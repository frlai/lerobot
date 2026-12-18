# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Activate passive boundaries while executing the application's native inference."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import torch

from .annotations import ExportBoundary, resolve_canonical_semantics
from .exporter import ExportSession
from .patches import get_model_patches
from .values import clone_values, flatten_values


class _BoundarySink(Protocol):
    def inputs(self, values: Mapping[str, Any]) -> dict[str, Any]: ...

    def outputs(self, values: Mapping[str, Any]) -> None: ...


@dataclass
class InferenceRecord:
    """Owned external values observed during one unchanged native invocation."""

    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)


class _Recorder:
    def __init__(self, record: InferenceRecord):
        self.record = record

    def inputs(self, values: Mapping[str, Any]) -> dict[str, Any]:
        self.record.inputs.update(clone_values(dict(values)))
        return dict(values)

    def outputs(self, values: Mapping[str, Any]) -> None:
        self.record.outputs.update(clone_values(dict(values)))


@contextmanager
def record_inference(target: Any) -> Iterator[InferenceRecord]:
    """Observe full numerical I/O while a caller executes its native inference path."""
    run = inference_entrypoint(target)
    if run is None:
        raise ValueError("A native inference entry point is required")
    declaration = getattr(run, "_export_boundary", None)
    if declaration is None or declaration.context is None:
        raise ValueError("The native inference boundary must expose its source context")
    context = declaration.context(getattr(run, "__self__", None))
    record = InferenceRecord()
    with activate_boundaries(context, _Recorder(record)):
        yield record


def inference_entrypoint(target: Any) -> Callable[..., Any] | None:
    """Find a native entry point from a bound method or an existing runner object."""
    boundary = getattr(target, "_export_boundary", None)
    if callable(target) and boundary is not None and boundary.kind == "inference":
        return target
    if not inspect.isfunction(target) and not inspect.ismethod(target):
        for name in dir(type(target)):
            declaration = getattr(getattr(type(target), name, None), "_export_boundary", None)
            if declaration is not None and declaration.kind == "inference":
                return getattr(target, name)
    return None


def _restore_attribute(stack: ExitStack, owner: Any, name: str, replacement: Any) -> None:
    """Restore an instance override or its original inherited definition exactly."""
    previous = vars(owner).get(name)
    present = name in vars(owner)
    setattr(owner, name, replacement)
    if present:
        stack.callback(setattr, owner, name, previous)
    else:
        stack.callback(delattr, owner, name)


def _plain(value: Any) -> Any:
    """Leave captured results on the host without carrying tracing into scheduling."""
    if isinstance(value, torch.Tensor):
        return getattr(value, "tensor", value)
    if isinstance(value, dict):
        return {name: _plain(child) for name, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_plain(child) for child in value)
    if isinstance(value, list):
        return [_plain(child) for child in value]
    return value


@contextmanager
def activate_boundaries(context: Mapping[str, Any], session: _BoundarySink) -> Iterator[None]:
    """Instrument declared reads/writes; never reproduce their inference orchestration."""
    from lerobot.processor import policy_output_to_transition, transition_to_prediction

    preprocessor, postprocessor, policy = (
        context["preprocessor"],
        context["postprocessor"],
        context["policy"],
    )
    pending: dict[str, Any] = {}
    active = ContextVar("lerobot_model_capture", default=False)
    with ExitStack() as stack:
        stack.callback(active.reset, active.set(False))
        classes = {}
        for processor in (preprocessor, postprocessor):
            owner = next(cls for cls in type(processor).__mro__ if "__call__" in vars(cls))
            method = vars(owner)["__call__"]
            boundary = getattr(method, "_export_boundary", None)
            if boundary is None or boundary.kind != "processor":
                raise ValueError("Native processor __call__ must declare its passive export boundary")
            classes[owner] = method

        def processor_wrapper(original):
            @wraps(original)
            def call(processor, data):
                if processor is preprocessor:
                    pending.clear()
                    token = active.set(True)
                    try:
                        return original(processor, session.inputs(data))
                    except BaseException:
                        active.reset(token)
                        raise
                if processor is postprocessor:
                    try:
                        result = original(processor, data)
                        outputs = {"action_chunk": result}
                        if pending:
                            outputs["prediction"] = dict(pending)
                        session.outputs(outputs)
                        if isinstance(session, ExportSession):
                            session._finalize_sample()
                        return _plain(result)
                    finally:
                        active.set(False)
                return original(processor, data)

            return call

        for owner, original in classes.items():
            _restore_attribute(stack, owner, "__call__", processor_wrapper(original))

        prediction = getattr(policy, "predict_action_chunk", None)
        if prediction is not None:
            declared = any(
                getattr(getattr(cls, "predict_action_chunk", None), "_export_boundary", None)
                for cls in type(policy).__mro__
            )
            if declared:

                @wraps(prediction)
                def predict(*args, **kwargs):
                    try:
                        result = prediction(*args, **kwargs)
                    except BaseException:
                        active.set(False)
                        raise
                    if active.get():
                        pending.update(transition_to_prediction(policy_output_to_transition(result)) or {})
                    return result

                _restore_attribute(stack, policy, "predict_action_chunk", predict)

        # Imported aliases must call the same activated function. The decorator
        # itself has no registry or import side effects.
        aliases = []
        for module in tuple(sys.modules.values()):
            module_name = getattr(module, "__name__", "")
            if module is None or not (
                module_name.startswith("lerobot.") or module_name in context.get("modules", ())
            ):
                continue
            for name, function in tuple(vars(module).items()):
                if not inspect.isfunction(function):
                    continue
                boundary = getattr(function, "_export_boundary", None)
                if boundary is not None and boundary.kind in {"input", "output"}:
                    aliases.append((module, name, function, boundary))
        wrappers = {}
        for module, name, function, boundary in aliases:
            if function not in wrappers:

                def input_wrapper(original: Callable, declaration: ExportBoundary):
                    @wraps(original)
                    def read(*args, **kwargs):
                        value = original(*args, **kwargs)
                        if not active.get():
                            return value
                        values = {declaration.name: value} if declaration.name is not None else value
                        if declaration.kind == "output":
                            session.outputs(values)
                            return value
                        traced = session.inputs(values)
                        return traced[declaration.name] if declaration.name is not None else traced

                    return read

                wrappers[function] = input_wrapper(function, boundary)
            _restore_attribute(stack, module, name, wrappers[function])
        yield


def capture_inference(
    run: Callable[..., Any],
    samples: Iterable[Any] | None,
    output_dir: str | Path,
    *,
    name: str,
    backend: str,
    iterations: int | None,
    config: Mapping[str, Any] | None,
    states: Iterable[Any],
    rtol: float,
    atol: float,
    source: Callable[..., Any] | None = None,
) -> Path:
    """Run existing inference N times, capturing the numerical path at its boundaries."""
    if iterations is not None and (isinstance(iterations, bool) or iterations < 1):
        raise ValueError("iterations must be a positive integer")
    batches = list(islice(samples, iterations)) if samples is not None else [None] * (iterations or 5)
    if not batches:
        raise ValueError("At least one native inference iteration is required")
    source = source or run
    declaration = getattr(source, "_export_boundary", None)
    if declaration is None or declaration.context is None:
        raise ValueError("The native inference boundary must expose its source context")
    context = dict(declaration.context(getattr(source, "__self__", None)))
    context["owner"] = getattr(source, "__self__", None)
    context["modules"] = {run.__module__, source.__module__}
    policy = context["policy"]
    if policy.config.type == "tdmpc":
        from .tdmpc import _export_native_tdmpc

        return _export_native_tdmpc(
            (lambda _: run()) if samples is None else run,
            batches,
            output_dir,
            context=context,
            backend=backend,
            config=config,
            rtol=rtol,
            atol=atol,
        )
    if context.get("full_chunk") is False:
        raise ValueError(
            "Capture full-chunk inference through PolicyRunner.predict; playback stays on the host"
        )
    spec = policy.chunk_inference_spec()
    deployment = {
        "action_output": "action_chunk",
        "n_action_steps": spec.execution_steps,
        "model_only": True,
        "input_format": "canonical",
        "capture_entrypoint": f"{source.__module__}.{source.__qualname__}",
        "provenance": dict(context.get("provenance", {})),
        **dict(config or {}),
    }
    if context.get("control_fps") is not None:
        deployment["control_fps"] = context["control_fps"]
    semantics = resolve_canonical_semantics(context)
    for carrier in (source, run):
        declared = getattr(carrier, "semantics", {})
        for direction in ("inputs", "outputs"):
            semantics[direction].update(declared.get(direction, {}))
    component = SimpleNamespace(
        **context,
        patches=get_model_patches(policy.config.type),
        semantics=semantics,
    )
    session = ExportSession(
        output_dir,
        name=name,
        backend=backend,
        component=component,
        config=deployment,
        states=states,
        max_cached_io=len(batches),
        rtol=rtol,
        atol=atol,
    )
    with session, activate_boundaries(context, session):
        for sample in batches:
            with session.sample():
                run(sample) if samples is not None else run()
    return session.bundle_path


def capture_method(
    run: Callable[..., Any],
    samples: Iterable[Any],
    output_dir: str | Path,
    *,
    target: tuple[Any, str],
    name: str,
    backend: str,
    context: Mapping[str, Any],
    semantics: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    max_cached_io: int = 16,
    output_fields: Iterable[str] | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Path:
    """Capture one declared numerical component during native controller execution.

    The caller still executes its original planner and processors. Independent
    export passes are needed when that host repeatedly invokes components: one
    executable graph cannot represent the controller's repeated calls as a DAG.
    """
    owner, attribute = target
    original = getattr(owner, attribute)
    declaration = getattr(original, "_export_boundary", None)
    if declaration is None or declaration.kind not in {"processor", "component"}:
        raise ValueError(f"{attribute} must have a passive component or processor declaration")
    signature = inspect.signature(original)
    component = SimpleNamespace(**context, semantics=dict(semantics or {}))
    session = ExportSession(
        output_dir,
        name=name,
        backend=backend,
        component=component,
        config=config,
        max_cached_io=max_cached_io,
        rtol=rtol,
        atol=atol,
    )
    calls = 0
    output_fields = tuple(output_fields) if output_fields is not None else None
    static_arguments: dict[str, Any] | None = None
    observed_shapes: list[dict[str, list[int]]] = []

    @wraps(original)
    def capture(*args, **kwargs):
        nonlocal calls, static_arguments
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        # Scalar control arguments stay in the native host. They are not model
        # inputs; a different branch requires a separately qualified component.
        values = {
            key: value
            for key, value in bound.arguments.items()
            if isinstance(value, (torch.Tensor, Mapping, tuple, list))
        }
        static = {key: value for key, value in bound.arguments.items() if key not in values}
        if static_arguments is None:
            static_arguments = static
        elif static != static_arguments:
            raise ValueError(f"Native component {name!r} changed its scalar control arguments")
        flat, _ = flatten_values(values)
        shapes = {key: list(value.shape) for key, value in flat.items() if isinstance(value, torch.Tensor)}
        if shapes not in observed_shapes:
            observed_shapes.append(shapes)
        with session.sample():
            bound.arguments.update(session.inputs(values))
            result = original(*bound.args, **bound.kwargs)
            published = {key: result[key] for key in output_fields} if output_fields is not None else result
            session.outputs({"result": published})
        calls += 1
        return _plain(result)

    with session, ExitStack() as stack:
        if attribute == "__call__":
            cls = next(cls for cls in type(owner).__mro__ if attribute in vars(cls))
            class_original = vars(cls)[attribute]

            @wraps(class_original)
            def call(instance, *args, **kwargs):
                if instance is owner:
                    return capture(*args, **kwargs)
                return class_original(instance, *args, **kwargs)

            _restore_attribute(stack, cls, attribute, call)
        else:
            _restore_attribute(stack, owner, attribute, capture)
        for sample in samples:
            run(sample)
        session.config.update(
            native_calls=calls,
            observed_input_shapes=observed_shapes,
            static_arguments=static_arguments or {},
        )
    if not calls:
        raise ValueError(f"Native inference did not execute component {name!r}")
    return session.bundle_path
