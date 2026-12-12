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

"""Capture native TD-MPC calls and deploy them inside the unchanged controller."""

from __future__ import annotations

import inspect
import json
import random
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .annotations import resolve_canonical_semantics
from .runtime import LeappRunner
from .values import clone_values, flatten_values


def _observe_native_calls(run, samples, targets, *, fields, device_type):
    """Own representative calls while the application advances exactly once."""
    from .capture import _restore_attribute

    records = {name: [] for name in targets}
    counts = dict.fromkeys(targets, 0)
    observed_shapes = {name: [] for name in targets}

    def observe(name, original):
        signature = inspect.signature(original)

        @wraps(original)
        def call(*args, **kwargs):
            counts[name] += 1
            bound = signature.bind(*args, **kwargs)
            values = {
                key: value
                for key, value in bound.arguments.items()
                if isinstance(value, (torch.Tensor, Mapping, tuple, list))
            }
            flat, _ = flatten_values(values)
            shapes = {
                key: list(value.shape) for key, value in flat.items() if isinstance(value, torch.Tensor)
            }
            if shapes not in observed_shapes[name]:
                observed_shapes[name].append(shapes)
            saved = records[name]
            retain = len(saved) < 16 or not any(record["shapes"] == shapes for record in saved)
            if retain:
                record = {
                    "args": clone_values(args),
                    "kwargs": clone_values(kwargs),
                    "shapes": shapes,
                    "inference_mode": torch.is_inference_mode_enabled(),
                    "grad_enabled": torch.is_grad_enabled(),
                    "autocast_enabled": torch.is_autocast_enabled(device_type),
                    "autocast_dtype": torch.get_autocast_dtype(device_type),
                }
            result = original(*args, **kwargs)
            if retain:
                published = {key: result[key] for key in fields} if name == "preprocessor" else result
                record["result"] = clone_values(published)
                if len(saved) < 16:
                    saved.append(record)
                else:
                    # Keep every observed shape, even after a long actor rollout.
                    duplicate = next(
                        (
                            i
                            for i, item in enumerate(saved)
                            if sum(other["shapes"] == item["shapes"] for other in saved) > 1
                        ),
                        None,
                    )
                    if duplicate is None:
                        raise ValueError(f"More than 16 distinct native shapes for component {name!r}")
                    saved[duplicate] = record
            return result

        return call

    with ExitStack() as stack:
        classes = {}
        for name, (owner, attribute) in targets.items():
            wrapped = observe(name, getattr(owner, attribute))
            if attribute == "__call__":
                cls = next(cls for cls in type(owner).__mro__ if attribute in vars(cls))
                original, dispatch = classes.setdefault(cls, (vars(cls)[attribute], {}))
                dispatch[id(owner)] = wrapped
            else:
                _restore_attribute(stack, owner, attribute, wrapped)
        for cls, (original, dispatch) in classes.items():

            def processor_call(original, dispatch):
                @wraps(original)
                def call(instance, *args, **kwargs):
                    selected = dispatch.get(id(instance))
                    return (
                        selected(*args, **kwargs)
                        if selected is not None
                        else original(instance, *args, **kwargs)
                    )

                return call

            _restore_attribute(stack, cls, "__call__", processor_call(original, dispatch))
        for sample in samples:
            run(sample)
    return records, counts, observed_shapes


def _export_native_tdmpc(
    run: Callable,
    samples: Sequence[Any],
    output_dir: str | Path,
    *,
    context: Mapping[str, Any],
    backend: str,
    rtol: float,
    atol: float,
    config: Mapping[str, Any] | None = None,
) -> Path:
    """Select observed numerical methods while replaying original native inference."""
    from .capture import capture_method

    policy = context["policy"]
    if policy.training or not policy.config.use_mpc:
        raise ValueError("Native TD-MPC export requires an evaluation-mode MPC policy.")
    components = {}
    for attribute in dir(type(policy.model)):
        method = getattr(policy.model, attribute)
        boundary = getattr(method, "_export_boundary", None)
        if boundary is not None and boundary.kind == "component":
            components[boundary.name] = (policy.model, attribute)
    targets = {
        "preprocessor": (context["preprocessor"], "__call__"),
        **components,
        "postprocessor": (context["postprocessor"], "__call__"),
    }
    source_semantics = resolve_canonical_semantics(context)
    output = Path(output_dir).resolve()
    calls = {}
    owner = context.get("owner")
    device_type = getattr(owner, "_device", next(policy.parameters()).device).type
    records, counts, observed_shapes = _observe_native_calls(
        run,
        samples,
        targets,
        fields=tuple(policy.config.input_features),
        device_type=device_type,
    )
    missing = [name for name, calls_recorded in records.items() if not calls_recorded]
    if missing:
        raise ValueError(f"Native inference did not execute components: {missing}")
    # Compilation preserves the application's exact state after its N callbacks.
    torch_state, numpy_state, python_state = (
        torch.random.get_rng_state(),
        np.random.get_state(),
        random.getstate(),
    )
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        for name, target in targets.items():
            semantics: dict[str, Any] = {}
            if name == "preprocessor":
                semantics = {
                    "inputs": {f"data.{key}": value for key, value in source_semantics["inputs"].items()}
                }
            elif name == "postprocessor":
                action = dict(source_semantics["outputs"].get("action_chunk", {}))
                if action.get("axes"):
                    action["axes"] = [action["axes"][0], *action["axes"][2:]]
                semantics = {"outputs": {"result": action}}
            elif name == "actor" and policy.config.n_pi_samples:
                lower = policy.config.n_pi_samples
                upper = lower + policy.config.n_gaussian_samples
                semantics = {"inputs": {"z": {"axes": [{"size": (lower, upper)}, None, None]}}}

            def replay(record, target=target, name=name):
                with (
                    torch.inference_mode(record["inference_mode"]),
                    torch.set_grad_enabled(record["grad_enabled"]),
                    torch.autocast(
                        device_type, enabled=record["autocast_enabled"], dtype=record["autocast_dtype"]
                    ),
                ):
                    result = getattr(target[0], target[1])(
                        *clone_values(record["args"]), **clone_values(record["kwargs"])
                    )
                published = (
                    {key: result[key] for key in policy.config.input_features}
                    if name == "preprocessor"
                    else result
                )
                torch.testing.assert_close(published, record["result"], rtol=rtol, atol=atol)

            path = capture_method(
                replay,
                records[name],
                output,
                target=target,
                name=name,
                backend=backend,
                context=context,
                semantics=semantics,
                output_fields=tuple(policy.config.input_features) if name == "preprocessor" else None,
                config={
                    "component": "tdmpc_native",
                    "method": target[1],
                    "capture_execution": "recorded_method_replay",
                    "source_inference_iterations": len(samples),
                    "source_native_calls": counts[name],
                    "replayed_method_calls": len(records[name]),
                    "source_observed_input_shapes": observed_shapes[name],
                    **dict(config or {}),
                },
                max_cached_io=16,
                rtol=rtol,
                atol=atol,
            )
            calls[name] = str(path.relative_to(output))
    finally:
        torch.random.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    policy.config.save_pretrained(output / "config")
    manifest = output / "tdmpc.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "source_inference_iterations": len(samples),
                "capture_execution": "single_native_pass_then_recorded_method_replay",
                "components": calls,
                "methods": {name: attribute for name, (_, attribute) in targets.items()},
                "config": "config",
                "provenance": dict(context.get("provenance", {})),
                "host_owns": ["native_controller", "warm_start", "queues", "random_sampling"],
                "unobserved": {"V": "Training-only value method is not invoked by native MPC inference."},
            },
            indent=2,
        )
        + "\n"
    )
    return manifest


def _bind_method(model: nn.Module, attribute: str, runner: LeappRunner, counts: dict[str, int], name: str):
    original = getattr(model, attribute)
    signature = inspect.signature(original)

    @wraps(original)
    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = {
            key: value
            for key, value in bound.arguments.items()
            if isinstance(value, (torch.Tensor, Mapping, tuple, list))
        }
        static = {key: value for key, value in bound.arguments.items() if key not in values}
        expected = runner.config.get("static_arguments", {})
        if static != expected:
            raise ValueError(f"Native component {name!r} received uncaptured scalar arguments: {static}")
        counts[name] += 1
        return runner.run(values)["result"]

    setattr(model, attribute, call)


def load_tdmpc_model(manifest_path: str | Path) -> nn.Module:
    """Bind exported learned methods to the original native TDMPCTOLD controller API.

    Native ``pi`` still owns Gaussian noise. All original learned modules are
    removed after binding, so no eager neural weights can serve as a fallback.
    """
    # Deployment reuses native stochastic methods, rather than maintaining copies.
    from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
    from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCTOLD

    path = Path(manifest_path)
    description = json.loads(path.read_text())
    if description.get("schema_version") != 2:
        raise ValueError("Native TD-MPC deployment requires manifest schema2.")
    config = TDMPCConfig.from_pretrained(path.parent / description["config"])
    with torch.random.fork_rng(devices=[]):
        model = TDMPCTOLD(config)
    runners = {
        name: LeappRunner(path.parent / relative)
        for name, relative in description["components"].items()
        if name not in ("preprocessor", "postprocessor")
    }
    counts = dict.fromkeys(runners, 0)
    for name, runner in runners.items():
        _bind_method(model, description["methods"][name], runner, counts, name)
    for attribute in tuple(model._modules):
        delattr(model, attribute)

    def unavailable_value(*args, **kwargs):
        raise RuntimeError("V was not observed in native MPC inference and was not exported.")

    device = next(iter(runners["encoder"]._input_devices.values()))
    model.register_parameter(
        "_device_anchor", nn.Parameter(torch.empty(0, device=device), requires_grad=False)
    )
    for attribute, value in {
        "V": unavailable_value,
        "runners": runners,
        "call_counts": counts,
        "description": description,
    }.items():
        setattr(model, attribute, value)
    return model.eval()


class _ProcessorAdapter:
    def __init__(self, bundle_path: Path):
        self.runner = LeappRunner(bundle_path)
        self.call_count = 0

    def __call__(self, values):
        self.call_count += 1
        return self.runner.run({"data": values})["result"]

    def reset(self):
        self.runner.reset()


def load_tdmpc_processors(manifest_path: str | Path) -> tuple[Callable, Callable]:
    """Load captured native processor calls with their original data/result trees."""
    path = Path(manifest_path)
    components = json.loads(path.read_text())["components"]
    return (
        _ProcessorAdapter(path.parent / components["preprocessor"]),
        _ProcessorAdapter(path.parent / components["postprocessor"]),
    )
