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

"""Model-component capture with distributed IO boundaries and native LEAPP metadata."""

import gc
import math
import re
import shutil
from collections.abc import Iterable, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from traceback import clear_frames
from typing import TYPE_CHECKING, Any

import torch
import yaml

from lerobot.utils.import_utils import _leapp_available, require_package

from .annotations import semantic_descriptions
from .patches._leapp090 import compatibility_context
from .patches._processors import processor_cache_context
from .state import StateBinding, discover_states
from .values import clone_values, describe_values, flatten_values, unflatten_values

if TYPE_CHECKING or _leapp_available:
    import leapp


def _merge_items(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    for name, child in incoming.items():
        if name not in target:
            target[name] = child
        elif target[name]["kind"] == child["kind"] == "dict":
            _merge_items(target[name]["items"], child["items"])
        else:
            raise ValueError(f"Model IO path is already registered: {name!r}")


def discover_component(component: Any, samples: Iterable[Any]) -> dict[str, Any]:
    """Template an existing model component without introducing a second inference path."""
    from .capture import inference_entrypoint, record_inference

    batches = list(samples)
    if not batches:
        raise ValueError("At least one discovery sample is required")
    entrypoint = inference_entrypoint(component)
    if entrypoint is not None:
        owner = getattr(entrypoint, "__self__", None)
        if owner is None:
            raise ValueError("Native discovery requires an existing runner or its bound inference method")
        owner.reset()
        try:
            with record_inference(entrypoint) as record:
                entrypoint(batches[0])
            native_template: dict[str, Any] = {
                "inputs": describe_values(record.inputs),
                "outputs": describe_values(record.outputs),
            }
        finally:
            owner.reset()
        native_template["states"] = discover_states(entrypoint, batches)
        return native_template
    reset = getattr(component, "reset", lambda: None)
    reset()
    try:
        with torch.no_grad():
            outputs = component(clone_values(batches[0]))
        template: dict[str, Any] = {
            "inputs": describe_values(batches[0]),
            "outputs": describe_values(outputs),
        }
    finally:
        reset()
    template["states"] = discover_states(component, batches) if hasattr(component, "reset") else []
    return template


class ExportSession:
    """Collect model inputs and outputs at multiple sites within each inference call.

    ``inputs`` returns traced values; callers must use those returned values.
    ``outputs`` collects final model results. A sample's output boundary is
    finalized once on leaving ``sample()``, preserving all computation between
    distributed reads and writes. Playback and controllers belong outside samples.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        name: str = "policy",
        backend: str = "onnx",
        component: Any = None,
        config: Mapping[str, Any] | None = None,
        max_cached_io: int = 5,
        states: Iterable[StateBinding] = (),
        rtol: float = 1e-4,
        atol: float = 1e-4,
    ) -> None:
        """Configure one model graph and its optional state/patch declarations."""
        self.name, self.backend, self.component = name, backend, component
        if any(not math.isfinite(value) or value < 0 for value in (rtol, atol)):
            raise ValueError("Validation tolerances must be finite and nonnegative")
        self.rtol, self.atol = float(rtol), float(atol)
        self.bundle_path = Path(output_dir).resolve() / name / f"{name}.yaml"
        self.config = deepcopy(dict(config or {}))
        self.max_cached_io = max_cached_io
        patches = getattr(component, "patches", None)
        self.states = tuple(states) + tuple(getattr(patches, "states", ()))
        if len({state.name for state in self.states}) != len(self.states):
            raise ValueError("State names must be unique")
        self._patches = patches
        self._stack = ExitStack()
        self._sample_active = False
        self._sample_finalized = False
        self._sample_count = 0
        self._input_tree: dict[str, Any] | None = None
        self._output_tree: dict[str, Any] | None = None
        self._described: dict[str, set[str]] = {"inputs": set(), "outputs": set()}
        self._original_states: list[tuple[StateBinding, torch.Tensor, torch.Tensor]] = []
        self._pending_outputs: dict[str, Any] = {}
        self._input_values: dict[str, Any] = {}
        self._input_items: dict[str, Any] = {}
        self._output_items: dict[str, Any] = {}

    def __enter__(self) -> "ExportSession":
        """Install export-only patches and start a fresh LEAPP session."""
        require_package("leapp", "leapp")
        if not hasattr(leapp.annotate, "set_semantics"):
            raise RuntimeError("This integration requires LEAPP with merged deferred semantics (PR #61)")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.name):
            raise ValueError("Export name must be a Python identifier")
        if self.backend not in {"onnx", "onnx-dynamo", "onnx-torchscript", "pt2", "jit-trace"}:
            raise ValueError(f"Unsupported export backend: {self.backend!r}")
        if leapp.ExportManager.is_interpret_graph_enabled():
            raise RuntimeError("Cannot export inside an active LEAPP capture session")
        if self.bundle_path.parent.exists():
            raise FileExistsError(f"Export directory already exists: {self.bundle_path.parent}")
        try:
            self._stack.enter_context(compatibility_context())
            self._stack.enter_context(processor_cache_context(self.component))
            configure = getattr(self._patches, "configure", None)
            self._stack.enter_context(configure(self.component) if configure else nullcontext())
            functions = getattr(self._patches, "functions", ())
            if callable(functions):
                functions = functions(self.component)
            for state in self.states:
                value = state.getter()
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"State {state.name!r} must be a Torch tensor")
                self._original_states.append((state, value, value.detach().clone()))
            leapp.start(
                name=self.name,
                save_path=str(self.bundle_path.parent.parent),
                max_cached_io=self.max_cached_io,
                patching=list(functions),
            )
            # Static declarations can describe ports before their first values exist.
            for direction in ("inputs", "outputs"):
                descriptions = semantic_descriptions(self.component, direction)
                self._set_semantics(direction, descriptions)
            for state in self.states:
                if state.semantics:
                    fields = dict(state.semantics)
                    if fields.get("axes") is not None:
                        fields["axes"] = [
                            leapp.Axis(**axis) if isinstance(axis, Mapping) else axis
                            for axis in fields["axes"]
                        ]
                    leapp.annotate.set_semantics(
                        self.name,
                        states=[leapp.TensorSemantics(state.name, **fields)],
                        allow_unregistered_ports=True,
                    )
            return self
        except BaseException as error:
            try:
                if leapp.ExportManager.is_interpret_graph_enabled():
                    leapp.stop()
            except BaseException as stop_error:
                error.add_note(f"Stopping export capture also failed: {stop_error}")
            try:
                self._restore()
            except BaseException as restore_error:
                error.add_note(f"Restoring export state also failed: {restore_error}")
            self._remove_incomplete()
            raise

    def _set_semantics(self, direction: str, descriptions: list[Any]) -> None:
        pending = [item for item in descriptions if item.name not in self._described[direction]]
        if pending:
            leapp.annotate.set_semantics(self.name, **{direction: pending}, allow_unregistered_ports=True)
            self._described[direction].update(item.name for item in pending)

    @contextmanager
    def sample(self):
        """Capture one model invocation; state updates finalize with all collected outputs."""
        if self._sample_active:
            raise RuntimeError("Capture samples cannot be nested")
        self._sample_active = True
        self._sample_finalized = False
        self._pending_outputs, self._input_values = {}, {}
        self._input_items, self._output_items = {}, {}
        try:
            for binding in self.states:
                value = binding.getter()
                traced = leapp.annotate.state_tensors(self.name, {binding.name: value})
                binding.setter(traced.clone())
            yield self
            if not self._sample_finalized:
                self._finalize_sample()
        finally:
            self._sample_active = False

    def _finalize_sample(self) -> None:
        """Close a known numerical boundary before returning to native host bookkeeping."""
        if not self._sample_active or self._sample_finalized:
            raise RuntimeError("No unfinished capture sample")
        if not self._pending_outputs:
            raise ValueError("A model sample must publish at least one output")
        input_tree = {"kind": "dict", "items": self._input_items}
        output_tree = {"kind": "dict", "items": self._output_items}
        if self._input_tree is None:
            self._input_tree, self._output_tree = input_tree, output_tree
        elif input_tree != self._input_tree or output_tree != self._output_tree:
            raise ValueError("Model IO structure changed across capture samples")
        for binding in self.states:
            binding.setter(leapp.annotate.update_state(self.name, {binding.name: binding.getter()}))
        leapp.annotate.output_tensors(self.name, self._pending_outputs, export_with=self.backend)
        self._sample_count += 1
        self._sample_finalized = True

    def inputs(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Register another group of inputs at its actual model boundary."""
        if not self._sample_active:
            raise RuntimeError("Register inputs inside session.sample()")
        if not isinstance(values, Mapping) or not values:
            raise ValueError("Model inputs must be a nonempty named mapping")
        flat, tree = flatten_values(values)
        if any(isinstance(value, str) for value in flat.values()) and not hasattr(leapp, "string"):
            raise RuntimeError("String inputs require LEAPP 0.9 or newer with string tracing")
        if set(flat) & self._input_values.keys():
            raise ValueError(
                "Input ports must be registered once per sample; use distinct names for distinct reads"
            )
        self._set_semantics("inputs", semantic_descriptions(self.component, "inputs", flat))
        traced_flat = {}
        if flat:
            traced = leapp.annotate.input_tensors(self.name, clone_values(flat))
            traced_values = (traced,) if len(flat) == 1 else traced
            traced_flat = dict(zip(flat, traced_values, strict=True))
        self._input_values.update(traced_flat)
        _merge_items(self._input_items, tree["items"])
        return unflatten_values(tree, traced_flat)

    def outputs(self, values: Mapping[str, Any]) -> None:
        """Discover another group of final model outputs without prematurely closing the node."""
        if not self._sample_active:
            raise RuntimeError("Register outputs inside session.sample()")
        if not isinstance(values, Mapping) or not values:
            raise ValueError("Model outputs must be a nonempty named mapping")
        flat, tree = flatten_values(values)
        if any(isinstance(value, str) for value in flat.values()):
            raise TypeError("LEAPP model outputs must be tensors; string inputs may feed tokenization")
        if self._pending_outputs.keys() & flat.keys():
            raise ValueError("Output ports must be unique within a sample")
        self._set_semantics("outputs", semantic_descriptions(self.component, "outputs", flat))
        self._pending_outputs.update(flat)
        _merge_items(self._output_items, tree["items"])

    def _restore(self) -> None:
        failure: BaseException | None = None
        with torch.no_grad():
            for state, value, snapshot in self._original_states:
                try:
                    value.copy_(snapshot)
                    state.setter(value)
                except BaseException as error:
                    if failure is None:
                        failure = error
                    else:
                        failure.add_note(f"Restoring another bound state also failed: {error}")
        try:
            self._stack.close()
        except BaseException as error:
            if failure is None:
                failure = error
            else:
                failure.add_note(f"Closing export contexts also failed: {error}")
        if failure is not None:
            raise failure

    def _remove_incomplete(self) -> None:
        if self.bundle_path.parent.exists():
            shutil.rmtree(self.bundle_path.parent)

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Restore source objects and compile only completed successful captures."""
        failure = exc
        try:
            leapp.stop()
            if exc_type is not None:
                return
            if not self._sample_count:
                raise ValueError("At least one capture sample is required")
            metadata = {
                **self.config,
                "schema_version": 2,
                "input_tree": self._input_tree,
                "output_tree": self._output_tree,
                "validation": {"rtol": self.rtol, "atol": self.atol, "strict": True},
            }
            metadata.setdefault("provenance", {})["leapp_version"] = leapp.__version__
            backend_params = getattr(self._patches, "backend_params", {}).get(self.backend, {})
            if backend_params:
                # String capture currently rejects backend options at its IO
                # boundary. Configure the completed node before compilation.
                leapp.ExportManager().nodes[self.name].setup_backend(self.backend, dict(backend_params))
            leapp.compile_graph(
                visualize=False,
                validate=False,
                graph_configs=leapp.GraphConfigs(extra={"lerobot": metadata}),
            )
            # Runtime validation loads its own model. Release unused compiler
            # allocations first so both copies fit alongside the native policy.
            if torch.cuda.is_initialized():
                gc.collect()
                torch.cuda.empty_cache()
            validation_context = getattr(self._patches, "validation_context", None)
            with validation_context(self.component, self.backend) if validation_context else nullcontext():
                try:
                    leapp.ExportManager().validate_all_models(rtol=self.rtol, atol=self.atol, strict=True)
                except BaseException as error:
                    # Completed validator frames can retain its cloned weight
                    # snapshots. Keep traceback locations, release their locals.
                    clear_frames(error.__traceback__)
                    raise
                finally:
                    # Saved YAML owns the remaining port metadata. Release raw
                    # capture and compiled weights before restoring source VRAM.
                    self._pending_outputs.clear()
                    self._input_values.clear()
                    leapp.ExportManager().reset_nodes()
                    gc.collect()
                    if torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
            description = yaml.safe_load(self.bundle_path.read_text())
            # LEAPP owns pruning, variable shapes, and its public port names.
            for direction in ("input", "output"):
                ports = description["pipeline"][f"{direction}s"]
                metadata[f"{direction}_ports"] = {
                    port: f"{node}/{port}" for node, names in ports.items() for port in names
                }
            description["pipeline"]["configs"]["lerobot"] = metadata
            self.bundle_path.write_text(yaml.safe_dump(description, sort_keys=False))
        except BaseException as error:
            failure = error
            self._remove_incomplete()
            raise
        finally:
            try:
                try:
                    self._restore()
                except BaseException as restore_error:
                    if failure is None:
                        raise
                    failure.add_note(f"Restoring export state also failed: {restore_error}")
            finally:
                self._pending_outputs.clear()
                self._input_values.clear()
                leapp.ExportManager().reset_nodes()
                if torch.cuda.is_initialized():
                    gc.collect()
                    torch.cuda.empty_cache()
                if exc_type is not None:
                    self._remove_incomplete()


def export_pipeline(
    pipeline: Any,
    samples: Iterable[Any] | None = None,
    output_dir: str | Path | None = None,
    *,
    name: str = "policy",
    backend: str = "onnx",
    config: Mapping[str, Any] | None = None,
    states: Iterable[StateBinding] = (),
    rtol: float = 1e-4,
    atol: float = 1e-4,
    iterations: int | None = None,
    objects: Iterable[Any] = (),
) -> Path:
    """Capture an existing native inference entry point or a numerical callable."""
    from .capture import capture_inference, inference_entrypoint

    if output_dir is None:
        raise ValueError("An output_dir is required")
    sources = [entry for target in (pipeline, *objects) if (entry := inference_entrypoint(target))]
    sources = list({id(getattr(entry, "__self__", entry)): entry for entry in sources}.values())
    if len(sources) > 1:
        raise ValueError("Export one native inference owner at a time")
    entrypoint = sources[0] if sources else None
    if entrypoint is not None:
        return capture_inference(
            pipeline if callable(pipeline) else entrypoint,
            samples,
            output_dir,
            name=name,
            backend=backend,
            iterations=iterations,
            config=config,
            states=states,
            rtol=rtol,
            atol=atol,
            source=entrypoint,
        )
    if samples is None:
        raise ValueError("Supply input samples or a native inference entry point")
    if iterations is not None and (isinstance(iterations, bool) or iterations < 1):
        raise ValueError("iterations must be a positive integer")
    from itertools import islice

    batches = list(islice(samples, iterations))
    if not batches:
        raise ValueError("At least one capture sample is required")
    deployment = (
        config
        if config is not None
        else getattr(pipeline, "export_config", getattr(pipeline, "_leapp_deployment", {}))
    )
    session = ExportSession(
        output_dir,
        name=name,
        backend=backend,
        component=pipeline,
        config=deployment,
        max_cached_io=len(batches),
        states=states,
        rtol=rtol,
        atol=atol,
    )
    with session:
        for batch in batches:
            with session.sample():
                session.outputs(pipeline(session.inputs(batch)))
    return session.bundle_path
