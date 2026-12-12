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

"""Run exported model components while LeRobot owns observation preparation and control."""

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import yaml

from lerobot.utils.import_utils import _leapp_rt_available, require_package

from .values import flatten_values, unflatten_values

if TYPE_CHECKING or _leapp_rt_available:
    import lrt

if TYPE_CHECKING:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.lerobot_types import EnvTransition, PolicyAction
    from lerobot.policies.pretrained import PreTrainedPolicy
    from lerobot.processor import PolicyProcessorPipeline


def make_identity_processors() -> tuple[
    "PolicyProcessorPipeline[dict[str, Any], dict[str, Any]]",
    "PolicyProcessorPipeline[PolicyAction, PolicyAction]",
]:
    """Create host pipelines that preserve every prepared model input.

    Use these with ``LeappRunner.as_policy`` because the bundle already owns
    numerical preprocessing and action decoding. Auxiliary inputs such as
    diffusion noise must survive the native transition conversion unchanged.
    """
    # Standalone artifact replay must not import LeRobot's processor implementations.
    from lerobot.processor.converters import create_transition
    from lerobot.processor.factory import make_policy_processor_pipelines

    def preserve_batch(batch: dict[str, Any]) -> "EnvTransition":
        return create_transition(complementary_data=batch)

    preprocessor, postprocessor = make_policy_processor_pipelines([], [])
    preprocessor.to_transition = preserve_batch
    return preprocessor, postprocessor


def _tree_ports(tree: Mapping[str, Any]) -> set[str]:
    if tree["kind"] == "leaf":
        return {tree["port"]}
    children = tree.get("items", ())
    if isinstance(children, Mapping):
        children = children.values()
    return {port for child in children for port in _tree_ports(child)}


def _validate_shape(spec: Mapping[str, Any], shape: tuple[int, ...], name: str) -> None:
    """Check queued observations too, when no native session invocation occurs."""
    if len(shape) != len(spec["shape"]):
        raise ValueError(f"Observation {name!r}: expected rank {len(spec['shape'])}, got {len(shape)}")
    for index, (expected, actual) in enumerate(zip(spec["shape"], shape, strict=True)):
        if expected != -1:
            if actual != expected:
                raise ValueError(f"Observation {name!r}: expected fixed dimension {expected}, got {actual}")
            continue
        bounds = spec["axes"][index]["size"]
        minimum, maximum = (1, bounds[0]) if len(bounds) == 1 else bounds[:2]
        step = bounds[2] if len(bounds) == 3 else 1
        if not minimum <= actual <= maximum:
            raise ValueError(f"Observation {name!r}: dimension {index} must be in [{minimum}, {maximum}]")
        if (actual - minimum) % step:
            raise ValueError(
                f"Observation {name!r}: dimension {index} must follow step {step} from {minimum}"
            )


class LeappRunner:
    """Run a model-owned preprocessor, inference, and action decoder from a bundle.

    ``run`` preserves structured outputs, including auxiliary predictions. Input
    preparation, queues, and controllers remain in the caller. ``select_action``
    is an optional Python playback helper; its queue is never part of the model.

    Args:
        bundle_path: Path to the exported LEAPP YAML description.
        device: Native session device. Defaults to CPU; use ``cuda:0`` for GPU bundles.
    """

    def __init__(self, bundle_path: str | Path, *, device: str | torch.device = "cpu"):
        """Load the models and validate the deployment's named port contract."""
        require_package("leapp-rt", extra="leapp-runtime", import_name="lrt")
        self.bundle_path = Path(bundle_path)
        self.bundle = lrt.Bundle.open(self.bundle_path)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        elif self.device.type == "cpu":
            self.device = torch.device("cpu")
        self.config: dict[str, Any] = self.bundle.pipeline_configs().get("lerobot", {})
        # The SDK does not currently expose feedback edges through Bundle's public API.
        self._has_feedback = bool(
            yaml.safe_load(self.bundle_path.read_text())["pipeline"].get("feedback_flow")
        )
        self.schema_version = self.config.get("schema_version")
        if self.schema_version not in (1, 2):
            raise ValueError("The bundle requires LeRobot deployment schema_version 1 or 2.")
        self.input_ports = self.config.get("input_ports" if self.schema_version == 2 else "input_aliases", {})
        self.output_ports = self.config.get(
            "output_ports" if self.schema_version == 2 else "output_aliases", {}
        )
        # Existing clients may inspect the schema-1 names; values remain fully qualified ports.
        self.input_aliases, self.output_aliases = self.input_ports, self.output_ports
        for direction, ports, expected in (
            ("input", self.input_ports, self.bundle.pipeline_inputs()),
            ("output", self.output_ports, self.bundle.pipeline_outputs()),
        ):
            if (
                not isinstance(ports, dict)
                or any(not isinstance(key, str) or not isinstance(value, str) for key, value in ports.items())
                or len(set(ports.values())) != len(ports)
                or set(ports.values()) != set(expected)
            ):
                raise ValueError(
                    f"Bundle {direction} ports must name each live external {direction} exactly once."
                )
        self._input_tree = self.config.get("input_tree") if self.schema_version == 2 else None
        self._output_tree = self.config.get("output_tree") if self.schema_version == 2 else None
        if self.schema_version == 2 and (self._input_tree is None or self._output_tree is None):
            raise ValueError("Schema-2 bundles require input_tree and output_tree metadata.")
        self._known_inputs = _tree_ports(self._input_tree) if self._input_tree else set(self.input_ports)
        if not set(self.input_ports) <= self._known_inputs:
            raise ValueError("The input tree must describe each live input port.")
        if self._output_tree and _tree_ports(self._output_tree) != set(self.output_ports):
            raise ValueError("The output tree must describe each live output port exactly once.")
        self._input_specs = {
            name: self._port_description(port, "inputs") for name, port in self.input_ports.items()
        }
        self._input_devices = dict.fromkeys(self.input_ports, self.device)
        self._actions: deque[torch.Tensor] = deque()
        self._queued_shapes: dict[str, tuple[int, ...]] = {}
        self.session = lrt.Session.open(self.bundle, lrt.SessionOptions(device=str(self.device)))

    def _port_description(self, port: str, direction: str) -> dict[str, Any]:
        node_name, port_name = port.split("/", 1)
        info = self.bundle.input_info if direction == "inputs" else self.bundle.output_info
        spec = info(node_name, port_name)
        if spec is None:
            raise ValueError(f"Bundle port {port!r} requires a tensor contract")
        return {**spec.metadata, "name": spec.name, "dtype": spec.dtype, "shape": spec.shape}

    def _prepare_inputs(self, observation: Any) -> dict[str, Any]:
        values, _ = flatten_values(observation)
        if not set(self.input_ports) <= set(values) or not set(values) <= self._known_inputs:
            raise ValueError(
                f"Observation keys require {sorted(self.input_ports)} and allow {sorted(self._known_inputs)}; "
                f"got {sorted(values)}."
            )
        inputs: dict[str, Any] = {}
        for name, spec in self._input_specs.items():
            value = values[name]
            if spec.get("kind") == "string":
                if not isinstance(value, str):
                    raise TypeError(f"Observation {name!r} requires a Python string.")
                capacity = spec["shape"][1] - 8
                if len(value.encode("utf-8")) > capacity:
                    raise ValueError(f"Observation {name!r} exceeds its {capacity}-byte capacity.")
                packed = lrt.pack_string(self.bundle, self.input_ports[name], value)
                inputs[self.input_ports[name]] = torch.from_numpy(packed).to(self.device)
                continue
            if not isinstance(value, (np.ndarray, torch.Tensor)):
                raise TypeError(f"Observation {name!r} must be a NumPy array or Torch tensor.")
            dtype = str(value.dtype).removeprefix("torch.")
            if dtype != spec["dtype"]:
                raise ValueError(f"Observation {name!r} requires dtype={spec['dtype']}; got dtype={dtype}.")
            _validate_shape(spec, tuple(value.shape), name)
            # Own storage across device conversion and native execution.
            tensor = (
                torch.from_numpy(value.copy()) if isinstance(value, np.ndarray) else value.detach().clone()
            )
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"Observation {name!r} contains non-finite values.")
            inputs[self.input_ports[name]] = tensor.to(self.device).contiguous()
        return inputs

    def _run_flat(self, inputs: Any) -> dict[str, Any]:
        outputs = self.session.run(self._prepare_inputs(inputs))
        return {name: torch.from_dlpack(outputs[port]).clone() for name, port in self.output_ports.items()}

    def run(self, inputs: Any) -> Any:
        """Run live tensor/string inputs and restore the model's original output tree.

        Args:
            inputs: Model inputs matching the captured value tree. Unused fields
                present in its input template are optional; unknown fields fail.

        Returns:
            Owned nested tensor outputs, independent of future runs and resets.
        """
        outputs = self._run_flat(inputs)
        return unflatten_values(self._output_tree, outputs) if self._output_tree else outputs

    def _action_output(self) -> str:
        name = self.config.get("action_output")
        if not isinstance(name, str) or name not in self.output_ports:
            raise ValueError("Action prediction requires an action_output port in the bundle.")
        return name

    def predict_action_chunk(self, observation: Any) -> torch.Tensor:
        """Return the model's owned, decoded ``[batch, chunk, action]`` prediction.

        Args:
            observation: Prepared model observations in the exported input layout.

        Returns:
            A finite floating action chunk. Its bounded dimensions may vary.
        """
        name = self._action_output()
        chunk = self._run_flat(observation)[name]
        if (
            not isinstance(chunk, torch.Tensor)
            or chunk.ndim != 3
            or not chunk.is_floating_point()
            or not torch.isfinite(chunk).all()
        ):
            raise ValueError(
                "Exported action output must be a finite floating [batch, chunk, action] tensor."
            )
        return chunk

    def select_action(self, observation: Any) -> torch.Tensor:
        """Play decoded chunks using a caller-side queue.

        Args:
            observation: Prepared model observations, validated on every call.

        Returns:
            An owned ``[batch, action]`` tensor. Call ``invalidate_actions`` when
            conditioning changes; this discards queued actions without resetting state.
        """
        count = self.config.get("n_action_steps")
        if type(count) is not int or count <= 0:
            raise ValueError("Action scheduling requires a positive n_action_steps in the bundle.")
        inputs = self._prepare_inputs(observation)
        shapes = {key: tuple(value.shape) for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        if self._actions:
            if shapes != self._queued_shapes:
                raise ValueError("Call invalidate_actions() before changing input shapes during playback.")
        else:
            chunk = self.predict_action_chunk(observation)
            if count > chunk.shape[1]:
                raise ValueError("n_action_steps must not exceed the predicted chunk length.")
            self._actions.extend(chunk[:, :count].unbind(dim=1))
            self._queued_shapes = shapes
        return self._actions.popleft().clone()

    def invalidate_actions(self) -> None:
        """Discard only queued playback actions, preserving the model's feedback state."""
        self._actions.clear()
        self._queued_shapes.clear()

    def reset(self) -> None:
        """Discard playback actions and restore fixed feedback state from the bundle."""
        self.invalidate_actions()
        self.session.reset()

    def _policy_inputs(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        # Processor converters may add scalar transition bookkeeping. Select model
        # fields before flattening so that only declared live inputs cross the boundary.
        if self._input_tree is None:
            raise ValueError("PolicyRunner adaptation requires a schema-2 input tree.")
        roots = {
            key
            for key, tree in self._input_tree["items"].items()
            if _tree_ports(tree) & self.input_ports.keys()
        }
        values, _ = flatten_values({key: value for key, value in batch.items() if key in roots})
        return {name: values[name] for name in self.input_ports if name in values}

    def as_policy(self, config: "PreTrainedConfig") -> "PreTrainedPolicy":
        """Adapt this component to LeRobot's existing ``PolicyRunner``.

        Pass the caller's original policy config and ``make_identity_processors()``:
        the exported component already owns normalization and action decoding.
        This optional integration imports the policy base, but never the original
        policy implementation or its weights. RTC and separate text queries are
        not declared by this adapter; auxiliary predictions remain available via ``run``.

        Args:
            config: The original model's configuration for feature validation.
                Prediction and execution lengths come from the exported component,
                preserving policies whose declared contract overrides config defaults.

        Returns:
            An inference-only policy using the existing LeRobot chunk contract.
        """
        # This host-only adapter is optional; standalone bundle replay imports no policy code.
        from lerobot.policies.chunk import ChunkPolicySpec
        from lerobot.policies.pretrained import PreTrainedPolicy

        if not self.config.get("model_only", False) or self.config.get("input_format") == "raw":
            raise ValueError(
                "PolicyRunner adaptation requires a model_only bundle with prepared observations."
            )
        action = self._port_description(self.output_ports[self._action_output()], "outputs")
        shape = action["shape"]
        execution_steps = self.config.get("n_action_steps")
        if (
            len(shape) != 3
            or any(type(size) is not int or size <= 0 for size in shape[1:])
            or type(execution_steps) is not int
            or execution_steps <= 0
        ):
            raise ValueError(
                "PolicyRunner adaptation requires fixed action horizon/width and positive n_action_steps."
            )
        chunk_spec = ChunkPolicySpec(
            prediction_steps=shape[1],
            execution_steps=execution_steps,
            retains_session_state=self._has_feedback,
        )
        runner = self

        class ExportedPolicy(PreTrainedPolicy):
            config_class = type(config)
            name = "leapp_component"

            def __init__(self):
                super().__init__(deepcopy(config))

            def chunk_inference_spec(self):
                return chunk_spec

            def predict_action_chunk(self, batch, **kwargs):
                if kwargs:
                    raise ValueError("Exported PolicyRunner adaptation supports plain chunk inference only.")
                outputs = runner.run(runner._policy_inputs(batch))
                flat, _ = flatten_values(outputs)
                action = flat[runner._action_output()]
                if isinstance(outputs, Mapping) and outputs.get("prediction") is not None:
                    return {"action": action, "prediction": outputs["prediction"]}
                return action

            def select_action(self, batch, **kwargs):
                if kwargs:
                    raise ValueError("Exported playback supports plain chunk inference only.")
                return runner.select_action(runner._policy_inputs(batch))

            def reset(self):
                runner.reset()

            def drop_queued_actions(self):
                runner.invalidate_actions()

            def count_queued_actions(self):
                return len(runner._actions)

            def get_optim_params(self):
                raise RuntimeError("Exported components support inference only.")

            def forward(self, batch):
                raise RuntimeError("Exported components support inference only.")

        return ExportedPolicy().eval()
