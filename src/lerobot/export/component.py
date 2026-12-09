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

"""A model-owned processor/inference component, independent of rollout scheduling."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from lerobot.configs import PreTrainedConfig
from lerobot.policies.chunk import ExecutionMode
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import (
    DeviceProcessorStep,
    PolicyProcessorPipeline,
    policy_output_to_transition,
    transition_to_policy_action,
    transition_to_prediction,
)
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

from .annotations import discover_semantics
from .patches import ModelPatches, get_model_patches


class ModelComponent:
    """Execute native preprocessing, direct chunk inference, and action postprocessing.

    Inputs have already undergone LeRobot's ordinary observation preparation:
    canonical keys, float BCHW images, state tensors, and task fields. ``prepare``
    is an explicit compatibility boundary for callers using another representation.
    Playback, controller dispatch, and observation acquisition remain with LeRobot.
    The policy author's ``chunk_inference_spec`` declares that its canonical
    processor pair supports full chunks. A caller supplying a different pair
    must qualify that behavior; layout checks alone cannot prove it. Model-owned
    memory needs state discovery and explicit bindings before export.
    """

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        *,
        fps: float | None = None,
        prepare: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        provenance: Mapping[str, Any] | None = None,
        patches: ModelPatches | None = None,
    ) -> None:
        """Honor the policy author's direct-chunk contract and declare export ownership."""
        if fps is not None and (isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0):
            raise ValueError("The control rate must be finite and positive")
        self.chunk_spec = policy.chunk_inference_spec()
        if not self.chunk_spec.current_observation_only or ExecutionMode.CHUNK not in self.chunk_spec.modes:
            raise ValueError("ModelComponent requires the policy's declared current-observation chunk mode")
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.prepare = prepare
        self.provenance = dict(provenance or {})
        self.patches = patches if patches is not None else get_model_patches(policy.config.type)
        self.inference_inputs = dict(self.patches.inference_inputs)
        self.export_config: dict[str, Any] = {
            "action_output": "action_chunk",
            "n_action_steps": self.chunk_spec.execution_steps,
            "provenance": self.provenance,
            "model_only": True,
            "input_format": "canonical",
        }
        if fps is not None:
            self.export_config["control_fps"] = fps
        self.semantics = discover_semantics(policy, preprocessor, fps=fps)
        if self.inference_inputs:
            self.export_config["inference_inputs"] = self.inference_inputs

    @property
    def _leapp_deployment(self) -> dict[str, Any]:
        """Read the public configuration through the original integration spelling."""
        return self.export_config

    @property
    def _leapp_semantics(self) -> dict[str, Any]:
        """Read the public semantics through the original integration spelling."""
        return self.semantics

    @torch.no_grad()
    def __call__(self, observations: dict[str, Any]) -> dict[str, Any]:
        """Run the existing native inference path and preserve auxiliary predictions."""
        inputs = dict(self.prepare(observations) if self.prepare is not None else observations)
        missing = set(self.inference_inputs.values()) - inputs.keys()
        if missing:
            raise ValueError(f"Model inference requires external inputs: {sorted(missing)}")
        inference_kwargs = {name: inputs[key] for name, key in self.inference_inputs.items()}
        for key in set(self.inference_inputs.values()):
            inputs.pop(key)
        batch = self.preprocessor(inputs)
        transition = policy_output_to_transition(self.policy.predict_action_chunk(batch, **inference_kwargs))
        actions = transition_to_policy_action(transition)
        if actions.ndim != 3 or actions.shape[1] != self.chunk_spec.prediction_steps:
            raise ValueError(
                "Policy action chunk does not match its declared [batch, prediction_steps, action] layout"
            )
        canonical = self.postprocessor(actions)
        if (
            not isinstance(canonical, torch.Tensor)
            or canonical.ndim != 3
            or canonical.shape[:2] != actions.shape[:2]
        ):
            raise ValueError(
                "The native postprocessor must preserve the declared action chunk batch and horizon"
            )
        outputs: dict[str, Any] = {"action_chunk": canonical}
        prediction = transition_to_prediction(transition)
        if prediction:
            outputs["prediction"] = prediction
        return outputs

    def reset(self) -> None:
        """Reset native model-owned session state without implementing playback."""
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()


def load_model_component(
    checkpoint: str | Path,
    revision: str | None = None,
    *,
    device: str = "cpu",
    fps: float | None = None,
) -> ModelComponent:
    """Strictly load the native policy class and saved processors from one revision."""
    source = str(checkpoint)
    resolved_revision = revision
    if not Path(source).is_dir() and not (revision and re.fullmatch(r"[0-9a-f]{40}", revision)):
        resolved_revision = HfApi().model_info(source, revision=revision).sha
    config = PreTrainedConfig.from_pretrained(
        source, revision=resolved_revision, cli_overrides=[f"--device={device}"]
    )
    patches = get_model_patches(config.type)
    context = patches.configure_config(config) if patches.configure_config is not None else nullcontext()
    with context:
        policy = get_policy_class(config.type).from_pretrained(
            source, config=config, revision=resolved_revision, strict=True
        )
    cpu = torch.device(device).type == "cpu"
    preprocessor, postprocessor = make_pre_post_processors(
        config,
        pretrained_path=source,
        pretrained_revision=resolved_revision,
        preprocessor_overrides=_cpu_processor_overrides(
            source, f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json", resolved_revision
        )
        if cpu
        else None,
        postprocessor_overrides=_cpu_processor_overrides(
            source, f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json", resolved_revision
        )
        if cpu
        else None,
    )
    for step in preprocessor.steps:
        if isinstance(step, DeviceProcessorStep):
            step.device = device
            step.__post_init__()
    return ModelComponent(
        policy,
        preprocessor,
        postprocessor,
        fps=fps,
        provenance={"checkpoint": source, "checkpoint_revision": resolved_revision},
        patches=patches,
    )


def _cpu_processor_overrides(source: str, filename: str, revision: str | None) -> dict[str, Any] | None:
    """Override saved Torch devices before processor constructors can initialize CUDA."""
    if Path(source).is_dir():
        path = Path(source) / filename
        if not path.is_file():
            return None  # A policy-specific factory may own other processor files.
    else:
        try:
            path = Path(hf_hub_download(source, filename=filename, revision=revision))
        except EntryNotFoundError:
            return None
    saved, _ = PolicyProcessorPipeline._load_config(str(path), filename, {})
    overrides = {}
    for step in saved["steps"]:
        saved_device = step.get("config", {}).get("device")
        if not isinstance(saved_device, str):
            continue
        try:
            torch.device(saved_device)
        except (RuntimeError, ValueError):
            continue
        key = step.get("registry_name") or step["class"].rsplit(".", 1)[-1]
        overrides[key] = {"device": "cpu"}
    return overrides or None
