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

"""Load native policy runners for export without introducing another inference path."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from lerobot.configs import FeatureType, PreTrainedConfig
from lerobot.inference import PolicyRunner
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.processor import DeviceProcessorStep, PolicyProcessorPipeline
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME
from lerobot.utils.feature_spec import FeatureSpec

from .patches import get_model_patches

_CHECKPOINT_CONVENTION = "checkpoint-declared-v1"


def _checkpoint_features(config: PreTrainedConfig) -> tuple[FeatureSpec, ...]:
    """Declare a fallback raw snapshot schema from checkpoint feature shapes.

    Native runner RGB observations are HWC uint8. Numeric PolicyFeatures normally
    omit a dtype, so the fallback explicitly chooses canonical float32. Callers
    with dataset or environment metadata should pass their original FeatureSpecs.
    """
    features = []
    for name, feature in (config.input_features or {}).items():
        shape = tuple(feature.shape)
        visual = feature.type == FeatureType.VISUAL
        if visual:
            if len(shape) != 3 or shape[0] != 3:
                raise ValueError(f"Checkpoint RGB feature {name!r} must have CHW shape with three channels")
            shape = (shape[1], shape[2], shape[0])
        features.append(
            FeatureSpec(
                name,
                shape,
                "uint8" if visual else str(getattr(feature, "dtype", "float32")).removeprefix("torch."),
                kind="rgb" if visual else "tensor",
                names=tuple(getattr(feature, "names", None) or ()),
                semantics=getattr(feature, "semantics", None) or _CHECKPOINT_CONVENTION,
            )
        )
    return tuple(features)


def _checkpoint_action(config: PreTrainedConfig) -> FeatureSpec:
    """Keep the checkpoint's known command order without guessing physical quantities."""
    feature = config.action_feature
    if feature is None:
        raise ValueError("A native runner requires a checkpoint action feature")
    return FeatureSpec(
        "action",
        tuple(feature.shape),
        "float32",
        names=tuple(getattr(config, "action_feature_names", None) or getattr(feature, "names", None) or ()),
        semantics=getattr(feature, "semantics", None) or _CHECKPOINT_CONVENTION,
    )


def load_policy_runner(
    checkpoint: str | Path,
    revision: str | None = None,
    *,
    device: str = "cpu",
    fps: float,
    features: Iterable[FeatureSpec] | None = None,
    action_feature: FeatureSpec | None = None,
    robot_type: str = "",
    descriptor: Any = None,
) -> PolicyRunner:
    """Strictly load checkpoint weights and saved processors into the native runner.

    ``fps`` is required because a checkpoint's numerical shapes do not establish
    its deployment control rate. Explicit source FeatureSpecs take precedence over
    the generic checkpoint-shape fallback. Inference remains ``runner.predict``.
    """
    if fps is None or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("The control rate must be finite and positive")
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
    runner = PolicyRunner(
        policy,
        preprocessor,
        postprocessor,
        action_interval=1.0 / fps,
        features=tuple(features) if features is not None else _checkpoint_features(config),
        action_feature=action_feature if action_feature is not None else _checkpoint_action(config),
        robot_type=robot_type,
    )
    runner.export_provenance = {  # type: ignore[attr-defined]
        "checkpoint": source,
        "checkpoint_revision": resolved_revision,
    }
    runner.export_descriptor = descriptor  # type: ignore[attr-defined]
    return runner


# Compatibility spelling; the returned object is always the native PolicyRunner.
load_model_component = load_policy_runner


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
