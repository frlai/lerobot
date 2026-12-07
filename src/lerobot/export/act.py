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

"""Compatibility entry points for the original raw-simulator ACT export example."""

from pathlib import Path
from typing import Any

import torch

from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import PolicyProcessorPipeline

from .component import ModelComponent, load_model_component
from .patches import ModelPatches

DEFAULT_ACT_CHECKPOINT = "aadarshram/act_pusht"
DEFAULT_ACT_REVISION = "864fd80821cccec9c6783e036684c46be52eda2a"


def _prepare_raw_observation(observations: dict[str, Any]) -> dict[str, Any]:
    arrays = {
        name: value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        for name, value in observations.items()
    }
    return prepare_canonical_observation(arrays)


class ACTPipeline(ModelComponent):
    """Keep the original raw HWC input spelling while delegating model computation.

    New integrations should prepare observations with LeRobot and use
    :class:`ModelComponent` at the canonical model-facing boundary.
    """

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        *,
        fps: float,
        provenance: dict[str, Any],
        patches: ModelPatches | None = None,
    ) -> None:
        """Adapt only the legacy input representation around the generic component."""
        super().__init__(
            policy,
            preprocessor,
            postprocessor,
            fps=fps,
            prepare=_prepare_raw_observation,
            provenance=provenance,
            patches=patches,
        )
        self.export_config["input_format"] = "raw"


def load_act_pipeline(
    checkpoint: str | Path,
    revision: str | None = None,
    *,
    fps: float = 10.0,
) -> ACTPipeline:
    """Load the native checkpoint using the original raw-input compatibility API."""
    component = load_model_component(checkpoint, revision, fps=fps)
    return ACTPipeline(
        component.policy,
        component.preprocessor,
        component.postprocessor,
        fps=fps,
        provenance=component.provenance,
        patches=component.patches,
    )
