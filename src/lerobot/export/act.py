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

"""ACT checkpoint defaults and a compatibility loader for the native PolicyRunner."""

from collections.abc import Iterable
from pathlib import Path

from lerobot.inference import PolicyRunner
from lerobot.utils.feature_spec import FeatureSpec

from .component import load_policy_runner

DEFAULT_ACT_CHECKPOINT = "aadarshram/act_pusht"
DEFAULT_ACT_REVISION = "864fd80821cccec9c6783e036684c46be52eda2a"


def load_act_pipeline(
    checkpoint: str | Path,
    revision: str | None = None,
    *,
    fps: float = 10.0,
    device: str = "cpu",
    features: Iterable[FeatureSpec] | None = None,
    action_feature: FeatureSpec | None = None,
    robot_type: str = "",
) -> PolicyRunner:
    """Load native ACT inference; callers supply ordinary ObservationSnapshots."""
    return load_policy_runner(
        checkpoint,
        revision,
        device=device,
        fps=fps,
        features=features,
        action_feature=action_feature,
        robot_type=robot_type,
    )
