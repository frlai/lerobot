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

"""Native camera negotiation must match pi0.5's existing resize and mask behavior."""

from types import SimpleNamespace

import pytest

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.feature_spec import FeatureSpec


def test_native_pi05_camera_contract_matches_its_preprocessing():
    policy = SimpleNamespace(
        config=SimpleNamespace(
            input_features={
                "observation.state": PolicyFeature(FeatureType.STATE, (8,)),
                "camera": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
                "empty_camera": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
            }
        )
    )
    state = FeatureSpec("observation.state", (8,), "float32", semantics="test-state")
    camera = FeatureSpec("camera", (256, 256, 3), "uint8", kind="rgb", semantics="test-camera")
    PI05Policy.validate_chunk_input_features(policy, (state, camera))
    with pytest.raises(ValueError, match="at least one camera"):
        PI05Policy.validate_chunk_input_features(policy, (state,))
    with pytest.raises(ValueError, match="all nonvisual inputs"):
        PI05Policy.validate_chunk_input_features(policy, (camera,))
    wrong_state = FeatureSpec("observation.state", (7,), "float32", semantics="test-state")
    with pytest.raises(ValueError, match="shape differs"):
        PI05Policy.validate_chunk_input_features(policy, (wrong_state, camera))
