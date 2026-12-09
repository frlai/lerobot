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

"""Check qualification input ownership and host schema without a multi-billion-parameter fixture."""

from types import SimpleNamespace

import numpy as np
import torch

from examples.leapp.qualify_pi05 import fresh_cases, make_noise, model_inputs, serving_contract
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.utils.feature_spec import FeatureSpec


def test_simulation_inputs_keep_raw_task_and_explicit_seeded_noise():
    config = SimpleNamespace(chunk_size=4, max_action_dim=3)
    raw = {
        "observation.images.image": np.full((1, 4, 5, 3), 128, np.uint8),
        "observation.state": np.zeros((1, 8), np.float32),
    }
    noise = make_noise(config, 1000)
    torch.testing.assert_close(noise, make_noise(config, 1000), rtol=0, atol=0)
    assert not torch.equal(noise, make_noise(config, 1001))
    sample = model_inputs(raw, "pick_up the bowl\n", noise)
    assert sample["task"] == ["pick_up the bowl\n"]
    assert sample["observation.images.image"].shape == (1, 3, 4, 5)
    torch.testing.assert_close(sample["observation.images.image"], torch.full((1, 3, 4, 5), 128 / 255))
    cases = fresh_cases(sample, config)
    assert len(cases) == 20
    assert cases["prompt"]["task"] != cases["held_out"]["task"]
    torch.testing.assert_close(cases["state"]["observation.state"][:, :3], torch.full((1, 3), 0.01))
    torch.testing.assert_close(sample["observation.state"], torch.zeros(1, 8))
    torch.testing.assert_close(cases["prompt"]["noise"], cases["held_out"]["noise"], rtol=0, atol=0)
    assert not torch.equal(cases["noise"]["noise"], cases["held_out"]["noise"])
    cases["held_out"]["noise"].zero_()
    torch.testing.assert_close(noise, make_noise(config, 1000), rtol=0, atol=0)


def test_serving_schema_excludes_internal_camera_padding_and_preserves_original_config():
    image = "observation.images.image"
    placeholder = "observation.images.empty_camera_0"
    config = SimpleNamespace(
        chunk_size=50,
        max_action_dim=32,
        input_features={
            image: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            placeholder: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
    )
    descriptor = SimpleNamespace(
        features=(
            FeatureSpec(image, (256, 256, 3), "uint8", kind="rgb", semantics="libero RGB"),
            FeatureSpec("observation.state", (8,), "float32", semantics="libero state"),
        )
    )
    serving, features = serving_contract(config, descriptor)
    assert set(serving.input_features) == {image, "observation.state", "noise"}
    assert set(config.input_features) == {image, "observation.state", placeholder}
    assert features[-1].name == "noise"
    assert features[-1].shape == (50, 32)
    assert serving.input_features[image] is not config.input_features[image]
