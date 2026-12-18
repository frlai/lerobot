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
import pytest
import torch

pytest.importorskip("leapp")

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.inference import PolicyRunner
from lerobot.policies.chunk import ChunkPolicySpec
from lerobot.policies.common import flow_matching
from lerobot.processor import (
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    UnnormalizerProcessorStep,
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from lerobot.utils.feature_spec import FeatureSpec
from reproduction import qualify_pi05
from reproduction.qualify_pi05 import (
    check_chunk_postprocessing,
    fresh_cases,
    native_record,
    observation_snapshot,
    serving_contract,
)


def test_simulation_inputs_keep_raw_values_and_native_rng_seeds():
    """Preserve raw simulator pixels and reproducible native noise."""
    raw = {
        "observation.images.image": np.full((1, 4, 5, 3), 128, np.uint8),
        "observation.state": np.zeros((1, 8), np.float32),
    }
    sample = observation_snapshot(raw, "pick_up the bowl\n")
    assert sample.task == "pick_up the bowl\n"
    assert sample.features["observation.images.image"].shape == (4, 5, 3)
    assert sample.features["observation.images.image"].dtype == np.uint8
    cases = fresh_cases(sample)
    assert len(cases) == 20
    assert cases["prompt"][0].task != cases["held_out"][0].task
    np.testing.assert_allclose(cases["state"][0].features["observation.state"][:3], 0.01)
    np.testing.assert_array_equal(sample.features["observation.state"], 0)
    assert cases["prompt"][1] == cases["held_out"][1]
    assert cases["noise"][1] != cases["held_out"][1]
    assert cases["image"][0].features["observation.images.image"].dtype == np.uint8
    assert "noise" not in sample.features
    raw["observation.images.image"].fill(0)
    np.testing.assert_array_equal(sample.features["observation.images.image"], 128)


def test_native_record_preserves_rng_and_full_chunk_before_playback_slicing():
    """Record the complete action chunk without consuming native RNG state."""
    action = PolicyFeature(type=FeatureType.ACTION, shape=(3,))
    preprocessor = PolicyProcessorPipeline(
        steps=[
            NormalizerProcessorStep(
                features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,))},
                norm_map={FeatureType.STATE: NormalizationMode.MEAN_STD},
                stats={"observation.state": {"mean": torch.ones(8), "std": torch.full((8,), 2.0)}},
            )
        ],
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )
    postprocessor = PolicyProcessorPipeline(
        steps=[
            UnnormalizerProcessorStep(
                features={"action": action},
                norm_map={FeatureType.ACTION: NormalizationMode.MEAN_STD},
                stats={"action": {"mean": torch.ones(3), "std": torch.full((3,), 3.0)}},
            )
        ],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    predicted = []

    def predict(batch):
        noise = flow_matching.sample_noise((1, 4, 3), "cpu")
        result = noise + batch["observation.state"][:, None, :3]
        predicted.append(result.clone())
        return result

    policy = SimpleNamespace(
        config=SimpleNamespace(device="cpu", action_feature=action),
        chunk_inference_spec=lambda: ChunkPolicySpec(4, 2),
        supports_text_generation=lambda: False,
        validate_chunk_input_features=lambda features: None,
        predict_action_chunk=predict,
        reset=lambda: None,
    )
    host = PolicyRunner(
        policy,
        preprocessor,
        postprocessor,
        action_interval=0.1,
        features=(FeatureSpec("observation.state", (8,), "float32", semantics="test state"),),
        action_feature=FeatureSpec("action", (3,), "float32", semantics="test action"),
    )
    snapshot = observation_snapshot({"observation.state": np.zeros((1, 8), np.float32)}, "pick cup")
    torch.manual_seed(1234)
    expected_noise = flow_matching.sample_noise((1, 4, 3), "cpu")
    expected_next_draw = torch.rand(3)
    original = type(preprocessor).__call__
    record, prediction = native_record(host, snapshot, 1234)
    assert len(predicted) == 1
    assert type(preprocessor).__call__ is original
    assert "noise" not in snapshot.features
    torch.testing.assert_close(record.inputs["noise"], expected_noise, rtol=0, atol=0)
    torch.testing.assert_close(torch.rand(3), expected_next_draw, rtol=0, atol=0)
    assert record.outputs["action_chunk"].shape == (1, 4, 3)
    assert prediction.canonical_actions.shape == (2, 3)
    torch.testing.assert_close(record.outputs["action_chunk"], postprocessor(predicted[0]), rtol=0, atol=0)
    torch.testing.assert_close(
        record.outputs["action_chunk"][0, :2], prediction.canonical_actions, rtol=0, atol=0
    )
    check_chunk_postprocessing(host, snapshot)
    assert not postprocessor.before_step_hooks


def test_serving_schema_excludes_internal_camera_padding_and_preserves_original_config():
    """Exclude camera padding from serving inputs without mutating policy config."""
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


@pytest.mark.parametrize("fail", [False, True])
def test_relocated_replay_restores_source_device_on_success_and_failure(tmp_path, monkeypatch, fail):
    """Exercise driver ownership with a fake CUDA device, without allocating GPU storage."""

    class Policy:
        parameter = SimpleNamespace(device=torch.device("cuda"))
        moves = []

        def parameters(self):
            yield self.parameter

        def to(self, *, device):
            self.moves.append(torch.device(device))
            self.parameter.device = torch.device(device)

    policy = Policy()
    error = RuntimeError("isolated replay failed")

    def replay(*args, **kwargs):
        assert policy.parameter.device.type == "cpu"
        assert kwargs["check"] is True
        if fail:
            raise error
        (tmp_path / "relocated").mkdir()
        (tmp_path / "relocated" / "report.json").write_text('{"passed": true}')

    monkeypatch.setattr(qualify_pi05.subprocess, "run", replay)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    if fail:
        with pytest.raises(RuntimeError, match="isolated replay failed") as raised:
            qualify_pi05.relocated_replay("policy.yaml", tmp_path, 1e-4, 1e-4, source_policy=policy)
        assert raised.value is error
    else:
        assert qualify_pi05.relocated_replay("policy.yaml", tmp_path, 1e-4, 1e-4, source_policy=policy) == {
            "passed": True
        }
    assert policy.moves == [torch.device("cpu"), torch.device("cuda")]
    assert policy.parameter.device.type == "cuda"
