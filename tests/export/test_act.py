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

"""ACT checkpoint, saved statistics, and chunk/postprocessor compatibility."""

import shutil
from copy import deepcopy

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.export.act import load_act_pipeline
from lerobot.export.capture import record_inference
from lerobot.inference import ObservationSnapshot, PolicyRunner
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import IdentityProcessorStep, RenameObservationsProcessorStep
from lerobot.scripts.lerobot_export_leapp import LeappExportConfig


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(41)
    config = ACTConfig(
        device="cpu",
        input_features={
            "observation.image": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        pretrained_backbone_weights=None,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        chunk_size=3,
        n_action_steps=2,
    )
    policy = ACTPolicy(config).eval()
    stats = {
        "observation.image": {"mean": torch.tensor([0.4, 0.5, 0.6]), "std": torch.tensor([0.2, 0.3, 0.4])},
        "observation.state": {"mean": torch.tensor([1.0, -2.0]), "std": torch.tensor([2.0, 3.0])},
        "action": {"mean": torch.tensor([5.0, -6.0]), "std": torch.tensor([7.0, 8.0])},
    }
    preprocessor, postprocessor = make_act_pre_post_processors(config, stats)
    path = tmp_path_factory.mktemp("act-checkpoint")
    config._save_pretrained(path)
    save_file(policy.state_dict(), path / "model.safetensors")
    preprocessor.save_pretrained(path)
    postprocessor.save_pretrained(path)
    return path, policy, preprocessor, postprocessor


def raw_observation():
    return {
        "observation.image": np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3),
        "observation.state": np.array([3.0, 7.0], dtype=np.float32),
    }


def observation():
    return ObservationSnapshot(raw_observation(), 0.0, "push")


def test_checkpoint_processors_and_chunk_equivalence(checkpoint):
    """Use the original runner and observe its full saved-processor output without another inference path."""
    path, reference, preprocessor, postprocessor = checkpoint
    runner = load_act_pipeline(path, fps=10)
    assert type(runner) is PolicyRunner
    raw = raw_observation()
    raw_copy = {name: value.copy() for name, value in raw.items()}
    with torch.no_grad():
        prepared = prepare_canonical_observation({name: value[None] for name, value in raw.items()})
        normalized = reference.predict_action_chunk(preprocessor(prepared))
        expected = torch.stack([postprocessor(normalized[:, i]) for i in range(3)], dim=1)
        with record_inference(runner) as record:
            result = runner.predict(ObservationSnapshot(raw, 0.0, "push"))
    torch.testing.assert_close(record.outputs["action_chunk"], expected, rtol=0, atol=0)
    torch.testing.assert_close(result.canonical_actions, expected[0, :2], rtol=0, atol=0)
    assert runner.policy.config.device == "cpu"
    assert runner.capabilities.execution_steps == 2
    assert runner.capabilities.action_interval == 0.1
    camera = next(feature for feature in runner.capabilities.features if feature.kind == "rgb")
    assert camera.shape == (32, 32, 3)
    assert camera.dtype == "uint8"
    assert camera.semantics == "checkpoint-declared-v1"
    for name, value in raw.items():
        np.testing.assert_array_equal(value, raw_copy[name])
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(runner.policy.state_dict()[name], value, rtol=0, atol=0)


def test_strict_checkpoint_loading(checkpoint, tmp_path):
    path = tmp_path / "incomplete"
    shutil.copytree(checkpoint[0], path)
    state = load_file(path / "model.safetensors")
    del state["model.action_head.bias"]
    save_file(state, path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_act_pipeline(path)


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf"), True, None])
def test_invalid_control_rate(checkpoint, fps):
    with pytest.raises(ValueError, match="control rate"):
        load_act_pipeline(checkpoint[0], fps=fps)


def test_custom_processors_and_hooks_use_native_path(checkpoint):
    class CustomIdentity(IdentityProcessorStep):
        pass

    runner = load_act_pipeline(checkpoint[0])
    runner.postprocessor.steps = [CustomIdentity()]
    calls = []
    runner.preprocessor.register_before_step_hook(lambda index, _: calls.append(index))
    with record_inference(runner) as record:
        assert runner.predict(observation()).canonical_actions.shape == (2, 2)
    assert record.outputs["action_chunk"].shape == (1, 3, 2)
    assert calls == list(range(len(runner.preprocessor.steps)))
    runner.policy.config.temporal_ensemble_coeff = 0.01
    with pytest.raises(ValueError, match="temporal ensembling"):
        PolicyRunner(
            runner.policy,
            runner.preprocessor,
            runner.postprocessor,
            action_interval=0.1,
            features=runner.capabilities.features,
            action_feature=runner.capabilities.action_feature,
        )


def test_example_revision_does_not_leak_to_custom_checkpoint():
    assert LeappExportConfig().revision == "864fd80821cccec9c6783e036684c46be52eda2a"
    assert LeappExportConfig(checkpoint_path="another/model").revision is None
    assert LeappExportConfig(revision="main").revision == "main"


def test_saved_rename_chain_obeys_native_canonical_input_contract(checkpoint, tmp_path):
    path = tmp_path / "renamed"
    shutil.copytree(checkpoint[0], path)
    preprocessor = deepcopy(checkpoint[2])
    preprocessor.steps[0].rename_map = {"observation.images.middle": "observation.image"}
    preprocessor.steps.insert(
        0, RenameObservationsProcessorStep(rename_map={"observation.images.raw": "observation.images.middle"})
    )
    preprocessor.save_pretrained(path)
    with pytest.raises(ValueError, match="Canonical features are already mapped"):
        load_act_pipeline(path)
