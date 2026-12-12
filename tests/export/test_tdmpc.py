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

"""Capture unchanged native TD-MPC inference and deploy its observed numerical calls."""

import random
from copy import deepcopy

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("leapp")

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.export.exporter import export_pipeline
from lerobot.export.tdmpc import load_tdmpc_model, load_tdmpc_processors
from lerobot.inference.sync import SyncInferenceEngine
from lerobot.policies.tdmpc import TDMPCConfig, TDMPCPolicy, make_tdmpc_pre_post_processors
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCTOLD


def make_engine(policy, processors):
    features = {
        name: {"shape": feature.shape, "dtype": "float32", "names": None}
        for name, feature in (policy.config.input_features | policy.config.output_features).items()
    }
    return SyncInferenceEngine(
        policy,
        *processors,
        dataset_features=features,
        ordered_action_keys=["x", "y"],
        task="same host task",
        device="cpu",
        robot_type="test",
    )


@pytest.fixture(scope="module")
def native_bundle(tmp_path_factory):
    torch.manual_seed(12)
    config = TDMPCConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        normalization_mapping=dict.fromkeys(
            (FeatureType.STATE, FeatureType.ENV, FeatureType.ACTION), NormalizationMode.MIN_MAX
        ),
        latent_dim=8,
        state_encoder_hidden_dim=16,
        mlp_dim=16,
        horizon=3,
        n_action_repeats=1,
        n_action_steps=2,
        cem_iterations=2,
        n_gaussian_samples=8,
        n_pi_samples=2,
        n_elites=3,
        device="cpu",
    )
    policy = TDMPCPolicy(config).eval()
    for layer in (policy.model._reward[-1], *[critic[-1] for critic in policy.model._Qs]):
        torch.nn.init.normal_(layer.weight, std=0.03)
    stats = {
        name: {"min": torch.full(feature.shape, -2.0), "max": torch.full(feature.shape, 4.0)}
        for name, feature in (config.input_features | config.output_features).items()
    }
    processors = make_tdmpc_pre_post_processors(config, stats)
    engine = make_engine(policy, processors)
    samples = [
        {
            "observation.state": np.full(2, value * 0.1, np.float32),
            "observation.environment_state": np.full(4, value * 0.2, np.float32),
        }
        for value in range(9)
    ]
    reference_engine = make_engine(deepcopy(policy), deepcopy(processors))

    def make_step(owner):
        state = {"calls": 0, "outputs": []}

        def step():
            # A normal application callback may advance a simulator and host RNG.
            sample = samples[state["calls"]]
            state["calls"] += 1
            np.random.random()
            random.random()
            state["outputs"].append(owner.get_action(deepcopy(sample)))

        return step, state

    reference_step, expected = make_step(reference_engine)
    source_step, actual = make_step(engine)
    initial = torch.random.get_rng_state(), np.random.get_state(), random.getstate()
    for _ in samples:
        reference_step()
    expected["rng"] = torch.random.get_rng_state(), np.random.get_state(), random.getstate()
    torch.random.set_rng_state(initial[0])
    np.random.set_state(initial[1])
    random.setstate(initial[2])
    path = export_pipeline(
        source_step,
        output_dir=tmp_path_factory.mktemp("tdmpc"),
        objects=(engine,),
        iterations=len(samples),
        backend="onnx",
    )
    actual["rng"] = torch.random.get_rng_state(), np.random.get_state(), random.getstate()
    return policy, path, processors, (engine, reference_engine, actual, expected)


def test_native_callback_runs_exactly_n_times_and_preserves_post_iteration_state(native_bundle):
    _, path, _, (engine, reference, actual, expected) = native_bundle
    assert actual["calls"] == expected["calls"] == 9
    torch.testing.assert_close(actual["outputs"], expected["outputs"], rtol=0, atol=0)
    assert torch.equal(actual["rng"][0], expected["rng"][0])
    np.testing.assert_equal(actual["rng"][1], expected["rng"][1])
    assert actual["rng"][2] == expected["rng"][2]
    torch.testing.assert_close(engine._policy._prev_mean, reference._policy._prev_mean, rtol=0, atol=0)
    for name in engine._policy._queues:
        torch.testing.assert_close(
            list(engine._policy._queues[name]), list(reference._policy._queues[name]), rtol=0, atol=0
        )
    description = yaml.safe_load((path.parent / "actor/actor.yaml").read_text())["pipeline"]["configs"][
        "lerobot"
    ]
    assert description["source_inference_iterations"] == 9
    assert description["capture_execution"] == "recorded_method_replay"


def test_passive_components_capture_native_shapes_and_preserve_native_sampling(native_bundle):
    policy, path, _, _ = native_bundle
    before = torch.random.get_rng_state()
    exported = load_tdmpc_model(path)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert type(exported) is TDMPCTOLD
    assert exported.pi.__func__ is TDMPCTOLD.pi
    assert sum(parameter.numel() for parameter in exported.parameters()) == 0
    assert set(exported.runners) == {"encoder", "actor", "dynamics", "transition", "critics"}
    for model in (policy.model, exported):
        torch.manual_seed(77)
        latent = torch.rand(2, 1, policy.config.latent_dim)
        action = torch.rand(2, 1, 2) * 2 - 1
        candidates = latent[:1].expand(10, -1, -1)
        candidate_actions = action[:1].expand(10, -1, -1)
        outputs = (
            model.pi(latent, 0.05),
            model.latent_dynamics(latent, action),
            model.latent_dynamics_and_reward(candidates, candidate_actions),
            model.Qs(candidates, candidate_actions),
        )
        if model is policy.model:
            expected, expected_rng = outputs, torch.random.get_rng_state()
        else:
            torch.testing.assert_close(outputs, expected, rtol=1e-4, atol=1e-4)
            assert torch.equal(torch.random.get_rng_state(), expected_rng)
    actor = yaml.safe_load((path.parent / "actor/actor.yaml").read_text())
    shapes = actor["pipeline"]["configs"]["lerobot"]["observed_input_shapes"]
    assert {shape["z"][0] for shape in shapes} == {2, 10}
    with pytest.raises(ValueError, match="uncaptured scalar"):
        exported.Qs(candidates, candidate_actions, return_min=True)
    with pytest.raises(RuntimeError, match="not observed"):
        exported.V(candidates)


def test_original_sync_engine_and_native_mpc_use_artifacts_across_refills_and_resets(native_bundle):
    policy, path, processors, _ = native_bundle
    native = make_engine(deepcopy(policy), deepcopy(processors))
    deployed_policy = deepcopy(policy)
    deployed_policy.model = load_tdmpc_model(path)
    deployed_policy.model_target = None
    deployed = make_engine(deployed_policy, load_tdmpc_processors(path))
    for episode in range(2):
        native.reset()
        deployed.reset()
        for step in range(9):
            observation = {
                "observation.state": np.full(2, 0.1 * step + episode, np.float32),
                "observation.environment_state": np.full(4, 0.2 * step, np.float32),
            }
            torch.manual_seed(100 + step)
            expected = native.get_action(deepcopy(observation))
            torch.manual_seed(100 + step)
            actual = deployed.get_action(deepcopy(observation))
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
            assert len(native._policy._queues["action"]) == len(deployed_policy._queues["action"])
            torch.testing.assert_close(
                deployed_policy._prev_mean, native._policy._prev_mean, rtol=1e-4, atol=1e-4
            )
    assert all(count > 0 for count in deployed_policy.model.call_counts.values())
    assert sum(parameter.numel() for parameter in deployed_policy.parameters()) == 0
