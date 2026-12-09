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

"""Exercise real exported TD-MPC networks inside the unchanged native planner."""

import shutil
import subprocess
import sys
import textwrap
from copy import deepcopy

import numpy as np
import pytest
import torch

pytest.importorskip("leapp")

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.export.tdmpc import ExportedTDMPCModel, export_tdmpc, load_tdmpc_processors
from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
from lerobot.policies.tdmpc.processor_tdmpc import make_tdmpc_pre_post_processors


@pytest.fixture(scope="module")
def neural_bundle(tmp_path_factory):
    torch.manual_seed(12)
    config = TDMPCConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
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
    config.normalization_mapping.update(
        {FeatureType.STATE: NormalizationMode.MIN_MAX, FeatureType.ENV: NormalizationMode.MIN_MAX}
    )
    stats = {
        name: {"min": torch.full(feature.shape, -2.0), "max": torch.full(feature.shape, 4.0)}
        for name, feature in (config.input_features | config.output_features).items()
    }
    processors = make_tdmpc_pre_post_processors(config, stats)
    for layer in (policy.model._reward[-1], *[critic[-1] for critic in policy.model._Qs]):
        torch.nn.init.normal_(layer.weight, std=0.03)
    samples = [
        {"observation.state": torch.randn(1, 2), "observation.environment_state": torch.randn(1, 4)}
        for _ in range(5)
    ]
    path = export_tdmpc(policy, processors, samples, tmp_path_factory.mktemp("tdmpc"), backend="onnx")
    return policy, path, processors


def test_neural_calls_preserve_candidate_shapes_values_and_host_rng(neural_bundle):
    policy, path, _ = neural_bundle
    exported = ExportedTDMPCModel(path)
    for shape in ((1,), (2, 1), (10,)):
        latent = torch.rand(*shape, policy.config.latent_dim)
        action = torch.rand(*shape, 2) * 2 - 1
        for model in (policy.model, exported):
            torch.manual_seed(77)
            np.random.seed(77)
            outputs = (
                model.latent_dynamics_and_reward(latent, action),
                model.latent_dynamics(latent, action),
                model.pi(latent, 0.05),
                model.V(latent),
                model.Qs(latent, action),
                model.Qs(latent, action, return_min=True),
            )
            if model is policy.model:
                expected = outputs
                expected_rng = torch.random.get_rng_state()
                expected_numpy_rng = np.random.get_state()
            else:
                torch.testing.assert_close(outputs, expected, rtol=1e-4, atol=1e-4)
                assert torch.equal(torch.random.get_rng_state(), expected_rng)
                np.testing.assert_equal(np.random.get_state(), expected_numpy_rng)
    with pytest.raises(ValueError, match="must be in"):
        exported.pi(torch.rand(11, policy.config.latent_dim))


def test_native_mpc_reuses_exported_neural_calls_warm_starts_and_action_queue(neural_bundle):
    policy, path, processors = neural_bundle
    native = deepcopy(policy)
    deployed = deepcopy(policy)
    deployed.model = ExportedTDMPCModel(path)
    deployed.model_target = None  # No original neural weights remain as an inference fallback.
    deployed_processors = load_tdmpc_processors(path)
    assert sum(parameter.numel() for parameter in deployed.parameters()) == 0
    for episode in range(2):
        native.reset()
        deployed.reset()
        for step in range(5):
            observation = {
                "observation.state": torch.full((1, 2), 0.1 * step + episode),
                "observation.environment_state": torch.full((1, 4), 0.2 * step),
            }
            torch.manual_seed(100 + step)
            expected = processors[1](native.select_action(processors[0](deepcopy(observation))))
            torch.manual_seed(100 + step)
            actual = deployed_processors[1](
                deployed.select_action(deployed_processors[0](deepcopy(observation)))
            )
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
            assert len(native._queues["action"]) == len(deployed._queues["action"])
            torch.testing.assert_close(deployed._prev_mean, native._prev_mean, rtol=1e-4, atol=1e-4)
    assert all(deployed.model.call_counts[name] > 0 for name in ("encoder", "actor", "transition", "critics"))


def test_relocated_numerical_components_run_without_source_policies_or_processors(neural_bundle, tmp_path):
    policy, path, processors = neural_bundle
    relocated = tmp_path / "relocated"
    shutil.copytree(path.parent, relocated)
    sample = {"observation.state": torch.ones(1, 2), "observation.environment_state": torch.ones(1, 4)}
    with torch.no_grad():
        expected = processors[1](policy.model.pi(policy.model.encode(processors[0](deepcopy(sample)))))
    torch.save(expected, tmp_path / "reference.pt")
    code = textwrap.dedent(
        """
        import sys
        for prefix in ('lerobot.policies', 'lerobot.processor'):
            sys.modules[prefix] = None
        import torch
        from lerobot.export.tdmpc import ExportedTDMPCModel, load_tdmpc_processors
        model = ExportedTDMPCModel(sys.argv[1])
        preprocessor, postprocessor = load_tdmpc_processors(sys.argv[1])
        raw = {'observation.state': torch.ones(1, 2), 'observation.environment_state': torch.ones(1, 4)}
        actual = postprocessor(model.pi(model.encode(preprocessor(raw))))
        expected = torch.load(sys.argv[2], weights_only=True)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        assert sys.modules['lerobot.policies'] is None
        assert sys.modules['lerobot.processor'] is None
        """
    )
    subprocess.run(
        [sys.executable, "-c", code, str(relocated / path.name), str(tmp_path / "reference.pt")],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
