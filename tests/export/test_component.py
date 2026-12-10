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

"""Strict native runner loading and original non-ACT inference behavior."""

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.export.component import _cpu_processor_overrides, load_model_component, load_policy_runner
from lerobot.export.patches.act import configure_config
from lerobot.inference import FeatureSpec, ObservationSnapshot, PolicyRunner
from lerobot.optim.optimizers import AdamWConfig
from lerobot.policies.chunk import ChunkPolicySpec
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import make_default_pre_post_processors


@PreTrainedConfig.register_subclass("leapp_component_fixture")
@dataclass
class TinyModelConfig(PreTrainedConfig):
    chunk_size: int = 3
    n_action_steps: int = 2
    use_memory: bool = False
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {"STATE": NormalizationMode.MEAN_STD, "ACTION": NormalizationMode.MEAN_STD}
    )

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        return AdamWConfig()

    def get_scheduler_preset(self):
        return None

    def validate_features(self):
        pass


class TinyModelPolicy(PreTrainedPolicy):
    """A genuine small policy that never calls its training forward method."""

    config_class = TinyModelConfig
    name = "leapp_component_fixture"

    def __init__(self, config):
        super().__init__(config)
        self.linear = torch.nn.Linear(2, 2).to(dtype=config.dtype)
        self.register_buffer("memory", torch.zeros(1, 2, dtype=config.dtype))
        self.configured = False

    def get_optim_params(self):
        return self.parameters()

    def reset(self):
        self.memory = torch.zeros_like(self.memory)

    def forward(self, batch):
        raise AssertionError("The training entry point must never be used for export")

    def select_action(self, batch):
        return self.predict_action_chunk(batch)["action"][:, 0]

    def predict_action_chunk(self, batch):
        value = self.linear(batch["observation.state"])
        if self.config.use_memory:
            self.memory = self.memory + value
            value = self.memory
        return {
            "action": torch.stack([value, value + 1, value + 2], dim=1),
            "prediction": {"observation": {"observation.state": value + 5}},
        }


@pytest.fixture
def component():
    config = TinyModelConfig(
        device="cpu",
        dtype=torch.float64,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    policy = TinyModelPolicy(config).eval()
    with torch.no_grad():
        policy.linear.weight.copy_(torch.tensor([[0.25, 0.5], [-0.5, 0.125]]))
        policy.linear.bias.copy_(torch.tensor([0.125, -0.25]))
    stats = {
        "observation.state": {"mean": torch.tensor([1.0, -2.0]), "std": torch.tensor([2.0, 3.0])},
        "action": {"mean": torch.tensor([10.0, -20.0]), "std": torch.tensor([3.0, 4.0])},
    }
    return PolicyRunner(
        policy,
        *make_default_pre_post_processors(config, stats),
        action_interval=0.05,
        features=(FeatureSpec("observation.state", (2,), "float64", semantics="fixture-state-v1"),),
        action_feature=FeatureSpec("action", (2,), "float32", semantics="fixture-action-v1"),
    )


def observation(value=0.5):
    return ObservationSnapshot(
        {"observation.state": np.array([value, value + 1], dtype=np.float64)}, 0.0, "move"
    )


def save_checkpoint(component, path):
    component.policy.config._save_pretrained(path)
    save_file(component.policy.state_dict(), path / "model.safetensors")
    component.preprocessor.save_pretrained(path)
    component.postprocessor.save_pretrained(path)


@pytest.mark.parametrize("device_step", [False, True])
def test_non_act_checkpoint_uses_native_factory_and_saved_processors(
    component, tmp_path, monkeypatch, device_step
):
    """Round-trip real saved weights/statistics and override CUDA before processor construction."""
    from lerobot.processor import DeviceProcessorStep

    if not device_step:
        for pipeline in (component.preprocessor, component.postprocessor):
            pipeline.steps = [step for step in pipeline.steps if not isinstance(step, DeviceProcessorStep)]
    save_checkpoint(component, tmp_path)
    if device_step:
        for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
            path = tmp_path / filename
            saved = json.loads(path.read_text())
            for step in saved["steps"]:
                if step.get("registry_name") == "device_processor":
                    step["config"]["device"] = "cuda"
            path.write_text(json.dumps(saved))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaded = load_policy_runner(
        tmp_path,
        fps=20,
        features=component.capabilities.features,
        action_feature=component.capabilities.action_feature,
        robot_type="fixture-robot",
    )
    assert type(loaded) is PolicyRunner
    assert type(loaded.policy) is TinyModelPolicy
    assert loaded.policy.config.dtype == torch.float64
    torch.testing.assert_close(
        loaded.predict(observation()).canonical_actions,
        component.predict(observation()).canonical_actions,
        rtol=0,
        atol=0,
    )
    assert loaded.capabilities.execution_steps == 2
    assert loaded.capabilities.prediction_steps == 3
    assert loaded.capabilities.features is not None
    assert loaded.capabilities.action_feature is component.capabilities.action_feature
    assert loaded.robot_type == "fixture-robot"
    assert loaded.export_provenance == {"checkpoint": str(tmp_path), "checkpoint_revision": None}
    context = loaded.predict._export_boundary.context(loaded)
    assert context["provenance"] == loaded.export_provenance
    assert load_model_component is load_policy_runner


def test_cpu_loader_preserves_policy_specific_processor_filenames(component, tmp_path, monkeypatch):
    from lerobot.policies.factory import make_pre_post_processors

    component.policy.config._save_pretrained(tmp_path)
    save_file(component.policy.state_dict(), tmp_path / "model.safetensors")
    component.preprocessor.save_pretrained(tmp_path, config_filename="custom_preprocessor.json")
    component.postprocessor.save_pretrained(tmp_path, config_filename="custom_postprocessor.json")

    def custom_factory(config, **kwargs):
        assert kwargs["preprocessor_overrides"] is None
        assert kwargs["postprocessor_overrides"] is None
        return make_pre_post_processors(
            config,
            **kwargs,
            preprocessor_config_filename="custom_preprocessor.json",
            postprocessor_config_filename="custom_postprocessor.json",
        )

    monkeypatch.setattr("lerobot.export.component.make_pre_post_processors", custom_factory)
    loaded = load_policy_runner(tmp_path, fps=20, features=component.capabilities.features)
    torch.testing.assert_close(
        loaded.predict(observation()).canonical_actions,
        component.predict(observation()).canonical_actions,
        rtol=0,
        atol=0,
    )


def test_checkpoint_fallback_schema_is_generic_and_explicit_metadata_wins(component, tmp_path):
    save_checkpoint(component, tmp_path)
    loaded = load_policy_runner(tmp_path, fps=20)
    feature = loaded.capabilities.features[0]
    assert feature.shape == (2,)
    assert feature.dtype == "float32"
    assert feature.semantics == "checkpoint-declared-v1"
    assert feature.names == ()
    assert loaded.capabilities.action_feature.semantics == "checkpoint-declared-v1"
    with pytest.raises(ValueError, match="Canonical feature names"):
        load_policy_runner(tmp_path, fps=20, features=())


def test_non_act_loader_preserves_strict_weights(component, tmp_path):
    save_checkpoint(component, tmp_path)
    state = component.policy.state_dict()
    state.pop("linear.bias")
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_policy_runner(tmp_path, fps=20)


def test_cpu_processor_probe_preserves_hub_errors_and_revision(monkeypatch):
    calls = []

    def denied(source, **kwargs):
        calls.append((source, kwargs))
        raise PermissionError("checkpoint access denied")

    monkeypatch.setattr("lerobot.export.component.hf_hub_download", denied)
    with pytest.raises(PermissionError, match="checkpoint access denied"):
        _cpu_processor_overrides("owner/model", "policy_preprocessor.json", "pinned")
    assert calls == [("owner/model", {"filename": "policy_preprocessor.json", "revision": "pinned"})]


def test_cpu_processor_overrides_use_native_class_names_and_torch_devices(tmp_path):
    saved = {
        "steps": [
            {
                "class": "lerobot.processor.device_processor.DeviceProcessorStep",
                "config": {"device": "cuda:0"},
            },
            {"registry_name": "custom_sensor", "config": {"device": "serial-port"}},
        ]
    }
    (tmp_path / "processor.json").write_text(json.dumps(saved))
    assert _cpu_processor_overrides(str(tmp_path), "processor.json", None) == {
        "DeviceProcessorStep": {"device": "cpu"}
    }


def test_native_record_observes_full_horizon_and_unprocessed_auxiliary_predictions(component):
    from lerobot.export.capture import record_inference

    with record_inference(component) as record:
        result = component.predict(observation())
    assert result.canonical_actions.shape == (2, 2)
    assert record.outputs["action_chunk"].shape == (1, 3, 2)
    assert record.outputs["action_chunk"].dtype == torch.float64
    with torch.no_grad():
        batch = component.preprocessor(component._batch(observation()))
        native = component.policy.predict_action_chunk(batch)
        torch.testing.assert_close(
            record.outputs["action_chunk"], component.postprocessor(native["action"]), rtol=0, atol=0
        )
    torch.testing.assert_close(
        record.outputs["prediction"]["observation"]["observation.state"],
        native["prediction"]["observation"]["observation.state"],
        rtol=0,
        atol=0,
    )


def test_native_state_reset_and_chunk_declaration(component):
    component.policy.config.use_memory = True
    first = component.predict(observation()).canonical_actions.clone()
    assert torch.count_nonzero(component.policy.memory)
    component.reset()
    assert torch.count_nonzero(component.policy.memory) == 0
    torch.testing.assert_close(component.predict(observation()).canonical_actions, first)
    component.policy.chunk_inference_spec = lambda: ChunkPolicySpec(
        prediction_steps=3, execution_steps=2, current_observation_only=False
    )
    with pytest.raises(ValueError, match="temporal observation"):
        PolicyRunner(
            component.policy,
            component.preprocessor,
            component.postprocessor,
            action_interval=0.05,
            features=component.capabilities.features,
            action_feature=component.capabilities.action_feature,
        )


def test_config_patch_restores_checkpoint_declaration():
    config = SimpleNamespace(pretrained_backbone_weights="original-weights")
    with configure_config(config):
        assert config.pretrained_backbone_weights is None
    assert config.pretrained_backbone_weights == "original-weights"
    with pytest.raises(RuntimeError), configure_config(config):
        assert config.pretrained_backbone_weights is None
        raise RuntimeError("loading failed")
    assert config.pretrained_backbone_weights == "original-weights"
