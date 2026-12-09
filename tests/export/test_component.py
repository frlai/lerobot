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

"""Native non-ACT component loading, auxiliary predictions, and export ownership."""

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.export.component import ModelComponent, _cpu_processor_overrides, load_model_component
from lerobot.export.patches import ModelPatches
from lerobot.export.patches.act import configure_config
from lerobot.optim.optimizers import AdamWConfig
from lerobot.policies.chunk import ChunkPolicySpec
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import make_default_pre_post_processors
from lerobot.scripts.lerobot_export_leapp import load_samples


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
    preprocessor, postprocessor = make_default_pre_post_processors(config, stats)
    return ModelComponent(policy, preprocessor, postprocessor, fps=20)


def observation(value=0.5):
    return {"observation.state": torch.tensor([[value, value + 1]], dtype=torch.float64)}


@pytest.mark.parametrize("device_step", [False, True])
def test_non_act_checkpoint_uses_native_factory_and_saved_processors(
    component, tmp_path, monkeypatch, device_step
):
    """Exercise convention-based loading and native normalization without an ACT/dtype whitelist."""
    from lerobot.processor import DeviceProcessorStep

    if not device_step:
        for pipeline in (component.preprocessor, component.postprocessor):
            pipeline.steps = [step for step in pipeline.steps if not isinstance(step, DeviceProcessorStep)]
    component.policy.config._save_pretrained(tmp_path)
    save_file(component.policy.state_dict(), tmp_path / "model.safetensors")
    component.preprocessor.save_pretrained(tmp_path)
    component.postprocessor.save_pretrained(tmp_path)
    if device_step:
        # A CPU export must override saved CUDA devices before construction.
        for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
            path = tmp_path / filename
            saved = json.loads(path.read_text())
            for step in saved["steps"]:
                if step.get("registry_name") == "device_processor":
                    step["config"]["device"] = "cuda"
            path.write_text(json.dumps(saved))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaded = load_model_component(tmp_path, fps=20)
    assert type(loaded.policy) is TinyModelPolicy
    assert loaded.policy.config.dtype == torch.float64
    expected = component(observation())
    actual = loaded(observation())
    torch.testing.assert_close(actual["action_chunk"], expected["action_chunk"], rtol=0, atol=0)
    torch.testing.assert_close(
        actual["prediction"]["observation"]["observation.state"],
        expected["prediction"]["observation"]["observation.state"],
        rtol=0,
        atol=0,
    )
    assert actual["action_chunk"].dtype == torch.float64
    assert loaded.export_config["n_action_steps"] == 2
    assert loaded.export_config["model_only"] is True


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
    loaded = load_model_component(tmp_path)
    torch.testing.assert_close(
        loaded(observation())["action_chunk"], component(observation())["action_chunk"], rtol=0, atol=0
    )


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


def test_auxiliary_predictions_bypass_action_postprocessing(component):
    native = component.policy.predict_action_chunk(component.preprocessor(observation()))
    actual = component(observation())
    torch.testing.assert_close(
        actual["action_chunk"], component.postprocessor(native["action"]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual["prediction"]["observation"]["observation.state"],
        native["prediction"]["observation"]["observation.state"],
        rtol=0,
        atol=0,
    )


def test_generic_component_does_not_invent_control_timing(component):
    untimed = ModelComponent(component.policy, component.preprocessor, component.postprocessor)
    assert "control_fps" not in untimed.export_config
    assert untimed.semantics["outputs"]["action_chunk"]["axes"][1] is None


def test_explicit_inference_inputs_replay_fresh_noise(component, monkeypatch, tmp_path):
    pytest.importorskip("leapp")
    from lerobot.export.exporter import export_pipeline
    from lerobot.export.runtime import LeappRunner

    original = component.policy.predict_action_chunk

    def predict(batch, *, noise):
        assert "denoising_noise" not in batch
        outputs = original(batch)
        outputs["action"] = outputs["action"] + noise
        return outputs

    monkeypatch.setattr(component.policy, "predict_action_chunk", predict)
    adapted = ModelComponent(
        component.policy,
        component.preprocessor,
        component.postprocessor,
        patches=ModelPatches(inference_inputs={"noise": "denoising_noise"}),
    )
    with pytest.raises(ValueError, match="denoising_noise"):
        adapted(observation())
    samples = [
        {**observation(value), "denoising_noise": torch.full((1, 3, 2), value, dtype=torch.float64)}
        for value in (0.0, 1.0)
    ]
    bundle = export_pipeline(adapted, samples, tmp_path)
    assert "denoising_noise" in samples[0]
    runner = LeappRunner(bundle)
    fresh = {**observation(0.75), "denoising_noise": torch.randn(1, 3, 2, dtype=torch.float64)}
    torch.testing.assert_close(runner.predict_action_chunk(fresh), adapted(fresh)["action_chunk"])
    assert runner.config["inference_inputs"] == {"noise": "denoising_noise"}


def test_native_state_reset_and_chunk_declaration(component):
    component.policy.config.use_memory = True
    first = component(observation())["action_chunk"].clone()
    assert torch.count_nonzero(component.policy.memory)
    component.reset()
    assert torch.count_nonzero(component.policy.memory) == 0
    torch.testing.assert_close(component(observation())["action_chunk"], first)
    component.policy.chunk_inference_spec = lambda: ChunkPolicySpec(
        prediction_steps=3, execution_steps=2, current_observation_only=False
    )
    with pytest.raises(ValueError, match="current-observation"):
        ModelComponent(component.policy, component.preprocessor, component.postprocessor)


def test_config_patch_restores_checkpoint_declaration():
    config = SimpleNamespace(pretrained_backbone_weights="original-weights")
    with configure_config(config):
        assert config.pretrained_backbone_weights is None
    assert config.pretrained_backbone_weights == "original-weights"
    with pytest.raises(RuntimeError), configure_config(config):
        assert config.pretrained_backbone_weights is None
        raise RuntimeError("loading failed")
    assert config.pretrained_backbone_weights == "original-weights"


def test_component_aux_export_and_scoped_patch_cleanup(component, tmp_path):
    """Capture native processors/auxiliary outputs and restore model patches even after failure."""
    pytest.importorskip("leapp")
    from lerobot.export.exporter import export_pipeline
    from lerobot.export.runtime import LeappRunner

    @contextmanager
    def configure(current):
        original = current.policy.configured
        current.policy.configured = True
        try:
            yield
        finally:
            current.policy.configured = original

    component.patches = ModelPatches(configure=configure)

    def fail(index, transition):
        assert component.policy.configured
        raise RuntimeError("intentional model preparation failure")

    component.preprocessor.register_before_step_hook(fail)
    with pytest.raises(RuntimeError, match="intentional model preparation"):
        export_pipeline(component, [observation()], tmp_path)
    assert not component.policy.configured
    component.preprocessor.before_step_hooks.clear()
    bundle = export_pipeline(component, [observation(), observation(1.5)], tmp_path)
    assert not component.policy.configured
    runner = LeappRunner(bundle)
    actual = runner.run(observation(0.75))
    expected = component(observation(0.75))
    torch.testing.assert_close(actual["action_chunk"], expected["action_chunk"], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        actual["prediction"]["observation"]["observation.state"],
        expected["prediction"]["observation"]["observation.state"],
        rtol=1e-4,
        atol=1e-4,
    )


def test_npz_canonical_numeric_and_language_examples(tmp_path):
    path = tmp_path / "samples.npz"
    np.savez(
        path,
        **{
            "observation.state": np.arange(8, dtype=np.float64).reshape(2, 1, 4),
            "task": np.array([["pick cup"], ["place cup"]]),
        },
    )
    samples = load_samples(path)
    assert samples[1]["task"] == ["place cup"]
    torch.testing.assert_close(samples[0]["observation.state"], torch.arange(4, dtype=torch.float64)[None])
    np.savez(path, bad=np.array([{"unsafe": "object"}], dtype=object))
    with pytest.raises(ValueError, match="Object arrays"):
        load_samples(path)
