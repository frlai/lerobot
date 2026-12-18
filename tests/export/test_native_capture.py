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

"""Capture the original runner and full decoded horizon without replacing inference."""

from contextlib import contextmanager
from functools import wraps
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("leapp")

from test_component import TinyModelConfig, TinyModelPolicy

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.export.annotations import export_semantics
from lerobot.export.capture import record_inference
from lerobot.export.exporter import ExportSession, export_pipeline
from lerobot.export.patches import ModelPatches
from lerobot.export.runtime import LeappRunner
from lerobot.export.state import StateBinding
from lerobot.inference import FeatureSpec, ObservationSnapshot, PolicyRunner
from lerobot.processor import make_default_pre_post_processors


def test_numerical_output_closes_capture_before_native_host_dimension_checks(tmp_path):
    from tests.inference.policy_helpers import ConformingPolicy, observation, runner_for, tiny_config

    class DataDependentPolicy(ConformingPolicy):
        def predict_action_chunk(self, batch, **kwargs):
            count = torch.nonzero(batch["observation.state"] > 0).float().sum()
            return torch.ones((1, 8, 3)) + count

    host = runner_for(DataDependentPolicy(tiny_config()))
    samples = [observation(1.0), observation(-1.0)]
    bundle = export_pipeline(host.predict, samples, tmp_path)
    assert type(host.capabilities.model_action_dim) is int
    deployed = LeappRunner(bundle)
    with record_inference(host) as record:
        host.predict(observation(0.5))
    torch.testing.assert_close(deployed.run(record.inputs)["action_chunk"], record.outputs["action_chunk"])


@pytest.mark.parametrize("normal_callback", ["bound", "samples", "zero_argument", "failure"])
def test_original_runner_full_chunk_and_auxiliary_predictions(tmp_path, monkeypatch, normal_callback):
    config = TinyModelConfig(
        device="cpu",
        dtype=torch.float64,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    policy = TinyModelPolicy(config).eval()
    stats = {
        "observation.state": {"mean": torch.tensor([1.0, -2.0]), "std": torch.tensor([2.0, 3.0])},
        "action": {"mean": torch.tensor([10.0, -20.0]), "std": torch.tensor([3.0, 4.0])},
    }
    pre, post = make_default_pre_post_processors(config, stats)
    runner = PolicyRunner(
        policy,
        pre,
        post,
        action_interval=0.05,
        features=(FeatureSpec("observation.state", (2,), "float64", semantics="test-state-v1"),),
        action_feature=FeatureSpec("action", (2,), "float32", semantics="test-action-v1"),
    )
    snapshots = [
        ObservationSnapshot({"observation.state": np.array([value, value + 1])}, 0.0, "move")
        for value in (0.1, 0.4, 0.8)
    ]
    chunks = []
    original = type(post).__call__

    @wraps(original)
    def record(processor, values):
        result = original(processor, values)
        if processor is post:
            chunks.append(result.detach().clone())
        return result

    monkeypatch.setattr(type(post), "__call__", record)
    reference = runner.predict(snapshots[0])
    assert reference.canonical_actions.shape == (2, 2)
    expected = chunks.pop()
    assert expected.shape == (1, 3, 2)
    caches = [(step, step._current_transition) for pipeline in (pre, post) for step in pipeline.steps]
    calls = []
    pending = iter(snapshots)

    @export_semantics(inputs={"observation.state": {"extra": {"source": "test callback"}}})
    def normal_step(observation=None):
        if observation is None:
            observation = next(pending)
        calls.append(observation)
        result = runner.predict(observation)
        if normal_callback == "failure":
            raise RuntimeError("native caller failed after inference")
        return result

    if normal_callback == "failure":
        with pytest.raises(RuntimeError, match="native caller failed"):
            export_pipeline(normal_step, snapshots, tmp_path, objects=(runner,))
        assert type(post).__call__ is record
        assert "predict_action_chunk" not in vars(policy)
        assert all(step._current_transition is previous for step, previous in caches)
        assert not (tmp_path / "policy").exists()
        return

    bundle = export_pipeline(
        runner.predict if normal_callback == "bound" else normal_step,
        None if normal_callback == "zero_argument" else snapshots,
        tmp_path,
        iterations=2,
        objects=() if normal_callback == "bound" else (runner,),
    )
    assert len(calls) == (0 if normal_callback == "bound" else 2)
    assert len(chunks) == 2  # Exactly two original native iterations were executed.
    assert type(post).__call__ is record
    assert "predict_action_chunk" not in vars(policy)
    assert all(step._current_transition is previous for step, previous in caches)
    deployed = LeappRunner(bundle)
    actual = deployed.run(
        {
            "observation.state": torch.from_numpy(snapshots[0].features["observation.state"].copy())[None],
            "task": ["move"],
            "robot_type": "",
        }
    )
    torch.testing.assert_close(actual["action_chunk"], expected)
    assert "prediction" in actual
    if normal_callback != "bound":
        description = yaml.safe_load(bundle.read_text())
        state = next(
            port for port in description["models"]["policy"]["inputs"] if port["name"] == "observation.state"
        )
        assert state["source"] == "test callback"


def test_host_noise_remains_outside_native_model_boundary(tmp_path):
    from lerobot.policies.common import flow_matching
    from tests.inference.policy_helpers import ConformingPolicy, observation, runner_for, tiny_config

    class NoisyPolicy(ConformingPolicy):
        def predict_action_chunk(self, batch, **kwargs):
            return super().predict_action_chunk(batch, **kwargs) + flow_matching.sample_noise(
                (1, 8, 3), "cpu"
            )

    runner = runner_for(NoisyPolicy(tiny_config()))

    def normal_step():
        flow_matching.sample_noise((1,), "cpu")  # Unrelated host work must stay outside capture.
        return runner.predict(observation())

    with record_inference(runner) as record:
        normal_step()
    bundle = export_pipeline(normal_step, output_dir=tmp_path, objects=(runner,), iterations=2)
    artifact = LeappRunner(bundle)
    assert "noise" in artifact.input_ports
    assert record.inputs["noise"].shape == (1, 8, 3)
    torch.testing.assert_close(artifact.predict_action_chunk(record.inputs), record.outputs["action_chunk"])


def test_failing_state_setter_still_closes_adapters_and_preserves_primary_error(tmp_path):
    active = []

    @contextmanager
    def configure(component):
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    original = torch.zeros(1)

    def setter(value):
        raise RuntimeError("state restoration failed")

    binding = StateBinding("memory", lambda: original, setter)
    component = SimpleNamespace(patches=ModelPatches(configure=configure))
    with (
        pytest.raises(ValueError, match="original inference failure") as raised,
        ExportSession(tmp_path, component=component, states=[binding]),
    ):
        raise ValueError("original inference failure")
    assert not active
    assert any("state restoration failed" in note for note in raised.value.__notes__)
