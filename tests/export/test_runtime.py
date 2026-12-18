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

"""Exercise queue scheduling and input ownership using a real exported ONNX pipeline."""

import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("leapp")
pytest.importorskip("lrt")

from lerobot.export.annotations import export_semantics
from lerobot.export.exporter import export_pipeline
from lerobot.export.runtime import LeappRunner, make_identity_processors
from lerobot.export.state import StateBinding


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    def pipeline(observation):
        state = observation["observation.state"]
        return {"action_chunk": torch.stack([state + i for i in (1, 2, 3)], dim=1)}

    pipeline._leapp_deployment = {"action_output": "action_chunk", "n_action_steps": 2, "control_fps": 10.0}
    samples = [{"observation.state": torch.full((1, 2), float(i))} for i in range(5)]
    return export_pipeline(pipeline, samples, tmp_path_factory.mktemp("runtime_export"))


def observation(value=0.0):
    return {"observation.state": np.full((1, 2), value, dtype=np.float32)}


def test_queue_refills_at_n_action_steps_and_reset_discards_pending_actions(bundle):
    runner = LeappRunner(bundle)
    for cycle in range(3):
        value = float(cycle * 10)
        torch.testing.assert_close(runner.select_action(observation(value)), torch.full((1, 2), value + 1))
        torch.testing.assert_close(
            runner.select_action(observation(value + 100)), torch.full((1, 2), value + 2)
        )
    runner.select_action(observation(50.0))
    runner.reset()
    torch.testing.assert_close(runner.select_action(observation(80.0)), torch.full((1, 2), 81.0))


@pytest.mark.parametrize("as_numpy", [False, True])
def test_runtime_owns_inputs_and_returned_outputs(bundle, as_numpy):
    runner = LeappRunner(bundle)
    source = torch.full((1, 2), 7.0)
    value = source.numpy() if as_numpy else source
    chunk = runner.predict_action_chunk({"observation.state": value})
    action = runner.select_action({"observation.state": value})
    expected_chunk, expected_action = chunk.clone(), action.clone()
    runner.predict_action_chunk(observation(-20.0))
    runner.reset()
    torch.testing.assert_close(source, torch.full_like(source, 7.0))
    torch.testing.assert_close(chunk, expected_chunk)
    torch.testing.assert_close(action, expected_action)


def test_reset_outside_inference_mode_preserves_caller_buffers_and_results(bundle):
    runner = LeappRunner(bundle)
    source = torch.full((1, 2), 7.0)
    with torch.inference_mode():
        chunk = runner.predict_action_chunk({"observation.state": source})
        action = runner.select_action({"observation.state": source})
        expected_chunk, expected_action = chunk.clone(), action.clone()
    runner.reset()
    torch.testing.assert_close(source, torch.full_like(source, 7.0))
    torch.testing.assert_close(chunk, expected_chunk)
    torch.testing.assert_close(action, expected_action)
    torch.testing.assert_close(runner.select_action(observation(20.0)), torch.full((1, 2), 21.0))


@pytest.mark.parametrize(
    "invalid, message",
    [
        ({}, "Observation keys"),
        ({"observation.state": np.zeros((2,), dtype=np.float32)}, "rank|fixed dimension"),
        ({"observation.state": np.zeros((1, 2), dtype=np.float64)}, "dtype="),
        ({"observation.state": [[0.0, 0.0]]}, "tensor|array"),
        ({"observation.state": np.full((1, 2), np.nan, dtype=np.float32)}, "non-finite"),
    ],
)
def test_invalid_observations_rejected_even_when_action_is_queued(bundle, invalid, message):
    runner = LeappRunner(bundle)
    runner.select_action(observation())
    with pytest.raises((ValueError, TypeError), match=message):
        runner.select_action(invalid)
    torch.testing.assert_close(runner.select_action(observation()), torch.full((1, 2), 2.0))


@pytest.mark.parametrize("mutation", ["missing_schedule", "too_many_steps", "ports"])
def test_unsupported_deployment_contracts_fail_clearly(bundle, mutation):
    description = yaml.safe_load(bundle.read_text())
    config = description["pipeline"]["configs"]["lerobot"]
    if mutation == "missing_schedule":
        del config["n_action_steps"]
    elif mutation == "too_many_steps":
        config["n_action_steps"] = 4
    else:
        config["input_ports"] = {"observation.state": "policy/missing"}
    modified = bundle.with_name(f"{mutation}.yaml")
    modified.write_text(yaml.safe_dump(description))
    with pytest.raises(ValueError, match="n_action_steps|input ports"):
        runner = LeappRunner(modified)
        runner.select_action(observation())


def test_relocated_bundle_runs_without_exporter_policy_or_processor_imports(bundle, tmp_path):
    destination = tmp_path / "relocated"
    shutil.copytree(bundle.parent, destination)
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys
        sys.modules['leapp'] = None
        class BlockPolicySources(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith(('lerobot.policies', 'lerobot.processor')):
                    raise ImportError('policy source is unavailable')
        sys.meta_path.insert(0, BlockPolicySources())
        import torch
        from lerobot.export.runtime import LeappRunner
        from lerobot.scripts.lerobot_eval_leapp import LeappEvalConfig
        runner = LeappRunner(sys.argv[1])
        action = runner.select_action({'observation.state': torch.full((1, 2), 4.0)})
        torch.testing.assert_close(action, torch.full((1, 2), 5.0))
        assert sys.modules['leapp'] is None
        """
    )
    subprocess.run([sys.executable, "-c", script, str(destination / bundle.name)], check=True, timeout=60)


def test_schema_one_bundles_remain_loadable(bundle):
    description = yaml.safe_load(bundle.read_text())
    config = description["pipeline"]["configs"]["lerobot"]
    config["schema_version"] = 1
    config["input_aliases"] = config.pop("input_ports")
    config["output_aliases"] = config.pop("output_ports")
    del config["input_tree"], config["output_tree"]
    legacy = bundle.with_name("legacy.yaml")
    legacy.write_text(yaml.safe_dump(description))
    runner = LeappRunner(legacy)
    torch.testing.assert_close(runner.select_action(observation(3.0)), torch.full((1, 2), 4.0))


def test_nested_auxiliary_outputs_and_optional_unused_inputs(tmp_path):
    def pipeline(inputs):
        state = inputs["observation"]["state"]
        return {
            "action_chunk": state[:, None] * 2,
            "prediction": ({"scores": state + 5}, [state - 3]),
            "none": None,
        }

    source = {"observation": {"state": torch.ones(1, 2)}, "unused": torch.zeros(1)}
    path = export_pipeline(pipeline, [source], tmp_path)
    runner = LeappRunner(path)
    assert set(runner.input_ports) == {"observation.state"}
    for inputs in (source, {"observation": {"state": torch.ones(1, 2)}}):
        actual = runner.run(inputs)
        torch.testing.assert_close(actual["action_chunk"], torch.ones(1, 1, 2) * 2)
        assert isinstance(actual["prediction"], tuple)
        assert isinstance(actual["prediction"][1], list)
        assert actual["none"] is None
        torch.testing.assert_close(actual["prediction"][0]["scores"], torch.ones(1, 2) * 6)
    snapshot = actual["prediction"][0]["scores"].clone()
    runner.reset()
    torch.testing.assert_close(actual["prediction"][0]["scores"], snapshot)
    with pytest.raises(ValueError, match="Observation keys"):
        runner.run({**source, "unknown": torch.ones(1)})


def test_bounded_shapes_validate_bounds_and_steps_and_return_live_output_shapes(tmp_path):
    @export_semantics(inputs={"observation.state": {"axes": [{"size": (1, 5, 2)}, None]}})
    def pipeline(inputs):
        state = inputs["observation.state"]
        return {"action_chunk": (state + 1).unsqueeze(1).repeat(1, 3, 1)}

    pipeline.export_config = {"action_output": "action_chunk", "n_action_steps": 2}
    path = export_pipeline(pipeline, [{"observation.state": torch.ones(5, 2)}], tmp_path)
    runner = LeappRunner(path)
    for batch in (1, 3, 5):
        inputs = {"observation.state": torch.full((batch, 2), float(batch))}
        torch.testing.assert_close(
            runner.predict_action_chunk(inputs), torch.full((batch, 3, 2), batch + 1.0)
        )
    for batch, error in ((2, "step"), (6, "must be in")):
        with pytest.raises(ValueError, match=error):
            runner.predict_action_chunk({"observation.state": torch.ones(batch, 2)})
    runner.select_action({"observation.state": torch.ones(1, 2)})
    with pytest.raises(ValueError, match="invalidate_actions"):
        runner.select_action({"observation.state": torch.ones(3, 2)})
    runner.invalidate_actions()
    assert runner.select_action({"observation.state": torch.ones(3, 2)}).shape == (3, 2)


def test_fixed_feedback_replays_and_invalidation_preserves_model_state(tmp_path):
    class Stateful:
        def __init__(self):
            self.memory = torch.full((1, 2), 10.0)
            self.export_config = {"action_output": "action_chunk", "n_action_steps": 2}

        def __call__(self, inputs):
            self.memory = self.memory + inputs["observation.state"]
            return {"action_chunk": self.memory[:, None, :].expand(-1, 3, -1) + 0}

    component = Stateful()
    path = export_pipeline(
        component,
        [{"observation.state": torch.ones(1, 2)}, {"observation.state": torch.ones(1, 2) * 2}],
        tmp_path,
        states=[StateBinding.attribute("memory", component, "memory")],
    )
    runner = LeappRunner(path)
    torch.testing.assert_close(runner.select_action(observation(1.0)), torch.full((1, 2), 11.0))
    runner.invalidate_actions()
    torch.testing.assert_close(runner.select_action(observation(2.0)), torch.full((1, 2), 13.0))
    runner.reset()
    torch.testing.assert_close(runner.select_action(observation(4.0)), torch.full((1, 2), 14.0))


@pytest.mark.parametrize("custom_spec", [False, True])
def test_native_policy_runner_and_queue_accept_exported_model_component(tmp_path, custom_spec):
    from lerobot.export.capture import record_inference
    from lerobot.inference import ExecutionMode, PolicyRunner
    from lerobot.policies.chunk import ChunkPolicySpec
    from lerobot.policies.rtc.action_queue import ActionQueue
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.processor.factory import make_policy_processor_pipelines
    from tests.inference.policy_helpers import (
        ConformingPolicy,
        observation as snapshot,
        runner_for,
        tiny_config,
    )

    class SourcePolicy(ConformingPolicy):
        name = "export_runtime_source"

        def supports_text_generation(self):
            return False

        def supports_rtc(self):
            return False

        def chunk_inference_spec(self):
            return ChunkPolicySpec(4, 2) if custom_spec else super().chunk_inference_spec()

        def predict_action_chunk(self, batch, **kwargs):
            state = batch["observation.state"] + batch["observation.environment_state"]
            return state[:, None, :].expand(-1, self.chunk_inference_spec().prediction_steps, -1) + 0.5

    source_policy = SourcePolicy(tiny_config())
    source_runner = runner_for(source_policy)
    samples = [snapshot(value) for value in (1, 2, 3)]
    path = export_pipeline(source_runner.predict, samples, tmp_path)
    model = LeappRunner(path)
    exported_policy = model.as_policy(source_policy.config)
    exported_runner = PolicyRunner(
        exported_policy,
        *make_policy_processor_pipelines([], []),
        action_interval=source_runner.capabilities.action_interval,
        features=source_runner.capabilities.features,
        action_feature=source_runner.capabilities.action_feature,
        modes=(ExecutionMode.CHUNK,),
    )
    for value in (1, 20, -4):
        original = source_runner.predict(snapshot(value))
        exported = exported_runner.predict(snapshot(value))
        torch.testing.assert_close(exported.canonical_actions, original.canonical_actions)
        assert exported.execution_steps == original.execution_steps == (2 if custom_spec else 3)
        outputs = []
        for chunk in (original, exported):
            queue = ActionQueue(RTCConfig(enabled=False))
            queue.merge(chunk.canonical_actions, chunk.canonical_actions, 0, task="same host task")
            outputs.append(torch.stack([queue.get() for _ in range(chunk.execution_steps)]))
        torch.testing.assert_close(outputs[0], outputs[1])
    assert exported_policy.chunk_inference_spec() == ChunkPolicySpec(
        prediction_steps=4 if custom_spec else 8,
        execution_steps=2 if custom_spec else 3,
        retains_session_state=False,
    )
    assert not exported_policy.training
    with record_inference(source_runner) as record:
        source_runner.predict(samples[0])
    model.select_action(record.inputs)
    exported_runner.reset(full=False)
    assert exported_policy.count_queued_actions() == 0
    exported_runner.reset()


def test_identity_processors_preserve_noise_through_policy_runner_and_queue(tmp_path):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.inference import ExecutionMode, FeatureSpec, ObservationSnapshot, PolicyRunner
    from lerobot.policies.rtc.action_queue import ActionQueue
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from tests.inference.policy_helpers import ConformingPolicy, tiny_config

    class SourcePolicy(ConformingPolicy):
        name = "export_noise_source"

        def supports_text_generation(self):
            return False

        def supports_rtc(self):
            return False

        def predict_action_chunk(self, batch, **kwargs):
            return batch["observation.state"][:, None, :] + batch["noise"]

    config = tiny_config()
    config.input_features["noise"] = PolicyFeature(type=FeatureType.STATE, shape=(8, 3))
    source = SourcePolicy(config)
    features = tuple(
        FeatureSpec(key, feature.shape, "float32", semantics="test model input")
        for key, feature in config.input_features.items()
    )
    native = PolicyRunner(
        source,
        *make_identity_processors(),
        action_interval=1 / 30,
        features=features,
        action_feature=FeatureSpec("action", (3,), "float32", semantics="test actions"),
        modes=(ExecutionMode.CHUNK,),
    )
    samples = [
        ObservationSnapshot(
            {
                "observation.state": np.full(3, value, dtype=np.float32),
                "observation.environment_state": np.zeros(3, dtype=np.float32),
                "noise": np.arange(24, dtype=np.float32).reshape(8, 3) * value,
            },
            capture_time=0.0,
            task="same host task",
        )
        for value in (1, 2, 3)
    ]
    artifact = LeappRunner(export_pipeline(native.predict, samples, tmp_path))
    runners = [
        native,
        *[
            PolicyRunner(
                policy,
                *make_identity_processors(),
                action_interval=1 / 30,
                features=features,
                action_feature=FeatureSpec("action", (3,), "float32", semantics="test actions"),
                modes=(ExecutionMode.CHUNK,),
            )
            for policy in (artifact.as_policy(config),)
        ],
    ]
    for value in (1, 5, -2):
        noise = np.arange(24, dtype=np.float32).reshape(8, 3) * value
        snapshot = ObservationSnapshot(
            {
                "observation.state": np.full(3, value, dtype=np.float32),
                "observation.environment_state": np.zeros(3, dtype=np.float32),
                "noise": noise,
            },
            capture_time=10.0,
            task="same host task",
        )
        expected = torch.from_numpy(noise[:3] + value)
        for runner in runners:
            chunk = runner.predict(snapshot)
            assert chunk.execution_steps == 3
            torch.testing.assert_close(chunk.canonical_actions, expected)
            queue = ActionQueue(RTCConfig(enabled=False))
            queue.merge(chunk.canonical_actions, chunk.canonical_actions, 0, task=snapshot.task)
            torch.testing.assert_close(torch.stack([queue.get() for _ in range(3)]), expected)
            assert queue.get() is None
            runner.reset()


def test_pusht_observation_component_prepares_new_and_legacy_model_inputs():
    from lerobot.scripts.lerobot_eval_leapp import pusht_observation

    source = {"pixels": np.full((4, 5, 3), 128, np.uint8), "agent_pos": np.array([2, 3], np.float64)}
    raw = pusht_observation(source, input_format="raw")
    canonical = pusht_observation(source, input_format="canonical")
    assert raw["observation.image"].shape == (1, 4, 5, 3)
    assert raw["observation.image"].dtype == np.uint8
    torch.testing.assert_close(canonical["observation.image"], torch.full((1, 3, 4, 5), 128 / 255))
    torch.testing.assert_close(canonical["observation.state"], torch.tensor([[2.0, 3.0]]))
