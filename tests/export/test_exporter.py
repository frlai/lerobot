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

import inspect
import shutil
import weakref
from contextlib import contextmanager

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("leapp")

import onnx
from leapp import InferenceManager

from lerobot.export.annotations import export_semantics
from lerobot.export.exporter import ExportSession, discover_component, export_pipeline
from lerobot.export.patches import ModelPatches
from lerobot.export.runtime import LeappRunner
from lerobot.export.state import StateBinding


@export_semantics(inputs={"observation.image": {"kind": "image"}})
def numerical_pipeline(observation):
    image = torch.from_numpy(observation["observation.image"]).permute(0, 3, 1, 2).float() / 255
    normalized = (image - 0.5) / 0.2
    state = torch.from_numpy(observation["observation.state"])
    prediction = normalized.mean(dim=(1, 2, 3)).unsqueeze(-1) + state * 2
    return {"action_chunk": (prediction * 3 + 4).unsqueeze(1).repeat(1, 3, 1)}


def sample(seed):
    rng = np.random.default_rng(seed)
    return {
        "observation.image": rng.integers(0, 256, (1, 8, 8, 3), dtype=np.uint8),
        "observation.state": rng.normal(size=(1, 2)).astype(np.float32),
    }


def test_numerical_pipeline_relocated_fresh_inputs(tmp_path):
    """Exercise raw NumPy capture, original port names, strict export and relocated replay."""
    original = sample(0)
    saved = {key: value.copy() for key, value in original.items()}
    reordered = dict(reversed(list(sample(1).items())))
    bundle = export_pipeline(numerical_pipeline, [original, reordered, sample(2)], tmp_path)
    for key in saved:
        np.testing.assert_array_equal(original[key], saved[key])
    description = yaml.safe_load(bundle.read_text())
    assert len(description["models"]) == 1
    assert description["models"]["policy"]["inputs"][0]["kind"] == "image"
    config = description["pipeline"]["configs"]["lerobot"]
    assert config["input_ports"]["observation.image"] == "policy/observation.image"
    copied = tmp_path / "relocated"
    shutil.copytree(bundle.parent, copied)
    manager = InferenceManager(str(copied / bundle.name))
    for seed in range(10, 30):
        observation = sample(seed)
        expected = numerical_pipeline(observation)["action_chunk"]
        actual = manager.run_policy(
            {port: torch.from_numpy(observation[key].copy()) for key, port in config["input_ports"].items()}
        )["policy/action_chunk"]
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    with pytest.raises(FileExistsError):
        export_pipeline(numerical_pipeline, [sample(0)], tmp_path)


def test_capture_failure_restores_patches_and_removes_incomplete_bundle(tmp_path):
    from_numpy = torch.from_numpy

    def fails(observation):
        torch.from_numpy(observation["observation.image"])
        raise ValueError("intentional capture failure")

    with pytest.raises(ValueError, match="intentional capture failure"):
        export_pipeline(fails, [sample(0)], tmp_path)
    assert torch.from_numpy is from_numpy
    assert not (tmp_path / "policy").exists()
    # A subsequent real capture in the same process must still work.
    assert export_pipeline(numerical_pipeline, [sample(1), sample(2)], tmp_path).is_file()


def test_model_backend_parameters_reach_exported_artifact(tmp_path):
    class Pipeline:
        patches = ModelPatches(backend_params={"onnx": {"opset_version": 22}})

        def __call__(self, observation):
            return {"result": observation["value"] * 2}

    bundle = export_pipeline(Pipeline(), [{"value": torch.ones(2)}], tmp_path)
    model = onnx.load(bundle.parent / "policy.onnx")
    assert next(item.version for item in model.opset_import if not item.domain) == 22
    runner = LeappRunner(bundle)
    torch.testing.assert_close(
        runner.run({"value": torch.tensor([3.0, 4.0])})["result"], torch.tensor([6.0, 8.0])
    )


@pytest.mark.parametrize("fail", [False, True])
def test_validation_context_runs_after_compile_and_keeps_strict_checks(tmp_path, monkeypatch, fail):
    from leapp import ExportManager

    events = []

    @contextmanager
    def validation_context(component, backend):
        assert backend == "onnx"
        assert (tmp_path / "policy" / "policy.onnx").is_file()
        captured_node = weakref.ref(ExportManager().nodes["policy"])
        events.append("enter")
        try:
            yield
        finally:
            assert not ExportManager().nodes
            assert captured_node() is None
            events.append("exit")

    class Pipeline:
        patches = ModelPatches(validation_context=validation_context)

        def __call__(self, observation):
            return {"result": observation["value"] * 2}

    original = ExportManager.validate_all_models

    def validate(manager, **kwargs):
        assert kwargs == {"rtol": 1e-4, "atol": 1e-4, "strict": True}
        assert events == ["enter"]
        events.append("validate")
        if fail:
            raise RuntimeError("intentional validation failure")
        return original(manager, **kwargs)

    monkeypatch.setattr(ExportManager, "validate_all_models", validate)
    if fail:
        with pytest.raises(RuntimeError, match="intentional validation failure"):
            export_pipeline(Pipeline(), [{"value": torch.ones(2)}], tmp_path)
        assert not (tmp_path / "policy").exists()
    else:
        assert export_pipeline(Pipeline(), [{"value": torch.ones(2)}], tmp_path).is_file()
    assert events == ["enter", "validate", "exit"]


@pytest.mark.parametrize("atol, accepted", [(1e-4, False), (1e-2, True)])
def test_explicit_tolerance_controls_strict_backend_validation(tmp_path, monkeypatch, atol, accepted):
    from leapp import ExportManager

    original = ExportManager.validate_all_models

    def validate(manager, **kwargs):
        backend = manager.nodes["policy"].export_backend
        compiled = backend.compiled_model

        def rounded_backend(*inputs):
            outputs = compiled(*inputs)
            if isinstance(outputs, torch.Tensor):
                return outputs + 0.005
            return tuple(output + 0.005 for output in outputs)

        backend.compiled_model = rounded_backend
        return original(manager, **kwargs)

    monkeypatch.setattr(ExportManager, "validate_all_models", validate)

    def pipeline(observation):
        return {"result": observation["value"] * 2}

    if accepted:
        bundle = export_pipeline(pipeline, [{"value": torch.ones(2)}], tmp_path, rtol=0, atol=atol)
        config = yaml.safe_load(bundle.read_text())["pipeline"]["configs"]["lerobot"]
        assert config["validation"] == {"rtol": 0, "atol": atol, "strict": True}
    else:
        with pytest.raises(Exception, match="Model validation failed"):
            export_pipeline(pipeline, [{"value": torch.ones(2)}], tmp_path, rtol=0, atol=atol)
        assert not (tmp_path / "policy").exists()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_validation_failure_releases_completed_frame_buffers_before_context_exit(
    tmp_path, monkeypatch, device
):
    """Real LEAPP validation exceptions must release compiled weights and reset snapshots."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from leapp import ExportManager
    from leapp.leapp_graph.traced_node import TracedTensorNode

    observed = {}

    @contextmanager
    def validation_context(component, backend):
        try:
            yield
        finally:
            assert observed["weight"]() is None
            assert observed["snapshot"]() is None

    class Pipeline:
        patches = ModelPatches(validation_context=validation_context)

        def __call__(self, observation):
            return {"result": observation["value"] * 2}

    original = ExportManager.validate_all_models

    def validate(manager, **kwargs):
        manager.reset_nodes()
        node = TracedTensorNode("ownership")
        module = torch.nn.Module()
        module.register_buffer("weight", torch.ones(8, device=device))
        observed["weight"] = weakref.ref(module.weight)
        node.export_backend.compiled_model = module
        node._build_validation_examples = lambda: [(0, [], [])]

        def failed(*args, **kwargs):
            frame = inspect.currentframe()
            while frame is not None and "initial_buffers" not in frame.f_locals:
                frame = frame.f_back
            assert frame is not None
            observed["snapshot"] = weakref.ref(frame.f_locals["initial_buffers"]["weight"])
            del frame
            raise RuntimeError("intentional inference failure")

        node._sample_mismatches = failed
        manager.nodes["ownership"] = node
        del module, node
        try:
            return original(manager, **kwargs)
        except Exception as error:
            observed["error"] = error
            raise

    monkeypatch.setattr(ExportManager, "validate_all_models", validate)
    with pytest.raises(Exception, match="Model validation failed") as raised:
        export_pipeline(Pipeline(), [{"value": torch.ones(2)}], tmp_path)
    assert raised.value is observed["error"]
    assert not (tmp_path / "policy").exists()


@pytest.mark.parametrize(
    "bad_samples, message",
    [
        ([], "At least one"),
        ([{"x": "text"}], "outputs must be tensors"),
        ([{"x": torch.ones(2)}, {"x": torch.ones(3)}], "description has changed"),
    ],
)
def test_invalid_capture_contract_before_session(tmp_path, bad_samples, message):
    with pytest.raises(Exception, match=message):
        export_pipeline(lambda x: x, bad_samples, tmp_path)
    assert not (tmp_path / "policy").exists()


def test_distributed_boundaries_preserve_all_computation(tmp_path):
    session = ExportSession(tmp_path, config={"action_output": "action_chunk", "n_action_steps": 2})
    with session:
        for offset in (0.0, 1.0):
            with session.sample():
                first = session.inputs({"observation": {"state": torch.tensor([[offset, 2.0]])}})
                intermediate = first["observation"]["state"] * 3
                second = session.inputs({"observation": {"goal": torch.tensor([[4.0, offset]])}})
                third = session.inputs({"observation_state": torch.ones(1, 2)})
                combined = intermediate + second["observation"]["goal"] + third["observation_state"] - 1
                session.outputs({"auxiliary": {"prediction": combined * 2}})
                session.outputs({"auxiliary": {"other": combined + 1}})
                session.outputs({"action_chunk": combined.unsqueeze(1).repeat(1, 2, 1)})
    runner = LeappRunner(session.bundle_path)
    result = runner.run(
        {
            "observation": {"state": torch.tensor([[5.0, 7.0]]), "goal": torch.tensor([[11.0, 13.0]])},
            "observation_state": torch.ones(1, 2),
        }
    )
    torch.testing.assert_close(result["auxiliary"]["prediction"], torch.tensor([[52.0, 68.0]]))
    torch.testing.assert_close(result["auxiliary"]["other"], torch.tensor([[27.0, 35.0]]))
    torch.testing.assert_close(result["action_chunk"], torch.tensor([[[26.0, 34.0], [26.0, 34.0]]]))


@pytest.mark.parametrize("copy_setter", [False, True])
def test_explicit_inplace_state_feedback_and_source_restoration(tmp_path, copy_setter):
    class Memory:
        def __init__(self):
            self.memory = torch.zeros(1, 2)
            self.constant = torch.ones(2)
            self.cache = {"last": torch.zeros(1, 2)}

        def reset(self):
            self.memory.zero_()
            self.cache["last"].zero_()

        def __call__(self, observation):
            self.memory.add_(observation["x"])
            self.cache["last"] = observation["x"].clone()
            return {"action_chunk": self.memory.unsqueeze(1) * 2}

    component = Memory()
    samples = [{"x": torch.full((1, 2), value)} for value in (1.0, 2.0, 3.0)]
    template = discover_component(component, samples)
    assert {item["path"] for item in template["states"]} == {"component.memory", "component.cache['last']"}
    original = component.memory
    binding = StateBinding.attribute("memory", component, "memory")
    if copy_setter:

        def copy_memory(value):
            component.memory.copy_(value)

        binding = StateBinding("memory", lambda: component.memory, copy_memory)
    bundle = export_pipeline(
        component,
        samples,
        tmp_path,
        states=[binding],
        config={"action_output": "action_chunk", "n_action_steps": 1},
    )
    assert component.memory is original
    torch.testing.assert_close(original, torch.zeros(1, 2))
    runner = LeappRunner(bundle)
    for value, total in ((4.0, 4.0), (5.0, 9.0), (6.0, 15.0)):
        result = runner.predict_action_chunk({"x": torch.full((1, 2), value)})
        torch.testing.assert_close(result, torch.full((1, 1, 2), total * 2))
    runner.reset()
    torch.testing.assert_close(
        runner.predict_action_chunk({"x": torch.ones(1, 2)}), torch.full((1, 1, 2), 2.0)
    )


def test_discovery_includes_private_memory_in_nested_modules():
    class Memory(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = torch.nn.Module()
            self.child._hidden = torch.zeros(1)
            self.register_buffer("constant", torch.ones(1))

        def reset(self):
            self.child._hidden.zero_()

        def forward(self, observation):
            self.child._hidden.add_(observation["x"])
            return {"memory": self.child._hidden.clone()}

    template = discover_component(Memory(), [{"x": torch.ones(1)}])
    assert [item["path"] for item in template["states"]] == ["component.child._hidden"]


def test_declared_variable_shape_replays_new_sizes(tmp_path):
    @export_semantics(inputs={"x": {"axes": [{"size": [2, 5]}, {"kind": "element"}]}})
    def pipeline(observation):
        return {"action_chunk": (observation["x"] * 3 + 1).unsqueeze(1)}

    bundle = export_pipeline(
        pipeline,
        [{"x": torch.ones(size, 2)} for size in (2, 4)],
        tmp_path,
        config={"action_output": "action_chunk", "n_action_steps": 1},
    )
    runner = LeappRunner(bundle)
    for size in (3, 5):
        value = torch.randn(size, 2)
        torch.testing.assert_close(runner.predict_action_chunk({"x": value}), (value * 3 + 1).unsqueeze(1))
    with pytest.raises(ValueError):
        runner.predict_action_chunk({"x": torch.ones(6, 2)})
