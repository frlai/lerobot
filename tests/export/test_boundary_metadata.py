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

"""Passive native boundary tags and conservative canonical metadata resolution."""

import inspect
import subprocess
import sys
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.export.annotations import export_boundary, resolve_canonical_semantics, semantic_descriptions
from lerobot.inference import PolicyRunner
from lerobot.policies.common.flow_matching import sample_noise
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import DataProcessorPipeline
from lerobot.utils.feature_spec import FeatureSpec
from tests.inference.policy_helpers import ConformingPolicy, runner_for, tiny_config


def test_boundary_returns_original_function_and_never_resolves_during_native_calls():
    calls = []

    def context(owner):
        calls.append(owner)
        return {"source": owner}

    def native(value, *, scale=2):
        return value * scale

    signature = inspect.signature(native)
    decorated = export_boundary("inference", context=context)(native)
    assert decorated is native
    assert inspect.signature(decorated) == signature
    assert not hasattr(decorated, "__wrapped__")
    assert decorated(3, scale=4) == 12
    assert calls == []
    metadata = decorated._export_boundary
    assert metadata.context("owner") == {"source": "owner"}
    assert calls == ["owner"]
    with pytest.raises(FrozenInstanceError):
        metadata.kind = "processor"


def test_native_tags_resolve_context_and_preserve_noise_rng():
    runner = runner_for(ConformingPolicy(tiny_config()))
    metadata = PolicyRunner.predict._export_boundary
    context = metadata.context(runner)
    assert context["policy"] is runner.policy
    assert context["preprocessor"] is runner.preprocessor
    assert context["postprocessor"] is runner.postprocessor
    assert context["features"] is runner.capabilities.features
    assert context["action_feature"] is runner.capabilities.action_feature
    assert context["control_fps"] == 30
    assert context["input_format"] == "canonical_bchw"
    assert context["max_text_input"] == runner.max_text_input
    assert DataProcessorPipeline.__call__._export_boundary.kind == "processor"
    assert PreTrainedPolicy.predict_action_chunk._export_boundary.kind == "prediction"
    assert PreTrainedPolicy.predict_action_chunk.__isabstractmethod__
    assert sample_noise._export_boundary.kind == "input"
    assert sample_noise._export_boundary.name == "noise"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        expected = torch.normal(mean=0.0, std=1.0, size=(2, 3), dtype=torch.float32, device="cpu")
        torch.manual_seed(17)
        torch.testing.assert_close(sample_noise((2, 3), "cpu"), expected, rtol=0, atol=0)


def test_native_imports_and_calls_do_not_import_leapp():
    script = """
import builtins
import sys
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'leapp' or name.startswith('leapp.'):
        raise AssertionError('Native boundary metadata imported LEAPP')
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from lerobot.inference import PolicyRunner
from lerobot.policies.common.flow_matching import sample_noise
from lerobot.processor import DataProcessorPipeline
assert PolicyRunner.predict._export_boundary.kind == 'inference'
assert DataProcessorPipeline.__call__._export_boundary.kind == 'processor'
assert sample_noise((1,), 'cpu').shape == (1,)
assert 'leapp' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def canonical_context():
    image = FeatureSpec("observation.images.front", (8, 9, 3), "uint8", "rgb", semantics="rgb-v1")
    state = FeatureSpec(
        "observation.state", (2,), "float32", names=("wrist", "elbow"), semantics="recorded-state-v1"
    )
    action = FeatureSpec("action", (2,), "float32", names=("x", "y"), semantics="recorded-command-v1")
    policy = SimpleNamespace(
        config=SimpleNamespace(
            input_features={
                image.name: PolicyFeature(FeatureType.VISUAL, (3, 8, 9)),
                state.name: PolicyFeature(FeatureType.STATE, (2,)),
            },
            output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
            chunk_size=5,
        )
    )
    return {
        "policy": policy,
        "features": (image, state),
        "action_feature": action,
        "control_fps": 20,
        "input_format": "canonical_bchw",
        "max_text_input": 17,
        "descriptor": SimpleNamespace(
            sim_type="fixture",
            semantics="fixture-delta-v1",
            control_mode="delta",
            fps=20,
            robot_type="fixture-robot",
            config={"source": "configured"},
        ),
    }


def test_canonical_semantics_preserve_known_layout_labels_timing_and_source_conventions():
    context = canonical_context()
    metadata = resolve_canonical_semantics(context)
    image = metadata["inputs"]["observation.images.front"]
    assert image["kind"] == "image"
    assert image["axes"] == [None, {"kind": "component", "names": ["r", "g", "b"]}, None, None]
    assert image["extra"]["lerobot"]["layout"] == "BCHW"
    assert image["extra"]["lerobot"]["range"] == [0, 1]
    state = metadata["inputs"]["observation.state"]
    assert state["axes"] == [None, {"kind": "element", "names": ["wrist", "elbow"]}]
    assert state["extra"]["lerobot"]["semantics"] == "recorded-state-v1"
    output = metadata["outputs"]["action_chunk"]
    assert output["axes"] == [
        None,
        {"kind": "time", "period_ms": 50},
        {"kind": "element", "names": ["x", "y"]},
    ]
    assert output["extra"]["lerobot"]["semantics"] == "recorded-command-v1"
    for fields in (state, output):
        assert not fields.keys() & {"kind", "reference", "expressed_in", "units"}
    output["extra"]["lerobot"]["environment"]["config"]["source"] = "changed"
    assert context["descriptor"].config == {"source": "configured"}
    text = metadata["inputs"]["task[0]"]
    assert text["axes"][1]["size"] == (len(("🤖" * 17).encode("utf-8")),)
    assert text["extra"]["lerobot"]["max_characters"] == 17


def test_unknown_image_layout_and_string_bound_remain_unspecified():
    context = canonical_context()
    context.pop("input_format")
    context.pop("max_text_input")
    metadata = resolve_canonical_semantics(context)
    image = metadata["inputs"]["observation.images.front"]
    assert image["kind"] == "image"
    assert "axes" not in image
    assert "layout" not in image["extra"]["lerobot"]
    assert "task[0]" not in metadata["inputs"]


def test_canonical_metadata_uses_native_descriptors_and_preserves_source_fields():
    pytest.importorskip("leapp")
    metadata = resolve_canonical_semantics(canonical_context())
    descriptions = semantic_descriptions(SimpleNamespace(semantics=metadata), "inputs")
    by_name = {description.name: description.to_dict() for description in descriptions}
    assert by_name["observation.images.front"]["kind"] == "image"
    assert by_name["observation.images.front"]["lerobot"]["layout"] == "BCHW"
    assert by_name["observation.state"]["lerobot"]["semantics"] == "recorded-state-v1"
    assert by_name["task[0]"]["kind"] == "string"


def test_environment_config_tuples_round_trip_without_python_yaml_tags():
    import yaml

    pytest.importorskip("leapp")
    context = canonical_context()
    context["descriptor"].config["names"] = ("x", "y")
    metadata = resolve_canonical_semantics(context)
    descriptions = semantic_descriptions(SimpleNamespace(semantics=metadata), "inputs")
    serialized = yaml.dump(descriptions[0].to_dict()["lerobot"]["environment"])
    restored = yaml.safe_load(serialized)
    assert restored["config"]["names"] == ["x", "y"]
    assert context["descriptor"].config["names"] == ("x", "y")
