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

"""Real HF fast-tokenizer capture and native deployment with live string inputs."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("leapp")

from lerobot.export.annotations import export_semantics
from lerobot.export.exporter import export_pipeline
from lerobot.export.runtime import LeappRunner


@pytest.fixture
def tokenizer():
    """Create an actual HF fast tokenizer locally, avoiding network/model downloads."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {
                "[UNK]": 0,
                "[PAD]": 1,
                "Task:": 2,
                "pick": 3,
                "place": 4,
                "red": 5,
                "blue": 6,
                "cup;": 7,
                "cube;": 8,
                "Action:": 9,
                "robot🤖;": 10,
                ";": 11,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        model_input_names=["input_ids", "attention_mask"],
    )


@pytest.fixture
def native_tokenizer_runtime():
    from leapp.text_runtime import resolve_library

    try:
        for backend in ("onnx", "pt2"):
            resolve_library(backend)
    except FileNotFoundError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("backend", ["onnx", pytest.param("pt2", marks=pytest.mark.gpu)])
def test_mixed_batched_text_tokenizer_export_and_native_replay(
    tmp_path, tokenizer, native_tokenizer_runtime, backend
):
    """Qualify both native operators, nested text IO, token bounds, and Python-free replay."""
    text_fields = {"kind": "string", "axes": [None, {"size": [64]}]}
    token_fields = {"axes": [None, {"size": [8, 8]}]}

    @export_semantics(
        inputs={"task[0]": text_fields, "task[1]": text_fields},
        outputs={"tokens.input_ids": token_fields, "tokens.attention_mask": token_fields},
    )
    def pipeline(observations):
        prompts = [
            "Task: " + task.strip().replace("_", " ").replace("\n", " ") + ";\nAction: "
            for task in observations["task"]
        ]
        encoded = tokenizer(prompts, max_length=8, padding="max_length", truncation=True, return_tensors="pt")
        score = (encoded["input_ids"] * encoded["attention_mask"]).sum(dim=1, keepdim=True).float()
        return {
            "tokens": dict(encoded),
            "action_chunk": (observations["observation.state"] + score).unsqueeze(1).repeat(1, 2, 1),
        }

    samples = [
        {"task": ["pick_red_cup", "place_blue_cube"], "observation.state": torch.zeros(2, 2)},
        {"task": [" place_red_cup ", "pick_robot🤖"], "observation.state": torch.ones(2, 2)},
    ]
    original_methods = (str.strip, str.replace, type(tokenizer).__call__)
    bundle = export_pipeline(
        pipeline,
        samples,
        tmp_path / "capture",
        backend=backend,
        config={"action_output": "action_chunk", "n_action_steps": 2},
    )
    assert (str.strip, str.replace, type(tokenizer).__call__) == original_methods
    description = yaml.safe_load(bundle.read_text())
    assert len(description["models"]) == 1
    ports = {port["name"]: port for port in description["models"]["policy"]["inputs"]}
    assert set(ports) == {"task[0]", "task[1]", "observation.state"}
    for name in ("task[0]", "task[1]"):
        assert ports[name]["kind"] == "string"
        assert ports[name]["dtype"] == "uint8"
        assert ports[name]["shape"] == [1, 72]

    relocated = tmp_path / "deployment"
    shutil.copytree(bundle.parent, relocated)
    runner = LeappRunner(relocated / bundle.name)
    cases = [
        {"task": ["place_red_cup", "pick_blue_cube"], "observation.state": torch.zeros(2, 2)},
        {"task": ["place_red_cup", "pick_blue_cube"], "observation.state": torch.ones(2, 2)},
        {"task": ["pick_robot🤖", "place_blue_cube"], "observation.state": torch.arange(4.0).reshape(2, 2)},
        {"task": ["", ""], "observation.state": torch.full((2, 2), -1.0)},
    ]
    replay = []
    for case in cases:
        expected = pipeline(case)
        actual = runner.run(case)
        for key in ("input_ids", "attention_mask"):
            torch.testing.assert_close(actual["tokens"][key].cpu(), expected["tokens"][key], rtol=0, atol=0)
        torch.testing.assert_close(actual["action_chunk"].cpu(), expected["action_chunk"], rtol=0, atol=0)
        replay.append(
            {
                "task": case["task"],
                "state": case["observation.state"].tolist(),
                "ids": expected["tokens"]["input_ids"].tolist(),
                "actions": expected["action_chunk"].tolist(),
            }
        )
    assert replay[0]["ids"] == replay[1]["ids"]
    assert replay[0]["actions"] != replay[1]["actions"]
    assert replay[1]["ids"] != replay[2]["ids"]
    with pytest.raises(ValueError, match="capacity"):
        runner.run({"task": ["🤖" * 17, "pick"], "observation.state": torch.zeros(2, 2)})
    expected_chunk = pipeline(cases[0])["action_chunk"]
    torch.testing.assert_close(runner.select_action(cases[0]).cpu(), expected_chunk[:, 0])
    with pytest.raises(ValueError, match="capacity"):
        runner.select_action({"task": ["🤖" * 17, "pick"], "observation.state": torch.zeros(2, 2)})
    torch.testing.assert_close(runner.select_action(cases[0]).cpu(), expected_chunk[:, 1])

    # The tokenizer JSON and native libraries suffice after the original Python
    # tokenizer and policy implementations have been removed from deployment.
    expected_path = tmp_path / "replay.json"
    expected_path.write_text(json.dumps(replay))
    script = """
import builtins
import json
import sys
import torch

original_import = builtins.__import__
def without_tokenizer_python(name, *args, **kwargs):
    if name.split('.')[0] in {'transformers', 'tokenizers'}:
        raise AssertionError('Python tokenizer imported during native replay')
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_tokenizer_python

from lerobot.export.runtime import LeappRunner
runner = LeappRunner(sys.argv[1])
with open(sys.argv[2]) as source:
    cases = json.load(source)
for case in cases:
    actual = runner.run({'task': case['task'], 'observation.state': torch.tensor(case['state'])})
    assert actual['tokens']['input_ids'].tolist() == case['ids']
    assert actual['action_chunk'].tolist() == case['actions']
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(relocated / bundle.name), str(expected_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_string_control_failure_restores_capture_patches(tmp_path):
    """A dependent string branch must fail instead of freezing the capture sample's branch."""
    original = str.strip

    def pipeline(observation):
        multiplier = 2 if observation["task"][0] else 3
        return {"action_chunk": observation["state"] * multiplier}

    with pytest.raises(RuntimeError, match="string control"):
        export_pipeline(pipeline, [{"task": ["pick"], "state": torch.ones(1)}], tmp_path)
    assert str.strip is original
    assert not (tmp_path / "policy").exists()


@pytest.mark.parametrize("backend", ["onnx", pytest.param("pt2", marks=pytest.mark.gpu)])
def test_tokenizer_consumed_inside_model_without_exposed_token_ports(
    tmp_path, tokenizer, native_tokenizer_runtime, backend
):
    """Keep token-width constraints internal when only the model's fixed action shape is public."""
    embedding = torch.nn.Embedding.from_pretrained(torch.arange(36.0).reshape(12, 3) / 10, freeze=True)

    @export_semantics(inputs={"task[0]": {"kind": "string", "axes": [None, {"size": [64]}]}})
    def pipeline(observation):
        encoded = tokenizer(
            observation["task"], max_length=8, padding="max_length", truncation=True, return_tensors="pt"
        )
        features = embedding(encoded["input_ids"]) * encoded["attention_mask"].unsqueeze(-1)
        action = features.sum(dim=1)[:, :2] + observation["state"]
        return {"action_chunk": action.unsqueeze(1)}

    samples = [
        {"task": ["pick red cup;"], "state": torch.zeros(1, 2)},
        {"task": ["place blue cube;"], "state": torch.ones(1, 2)},
    ]
    bundle = export_pipeline(pipeline, samples, tmp_path, backend=backend)
    description = yaml.safe_load(bundle.read_text())
    assert description["pipeline"]["outputs"] == {"policy": ["action_chunk"]}
    runner = LeappRunner(bundle)
    for text in ("place red cup;", "pick robot🤖;", "", "pick blue cube;"):
        observation = {"task": [text], "state": torch.tensor([[0.25, -0.5]])}
        expected = pipeline(observation)["action_chunk"]
        actual = runner.run(observation)["action_chunk"]
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)


def test_state_to_decimal_prompt_requires_an_explicit_adapter(tmp_path, tokenizer, native_tokenizer_runtime):
    """Cross-bin samples reject frozen numeric prompts despite otherwise working text tokenization."""
    from tokenizers.models import WordLevel

    vocabulary = tokenizer.get_vocab()
    vocabulary.update({str(value): index + len(vocabulary) for index, value in enumerate(range(-1, 256))})
    tokenizer.backend_tokenizer.model = WordLevel(vocabulary, unk_token="[UNK]")

    @export_semantics(
        inputs={"task[0]": {"kind": "string", "axes": [None, {"size": [64]}]}},
        outputs={"ids": {"axes": [None, {"size": [12, 12]}]}},
    )
    def pipeline(observation):
        bins = np.linspace(-1, 1, 257)[:-1]
        digits = np.asarray(np.digitize(observation["state"].cpu().numpy(), bins=bins)) - 1
        state_text = " ".join(map(str, digits[0]))
        prompt = "Task: " + observation["task"][0].strip() + ", State: " + state_text + " ;\nAction: "
        return {
            "ids": tokenizer(
                [prompt], padding="max_length", max_length=12, truncation=True, return_tensors="pt"
            )["input_ids"]
        }

    samples = [
        {"task": ["pick"], "state": torch.tensor([[-1.0, -0.5]])},
        {"task": ["pick"], "state": torch.tensor([[0.5, 1.0]])},
    ]
    assert not torch.equal(pipeline(samples[0])["ids"], pipeline(samples[1])["ids"])
    with pytest.raises(Exception, match="Model validation failed"):
        export_pipeline(pipeline, samples, tmp_path)
    assert not (tmp_path / "policy").exists()
