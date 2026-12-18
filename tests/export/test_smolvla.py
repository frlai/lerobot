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

"""Native SmolVLA prompts, scoped adapters, and fresh live-text tokenizer replay."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from lerobot.export.patches.smolvla import (
    _append_newline,
    _ensure_task_newline,
    configure,
    configure_config,
    make_function_patches,
)
from lerobot.processor import NewLineTaskProcessorStep


@pytest.mark.parametrize(
    "task",
    [
        None,
        "",
        "\n",
        "pick cup",
        "pick cup\n",
        "pick cup\n\n",
        "\r\n",
        "你好_🦾",
        [],
        ["a", "b\n", "c\n\n"],
        [1, "a"],
    ],
)
def test_newline_adapter_matches_native_values(task):
    source = {"task": task, "index": 3}
    expected = NewLineTaskProcessorStep().complementary_data(deepcopy(source))
    actual = deepcopy(source)
    if isinstance(task, str):
        actual["task"] = _ensure_task_newline(task)
    elif isinstance(task, list) and all(isinstance(item, str) for item in task):
        actual["task"] = [_ensure_task_newline(item) for item in task]
    assert actual == expected
    assert NewLineTaskProcessorStep().complementary_data({"index": 3}) == {"index": 3}


def test_smolvla_configuration_and_prompt_patch_restore_after_failure():
    pytest.importorskip("leapp")
    config = SimpleNamespace(compile_model=True, load_vlm_weights=True)
    with pytest.raises(RuntimeError, match="intentional"), configure_config(config):
        assert config.compile_model is False
        assert config.load_vlm_weights is True
        raise RuntimeError("intentional construction failure")
    assert config.compile_model is True
    original = NewLineTaskProcessorStep.complementary_data
    with pytest.raises(RuntimeError, match="intentional"), configure(None):
        assert NewLineTaskProcessorStep.complementary_data is original
        raise RuntimeError("intentional capture failure")
    assert NewLineTaskProcessorStep.complementary_data is original


@pytest.mark.parametrize("value", ["", "\n", "x", "x\n", "x\n\n", "\r\n", "你好_🦾"])
def test_utf8_newline_lowering_matches_native(value):
    pytest.importorskip("leapp")
    from leapp import Utf8Text

    encoded = value.encode("utf-8")
    data = torch.zeros(1, 64, dtype=torch.uint8)
    data[0, : len(encoded)] = torch.tensor(list(encoded), dtype=torch.uint8)
    result = _append_newline(
        Utf8Text(data, torch.tensor([len(encoded)]), 64, True), replacement="\n", count=1, flags=0
    )
    actual = bytes(result.data[0, : result.lengths[0]].tolist()).decode("utf-8")
    assert actual == NewLineTaskProcessorStep().complementary_data({"task": value})["task"]


@pytest.mark.parametrize("backend", ["onnx", pytest.param("pt2", marks=pytest.mark.gpu)])
def test_live_newlines_and_hf_tokens_export_and_replay(tmp_path, backend):
    pytest.importorskip("leapp")
    pytest.importorskip("transformers")
    from leapp.text_runtime import resolve_library
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from lerobot.export.exporter import export_pipeline
    from lerobot.export.patches import ModelPatches
    from lerobot.export.runtime import LeappRunner
    from lerobot.processor import (
        PolicyProcessorPipeline,
        TokenizerProcessorStep,
        batch_to_transition,
        newline_task_processor,
        transition_to_batch,
    )
    from lerobot.processor.batch_processor import AddBatchDimensionProcessorStep
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    try:
        resolve_library("onnx")
        resolve_library("pt2")
    except FileNotFoundError as error:
        pytest.skip(str(error))
    vocabulary = {
        text: index for index, text in enumerate(["[UNK]", "[PAD]", "pick cup", "place bowl", "你好", "\n"])
    }
    tokenizer_backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"(\n)"), behavior="isolated")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        model_input_names=["input_ids", "attention_mask"],
    )
    preprocessor = PolicyProcessorPipeline(
        steps=[
            AddBatchDimensionProcessorStep(),
            NewLineTaskProcessorStep(),
            TokenizerProcessorStep(tokenizer=tokenizer, max_length=16),
        ],
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )

    class Prompt:
        patches = ModelPatches(configure=configure, functions=make_function_patches)
        semantics = {
            "inputs": {"task[0]": {"kind": "string", "axes": [None, {"size": [64]}]}},
            "outputs": {
                "tokens": {"axes": [None, {"size": [16, 16]}]},
                "mask": {"axes": [None, {"size": [16, 16]}]},
            },
        }

        def __init__(self):
            self.preprocessor = preprocessor

        def __call__(self, observation):
            result = self.preprocessor(observation)
            return {"tokens": result[OBS_LANGUAGE_TOKENS], "mask": result[OBS_LANGUAGE_ATTENTION_MASK]}

    pipeline = Prompt()
    samples = [
        {"observation.state": torch.zeros(1, 1), "task": [text]} for text in ("pick cup", "place bowl\n")
    ]
    original = NewLineTaskProcessorStep.complementary_data
    original_helper = newline_task_processor._ensure_task_newline
    bundle = export_pipeline(pipeline, samples, tmp_path, backend=backend)
    assert NewLineTaskProcessorStep.complementary_data is original
    assert newline_task_processor._ensure_task_newline is original_helper
    runner = LeappRunner(bundle)
    for text in ("pick cup\n", "pick cup\n\n", "place bowl", "你好", ""):
        observation = {"observation.state": torch.zeros(1, 1), "task": [text]}
        expected = pipeline(deepcopy(observation))
        actual = runner.run(observation)
        for key in expected:
            torch.testing.assert_close(actual[key].cpu(), expected[key], rtol=0, atol=0)
