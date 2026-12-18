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

"""Faithful pi0.5 numeric-state prompts and live HF tokenization export."""

import gc
import weakref
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("leapp")
pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.export.exporter import ExportSession, export_pipeline
from lerobot.export.patches import get_model_patches
from lerobot.export.patches.pi05 import (
    _format_pi05_prompts,
    _state_text,
    _StateTextEncoder,
    configure,
    configure_config,
    make_function_patches,
    validation_context,
)
from lerobot.export.runtime import LeappRunner
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import (
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
    TokenizerProcessorStep,
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from lerobot.processor.batch_processor import AddBatchDimensionActionStep, AddBatchDimensionProcessorStep
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE


def native_state_text(state):
    discretized = np.asarray(np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1])) - 1
    return " ".join(map(str, discretized))


def decode_packed(packed):
    row = packed.detach().cpu().numpy()[0]
    length = int.from_bytes(row[:8].tobytes(), "little")
    return row[8 : 8 + length].tobytes().decode("utf-8")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_state_text_exact_bin_boundaries_and_nonfinite(dtype):
    """The lookup lowering must match NumPy at both sides of every discretization edge."""
    bins = torch.from_numpy(np.linspace(-1, 1, 257)[:-1]).to(dtype)
    values = torch.cat(
        [
            torch.nextafter(bins, torch.full_like(bins, -float("inf"))),
            bins,
            torch.nextafter(bins, torch.full_like(bins, float("inf"))),
            torch.tensor([-2, 2, -float("inf"), float("inf"), float("nan")], dtype=dtype),
        ]
    )
    actual = decode_packed(_StateTextEncoder()(values))
    assert actual == native_state_text(values.numpy())


@pytest.mark.parametrize("include_state", [False, True])
@pytest.mark.parametrize("temporal", [False, True])
def test_prompt_adapter_matches_native_processor(include_state, temporal):
    step = Pi05PrepareStateTokenizerProcessorStep(include_state_in_prompt=include_state)
    state = torch.tensor([[-2.0, -1.0, 0.0, 2.0], [float("nan"), float("inf"), -0.5, 0.5]])
    if temporal:
        state = torch.stack([torch.zeros_like(state), state], dim=1)
    batch = {OBS_STATE: state, "task": [" \tPick_the_café\n cup \n", "你好_🦾\nplace cup"]}
    expected = step(batch_to_transition(deepcopy(batch)))
    original_state = state.clone()
    actual = _format_pi05_prompts(state, batch["task"], include_state_in_prompt=include_state)
    assert actual == expected["complementary_data"]["task"]
    torch.testing.assert_close(state, original_state, equal_nan=True)


@pytest.mark.parametrize("include_state", [False, True])
def test_native_prompt_helper_preserves_saved_prompt_bytes(include_state):
    """Extraction preserves punctuation, whitespace, Unicode, and original bin labels."""
    from lerobot.policies.pi05.processor_pi05 import _format_pi05_prompts as native_prompts

    state = torch.tensor([[-2.0, -1.0, 0.0, 2.0], [-0.5, 0.5, -float("inf"), float("inf")]])
    tasks = [" \tPick_the_café\n cup \n", "你好_🦾\nplace cup"]
    expected = (
        [
            "Task: Pick the café  cup, State: -1 0 128 255;\nAction: ",
            "Task: 你好 🦾 place cup, State: 64 192 -1 255;\nAction: ",
        ]
        if include_state
        else ["Task: Pick the café  cup;\nAction: ", "Task: 你好 🦾 place cup;\nAction: "]
    )
    for formatter in (native_prompts, _format_pi05_prompts):
        actual = formatter(state, tasks, include_state_in_prompt=include_state)
        assert [text.encode("utf-8") for text in actual] == [text.encode("utf-8") for text in expected]


def test_pi05_patch_declarations_and_configuration_restore():
    config = SimpleNamespace(compile_model=True)
    with configure_config(config):
        assert config.compile_model is False
    assert config.compile_model is True
    with pytest.raises(RuntimeError), configure_config(config):
        assert config.compile_model is False
        raise RuntimeError("intentional load failure")
    assert config.compile_model is True
    original = Pi05PrepareStateTokenizerProcessorStep.__call__
    with pytest.raises(RuntimeError), configure(None):
        assert Pi05PrepareStateTokenizerProcessorStep.__call__ is original
        raise RuntimeError("intentional capture failure")
    assert Pi05PrepareStateTokenizerProcessorStep.__call__ is original


def test_numeric_state_cannot_silently_freeze_without_string_capture():
    state = torch.tensor([0.0, 0.5])
    state.is_tracing = True
    with pytest.raises(RuntimeError, match="task string registered as an export input"):
        _state_text(state)
    empty = torch.empty(0)
    assert _state_text(empty) == ""


@pytest.mark.parametrize("fail", [False, True])
def test_valid_convolution_function_patch_is_scoped_and_restored(tmp_path, fail):
    import leapp
    from torch.nn import functional

    from lerobot.policies.pi05 import processor_pi05

    policy = torch.nn.Conv2d(3, 16, 14, stride=14, padding="valid").eval()
    sample = torch.randn(1, 3, 28, 28)
    expected = policy(sample)
    original = functional.conv2d
    original_format = processor_pi05._format_pi05_prompts
    original_processor = Pi05PrepareStateTokenizerProcessorStep.__call__
    expected_error = (
        pytest.raises(RuntimeError, match="intentional capture failure") if fail else nullcontext()
    )
    with expected_error, configure(SimpleNamespace(policy=policy)):
        leapp.start("conv", save_path=str(tmp_path), patching=list(make_function_patches(None)))
        try:
            assert policy.padding == "valid"
            assert functional.conv2d is not original
            assert processor_pi05._format_pi05_prompts is not original_format
            assert Pi05PrepareStateTokenizerProcessorStep.__call__ is original_processor
            tracked = leapp.annotate.input_tensors("conv", {"image": sample.clone()})
            torch.testing.assert_close(policy(tracked), expected, rtol=0, atol=0)
            if fail:
                raise RuntimeError("intentional capture failure")
        finally:
            leapp.stop()
            leapp.ExportManager().reset_nodes()
    assert policy.padding == "valid"
    assert functional.conv2d is original
    assert processor_pi05._format_pi05_prompts is original_format


def test_valid_convolution_bfloat16_capture_matches_native(tmp_path):
    """The function patch retains native autocast precision through normalization."""
    import leapp

    policy = torch.nn.Conv2d(3, 4, 2, stride=2, padding="valid").eval()
    sample = torch.randn(1, 3, 8, 8)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        expected = policy(sample)
    with configure(SimpleNamespace(policy=policy)):
        leapp.start("conv", save_path=str(tmp_path), patching=list(make_function_patches(None)))
        try:
            tracked = leapp.annotate.input_tensors("conv", {"image": sample.clone()})
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                actual = policy(tracked)
            leapp.annotate.output_tensors("conv", {"result": actual}, export_with="pt2")
            leapp.stop()
            normalized = leapp.ExportManager().nodes["conv"].m
            with torch.no_grad():
                replay = normalized(sample)
            assert replay.dtype == expected.dtype == torch.bfloat16
            torch.testing.assert_close(replay, expected, rtol=0, atol=0)
        finally:
            if leapp.ExportManager.is_interpret_graph_enabled():
                leapp.stop()
            leapp.ExportManager().reset_nodes()
    assert policy.padding == "valid"


@pytest.mark.parametrize("backend", ["pt2", "onnx", "unknown"])
def test_validation_context_cpu_and_other_backends_are_noop(monkeypatch, backend):
    policy = torch.nn.Linear(2, 2, dtype=torch.float64)
    expected = {name: value.clone() for name, value in policy.state_dict().items()}

    def unexpected_move(*args, **kwargs):
        raise AssertionError("CPU policy must not move")

    monkeypatch.setattr(policy, "to", unexpected_move)
    with validation_context(SimpleNamespace(policy=policy), backend):
        assert next(policy.parameters()).device.type == "cpu"
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("fail", [False, True])
def test_pt2_validation_offload_restores_source_device_dtype_values(fail):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    policy = torch.nn.Linear(2, 2, dtype=torch.float64, device="cuda")
    policy.register_buffer("constant", torch.arange(3, dtype=torch.int64, device="cuda"))
    expected = {name: value.detach().cpu().clone() for name, value in policy.state_dict().items()}
    original_device = next(policy.parameters()).device
    expected_error = (
        pytest.raises(RuntimeError, match="intentional validation failure") if fail else nullcontext()
    )
    with expected_error, validation_context(SimpleNamespace(policy=policy), "pt2"):
        assert all(value.device.type == "cpu" for value in policy.state_dict().values())
        if fail:
            raise RuntimeError("intentional validation failure")
    for name, value in policy.state_dict().items():
        assert value.device == original_device
        torch.testing.assert_close(value.cpu(), expected[name], rtol=0, atol=0)


@pytest.mark.gpu
def test_validation_failure_is_preserved_if_device_restoration_fails(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    policy = torch.nn.Linear(2, 2, device="cuda")
    original_device = next(policy.parameters()).device
    original_to = policy.to

    def move(*args, **kwargs):
        if kwargs.get("device") == original_device:
            raise RuntimeError("intentional device restoration failure")
        return original_to(*args, **kwargs)

    monkeypatch.setattr(policy, "to", move)
    try:
        with (
            pytest.raises(ValueError, match="intentional validation failure") as raised,
            validation_context(SimpleNamespace(policy=policy), "pt2"),
        ):
            raise ValueError("intentional validation failure")
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert "device restoration failure" in str(raised.value.__cause__)
        assert any("also failed" in note for note in raised.value.__notes__)
    finally:
        original_to(device=original_device)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("fail", [False, True])
def test_processor_transition_caches_release_capture_and_restore_prior_objects(tmp_path, device, fail):
    """Actual processor caches must release the source graph before device restoration."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    import leapp

    policy = torch.nn.Linear(32, 32, device=device).eval()
    normalizer = NormalizerProcessorStep(
        features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(32,))},
        norm_map={FeatureType.STATE: NormalizationMode.MEAN_STD},
        stats={OBS_STATE: {"mean": torch.zeros(32), "std": torch.ones(32)}},
    )
    to_batch = AddBatchDimensionProcessorStep()
    preprocessor = PolicyProcessorPipeline(
        steps=[RenameObservationsProcessorStep(), to_batch, normalizer],
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )
    postprocessor = PolicyProcessorPipeline(
        steps=[AddBatchDimensionActionStep()],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    preprocessor({OBS_STATE: torch.zeros(1, 32)})
    postprocessor(torch.zeros(1, 32))
    steps = (
        *preprocessor.steps,
        to_batch.to_batch_action_processor,
        to_batch.to_batch_observation_processor,
        to_batch.to_batch_complementary_data_processor,
        *postprocessor.steps,
    )
    previous = [step._current_transition for step in steps]
    component = SimpleNamespace(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        patches=get_model_patches("pi05"),
    )
    session = ExportSession(tmp_path, component=component, backend="pt2")
    session.__enter__()
    try:
        with session.sample():
            observation = preprocessor(session.inputs({OBS_STATE: torch.randn(1, 4, 32, device=device)}))
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
                result = postprocessor(policy(observation[OBS_STATE]).float())
            session.outputs({"result": result})
            del observation, result
        leapp.stop()
        node = leapp.ExportManager().nodes["policy"]
        node_ref = weakref.ref(node)
        weights = [weakref.ref(value) for value in node._parameter_constants.values()]
        del node
        assert all(
            type(value) is torch.Tensor
            for stats in normalizer._tensor_stats.values()
            for value in stats.values()
        )
        leapp.ExportManager().reset_nodes()
        session._pending_outputs.clear()
        session._input_values.clear()
        gc.collect()
        assert node_ref() is not None  # The native processors still own captured transitions.
        expected_error = (
            pytest.raises(RuntimeError, match="intentional validation failure") if fail else nullcontext()
        )
        with expected_error, validation_context(component, "pt2"):
            gc.collect()
            assert node_ref() is None
            assert all(ref() is None for ref in weights)
            assert all(step._current_transition is None for step in steps)
            if fail:
                raise RuntimeError("intentional validation failure")
        assert next(policy.parameters()).device.type == device
    finally:
        if leapp.ExportManager.is_interpret_graph_enabled():
            leapp.stop()
        session._stack.close()
        leapp.ExportManager().reset_nodes()
    assert all(step._current_transition is prior for step, prior in zip(steps, previous, strict=True))


@pytest.fixture
def prompt_pipeline():
    vocabulary = {
        token: index
        for index, token in enumerate(
            [
                "[UNK]",
                "[PAD]",
                "Task",
                ":",
                ",",
                "State",
                ";",
                "Action",
                "-",
                "pick",
                "cup",
                "place",
                "bowl",
                "café",
                "你好",
            ]
            + [str(value) for value in range(256)]
        )
    }
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        model_input_names=["input_ids", "attention_mask"],
    )
    processor = PolicyProcessorPipeline(
        steps=[
            AddBatchDimensionProcessorStep(),
            Pi05PrepareStateTokenizerProcessorStep(),
            TokenizerProcessorStep(tokenizer=tokenizer, max_length=64),
        ],
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )

    class PromptPipeline:
        patches = get_model_patches("pi05")
        policy = torch.nn.Identity()
        semantics = {
            "inputs": {"task[0]": {"kind": "string", "axes": [None, {"size": (96,)}]}},
            "outputs": {
                "tokens": {"axes": [None, {"size": (1, 64)}]},
                "mask": {"axes": [None, {"size": (1, 64)}]},
            },
        }

        def __call__(self, observation):
            result = processor(observation)
            return {"tokens": result[OBS_LANGUAGE_TOKENS], "mask": result[OBS_LANGUAGE_ATTENTION_MASK]}

    return PromptPipeline()


@pytest.mark.parametrize("backend", ["onnx", "onnx-dynamo", pytest.param("pt2", marks=pytest.mark.gpu)])
def test_live_state_and_task_reach_exported_tokenizer(prompt_pipeline, tmp_path, backend):
    """Reload native HF tokenization and vary task/state independently to catch frozen prompt text."""
    from leapp.text_runtime import resolve_library

    try:
        resolve_library("onnx")
        resolve_library("pt2")
    except FileNotFoundError as error:
        pytest.skip(str(error))
    initial = {OBS_STATE: torch.tensor([[-1.0, 0.0, 0.5, 1.0]]), "task": [" pick_cup\n"]}
    second = {OBS_STATE: torch.tensor([[-0.9, 0.1, 0.4, 0.9]]), "task": [" place_bowl\n"]}
    original = Pi05PrepareStateTokenizerProcessorStep.__call__
    bundle = export_pipeline(prompt_pipeline, [initial, second], tmp_path, backend=backend)
    assert Pi05PrepareStateTokenizerProcessorStep.__call__ is original
    runner = LeappRunner(bundle)
    initial_tokens = prompt_pipeline(deepcopy(initial))["tokens"]
    for sample in (
        {OBS_STATE: torch.tensor([[-0.5, 0.25, 0.75, 2.0]]), "task": initial["task"]},
        {OBS_STATE: initial[OBS_STATE], "task": ["place bowl"]},
        {OBS_STATE: torch.tensor([[-2.0, -1.0, -0.25, 0.625]]), "task": ["café_你好"]},
    ):
        expected = prompt_pipeline(deepcopy(sample))
        actual = runner.run(sample)
        torch.testing.assert_close(actual["tokens"].cpu(), expected["tokens"], rtol=0, atol=0)
        torch.testing.assert_close(actual["mask"].cpu(), expected["mask"], rtol=0, atol=0)
        assert not torch.equal(actual["tokens"].cpu(), initial_tokens)
