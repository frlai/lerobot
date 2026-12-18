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

"""Compare GR00T's scoped compatibility helpers with their original implementations."""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.export.patches.groot import _area_resize, _position_ids, _prepare_language
from lerobot.policies.groot.utils import prepare_n1_7_language_batch


@pytest.mark.parametrize(
    "shape,target", [((243, 243, 3), (256, 256)), ((5, 7, 3), (11, 9)), ((1, 1, 3), (2, 2))]
)
def test_area_resize_matches_opencv_exactly(shape, target):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(42)
    for _ in range(5):
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        expected = cv2.resize(image, target, interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(_area_resize(image, target, cv2.INTER_AREA), expected)


def test_area_resize_rejects_unqualified_downscaling():
    cv2 = pytest.importorskip("cv2")
    with pytest.raises(ValueError, match="upscaling"):
        _area_resize(np.zeros((256, 256, 3), np.uint8), (128, 128), cv2.INTER_AREA)


@pytest.mark.parametrize("formalize", [False, True])
def test_language_helper_keeps_native_unicode_and_empty_task_rules(formalize):
    tasks = ["", "\n", " Take_CUP! 🤖 Café ΣΟΣ\t", "你好，世界！", "123⁰½_", "हिन्दी"]
    assert _prepare_language(tasks, len(tasks), formalize_language=formalize) == prepare_n1_7_language_batch(
        tasks, len(tasks), formalize_language=formalize
    )


def test_multiview_expansion_does_not_expand_previously_inserted_image_tokens():
    pytest.importorskip("transformers")
    from transformers.processing_utils import ProcessorMixin

    from lerobot.export.patches.groot import _encode_vlm

    class Tokenizer:
        init_kwargs = {}

        def __call__(self, text, **kwargs):
            self.text = text
            return {"input_ids": torch.zeros(1, 1, dtype=torch.int64)}

    token = "<|image_pad|>"
    replacements = [token * 4, token * 2]
    tokenizer = Tokenizer()
    processor = SimpleNamespace(
        tokenizer=tokenizer,
        image_token=token,
        all_special_multimodal_tokens=[token],
        valid_processor_kwargs={},
        _merge_kwargs=lambda *args, **kwargs: {"images_kwargs": {}, "text_kwargs": {}},
        _process_images=lambda *args, **kwargs: ({}, replacements),
    )
    prompt = f"first {token}, second {token}, task"
    expected, _ = ProcessorMixin.get_text_with_replacements(processor, [prompt], replacements, [], [])
    _encode_vlm(processor, text=[prompt], images=[None, None])
    assert tokenizer.text == expected


@pytest.mark.parametrize("left,tail", [(0, 3), (5, 15), (13, 1)])
def test_multimodal_positions_keep_native_padding_and_grid_geometry(left, tail):
    pytest.importorskip("transformers")
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    model = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    model.get_vision_position_ids = MethodType(Qwen3VLModel.get_vision_position_ids, model)
    types = torch.tensor([[0] * left + [0, 1, 1, 1, 1, 0, 0, 1, 1, 0] + [0] * tail])
    mask = torch.ones_like(types)
    mask[:, :left] = 0
    ids = torch.zeros_like(types)
    grid = torch.tensor([[1, 4, 4], [1, 2, 4]])
    expected, delta = Qwen3VLModel.get_rope_index(model, ids, types, grid, attention_mask=mask)
    actual = _position_ids(
        model, input_ids=ids, mm_token_type_ids=types, image_grid_thw=grid, attention_mask=mask
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(model.rope_deltas, delta, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape,target,crop,letterbox,use_torch,backend",
    [
        ((256, 256), 256, 0.95, False, False, "onnx"),
        ((256, 256), 256, 0.95, False, False, "pt2"),
        ((19, 31), 48, 0.95, True, False, "pt2"),
        ((31, 19), 48, 0.8, True, False, "pt2"),
        ((19, 31), 48, 0.95, True, True, "pt2"),
        ((31, 19), 48, 0.8, True, True, "pt2"),
        ((480, 640), 256, 0.95, True, True, "pt2"),
    ],
)
def test_image_capture_keeps_fresh_camera_pixels_live(
    tmp_path, shape, target, crop, letterbox, use_torch, backend
):
    pytest.importorskip("leapp")
    pytest.importorskip("transformers")
    pytest.importorskip("cv2")
    from lerobot.export import export_pipeline
    from lerobot.export.patches import ModelPatches
    from lerobot.export.patches.groot import make_function_patches
    from lerobot.export.runtime import LeappRunner
    from lerobot.policies.groot import processor_groot

    def pixels(batch):
        image = batch["image"]
        transform = processor_groot._transform_n1_7_image_for_vlm_albumentations
        if use_torch:
            image = torch.from_numpy(image).permute(2, 0, 1)
            transform = processor_groot._transform_n1_7_image_for_vlm_torch
        return {
            "pixels": transform(
                image,
                image_crop_size=None,
                image_target_size=[target, target],
                shortest_image_edge=target,
                crop_fraction=crop,
                letter_box_transform=letterbox,
            )
        }

    pixels.patches = ModelPatches(functions=make_function_patches)
    rng = np.random.default_rng(17)
    samples = [{"image": rng.integers(0, 256, (*shape, 3), dtype=np.uint8)} for _ in range(3)]
    bundle = export_pipeline(pixels, samples, tmp_path / "images", backend=backend, rtol=0, atol=0)
    runner = LeappRunner(bundle, device="cpu")
    for _ in range(5):
        sample = {"image": rng.integers(0, 256, (*shape, 3), dtype=np.uint8)}
        np.testing.assert_array_equal(runner.run(sample)["pixels"].numpy(), pixels(sample)["pixels"])


def test_native_camera_packing_and_action_concatenation_replay_fresh_inputs(tmp_path):
    pytest.importorskip("leapp")
    pytest.importorskip("transformers")
    pytest.importorskip("cv2")
    from lerobot.export import export_pipeline
    from lerobot.export.patches import ModelPatches
    from lerobot.export.patches.groot import make_function_patches
    from lerobot.export.runtime import LeappRunner
    from lerobot.policies.groot.processor_groot import GrootN17PackInputsStep, GrootN17VLMEncodeStep
    from lerobot.processor.converters import create_transition

    pack = GrootN17PackInputsStep(video_horizon=1)
    encoder = GrootN17VLMEncodeStep(
        use_albumentations=True,
        image_target_size=[16, 16],
        shortest_image_edge=16,
        crop_fraction=0.95,
    )

    def pipeline(inputs):
        transition = pack(
            create_transition(
                observation={
                    "observation.images.image": inputs["front"],
                    "observation.images.wrist_image": inputs["wrist"],
                },
                complementary_data={"task": ["take cup"]},
            )
        )
        frames = encoder._build_sample_images(transition["observation"]["video"], 1, None)[0]
        return {
            "front_pixels": frames[0],
            "wrist_pixels": frames[1],
            "action": np.concatenate([inputs["arm"].numpy(), inputs["gripper"].numpy()], axis=-1),
        }

    pipeline.patches = ModelPatches(functions=make_function_patches)
    rng = np.random.default_rng(19)

    def sample():
        return {
            **{
                name: torch.from_numpy(rng.integers(0, 256, (1, 3, 16, 16), dtype=np.uint8))
                for name in ("front", "wrist")
            },
            "arm": torch.from_numpy(rng.normal(size=(1, 16, 6)).astype(np.float32)),
            "gripper": torch.from_numpy(rng.normal(size=(1, 16, 1)).astype(np.float32)),
        }

    runner = LeappRunner(export_pipeline(pipeline, [sample(), sample()], tmp_path, rtol=0, atol=0))
    for _ in range(5):
        inputs = sample()
        actual = runner.run(inputs)
        for name, expected in pipeline(inputs).items():
            np.testing.assert_array_equal(actual[name].numpy(), expected)


def test_live_language_cleanup_replays_through_native_tokenizer(tmp_path):
    pytest.importorskip("leapp")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from leapp.text_runtime import resolve_library

    try:
        resolve_library("onnx")
    except FileNotFoundError as error:
        pytest.skip(str(error))
    from lerobot.export import export_pipeline
    from lerobot.export.patches import ModelPatches
    from lerobot.export.patches.groot import make_function_patches
    from lerobot.export.runtime import LeappRunner
    from lerobot.policies.groot import processor_groot

    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"[UNK]": 0, "[PAD]": 1, "take_cup": 2, "café": 3, "perform": 4, "the": 5, "task": 6},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", model_input_names=["input_ids"]
    )

    def tokens(batch):
        text = processor_groot.prepare_n1_7_language_batch([batch["task"]], 1, formalize_language=True)
        return dict(tokenizer(text, return_tensors="pt", padding="max_length", max_length=8, truncation=True))

    tokens.patches = ModelPatches(functions=make_function_patches)
    tokens.semantics = {
        "inputs": {"task": {"kind": "string", "axes": [None, {"size": [128]}]}},
        "outputs": {"input_ids": {"axes": [None, {"size": [8, 8]}]}},
    }
    samples = [{"task": "TAKE_CUP! Café 🤖"}, {"task": ""}]
    runner = LeappRunner(export_pipeline(tokens, samples, tmp_path / "text", rtol=0, atol=0))
    for task in ("\n", "Café TAKE_CUP!", "你好，世界！", "İΣΟΣ", ""):
        sample = {"task": task}
        torch.testing.assert_close(
            runner.run(sample)["input_ids"], tokens(sample)["input_ids"], rtol=0, atol=0
        )


def test_letterbox_padding_rejects_other_border_semantics():
    cv2 = pytest.importorskip("cv2")
    from lerobot.export.patches.groot import _copy_make_border

    image = np.zeros((3, 5, 3), dtype=np.uint8)
    for mode, fill in ((cv2.BORDER_REFLECT, 0), (cv2.BORDER_CONSTANT, 1)):
        with pytest.raises(ValueError, match="constant-zero"):
            _copy_make_border(image, 1, 1, 0, 0, mode, value=fill)
