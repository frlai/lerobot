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

"""Scoped adaptations for the native GR00T N1.7 inference path."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as functional

from ._compiler import immutable_inference_compiler_compatibility

if TYPE_CHECKING:
    from leapp import FunctionPatch


@lru_cache(maxsize=1)
def _language_characters() -> torch.Tensor:
    """Match Python's original Unicode character predicate, including whitespace."""
    return torch.tensor(
        [chr(code).isalnum() or chr(code).isspace() or code == 95 for code in range(0x110000)],
        dtype=torch.bool,
    )


def _filter_language(text: Any, *, replacement: str, count: int, flags: int) -> Any:
    if replacement != "" or count or flags:
        raise ValueError("GR00T language capture requires its original character-filter rule")
    code, valid = text.codepoints()
    return text.filter(valid & _language_characters().to(code.device)[code])


def _default_language(text: Any, *, replacement: str, count: int, flags: int) -> Any:
    from leapp import Utf8Text

    if replacement != "Perform the task." or count or flags:
        raise ValueError("GR00T language capture requires its original empty-task default")
    encoded = replacement.encode("utf-8")
    capacity = max(text.capacity, len(encoded))
    original = functional.pad(text.data, (0, capacity - text.capacity))
    fallback = functional.pad(
        torch.tensor(list(encoded), dtype=torch.uint8, device=text.data.device)[None, :],
        (0, capacity - len(encoded)),
    )
    empty = text.lengths == 0
    return Utf8Text(
        torch.where(empty[:, None], fallback, original),
        torch.where(empty, len(encoded), text.lengths),
        capacity,
        text.scalar,
    )


def _prepare_language(language: Any, batch_size: int, *, formalize_language: bool) -> list[str]:
    """Preserve the native string-list contract without branching on live text."""
    if language is None:
        languages = ["Perform the task."] * batch_size
    elif isinstance(language, str):
        languages = [language] * batch_size
    elif isinstance(language, (list, tuple)):
        languages = list(language)
        if not languages:
            languages = ["Perform the task."] * batch_size
        elif len(languages) == 1 and batch_size > 1:
            languages *= batch_size
        elif len(languages) != batch_size:
            raise ValueError("GR00T language batch does not match the observation batch")
    else:
        languages = [str(language)] * batch_size
    result = []
    for item in languages:
        if not isinstance(item, str):
            item = str(item) if item else "Perform the task."
        text = re.sub(r"\A\Z", "Perform the task.", item)
        if formalize_language:
            text = re.sub(r"[^\w\s]", "", text.lower())
        result.append(text)
    return result


def _position_ids(model: Any, **kwargs: Any) -> torch.Tensor:
    """Tensor form of Qwen's image-only M-RoPE grouping, retaining live token positions."""
    ids, grid = kwargs["input_ids"], kwargs["image_grid_thw"]
    if ids.shape[0] != 1 or grid is None or kwargs.get("video_grid_thw") is not None:
        raise ValueError("GR00T export currently supports batch-one image observations")
    if kwargs.get("past_key_values") is not None:
        raise ValueError("GR00T chunk export does not support cached text generation")
    mask = kwargs.get("attention_mask")
    valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
    image = (kwargs["mm_token_type_ids"] == 1) & valid
    order = torch.ones_like(ids).cumsum(1) - 1
    last = torch.ones_like(ids).sum(1, keepdim=True) - 1
    previous = (order - 1).clamp(min=0)
    before = image.gather(1, previous) & (order > 0)
    after = image.gather(1, torch.minimum(order + 1, last)) & (order < last)
    start, end = image & ~before, image & ~after
    group = (start.long().cumsum(1) - 1).clamp(min=0)
    dimensions = grid.to(device=ids.device, dtype=torch.int64)
    height = dimensions[:, 1] // model.config.vision_config.spatial_merge_size
    width = dimensions[:, 2] // model.config.vision_config.spatial_merge_size
    h, w = height[group], width[group]
    tokens = dimensions[:, 0][group] * h * w
    change = torch.where(end, torch.maximum(h, w) - tokens, 0)
    adjustment = change.cumsum(1)
    previous_adjustment = adjustment.gather(1, previous) * (order > 0)
    index = valid.long().cumsum(1) - 1
    first = torch.zeros((1, grid.shape[0]), dtype=index.dtype, device=index.device)
    first = first.scatter_add(1, group, torch.where(start, index, 0)).gather(1, group)
    local = index - first
    base = first + previous_adjustment
    positions = torch.stack((local // (h * w), (local % (h * w)) // w, local % w), dim=0) + base.unsqueeze(0)
    positions = torch.where(image.unsqueeze(0), positions, (index + adjustment).unsqueeze(0))
    positions = torch.where(valid.unsqueeze(0), positions, 0)
    model.rope_deltas = change.sum(1, keepdim=True)
    return positions


def _area_resize(src: np.ndarray, dsize: tuple[int, int], interpolation: int = 1) -> np.ndarray:
    """OpenCV's fixed-point uint8 INTER_AREA upscale, expressed as tensor operations."""
    import cv2

    height, width = dsize[1], dsize[0]
    if src.dtype != np.uint8 or src.ndim != 3 or interpolation != cv2.INTER_AREA:
        raise ValueError("GR00T image export requires HWC uint8 INTER_AREA resizing")
    if height < src.shape[0] or width < src.shape[1]:
        raise ValueError("GR00T image export currently supports INTER_AREA upscaling only")
    image = torch.from_numpy(src).to(torch.int32)

    def coefficients(source: int, target: int) -> tuple[torch.Tensor, ...]:
        destination: np.ndarray = np.arange(target, dtype=np.float64)
        index = np.floor(destination * (source / target)).astype(np.int64)
        fraction = ((destination + 1) - (index + 1) * (target / source)).astype(np.float32)
        fraction = np.where(fraction <= 0, 0, fraction - np.floor(fraction))
        fraction = np.where(index >= source - 1, 0, fraction)
        return tuple(
            torch.from_numpy(value).to(image.device)
            for value in (
                index,
                np.minimum(index + 1, source - 1),
                np.rint((1 - fraction) * 2048).astype(np.int32),
                np.rint(fraction * 2048).astype(np.int32),
            )
        )

    x0, x1, a0, a1 = coefficients(src.shape[1], width)
    y0, y1, b0, b1 = coefficients(src.shape[0], height)
    horizontal = image[:, x0] * a0[None, :, None] + image[:, x1] * a1[None, :, None]
    upper = (horizontal[y0] // 16) * b0[:, None, None]
    lower = (horizontal[y1] // 16) * b1[:, None, None]
    value = (upper // 65536 + lower // 65536 + 2) // 4
    return value.to(torch.uint8).numpy()


def _copy_make_border(
    src: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
    borderType: int,  # noqa: N803
    value: int = 0,
) -> np.ndarray:
    """Keep native GR00T's zero-filled HWC letterboxing connected to its input."""
    import cv2

    if borderType != cv2.BORDER_CONSTANT or value != 0 or src.ndim != 3:
        raise ValueError("GR00T image export requires HWC constant-zero border padding")
    image = torch.from_numpy(src).permute(2, 0, 1)
    return functional.pad(image, (left, right, top, bottom)).permute(1, 2, 0).numpy()


def _ascontiguousarray(array: Any, dtype: Any = None) -> np.ndarray:
    """Preserve tracing through NumPy's C-level, subclass-stripping layout conversion."""
    value = torch.from_numpy(np.asarray(array, dtype=dtype))
    return torch.atleast_1d(value).contiguous().numpy()


def _chat_renderer(original: Any) -> Any:
    """Let the native template render structure, retaining unchanged live text insertions."""

    def render(conversations: Any, **kwargs: Any) -> Any:
        if kwargs.get("return_assistant_tokens_mask") or kwargs.get("continue_final_message"):
            raise ValueError("GR00T export supports inference chat without assistant masks")
        insertions: list[tuple[str, str]] = []
        copied = []
        for conversation in conversations:
            messages = []
            for message in conversation:
                content = []
                for item in message["content"]:
                    item = dict(item)
                    value = item.get("text")
                    if isinstance(value, str) and type(value) is not str:
                        marker = f"LEAPP_TEXT_INSERTION_{len(insertions)}_END"
                        insertions.append((marker, value))
                        item["text"] = marker
                    content.append(item)
                messages.append({**message, "content": content})
            copied.append(messages)
        rendered, indices = original(conversations=copied, **kwargs)
        for marker, value in insertions:
            for index, text in enumerate(rendered):
                parts = text.split(marker)
                if len(parts) == 2:
                    rendered[index] = parts[0] + value + parts[1]
                    break
            else:
                raise ValueError("GR00T chat template must insert each text value unchanged once")
        return rendered, indices

    return render


def _encode_vlm(processor: Any, *, text: list[str], images: list[Any], **kwargs: Any) -> Any:
    """Reuse native image processing/tokenization around tensor-safe placeholder expansion."""
    merged = processor._merge_kwargs(
        processor.valid_processor_kwargs,
        tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
        **kwargs,
    )
    processed, replacements = processor._process_images(images, **merged["images_kwargs"])
    if len(images) % len(text):
        raise ValueError("GR00T image batches must have the same number of views")
    views = len(images) // len(text)
    prompts = []
    for index, prompt in enumerate(text):
        slots = [
            (f"<LEAPP_IMAGE_SLOT_{view}>", replacement)
            for view, replacement in enumerate(replacements[index * views : (index + 1) * views])
        ]
        for marker, _ in slots:
            prompt = prompt.replace(processor.image_token, marker, 1)
        for marker, replacement in slots:
            prompt = prompt.replace(marker, replacement)
        prompts.append(prompt)
    text_kwargs = dict(merged["text_kwargs"])
    multimodal = text_kwargs.pop("return_mm_token_type_ids", False)
    if text_kwargs.pop("return_text_replacement_offsets", False):
        raise ValueError("GR00T export does not expose text-replacement offsets")
    encoded = processor.tokenizer(prompts, **text_kwargs)
    if multimodal:
        encoded["mm_token_type_ids"] = (encoded["input_ids"] == processor.image_token_id).long()
    return {**encoded, **processed}


@contextmanager
def configure(component: Any) -> Iterator[None]:
    """Restore model and processor scratch caches after scoped capture."""
    for step in component.preprocessor.steps:
        if hasattr(step, "formalize_language") and not step.formalize_language:
            raise ValueError("GR00T export currently requires the checkpoint's native language formalization")
    model = component.policy._groot_model.backbone.model.model
    previous = model.rope_deltas
    caches = [
        (step, step._last_raw_state)
        for step in component.preprocessor.steps
        if hasattr(step, "_last_raw_state")
    ]
    try:
        with immutable_inference_compiler_compatibility():
            yield
    finally:
        model.rope_deltas = previous
        for step, value in caches:
            step._last_raw_state = value


def make_function_patches(component: Any) -> tuple[FunctionPatch, ...]:
    """Bind only unsupported operations inside the native GR00T inference path."""
    import cv2
    from leapp import FunctionPatch, regex_sub_patch
    from transformers import processing_utils

    from lerobot.policies.groot import groot_n1_7, processor_groot

    return (
        FunctionPatch(processor_groot, "prepare_n1_7_language_batch", _prepare_language),
        FunctionPatch(groot_n1_7, "_compute_n1_7_position_ids", _position_ids),
        FunctionPatch(processor_groot, "_encode_n1_7_vlm", _encode_vlm),
        FunctionPatch(cv2, "resize", _area_resize),
        FunctionPatch(cv2, "copyMakeBorder", _copy_make_border),
        FunctionPatch(np, "ascontiguousarray", _ascontiguousarray),
        FunctionPatch(
            processing_utils, "render_jinja_template", _chat_renderer(processing_utils.render_jinja_template)
        ),
        regex_sub_patch({r"\A\Z": _default_language, r"[^\w\s]": _filter_language}),
    )
