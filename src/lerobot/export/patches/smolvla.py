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

"""SmolVLA export adaptations which preserve native prompt and model execution."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch

from ._processors import processor_cache_context

if TYPE_CHECKING:
    from leapp import FunctionPatch


def _append_newline(text: Any, *, replacement: str, count: int, flags: int) -> Any:
    """Lower only the registered native newline rule on bounded UTF-8 bytes."""
    from leapp import Utf8Text

    if replacement != "\n" or count != 1 or flags != 0:
        raise ValueError("SmolVLA newline capture requires replacement='\\n', count=1, flags=0")
    last = torch.gather(text.data, 1, (text.lengths - 1).clamp(min=0)[:, None]).squeeze(1)
    present = (text.lengths > 0) & (last == 10)
    data = torch.cat((text.data, torch.zeros_like(text.data[:, :1])), dim=1)
    data = data.scatter(
        1, text.lengths[:, None], torch.full_like(text.lengths[:, None], 10, dtype=torch.uint8)
    )
    return Utf8Text(data, text.lengths + (~present).to(torch.int64), text.capacity + 1, text.scalar)


def make_function_patches(component: Any) -> tuple[FunctionPatch, ...]:
    """Build the optional public regex adapter only when an export session starts."""
    from leapp import FunctionPatch, regex_sub_patch

    from lerobot.processor import newline_task_processor

    return (
        FunctionPatch(newline_task_processor, "_ensure_task_newline", _ensure_task_newline),
        regex_sub_patch({r"\n?$": _append_newline}),
    )


def _ensure_task_newline(task: str) -> str:
    """Preserve native trailing-newline behavior without branching on live text."""
    return re.sub(r"\n?$", "\n", task, count=1)


@contextmanager
def configure_config(config: Any) -> Iterator[None]:
    """Keep the native denoiser eager while the export layer records its operations."""
    original = config.compile_model
    config.compile_model = False
    try:
        yield
    finally:
        config.compile_model = original


@contextmanager
def configure(component: Any) -> Iterator[None]:
    """Release captured processor caches and restore their previous objects afterward."""
    with processor_cache_context(component):
        yield
