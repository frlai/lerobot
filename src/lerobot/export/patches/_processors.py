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

"""Ownership of native processor transition caches during export."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from lerobot.processor import ProcessorStep


def _processor_steps(component: Any) -> Iterator[ProcessorStep]:
    pending = [
        step
        for name in ("preprocessor", "postprocessor")
        for step in getattr(getattr(component, name, None), "steps", ())
        if isinstance(step, ProcessorStep)
    ]
    visited: set[int] = set()
    while pending:
        step = pending.pop()
        if id(step) in visited:
            continue
        visited.add(id(step))
        yield step
        pending.extend(child for child in vars(step).values() if isinstance(child, ProcessorStep))


def clear_processor_transitions(component: Any) -> None:
    """Release captured values retained by composite and ordinary processor steps."""
    for step in _processor_steps(component):
        if hasattr(step, "_current_transition"):
            step._current_transition = None


@contextmanager
def processor_cache_context(component: Any) -> Iterator[None]:
    """Restore each source cache object after capture, including failures."""
    previous = [(step, step._current_transition) for step in _processor_steps(component)]
    try:
        yield
    finally:
        for step, transition in previous:
            step._current_transition = transition
