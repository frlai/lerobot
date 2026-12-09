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

"""Scoped pi0.5 state-to-prompt capture, preserving native digitization and text.

The pinned LEAPP string backend has no public numeric-to-string lowering. This
adapter isolates its packed UTF-8 bridge here; neither the model implementation
nor the Hugging Face tokenizer is replaced.
"""

import gc
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache, wraps
from typing import Any

import numpy as np
import torch

from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor.pipeline import ProcessorStep
from lerobot.utils.constants import OBS_STATE

from ._compiler import pi05_compiler_compatibility


class _StateTextEncoder(torch.nn.Module):
    """Lower the native 256-bin discretization and decimal join to Torch operations."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("bins", torch.from_numpy(np.linspace(-1, 1, 257)[:-1]))
        table = torch.zeros(257, 4, dtype=torch.uint8)
        lengths = []
        for index, number in enumerate(range(-1, 256)):
            digits = str(number).encode("ascii")
            table[index, : len(digits)] = torch.tensor(list(digits), dtype=torch.uint8)
            table[index, 3] = ord(" ")
            lengths.append(len(digits))
        self.register_buffer("digits", table)
        self.register_buffer("digit_lengths", torch.tensor(lengths, dtype=torch.int64))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return one packed string: eight length bytes followed by bounded UTF-8 data."""
        values = state.to(torch.float64)
        # np.digitize(..., right=False) counts boundaries <= the input. NumPy
        # puts NaN above every finite boundary; comparisons alone would not.
        indices = (values[:, None] >= self.bins.to(values.device)).to(torch.int64).sum(1) - 1
        indices = torch.where(torch.isnan(values), 255, indices) + 1
        digits = self.digits.to(values.device)[indices]
        lengths = self.digit_lengths.to(values.device)[indices]
        position = torch.arange(4, device=values.device)[None, :]
        separator = (position == 3) & (
            torch.arange(state.shape[0], device=values.device)[:, None] < state.shape[0] - 1
        )
        keep = (position < lengths[:, None]) | separator
        keep = keep.reshape(1, -1)
        data = digits.reshape(1, -1).to(torch.int64)
        destinations = torch.clamp(keep.to(torch.int64).cumsum(1) - 1, min=0)
        packed_data = torch.zeros_like(data).scatter_add(1, destinations, torch.where(keep, data, 0))
        length = keep.to(torch.int64).sum(1, keepdim=True)
        weights = torch.tensor([256**index for index in range(8)], device=values.device, dtype=torch.int64)
        header = torch.div(length, weights, rounding_mode="floor").remainder(256)
        return torch.cat((header, packed_data), dim=1).to(torch.uint8)


@lru_cache(maxsize=1)
def _state_encoder() -> _StateTextEncoder:
    return _StateTextEncoder()


def _native_state_text(state: torch.Tensor) -> str:
    value = getattr(state, "tensor", state)
    bins = np.linspace(-1, 1, 257)[:-1]
    discretized = np.asarray(np.digitize(value.detach().cpu().numpy(), bins=bins)) - 1
    return " ".join(map(str, discretized))


def _state_text(state: torch.Tensor) -> str:
    # Optional, pinned export boundary. Keep the private string API out of normal
    # LeRobot imports, and fail clearly rather than publishing frozen state text.
    from leapp.leapp_graph.datatypes.primitives.traced_string import ACTIVE, TracedString

    capture = ACTIVE.get()
    sample = _native_state_text(state)
    if capture is None:
        if getattr(state, "is_tracing", False):
            raise RuntimeError("pi0.5 state prompts require a task string registered as an export input")
        return sample
    if state.shape[0] == 0:
        return sample
    packed = _state_encoder()(state)
    if getattr(packed, "proxy", None) is None:
        raise RuntimeError("pi0.5 state prompt formatting requires a traced state tensor")
    return TracedString.from_packed(sample, capture, packed)


def _prepare_state_tokenizer(step: Any, transition: EnvTransition) -> EnvTransition:
    """Use the original prompt contract with a traceable numeric-state string bridge."""
    transition = transition.copy()
    observation = transition.get(TransitionKey.OBSERVATION)
    state = observation.get(OBS_STATE) if observation is not None else None
    if state is None:
        raise ValueError("State is required for PI05")
    complementary_data = transition.get(TransitionKey.COMPLEMENTARY_DATA)
    if complementary_data is None:
        raise ValueError("Complementary data is required for PI05")
    tasks = complementary_data.get(step.task_key)
    if tasks is None:
        raise ValueError("No task found in complementary data")
    state = state.clone()
    prompt_state = state[:, -1] if state.ndim == 3 else state
    prompts = []
    for index, task in enumerate(tasks):
        cleaned = task.strip().replace("_", " ").replace("\n", " ")
        if step.include_state_in_prompt:
            prompt = "Task: " + cleaned + ", State: " + _state_text(prompt_state[index]) + ";\nAction: "
        else:
            prompt = "Task: " + cleaned + ";\nAction: "
        prompts.append(prompt)
    complementary_data[step.task_key] = prompts
    return transition


@contextmanager
def configure_config(config: Any) -> Iterator[None]:
    """Avoid torch.compile around the native denoiser while LEAPP captures it."""
    original = config.compile_model
    config.compile_model = False
    try:
        yield
    finally:
        config.compile_model = original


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


@contextmanager
def validation_context(component: Any, backend: str) -> Iterator[None]:
    """Offload source weights only while PT2 validates its independent compiled weights."""
    if backend not in ("pt2", "exported-program"):
        yield
        return
    # ProcessorStep.reset() does not release its last transition. These cached
    # traced values otherwise retain the entire source-weight capture graph.
    for step in _processor_steps(component):
        if hasattr(step, "_current_transition"):
            step._current_transition = None
    policy: torch.nn.Module = component.policy
    devices = {value.device for value in policy.parameters()} | {value.device for value in policy.buffers()}
    if len(devices) > 1:
        raise ValueError("pi0.5 PT2 validation requires policy parameters and buffers on one device")
    device = next(iter(devices), torch.device("cpu"))
    if device.type == "cpu":
        yield
        return
    if device.type != "cuda":
        raise ValueError("pi0.5 PT2 validation supports CPU or CUDA policies")
    failure: BaseException | None = None
    try:
        policy.to(device="cpu")
        gc.collect()
        torch.cuda.empty_cache()
        yield
    except BaseException as error:
        failure = error
        raise
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        try:
            policy.to(device=device)
        except Exception as restore_error:
            if failure is None:
                raise
            failure.add_note(f"Restoring the pi0.5 policy to {device} also failed: {restore_error}")
            raise failure from restore_error


@contextmanager
def configure(component: Any) -> Iterator[None]:
    """Replace only prompt formatting during capture and restore the original method."""
    from leapp import ExportManager
    from leapp.leapp_graph.datatypes.primitives.traced_string import ACTIVE, TracedString

    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

    if not callable(getattr(TracedString, "from_packed", None)) or not hasattr(ACTIVE, "get"):
        raise RuntimeError("pi0.5 export requires the pinned LEAPP packed-string capture API")
    _state_encoder()  # Build constant lookup tables before LEAPP installs tracing patches.
    processor_type: Any = Pi05PrepareStateTokenizerProcessorStep
    original = processor_type.__call__

    @wraps(original)
    def capture(step: Pi05PrepareStateTokenizerProcessorStep, transition: EnvTransition) -> EnvTransition:
        if not ExportManager.is_interpret_graph_enabled():
            return original(step, transition)
        return _prepare_state_tokenizer(step, transition)

    with pi05_compiler_compatibility():
        previous_transitions = [
            (step, step._current_transition)
            for step in _processor_steps(component)
            if hasattr(step, "_current_transition")
        ]
        policy = getattr(component, "policy", None)
        valid_convolutions: list[torch.nn.Conv2d] = []
        if policy is not None:
            valid_convolutions = [
                module
                for module in policy.modules()
                if isinstance(module, torch.nn.Conv2d) and module.padding == "valid"
            ]
        try:
            # Torch's autocast decomposition drops casts for conv2d.padding.
            # Numeric zero padding selects the equivalent conv2d.default path.
            for module in valid_convolutions:
                module.padding = (0, 0)
            processor_type.__call__ = capture
            yield
        finally:
            processor_type.__call__ = original
            for module in valid_convolutions:
                module.padding = "valid"
            for step, transition in previous_transitions:
                step._current_transition = transition
