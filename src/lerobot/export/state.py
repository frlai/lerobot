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

"""Explicit model-state bindings and conservative discovery of mutable tensors."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class StateBinding:
    """Bind a model-owned tensor attribute to a LEAPP feedback input and update.

    Bind only model memory. Playback queues and controller state remain in LeRobot.
    A binding also handles in-place updates: capture executes on a traced clone,
    and the owning attribute is restored when the export session exits.
    """

    name: str
    getter: Callable[[], torch.Tensor]
    setter: Callable[[torch.Tensor], None]
    semantics: Mapping[str, Any] | None = None

    @classmethod
    def attribute(cls, name: str, owner: Any, attribute: str, semantics=None) -> "StateBinding":
        """Describe an attribute without changing the original model implementation."""
        return cls(
            name, lambda: getattr(owner, attribute), lambda value: setattr(owner, attribute, value), semantics
        )


def _state_owners(component: Any) -> dict[str, Any]:
    owners = {"component": component}
    policy = getattr(component, "policy", None)
    if policy is not None:
        owners["policy"] = policy
    for direction in ("preprocessor", "postprocessor"):
        processor = getattr(component, direction, None)
        for index, step in enumerate(getattr(processor, "steps", ())):
            owners[f"{direction}.steps[{index}]"] = step
    for path, owner in list(owners.items()):
        if isinstance(owner, torch.nn.Module):
            owners.update({f"{path}.{name}": module for name, module in owner.named_modules() if name})
    return owners


def _snapshot(owners: Mapping[str, Any]) -> dict[str, tuple[torch.Tensor, bool]]:
    tensors: dict[str, tuple[torch.Tensor, bool]] = {}

    def collect(path: str, value: Any) -> None:
        if isinstance(value, torch.nn.Parameter):
            return
        if isinstance(value, torch.Tensor):
            tensors.setdefault(path, (value.detach().clone(), False))
        elif isinstance(value, Mapping):
            for key, child in value.items():
                collect(f"{path}[{key!r}]", child)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                collect(f"{path}[{index}]", child)

    for path, owner in owners.items():
        if isinstance(owner, torch.nn.Module):
            for name, tensor in owner.named_buffers(recurse=False):
                tensors[f"{path}.{name}"] = (tensor.detach().clone(), True)
        for name, value in vars(owner).items():
            # Registered module internals are covered by named_buffers above.
            if name not in {"_parameters", "_buffers", "_modules"}:
                collect(f"{path}.{name}", value)
    return tensors


def discover_states(component: Any, samples: Iterable[Any]) -> list[dict[str, Any]]:
    """Report tensor changes across eager calls; do not guess that every buffer is state.

    Discovery executes the component and resets it before and afterwards. Candidates
    need an explicit StateBinding, or registered-buffer capture, before export.
    A custom reset must restore model-owned memory. Arbitrary Python objects and
    hidden native caches require a model-specific declaration.
    """
    from .values import clone_values

    owner = getattr(component, "__self__", component)
    reset = getattr(owner, "reset", None)
    if reset is None:
        raise ValueError("State discovery requires a component reset() method")
    reset()
    owners = _state_owners(owner)
    previous = _snapshot(owners)
    candidates: dict[str, dict[str, Any]] = {}
    try:
        with torch.no_grad():
            for sample in samples:
                component(clone_values(sample))
                current = _snapshot(owners)
                for path, (value, registered) in current.items():
                    before = previous.get(path)
                    if before is None or value.shape != before[0].shape or not torch.equal(value, before[0]):
                        candidates[path] = {
                            "path": path,
                            "shape": list(value.shape),
                            "dtype": str(value.dtype).removeprefix("torch."),
                            "registered_buffer": registered,
                            "capture": "module buffer reassignment or explicit StateBinding"
                            if registered
                            else "explicit StateBinding",
                        }
                previous = current
    finally:
        reset()
    return list(candidates.values())
