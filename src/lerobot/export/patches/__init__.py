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

"""Scoped, model-specific export adaptations; native numerical code stays unchanged."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .act import configure_config as configure_act_config
from .groot import configure as configure_groot, make_function_patches as groot_function_patches
from .pi05 import (
    configure as configure_pi05,
    configure_config as configure_pi05_config,
    make_function_patches as pi05_function_patches,
    validation_context as validate_pi05_context,
)
from .smolvla import (
    configure as configure_smolvla,
    configure_config as configure_smolvla_config,
    make_function_patches as smolvla_function_patches,
)

if TYPE_CHECKING:
    from leapp import FunctionPatch

    from ..state import StateBinding


@dataclass(frozen=True)
class ModelPatches:
    """Export-session function patches, state bindings, and reversible setup.

    ``configure_config`` runs only while constructing/loading the checkpoint.
    ``configure`` runs inside the export session. ``validation_context`` runs
    after successful compilation, around strict validation of the named backend.
    Adaptations must preserve numerical code and restore their source objects.
    """

    functions: tuple[FunctionPatch, ...] | Callable[[Any], tuple[FunctionPatch, ...]] = ()
    states: tuple[StateBinding, ...] = ()
    configure: Callable[[Any], AbstractContextManager[Any]] | None = None
    configure_config: Callable[[Any], AbstractContextManager[Any]] | None = None
    validation_context: Callable[[Any, str], AbstractContextManager[Any]] | None = None
    backend_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


_MODEL_PATCHES: dict[str, ModelPatches] = {
    "act": ModelPatches(configure_config=configure_act_config),
    "groot": ModelPatches(functions=groot_function_patches, configure=configure_groot),
    "pi05": ModelPatches(
        functions=pi05_function_patches,
        configure=configure_pi05,
        configure_config=configure_pi05_config,
        validation_context=validate_pi05_context,
        backend_params={"onnx": {"opset_version": 22}, "onnx-dynamo": {"opset_version": 22}},
    ),
    "smolvla": ModelPatches(
        functions=smolvla_function_patches,
        configure=configure_smolvla,
        configure_config=configure_smolvla_config,
    ),
}


def register_model_patches(policy_type: str, patches: ModelPatches) -> None:
    """Select export-only adaptations by the policy config's existing type name."""
    _MODEL_PATCHES[policy_type] = patches


def get_model_patches(policy_type: str) -> ModelPatches:
    """Return the registered export adaptations, or an empty patch set."""
    return _MODEL_PATCHES.get(policy_type, ModelPatches())
