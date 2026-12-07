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

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .act import configure_config as configure_act_config

if TYPE_CHECKING:
    from leapp import FunctionPatch

    from ..state import StateBinding


@dataclass(frozen=True)
class ModelPatches:
    """Export-session function patches, state bindings, and reversible setup.

    ``configure_config`` runs only while constructing/loading the checkpoint.
    ``configure`` runs only inside the export session. Neither may replace the
    model's numerical algorithm or leave changes behind after its context exits.
    """

    functions: tuple[FunctionPatch, ...] = ()
    states: tuple[StateBinding, ...] = ()
    configure: Callable[[Any], AbstractContextManager[Any]] | None = None
    configure_config: Callable[[Any], AbstractContextManager[Any]] | None = None


_MODEL_PATCHES: dict[str, ModelPatches] = {"act": ModelPatches(configure_config=configure_act_config)}


def register_model_patches(policy_type: str, patches: ModelPatches) -> None:
    """Select export-only adaptations by the policy config's existing type name."""
    _MODEL_PATCHES[policy_type] = patches


def get_model_patches(policy_type: str) -> ModelPatches:
    """Return the registered export adaptations, or an empty patch set."""
    return _MODEL_PATCHES.get(policy_type, ModelPatches())
