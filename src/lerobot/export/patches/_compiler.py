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

"""Pinned compiler adaptations for immutable pi0.5 and GR00T inference graphs."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch
import torch.fx as fx


@contextmanager
def immutable_inference_compiler_compatibility() -> Iterator[None]:
    """Group equivalent autocast scopes and pause string observation during numeric replay.

    Grouping preserves each operation's recorded CPU/CUDA scope. It is qualified
    for immutable inference weights in the qualified model adapters: LEAPP metadata does not retain
    original context identity or cache settings for arbitrary mutable models.
    """
    # Private optional APIs are isolated at this pinned, export-only boundary.
    from leapp.leapp_graph import aten_rewrites, traced_node
    from leapp.leapp_graph.datatypes.primitives.traced_string import ACTIVE

    original_interpreter: Any = getattr(aten_rewrites, "_AutocastInterpreter", None)
    original_functionalize: Any = getattr(traced_node, "functionalize_graph", None)
    if (
        not isinstance(original_interpreter, type)
        or not issubclass(original_interpreter, fx.Interpreter)
        or not callable(original_functionalize)
        or not all(hasattr(ACTIVE, name) for name in ("get", "set", "reset"))
    ):
        raise RuntimeError("Immutable inference export requires the pinned LEAPP compiler/string APIs")

    class GroupedAutocastInterpreter(fx.Interpreter):
        def run(self, *args: Any, **kwargs: Any) -> Any:
            self.scopes = ExitStack()
            self.current_scope: dict[str, Any] | None = None
            try:
                return super().run(*args, **kwargs)
            finally:
                self.scopes.close()

        def run_node(self, node: fx.Node) -> Any:
            desired = node.meta.get("leapp_autocast", {})
            if desired != self.current_scope:
                self.scopes.close()
                self.scopes = ExitStack()
                self.current_scope = dict(desired)
                for device in ("cpu", "cuda"):
                    self.scopes.enter_context(
                        torch.autocast(device, dtype=desired.get(device), enabled=device in desired)
                    )
            return super().run_node(node)

    def functionalize(graph: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(graph, "recording", None) is not False:
            raise RuntimeError("Compiler compatibility requires completed graph recording")
        token = ACTIVE.set(None)
        try:
            return original_functionalize(graph, *args, **kwargs)
        finally:
            ACTIVE.reset(token)

    aten_rewrites._AutocastInterpreter = GroupedAutocastInterpreter
    traced_node.functionalize_graph = functionalize
    try:
        yield
    finally:
        traced_node.functionalize_graph = original_functionalize
        aten_rewrites._AutocastInterpreter = original_interpreter
