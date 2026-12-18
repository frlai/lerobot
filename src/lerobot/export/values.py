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

"""Named port discovery for structured model inputs and predictions."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


def clone_values(value: Any) -> Any:
    """Copy owned numerical storage without changing the model's container types."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {key: clone_values(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(clone_values(item) for item in value)
    if isinstance(value, list):
        return [clone_values(item) for item in value]
    return value


def flatten_values(value: Any, prefix: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    """Discover tensor/array/string leaves and a reversible, JSON-compatible tree.

    Public top-level names stay unchanged. Nested dictionaries use dots and
    sequences use ``[index]``. Ambiguous paths fail rather than silently aliasing.
    Python numeric scalars must be made tensors by the producer; treating them as
    constants would conceal lost numerical dependencies.
    """
    flat: dict[str, Any] = {}

    def visit(item: Any, path: str) -> dict[str, Any]:
        if isinstance(item, Mapping):
            children = {}
            for key, child in item.items():
                if not isinstance(key, str) or not key.strip() or "/" in key:
                    raise ValueError("Model IO keys must be nonempty strings without '/'")
                children[key] = visit(child, f"{path}.{key}" if path else key)
            return {"kind": "dict", "items": children}
        if isinstance(item, (list, tuple)):
            return {
                "kind": "tuple" if isinstance(item, tuple) else "list",
                "items": [visit(child, f"{path}[{index}]") for index, child in enumerate(item)],
            }
        if item is None:
            return {"kind": "constant", "value": None}
        if not isinstance(item, (torch.Tensor, np.ndarray, str)):
            raise TypeError(
                f"Model port {path!r} must be a tensor, array or string, got {type(item).__name__}"
            )
        if isinstance(item, np.ndarray) and item.dtype.kind in "OUSV":
            raise TypeError(f"Model port {path!r}: use Python strings rather than object/string arrays")
        name = path or "value"
        if name in flat:
            raise ValueError(f"Ambiguous model IO path: {name!r}")
        flat[name] = item
        return {"kind": "leaf", "port": name}

    return flat, visit(value, prefix)


def unflatten_values(tree: Mapping[str, Any], flat: Mapping[str, Any]) -> Any:
    """Restore a discovered model value tree using its named port values."""
    kind = tree["kind"]
    if kind == "leaf":
        return flat[tree["port"]]
    if kind == "constant":
        return tree["value"]
    if kind == "dict":
        return {key: unflatten_values(child, flat) for key, child in tree["items"].items()}
    values = [unflatten_values(child, flat) for child in tree["items"]]
    if kind == "tuple":
        return tuple(values)
    if kind == "list":
        return values
    raise ValueError(f"Unknown model IO tree kind: {kind!r}")


def describe_values(value: Any) -> dict[str, Any]:
    """Build an editable IO template from a representative model value."""
    flat, tree = flatten_values(value)
    ports = {}
    for name, item in flat.items():
        ports[name] = (
            {"type": "string", "observed_utf8_bytes": len(item.encode("utf-8"))}
            if isinstance(item, str)
            else {
                "type": "tensor",
                "shape": list(item.shape),
                "dtype": str(item.dtype).removeprefix("torch."),
            }
        )
    return {"tree": tree, "ports": ports}
