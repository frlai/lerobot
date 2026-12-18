# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Portions copyright 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Scoped indexing/shape fixes missing from the released LEAPP 0.9.0 exporter.

These backport the three fixes previously carried in the dependency fork.
They patch tracer methods because FunctionPatch accepts module functions only;
model workarounds remain public FunctionPatch bindings. No runtime uses this file.
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from importlib.metadata import version
from typing import Any
from unittest.mock import patch

import torch
from torch.fx import Proxy
from torch.overrides import TorchFunctionMode


@contextmanager
def compatibility_context() -> Iterator[None]:
    """Restore every tracer hook after compilation, including failed captures."""
    # Optional exporter internals are needed only for an activated export session.
    from leapp.leapp_graph.custom_operator_registry import tokenizer_operator
    from leapp.leapp_graph.datatypes.torch.patching import TorchPatchBackend
    from leapp.leapp_graph.datatypes.torch.traced_tensor import TracedTensor
    from leapp.leapp_graph.datatypes.traced_data import TracedData
    from leapp.utils import shape_values
    from leapp.utils.shape_contracts import has_variable_inputs

    if version("leapp") != "0.9.0":
        raise RuntimeError("Export compatibility requires the pinned leapp==0.9.0 release")
    original_install, original_uninstall = TorchPatchBackend.install, TorchPatchBackend.uninstall
    original_enabled = shape_values.enabled
    original_assignment = TracedData._create_setitem_proxy
    original_stock = tokenizer_operator.call_stock

    class IndexingMode(TorchFunctionMode):
        def __init__(self, backend: Any):
            super().__init__()
            self.handlers = {
                torch.Tensor.__getitem__: backend._create_getitem_patch(torch.Tensor.__getitem__),
                torch.Tensor.__setitem__: backend._create_setitem_patch(torch.Tensor.__setitem__),
            }

        def __torch_function__(self, function, types, args=(), kwargs=None):
            return self.handlers.get(function, function)(*args, **(kwargs or {}))

    def install(backend):
        if backend.installed:
            return
        original_install(backend)
        try:
            mode = IndexingMode(backend)
            mode.__enter__()
            backend._lerobot_indexing = mode
        except BaseException:
            original_uninstall(backend)
            raise

    def uninstall(backend):
        if not backend.installed:
            return
        try:
            backend._lerobot_indexing.__exit__(None, None, None)
        finally:
            del backend._lerobot_indexing
            original_uninstall(backend)

    def enabled(tensor):
        if not tensor._data_dependent_shape:
            return original_enabled(tensor)
        return (
            not shape_values._DYNAMIC_SHAPE_TRACING_SUPPRESSED.get()
            and tensor.is_tracing
            and not tensor.describes_replaced_graph()
        )

    def propagate_shape(original):
        @wraps(original)
        def copied(tensor, *args, **kwargs):
            result = original(tensor, *args, **kwargs)
            result._data_dependent_shape = tensor._data_dependent_shape
            return result

        return copied

    def call_stock(*args, **kwargs):
        # The tokenizer operator captures this whole native call. Suspend only
        # our indexing observer while the unchanged stock-code check profiles it.
        if not isinstance(torch.overrides._get_current_function_mode(), IndexingMode):
            return original_stock(*args, **kwargs)
        with torch.overrides._pop_mode_temporarily():
            return original_stock(*args, **kwargs)

    def assignment(tensor, key, value, real_value=None):
        dynamic = getattr(tensor, "_data_dependent_shape", False) or has_variable_inputs(tensor.context_obj)
        if not dynamic or not tensor._is_supported_index_key(key):
            return original_assignment(tensor, key, value, real_value=real_value)

        create = tensor.context_obj.tracer.create_proxy
        target = tensor.proxy
        shape = create("call_function", getattr, (target, "shape"), {})
        count = create("call_method", "numel", (target,), {})
        positions = create(
            "call_function", torch.arange, (count,), {"dtype": torch.long, "device": tensor.tensor.device}
        )
        positions = create("call_method", "reshape", (positions, shape), {})
        selected = tensor._lower_index_key(positions, key)
        indices = create("call_method", "reshape", (selected, (-1,)), {})
        if not isinstance(value, Proxy):
            source = torch.as_tensor(
                real_value if real_value is not None else value,
                dtype=tensor.tensor.dtype,
                device=tensor.tensor.device,
            )
            value = tensor._register_setitem_tensor(source, "_setitem_value")
        source = create("call_method", "to", (value, target), {})
        source = create("call_method", "expand_as", (source, tensor._lower_index_key(target, key)), {})
        source = create("call_method", "reshape", (source, (-1,)), {})
        flat = create("call_method", "reshape", (target, (-1,)), {})
        updated = create("call_function", torch.index_put, (flat, (indices,), source), {})
        return create("call_method", "reshape", (updated, shape), {})

    with ExitStack() as stack:
        # Changing Tensor.__getitem__ changes CPython sequence slots even after
        # restoring its descriptor. Observe native dispatch instead.
        functions = [
            (module, name) for module, name in TorchPatchBackend._FUNCTIONS if module is not torch.Tensor
        ]
        for owner, name, replacement in (
            (TorchPatchBackend, "_FUNCTIONS", functions),
            (TorchPatchBackend, "install", install),
            (TorchPatchBackend, "uninstall", uninstall),
            (shape_values, "enabled", enabled),
            (tokenizer_operator, "call_stock", call_stock),
            (TracedTensor, "_new", propagate_shape(TracedTensor._new)),
            (TracedTensor, "_new_alias", propagate_shape(TracedTensor._new_alias)),
            (TracedData, "_create_setitem_proxy", assignment),
        ):
            stack.enter_context(patch.object(owner, name, replacement))
        yield
