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

import numpy as np
import pytest
import torch

from lerobot.export.values import clone_values, describe_values, flatten_values, unflatten_values


def test_structured_discovery_and_storage_ownership():
    value = {
        "image": torch.ones(1, 3, 4, 4),
        "tasks": ["pick", "place"],
        "prediction": (np.ones((1, 2), dtype=np.float32), None),
    }
    flat, tree = flatten_values(value)
    assert list(flat) == ["image", "tasks[0]", "tasks[1]", "prediction[0]"]
    restored = unflatten_values(tree, clone_values(flat))
    assert isinstance(restored["prediction"], tuple)
    assert restored["prediction"][1] is None
    assert restored["tasks"] == ["pick", "place"]
    restored["image"].zero_()
    restored["prediction"][0].fill(0)
    assert value["image"].sum() == 48
    assert value["prediction"][0].sum() == 2
    template = describe_values(value)
    assert template["ports"]["image"] == {"type": "tensor", "shape": [1, 3, 4, 4], "dtype": "float32"}
    assert template["ports"]["tasks[0]"]["type"] == "string"


@pytest.mark.parametrize(
    "value, message",
    [
        ({"a.b": torch.ones(1), "a": {"b": torch.ones(1)}}, "Ambiguous"),
        ({"x": 3}, "must be a tensor"),
        ({"x": np.array(["task"])}, "use Python strings"),
        ({"x/y": torch.ones(1)}, "without '/'"),
    ],
)
def test_ambiguous_or_untraceable_ports_fail(value, message):
    with pytest.raises((TypeError, ValueError), match=message):
        flatten_values(value)
