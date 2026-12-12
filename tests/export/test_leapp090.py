# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Regression coverage for scoped compatibility with the published exporter."""

import pytest
import torch

pytest.importorskip("leapp")
pytest.importorskip("lrt")

import leapp
from leapp.leapp_graph.datatypes.torch.patching import TorchPatchBackend
from leapp.leapp_graph.datatypes.traced_data import TracedData

from lerobot.export import export_pipeline
from lerobot.export.patches._leapp090 import compatibility_context
from lerobot.export.runtime import LeappRunner


def test_indexing_preserves_native_scalar_tensor_construction_and_restores_after_failure(tmp_path):
    original = TorchPatchBackend.install, TorchPatchBackend._FUNCTIONS, TracedData._create_setitem_proxy

    def check():
        torch.testing.assert_close(torch.tensor([torch.tensor(3)]), torch.tensor([3]))

    check()
    with pytest.raises(RuntimeError, match="capture interrupted"), compatibility_context():
        leapp.start("slots", save_path=str(tmp_path))
        try:
            check()
            raise RuntimeError("capture interrupted")
        finally:
            leapp.stop()
    check()
    assert (
        TorchPatchBackend.install,
        TorchPatchBackend._FUNCTIONS,
        TracedData._create_setitem_proxy,
    ) == original


@pytest.mark.parametrize("backend", ["onnx", "pt2"])
def test_data_dependent_assignment_and_copied_shapes_replay_fresh_lengths(tmp_path, backend):
    def pipeline(observation):
        source = observation["state"]
        indices = torch.nonzero(source > 0).flatten()
        picked = source[indices].clone().detach().to(dtype=torch.float64)
        grid = picked.reshape(picked.shape[0], 1).expand(-1, 6).clone()
        grid[:, 1::3] = grid[:, 2::3] + 10
        return {"value": grid.sum(dim=0, keepdim=True)}

    samples = [{"state": torch.tensor(value)} for value in ([1.0, -1, 2, -2], [1.0, 3, 2, -2])]
    path = export_pipeline(pipeline, samples, tmp_path, backend=backend)
    runner = LeappRunner(path)
    for values in ([2.0, 4, 6, 8], [-1.0, -2, 5, -4]):
        inputs = {"state": torch.tensor(values)}
        torch.testing.assert_close(runner.run(inputs)["value"], pipeline(inputs)["value"])


def test_failed_export_restores_compatibility_hooks_and_native_tensor_slots(tmp_path):
    original = TorchPatchBackend.install, TracedData._create_setitem_proxy

    def failed(inputs):
        raise RuntimeError("expected failure")

    with pytest.raises(RuntimeError, match="expected failure"):
        export_pipeline(failed, [{"state": torch.ones(1)}], tmp_path)
    assert (TorchPatchBackend.install, TracedData._create_setitem_proxy) == original
    torch.testing.assert_close(torch.tensor([torch.tensor(7)]), torch.tensor([7]))


def test_indexing_compatibility_preserves_strict_tokenizer_code_validation(tmp_path):
    pytest.importorskip("transformers")
    from leapp.leapp_graph.custom_operator_registry import tokenizer_operator

    def foreign_tokenizer(receiver):
        return {"input_ids": torch.ones(1, 1, dtype=torch.int64)}

    with compatibility_context():
        leapp.start("stock", save_path=str(tmp_path))
        try:
            with pytest.raises(RuntimeError, match="outside the Hugging Face fast path"):
                tokenizer_operator.call_stock(foreign_tokenizer, None, (), {})
        finally:
            leapp.stop()
