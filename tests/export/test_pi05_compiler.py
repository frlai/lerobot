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

"""Exact scopes and bounded compiler graph growth for pi0.5's pinned adapter."""

from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
import torch.nn.functional as F  # noqa: N812

pytest.importorskip("leapp")

from leapp.leapp_graph import aten_rewrites, traced_node
from leapp.leapp_graph.datatypes.primitives.traced_string import ACTIVE

from lerobot.export.patches._compiler import immutable_inference_compiler_compatibility


def graph(blocks, device="cpu", mixed=False):
    root = torch.nn.Module()
    root.register_buffer("weight", torch.arange(16.0, device=device).reshape(4, 4) / 32)
    graph = fx.Graph()
    value = graph.placeholder("value")
    weight = graph.get_attr("weight")
    scopes = (
        [{"cpu": torch.bfloat16}, {}, {"cuda": torch.bfloat16}, {}] if mixed else [{device: torch.bfloat16}]
    )
    for index in range(blocks):
        scope = scopes[index % len(scopes)]
        if mixed:
            value = graph.call_method("float", (value,))
        value = graph.call_function(F.linear, (value, weight))
        value.meta["leapp_autocast"] = scope
        value = graph.call_function(torch.tanh, (value,))
        value.meta["leapp_autocast"] = scope
    graph.output(value)
    return fx.GraphModule(root, graph)


def ambient():
    return tuple(
        (torch.is_autocast_enabled(device), torch.get_autocast_dtype(device)) for device in ("cpu", "cuda")
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_grouped_scopes_match_native_and_restore_ambient(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module = graph(8, device, mixed=True)
    sample = torch.tensor([[0.1, 0.2, 0.3, 0.4]], device=device)
    original = aten_rewrites._AutocastInterpreter
    with torch.autocast(device, dtype=torch.bfloat16):
        before = ambient()
        for scale in (0.2, 1.0, 3.0):
            expected = original(module).run(sample * scale)
            with immutable_inference_compiler_compatibility():
                actual = aten_rewrites._AutocastInterpreter(module).run(sample * scale)
            assert torch.equal(actual, expected)
            assert actual.dtype == expected.dtype
            assert ambient() == before
    assert aten_rewrites._AutocastInterpreter is original


def test_grouping_bounds_exported_scope_modules():
    module = graph(32)
    sample = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    baseline = torch.export.export(aten_rewrites._AutocastModule(module), (sample,), strict=False)
    with immutable_inference_compiler_compatibility():
        grouped = torch.export.export(aten_rewrites._AutocastModule(module), (sample,), strict=False)

    def modules(program):
        return sum(isinstance(item, fx.GraphModule) for item in program.graph_module.modules())

    assert modules(grouped) <= 10
    assert modules(baseline) > 4 * modules(grouped)
    for scale in (0.2, 1.0, 3.0):
        expected = baseline.module()(sample * scale)
        actual = grouped.module()(sample * scale)
        assert actual.dtype == expected.dtype == torch.bfloat16
        assert torch.equal(actual, expected)


def test_compiler_only_pauses_strings_and_restores_after_failure(monkeypatch):
    original_interpreter = aten_rewrites._AutocastInterpreter
    capture = object()

    def failing(graph):
        assert graph.recording is False
        assert ACTIVE.get() is None
        raise RuntimeError("intentional compiler failure")

    monkeypatch.setattr(traced_node, "functionalize_graph", failing)
    token = ACTIVE.set(capture)
    try:
        with immutable_inference_compiler_compatibility():
            assert ACTIVE.get() is capture  # The user/model body keeps its string observer.
            with pytest.raises(RuntimeError, match="completed graph recording"):
                traced_node.functionalize_graph(SimpleNamespace(recording=True))
            assert ACTIVE.get() is capture
            with pytest.raises(RuntimeError, match="intentional compiler failure"):
                traced_node.functionalize_graph(SimpleNamespace(recording=False))
            assert ACTIVE.get() is capture
        assert traced_node.functionalize_graph is failing
        assert aten_rewrites._AutocastInterpreter is original_interpreter
    finally:
        ACTIVE.reset(token)


def test_grouped_interpreter_restores_scopes_after_operation_failure():
    module = graph(1)
    with immutable_inference_compiler_compatibility():

        class Failing(aten_rewrites._AutocastInterpreter):
            def call_function(self, *args, **kwargs):
                raise RuntimeError("intentional operation failure")

        with torch.autocast("cpu", dtype=torch.bfloat16):
            before = ambient()
            with pytest.raises(RuntimeError, match="intentional operation failure"):
                Failing(module).run(torch.ones(1, 4))
            assert ambient() == before


@pytest.mark.gpu
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.usefixtures("leapp_compatibility")
def test_siglip_autocast_matches_native_before_and_after_functionalization(tmp_path, attention):
    """String-padding convolution must keep its native BF16 casts after decomposition."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("transformers")
    import leapp
    from transformers import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer, SiglipVisionEmbeddings

    from lerobot.export.patches.pi05 import configure

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config = SiglipVisionConfig(
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                image_size=28,
                patch_size=14,
            )
            config._attn_implementation = attention
            self.embeddings = SiglipVisionEmbeddings(config)
            self.encoder = SiglipEncoderLayer(config)
            self.norm = torch.nn.LayerNorm(64, eps=config.layer_norm_eps)

        def forward(self, image):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embedding = self.embeddings(image)
                encoded = self.encoder(embedding, None)
                return {"embedding": embedding, "encoded": encoded, "normalized": self.norm(encoded)}

    torch.manual_seed(123)
    policy = Vision().cuda().eval()
    assert policy.embeddings.patch_embedding.padding == "valid"
    images = [torch.randn(1, 3, 28, 28, device="cuda") * scale for scale in (0.2, 1.0, 3.0)]
    with torch.no_grad():
        expected = [policy(image) for image in images]
        with configure(SimpleNamespace(policy=policy)):
            leapp.start("vision", save_path=str(tmp_path))
            try:
                value = leapp.annotate.input_tensors("vision", {"image": images[0].clone()})
                returned = policy(value)
                for name, tensor in returned.items():
                    torch.testing.assert_close(tensor.tensor, expected[0][name], rtol=0, atol=0)
                leapp.annotate.output_tensors("vision", returned)
                module = leapp.ExportManager().nodes["vision"].m
            finally:
                leapp.stop()
        assert policy.embeddings.patch_embedding.padding == "valid"
        try:
            for image, reference in zip(images, expected, strict=True):
                actual = dict(zip(reference, module(image), strict=True))
                for name in reference:
                    torch.testing.assert_close(actual[name], reference[name], rtol=0, atol=0)
        finally:
            leapp.ExportManager().reset_nodes()
