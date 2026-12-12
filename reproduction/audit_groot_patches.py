"""Local removal probes; no weights or simulator needed."""

import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, processing_utils
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

from lerobot.export import export_pipeline
from lerobot.export.patches import ModelPatches
from lerobot.export.patches.groot import make_function_patches
from lerobot.policies.groot import groot_n1_7, processor_groot as g

UNKNOWN_PIECE = "[UNK]"
PADDING_PIECE = "[PAD]"
IMAGE_PIECE = "<image>"

root = Path("outputs/groot-patch-audit")
root.mkdir(exist_ok=True)
backend = Tokenizer(
    models.WordLevel(
        {"[UNK]": 0, "[PAD]": 1, "take": 2, "cup": 3, "move": 4, "plate": 5, "pixel": 6},
        unk_token=UNKNOWN_PIECE,
    )
)
backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=backend,
    unk_token=UNKNOWN_PIECE,
    pad_token=PADDING_PIECE,
    model_input_names=["input_ids"],
)


def encode(text):
    """Tokenize a probe prompt with a fixed output length."""
    return dict(tokenizer(text, return_tensors="pt", padding="max_length", max_length=64, truncation=True))


def language(x):
    """Probe native GR00T instruction cleanup."""
    return encode(g.prepare_n1_7_language_batch([x["task"]], 1, formalize_language=True))


def chat(x):
    """Probe live text insertion through a native chat template."""
    text, _ = processing_utils.render_jinja_template(
        conversations=[[{"role": "user", "content": [{"type": "text", "text": x["task"]}]}]],
        chat_template="{% for m in messages %}{{ m['content'][0]['text'] }}{% endfor %}",
    )
    return encode(text)


proc = SimpleNamespace(image_token=IMAGE_PIECE, all_special_multimodal_tokens=["<image>"])


def expansion(x):
    """Probe native multimodal image-token expansion."""
    text, _ = processing_utils.ProcessorMixin.get_text_with_replacements(
        proc, [x["task"]], ["pixel " * 4, "pixel " * 2], [], []
    )
    return encode(text)


def resize(x):
    """Probe native OpenCV image upscaling."""
    import cv2

    return {"pixels": cv2.resize(x["image"], (16, 16), interpolation=cv2.INTER_AREA)}


model = SimpleNamespace(
    config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)), rope_deltas=None
)
for name in ("get_vision_position_ids", "get_rope_index", "compute_3d_position_ids"):
    setattr(model, name, MethodType(getattr(Qwen3VLModel, name), model))


def positions(x):
    """Probe native Qwen multimodal position IDs."""
    return {"positions": groot_n1_7._compute_n1_7_position_ids(model, inputs_embeds=None, **x)}


def position_sample(left):
    """Build a multimodal input with variable left padding."""
    types = torch.tensor([[0] * left + [0, 1, 1, 1, 1, 0, 0, 1, 1, 0] + [0] * (6 - left)])
    mask = torch.ones_like(types)
    mask[:, :left] = 0
    return {
        "input_ids": torch.zeros_like(types),
        "mm_token_type_ids": types,
        "attention_mask": mask,
        "image_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 4]]),
    }


cases = [
    ("language", "prepare_n1_7_language_batch", language, [{"task": "TAKE cup!"}, {"task": "MOVE plate!"}]),
    ("chat", "render_jinja_template", chat, [{"task": "take cup"}, {"task": "move plate"}]),
    (
        "multimodal_expansion",
        "_encode_n1_7_vlm",
        expansion,
        [{"task": "<image> <image> take cup"}, {"task": "<image> <image> move plate"}],
    ),
    ("opencv", "resize", resize, [{"image": np.full((8, 8, 3), v, dtype=np.uint8)} for v in (10, 42)]),
    ("positions", "_compute_n1_7_position_ids", positions, [position_sample(0), position_sample(2)]),
]
report = {}
for label, drop, fn, samples in cases:
    fn.patches = ModelPatches(
        functions=lambda _, drop=drop: tuple(
            p for p in make_function_patches(None) if p.function_name != drop
        )
    )
    if "task" in samples[0]:
        fn.semantics = {"inputs": {"task": {"kind": "string", "axes": [None, {"size": [256]}]}}}
    try:
        path = export_pipeline(fn, samples, root / label, backend="onnx")
        result = {"status": "native_export_passed", "bundle": str(path)}
    except Exception as error:
        result = {"status": "native_export_failed", "type": type(error).__name__, "reason": str(error)[:1800]}
    report[label] = result
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("AUDIT", label, result, flush=True)
