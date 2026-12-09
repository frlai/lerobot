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

"""Qualify a native SmolVLA checkpoint, full pipeline export, and complete LIBERO videos."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import constants as hub_constants, hf_hub_download
from qualify_pi05 import (
    NativeComponentPolicy,
    collect_samples,
    configure_libero,
    fresh_cases,
    host_runner,
    play_episode,
    serving_contract,
)
from transformers import AutoTokenizer

from lerobot.configs import PreTrainedConfig
from lerobot.export.annotations import discover_semantics
from lerobot.export.component import load_model_component
from lerobot.export.exporter import export_pipeline
from lerobot.export.runtime import LeappRunner
from lerobot.export.values import clone_values
from lerobot.processor import TokenizerProcessorStep

CHECKPOINT = "BurgQ/smolvla-libero-bs32-100k"
REVISION = "238fb0654cd598e287f8b6c2d64bd09af239c76f"
BACKBONE_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


def qualify(args) -> dict[str, Any]:
    """Compare native and exported chunk computation, then use native host playback."""
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_libero(output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    report = {
        "checkpoint": args.checkpoint_path,
        "checkpoint_revision": args.revision,
        "backbone_revision": BACKBONE_REVISION,
        "tokenizer_revision": args.tokenizer_revision,
        "backend": args.backend,
        "device": args.device,
        "suite": args.suite,
        "task_id": args.task_id,
        "command": sys.argv,
        "rtol": args.rtol,
        "atol": args.atol,
        "qualified": False,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("lerobot", "leapp", "torch", "transformers", "hf-libero")
        },
        "rendering": {
            name: os.environ.get(name) for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "LD_LIBRARY_PATH")
        },
    }

    def save(stage):
        report.update(stage=stage, elapsed_seconds=time.monotonic() - started)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(stage, flush=True)

    save("collecting")
    try:
        config = PreTrainedConfig.from_pretrained(
            args.checkpoint_path, revision=args.revision, cli_overrides=[f"--device={args.device}"]
        )
        samples, descriptor = collect_samples(config, args.suite, args.task_id)
        torch.save(samples, output / "capture_inputs.pt")
        save("collected")
        component = load_model_component(
            args.checkpoint_path, args.revision, device=args.device, fps=descriptor.fps
        )
        # Native SmolVLA loads AutoConfig/AutoProcessor by name. Resolve its
        # cached main reference and run this qualifier offline for immutable replay.
        backbone_config = Path(hf_hub_download(config.vlm_model_name, "config.json", local_files_only=True))
        if backbone_config.parent.name != BACKBONE_REVISION:
            raise ValueError("Native backbone cache main must point to the pinned SmolVLM revision")
        report["native_backbone_config"] = {
            "source": config.vlm_model_name,
            "revision": backbone_config.parent.name,
            "hub_offline": hub_constants.HF_HUB_OFFLINE,
        }
        component.provenance.update(
            backbone=config.vlm_model_name,
            backbone_revision=BACKBONE_REVISION,
            tokenizer_revision=args.tokenizer_revision,
        )
        component.semantics = discover_semantics(
            component.policy,
            component.preprocessor,
            features=(*descriptor.features, descriptor.action_feature),
            fps=descriptor.fps,
        )
        for step in component.preprocessor.steps:
            if isinstance(step, TokenizerProcessorStep):
                step.input_tokenizer = AutoTokenizer.from_pretrained(
                    step.tokenizer_name, revision=args.tokenizer_revision
                )
        if component.export_config.get("inference_inputs") != {"noise": "noise"}:
            raise ValueError("SmolVLA qualification requires explicit diffusion noise")
        native = [component(clone_values(sample))["action_chunk"].cpu() for sample in samples]
        assert all(torch.isfinite(value).all() for value in native)
        torch.save(native, output / "native_capture_actions.pt")
        report.update(
            capture_samples=len(samples),
            n_action_steps=config.n_action_steps,
            denoising_steps=config.num_steps,
        )
        save("native_baseline")
        bundle = args.bundle_path or export_pipeline(
            component, samples, output / "export", backend=args.backend, rtol=args.rtol, atol=args.atol
        )
        runner = LeappRunner(bundle)
        assert {"task[0]", "noise", "observation.state"} <= set(runner.input_ports)
        report["bundle"] = str(bundle)
        save("exported")
        cases = fresh_cases(samples[0], config)
        errors = {}
        for name, sample in cases.items():
            expected = component(clone_values(sample))["action_chunk"].cpu()
            actual = runner.predict_action_chunk(clone_values(sample)).cpu()
            torch.testing.assert_close(actual, expected, rtol=args.rtol, atol=args.atol)
            errors[name] = (actual - expected).abs().max().item()
        report["fresh_max_absolute_errors"] = errors
        component.reset()
        runner.reset()
        torch.testing.assert_close(
            runner.predict_action_chunk(clone_values(samples[0])).cpu(),
            native[0],
            rtol=args.rtol,
            atol=args.atol,
        )
        report["episode_reset_parity"] = True
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("replay_bundle.py")),
                "--bundle",
                str(bundle),
                "--captures",
                str(output / "capture_inputs.pt"),
                "--references",
                str(output / "native_capture_actions.pt"),
                "--output-dir",
                str(output / "relocated"),
                "--rtol",
                str(args.rtol),
                "--atol",
                str(args.atol),
            ],
            check=True,
        )
        report["relocated_policy_free_replay"] = json.loads(
            (output / "relocated" / "report.json").read_text()
        )
        save("fresh_replay_passed")
        serving, features = serving_contract(config, descriptor)
        native_host = host_runner(NativeComponentPolicy(component, serving), features, descriptor)
        exported_host = host_runner(runner.as_policy(serving), features, descriptor)

        def shadow(inputs, expected):
            actual = runner.predict_action_chunk(inputs).cpu()[0, : len(expected)]
            torch.testing.assert_close(actual, expected, rtol=args.rtol, atol=args.atol)

        report["native_episodes"], report["exported_episodes"] = [], []
        for seed in range(args.n_episodes):
            for label, host in (("native", native_host), ("exported", exported_host)):
                episode = play_episode(
                    host,
                    config,
                    args.suite,
                    args.task_id,
                    seed,
                    output / f"{label}-{seed}.mp4",
                    shadow=shadow if label == "native" else None,
                )
                report[f"{label}_episodes"].append(episode)
                save(f"{label}_episode_{seed}_complete")
        report["qualified"] = True
        save("complete")
        return report
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        save("failed")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", default=CHECKPOINT)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--tokenizer-revision", default=BACKBONE_REVISION)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smolvla-qualification"))
    parser.add_argument("--bundle-path", type=Path)
    parser.add_argument("--backend", choices=("onnx", "pt2"), default="pt2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--n-episodes", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if len(args.revision) != 40 or any(char not in "0123456789abcdef" for char in args.revision):
        parser.error("--revision must be an immutable checkpoint SHA")
    if args.n_episodes < 1:
        parser.error("--n-episodes must include a complete native/exported episode pair")
    qualify(args)


if __name__ == "__main__":
    main()
