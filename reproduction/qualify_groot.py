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

"""Qualify native GR00T N1.7 capture, live language, and complete LIBERO replay."""

import argparse
import importlib.metadata
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
from huggingface_hub import constants as hub_constants, hf_hub_download, snapshot_download
from qualify_pi05 import (
    collect_samples,
    configure_libero,
    fresh_cases,
    host_runner,
    native_record,
    play_episode,
    relocated_replay,
)

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.export import export_pipeline
from lerobot.export.runtime import LeappRunner
from lerobot.inference import FeatureSpec, PolicyRunner
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.policies.groot.processor_groot import make_groot_pre_post_processors

CHECKPOINT = "nvidia/GR00T-N1.7-LIBERO"
REVISION = "2ea293aa20ba7cf5bbf3ba17a5fbcb1a01cbfe21"
BACKBONE_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"


def qualify(args):
    """Run original checkpoint inference and compare its full decoded chunks with the artifact."""
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {
        "checkpoint": CHECKPOINT,
        "checkpoint_revision": REVISION,
        "backbone_revision": BACKBONE_REVISION,
        "backend": args.backend,
        "device": "cuda",
        "rtol": args.rtol,
        "atol": args.atol,
        "qualified": False,
        "versions": {
            name: importlib.metadata.version(name) for name in ("lerobot", "leapp", "torch", "transformers")
        },
    }

    def save(stage):
        report.update(stage=stage, elapsed_seconds=time.monotonic() - started)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(stage, flush=True)

    save("loading")
    try:
        if not hub_constants.HF_HUB_OFFLINE:
            raise ValueError("Use HF_HUB_OFFLINE=1 after caching the pinned checkpoint and backbone")
        backbone_config = Path(
            hf_hub_download("nvidia/Cosmos-Reason2-2B", "config.json", local_files_only=True)
        )
        if backbone_config.parent.name != BACKBONE_REVISION:
            raise ValueError("The native backbone cache must resolve to the pinned revision")
        checkpoint = (
            args.checkpoint_path or Path(snapshot_download(CHECKPOINT, revision=REVISION)) / "libero_10"
        )
        configure_libero(output)
        samples, descriptor = collect_samples(args.suite, args.task_id)
        features = tuple(
            replace(feature, name=feature.name.replace(".image2", ".wrist_image"))
            for feature in descriptor.features
        )
        samples = [
            replace(
                sample,
                features={
                    key.replace(".image2", ".wrist_image"): value for key, value in sample.features.items()
                },
            )
            for sample in samples
        ]
        config = GrootConfig(
            base_model_path=str(checkpoint),
            embodiment_tag="libero_sim",
            device="cuda",
            dtype=torch.bfloat16,
            input_features={
                feature.name: PolicyFeature(
                    type=FeatureType.VISUAL if feature.kind == "rgb" else FeatureType.STATE,
                    shape=(3, *feature.shape[:2]) if feature.kind == "rgb" else feature.shape,
                )
                for feature in features
            },
            output_features={
                "action": PolicyFeature(type=FeatureType.ACTION, shape=descriptor.action_feature.shape)
            },
        )
        policy = GrootPolicy.from_pretrained(checkpoint, config=config, strict=True).eval().to("cuda")
        host = PolicyRunner(
            policy,
            *make_groot_pre_post_processors(config),
            action_interval=1 / descriptor.fps,
            features=features,
            action_feature=descriptor.action_feature,
            robot_type=descriptor.robot_type,
        )
        host.export_provenance = {
            "checkpoint": CHECKPOINT,
            "checkpoint_revision": REVISION,
            "backbone_revision": BACKBONE_REVISION,
        }
        host.export_descriptor = replace(descriptor, features=features)
        torch.manual_seed(42)
        records = [native_record(host, sample)[0] for sample in samples]
        captures = [record.inputs for record in records]
        references = [record.outputs["action_chunk"].cpu() for record in records]
        torch.save(captures, output / "capture_inputs.pt")
        torch.save(references, output / "native_capture_actions.pt")
        report.update(
            capture_samples=len(samples),
            prediction_steps=policy.chunk_inference_spec().prediction_steps,
            execution_steps=policy.chunk_inference_spec().execution_steps,
            denoising_steps=policy._groot_model.config.num_inference_timesteps,
        )
        save("exporting")
        torch.manual_seed(42)
        bundle = args.bundle_path or export_pipeline(
            host.predict,
            samples,
            output / "export",
            iterations=5,
            backend=args.backend,
            rtol=args.rtol,
            atol=args.atol,
        )
        report["bundle"] = str(bundle)
        save("fresh_replay")
        artifact = LeappRunner(bundle, device="cuda")
        errors = {}
        for name, (sample, seed) in fresh_cases(samples[0]).items():
            record, _ = native_record(host, sample, seed)
            actual = artifact.predict_action_chunk(record.inputs).cpu()
            expected = record.outputs["action_chunk"].cpu()
            errors[name] = (actual - expected).abs().max().item()
            report["fresh_max_absolute_errors"] = errors
            torch.testing.assert_close(actual, expected, rtol=args.rtol, atol=args.atol)
        report["relocated_policy_free_replay"] = relocated_replay(
            bundle, output, args.rtol, args.atol, source_policy=policy
        )
        extra = FeatureSpec(
            "noise",
            (policy._groot_model.config.action_horizon, policy._groot_model.config.max_action_dim),
            "float32",
            semantics="diffusion starting noise",
        )
        serving_config = replace(
            config,
            input_features={
                **config.input_features,
                "noise": PolicyFeature(type=FeatureType.STATE, shape=extra.shape),
            },
        )
        serving = artifact.as_policy(serving_config)
        exported_host = host_runner(serving, (*features, extra), descriptor)
        if captures[0]["noise"].dtype != torch.float32:
            raise ValueError("This NumPy rollout harness requires the checkpoint's native FP32 noise")
        save("simulation")
        report.update(native_episodes=[], exported_episodes=[])

        def shadow(inputs, expected):
            torch.testing.assert_close(
                artifact.predict_action_chunk(inputs).cpu(), expected, rtol=args.rtol, atol=args.atol
            )

        names = {"observation.images.image2": "observation.images.wrist_image"}
        for seed in range(args.n_episodes):
            report["native_episodes"].append(
                play_episode(
                    host,
                    config,
                    args.suite,
                    args.task_id,
                    seed,
                    output / f"native-{seed}.mp4",
                    shadow=shadow,
                    input_names=names,
                )
            )
            report["exported_episodes"].append(
                play_episode(
                    exported_host,
                    config,
                    args.suite,
                    args.task_id,
                    seed,
                    output / f"exported-{seed}.mp4",
                    input_names=names,
                )
            )
            save("simulation")
        report["qualified"] = True
        save("complete")
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        save("failed")
        raise
    return report


def main():
    """Run the pinned-checkpoint qualification with stage-aware reports and proof videos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--bundle-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", default="pt2")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--n-episodes", type=int, default=2)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qualify(args)


if __name__ == "__main__":
    main()
