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

"""Qualify pretrained TD-MPC neural exports inside native MPC with complete PushT videos.

The public checkpoint predates LeRobot processor files. Its neural keys load
strictly; its eight saved min/max buffers become current processor statistics.
No network, planner, sampling schedule, or normalization formula is changed.
"""

import argparse
import importlib
import importlib.metadata
import json
import time
from dataclasses import fields
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.export.tdmpc import ExportedTDMPCModel, export_tdmpc, load_tdmpc_processors
from lerobot.export.values import clone_values
from lerobot.policies.tdmpc import TDMPCConfig, TDMPCPolicy, make_tdmpc_pre_post_processors
from lerobot.utils.io_utils import write_video

CHECKPOINT = "alexandersoare/tdmpc_pusht_keypoints"
REVISION = "9c64ed53dd93328027371f6022d6ab8fbdad5dac"


def load_checkpoint(checkpoint: str, revision: str):
    """Translate the pinned checkpoint's legacy config and saved normalization state."""
    data = json.loads(Path(hf_hub_download(checkpoint, "config.json", revision=revision)).read_text())
    accepted = {field.name for field in fields(TDMPCConfig)}
    config = TDMPCConfig(
        **{key: value for key, value in data.items() if key in accepted},
        input_features={
            key: PolicyFeature(
                type=FeatureType.STATE if key == "observation.state" else FeatureType.ENV, shape=tuple(shape)
            )
            for key, shape in data["input_shapes"].items()
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=tuple(data["output_shapes"]["action"]))
        },
        normalization_mapping=dict.fromkeys(
            (FeatureType.STATE, FeatureType.ENV, FeatureType.ACTION), NormalizationMode.MIN_MAX
        ),
        device="cpu",
    )
    if any(
        mode != "min_max"
        for mode in (
            *data["input_normalization_modes"].values(),
            *data["output_normalization_modes"].values(),
        )
    ):
        raise ValueError("This legacy checkpoint adapter requires its documented min/max normalization.")
    policy = TDMPCPolicy(config).eval()
    saved = load_file(hf_hub_download(checkpoint, "model.safetensors", revision=revision))
    networks = {key: value for key, value in saved.items() if key.startswith(("model.", "model_target."))}
    policy.load_state_dict(networks, strict=True)
    stats = {}
    for feature in (*config.input_features, "action"):
        prefix = "unnormalize_outputs" if feature == "action" else "normalize_inputs"
        stats[feature] = {
            bound: saved[f"{prefix}.buffer_{feature.replace('.', '_')}.{bound}"] for bound in ("min", "max")
        }
    for bound in ("min", "max"):
        torch.testing.assert_close(
            saved[f"normalize_targets.buffer_action.{bound}"], stats["action"][bound], rtol=0, atol=0
        )
    known = {
        f"normalize_inputs.buffer_{feature.replace('.', '_')}.{bound}"
        for feature in config.input_features
        for bound in ("min", "max")
    }
    known |= {
        f"{prefix}.buffer_action.{bound}"
        for prefix in ("normalize_targets", "unnormalize_outputs")
        for bound in ("min", "max")
    }
    assert saved.keys() - networks.keys() == known
    return policy, make_tdmpc_pre_post_processors(config, stats), len(networks)


def make_env():
    importlib.import_module("gym_pusht")
    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type="environment_state_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=300,
        visualization_width=384,
        visualization_height=384,
    )


def canonical(raw):
    return {
        "observation.state": torch.as_tensor(raw["agent_pos"], dtype=torch.float32).unsqueeze(0),
        "observation.environment_state": torch.as_tensor(
            raw["environment_state"], dtype=torch.float32
        ).unsqueeze(0),
    }


def rollout(policy, processors, seed: int, video: Path):
    preprocessor, postprocessor = processors
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    torch.manual_seed(10_000 + seed)
    np.random.seed(10_000 + seed)
    env = make_env()
    observations, actions, rewards, frames = [], [], [], []
    try:
        raw, _ = env.reset(seed=seed)
        frames.append(env.render())
        for _ in range(300):
            observation = canonical(raw)
            observations.append(clone_values(observation))
            action = postprocessor(policy.select_action(preprocessor(clone_values(observation))))
            actions.append(action.clone())
            raw, reward, terminated, truncated, _ = env.step(action[0].numpy())
            frames.append(env.render())
            rewards.append(float(reward))
            if terminated or truncated:
                break
        assert terminated or truncated, "A proof rollout must finish the complete simulator episode."
        write_video(video, frames, fps=10)
        return (
            {
                "seed": seed,
                "steps": len(actions),
                "success": bool(terminated),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "sum_reward": sum(rewards),
                "max_reward": max(rewards),
                "video": str(video),
            },
            observations,
            actions,
        )
    finally:
        env.close()


def numerical_parity(
    native, exported, native_processors, artifact_processors, samples, rtol: float, atol: float
):
    generator = torch.Generator().manual_seed(62)
    maximum = 0.0
    comparisons = 0
    for index, sample in enumerate(samples):
        expected_inputs = native_processors[0](clone_values(sample))
        actual_inputs = artifact_processors[0](clone_values(sample))
        for name in actual_inputs:
            torch.testing.assert_close(actual_inputs[name], expected_inputs[name], rtol=rtol, atol=atol)
            maximum = max(maximum, (actual_inputs[name] - expected_inputs[name]).abs().max().item())
            comparisons += 1
        expected_latent, actual_latent = native.encode(expected_inputs), exported.encode(actual_inputs)
        torch.testing.assert_close(actual_latent, expected_latent, rtol=rtol, atol=atol)
        count = (1, 51, 563)[index % 3]
        latent = (
            expected_latent.expand(count, -1)
            + torch.randn(count, native.config.latent_dim, generator=generator) * 0.01
        )
        action = torch.rand(count, native.config.action_feature.shape[0], generator=generator) * 2 - 1
        expected = (
            expected_latent,
            *native.latent_dynamics_and_reward(latent, action),
            native.pi(latent),
            native.Qs(latent, action),
            native.V(latent),
            native_processors[1](action[:1]),
        )
        actual = (
            actual_latent,
            *exported.latent_dynamics_and_reward(latent, action),
            exported.pi(latent),
            exported.Qs(latent, action),
            exported.V(latent),
            artifact_processors[1](action[:1]),
        )
        for output, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(output, reference, rtol=rtol, atol=atol)
            maximum = max(maximum, (output - reference).abs().max().item())
            comparisons += 1
    return {
        "observations": len(samples),
        "output_comparisons": comparisons,
        "candidate_rows": [1, 51, 563],
        "max_absolute_error": maximum,
        "rtol": rtol,
        "atol": atol,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tdmpc-qualification"))
    parser.add_argument("--n-episodes", type=int, default=1)
    parser.add_argument("--backend", choices=("onnx", "onnx-torchscript", "pt2"), default="pt2")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.n_episodes <= 0 or len(args.revision) != 40:
        raise ValueError("Use a positive episode count and an immutable 40-character checkpoint revision.")
    torch.set_num_threads(1)
    started = time.monotonic()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "videos").mkdir(exist_ok=True)
    policy, processors, loaded_keys = load_checkpoint(args.checkpoint, args.revision)
    capture, fresh = [], []
    env = make_env()
    try:
        for seed in (*range(1000, 1005), *range(2000, 2020)):
            raw, _ = env.reset(seed=seed)
            sample = canonical(raw)
            if seed >= 2000:
                if seed % 2:
                    sample["observation.state"] += 7.0
                else:
                    sample["observation.environment_state"] -= 9.0
                fresh.append(sample)
            else:
                capture.append(sample)
    finally:
        env.close()
    torch.save(capture, output / "capture_inputs.pt")
    native_results, shared = [], []
    with torch.no_grad():
        for seed in range(args.n_episodes):
            result, observations, actions = rollout(
                policy, processors, seed, output / "videos" / f"native_seed{seed}.mp4"
            )
            native_results.append(result)
            shared.append((observations, actions))
            print(json.dumps({"native_episode": result}), flush=True)
        policy.reset()
        manifest = export_tdmpc(
            policy,
            processors,
            capture,
            output / "export",
            backend=args.backend,
            provenance={"checkpoint": args.checkpoint, "revision": args.revision},
            rtol=args.rtol,
            atol=args.atol,
        )
        exported = ExportedTDMPCModel(manifest)
        artifact_processors = load_tdmpc_processors(manifest)
        numerical = numerical_parity(
            policy.model, exported, processors, artifact_processors, fresh, args.rtol, args.atol
        )
        processors = artifact_processors
        policy.model = exported
        policy.model_target = None
        assert sum(parameter.numel() for parameter in policy.parameters()) == 0
        shared_maximum = 0.0
        shared_matches = True
        for seed, (observations, actions) in enumerate(shared):
            policy.reset()
            torch.manual_seed(10_000 + seed)
            for observation, expected in zip(observations, actions, strict=True):
                actual = processors[1](policy.select_action(processors[0](clone_values(observation))))
                shared_maximum = max(shared_maximum, (actual - expected).abs().max().item())
                shared_matches &= bool(torch.allclose(actual, expected, rtol=args.rtol, atol=args.atol))
        deployed_results = []
        for seed in range(args.n_episodes):
            result, _, _ = rollout(policy, processors, seed, output / "videos" / f"exported_seed{seed}.mp4")
            deployed_results.append(result)
            print(json.dumps({"exported_episode": result}), flush=True)
    assert all(exported.call_counts[name] > 0 for name in exported.runners)
    assert all(processor.call_count > 0 for processor in artifact_processors)
    report = {
        "qualified": shared_matches,
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        "strict_neural_state_keys": loaded_keys,
        "legacy_statistics_buffers": 8,
        "backend": args.backend,
        "manifest": str(manifest),
        "numerical_component_parity": numerical,
        "shared_rollout_observations": {
            "count": sum(len(observations) for observations, _ in shared),
            "max_action_error_pixels": shared_maximum,
            "matches_neural_tolerance": shared_matches,
        },
        "native_episodes": native_results,
        "exported_episodes": deployed_results,
        "exported_neural_call_counts": exported.call_counts,
        "exported_processor_call_counts": [processor.call_count for processor in artifact_processors],
        "remaining_eager_parameter_elements": 0,
        "host_owns": ["MPC", "warm_start", "queues", "RNG"],
        "action_representation": "PushT target coordinates in pixels; no physical-unit conversion inferred",
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "leapp", "gym-pusht")},
        "elapsed_seconds": time.monotonic() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
