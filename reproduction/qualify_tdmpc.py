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
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.export.exporter import export_pipeline
from lerobot.export.tdmpc import load_tdmpc_model, load_tdmpc_processors
from lerobot.export.values import clone_values
from lerobot.inference.sync import SyncInferenceEngine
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
    """Create the PushT environment used by the pinned TD-MPC checkpoint."""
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
    """Convert a raw PushT observation to policy input arrays."""
    return {
        "observation.state": np.asarray(raw["agent_pos"], dtype=np.float32),
        "observation.environment_state": np.asarray(raw["environment_state"], dtype=np.float32),
    }


def make_engine(policy, processors, checkpoint: str, revision: str):
    """Build a host inference engine with the checkpoint processors."""
    features = {
        name: {"shape": feature.shape, "dtype": "float32", "names": None}
        for name, feature in (policy.config.input_features | policy.config.output_features).items()
    }
    engine = SyncInferenceEngine(
        policy,
        *processors,
        dataset_features=features,
        ordered_action_keys=["x", "y"],
        task="Push the T into the target",
        device="cpu",
        robot_type="pusht",
    )
    engine.export_control_fps = 10.0
    engine.export_provenance = {"checkpoint": checkpoint, "revision": revision}
    return engine


def rollout(engine, seed: int, video: Path):
    """Run a seeded episode and save its video and outcome."""
    engine.reset()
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
            action = engine.get_action(observation)
            actions.append(action.clone())
            raw, reward, terminated, truncated, _ = env.step(action.numpy())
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


def compare_native_calls(native, deployed, observations, *, seed: int, rtol: float, atol: float):
    """Compare actions and RNG state on shared observations."""
    native.reset()
    deployed.reset()
    maximum = 0.0
    for index, sample in enumerate(observations):
        torch.manual_seed(seed + index)
        expected = native.get_action(clone_values(sample))
        expected_rng = torch.random.get_rng_state()
        torch.manual_seed(seed + index)
        actual = deployed.get_action(clone_values(sample))
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        assert torch.equal(torch.random.get_rng_state(), expected_rng)
        maximum = max(maximum, (actual - expected).abs().max().item())
    return {
        "observations": len(observations),
        "max_action_error": maximum,
        "rtol": rtol,
        "atol": atol,
        "host_rng_preserved": True,
    }


def main():
    """Parse arguments and qualify the exported TD-MPC components."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tdmpc-native-capture"))
    parser.add_argument("--n-episodes", type=int, default=1)
    parser.add_argument("--capture-iterations", type=int, default=21)
    parser.add_argument("--backend", choices=("onnx", "onnx-torchscript", "pt2"), default="pt2")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.n_episodes <= 0 or args.capture_iterations < 1 or len(args.revision) != 40:
        raise ValueError("Use positive iteration/episode counts and an immutable checkpoint revision.")
    torch.set_num_threads(1)
    started = time.monotonic()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "videos").mkdir(exist_ok=True)
    policy, processors, loaded_keys = load_checkpoint(args.checkpoint, args.revision)
    native = make_engine(policy, processors, args.checkpoint, args.revision)
    native_results, shared = [], []
    for seed in range(args.n_episodes):
        result, observations, actions = rollout(native, seed, output / "videos" / f"native_seed{seed}.mp4")
        native_results.append(result)
        shared.append((observations, actions))
        print(json.dumps({"native_episode": result}), flush=True)
    capture = shared[0][0][: args.capture_iterations]
    torch.save(capture, output / "capture_inputs.pt")
    manifest = export_pipeline(
        native.get_action,
        capture,
        output / "export",
        backend=args.backend,
        iterations=args.capture_iterations,
        rtol=args.rtol,
        atol=args.atol,
    )
    deployed_policy = TDMPCPolicy(deepcopy(policy.config)).eval()
    deployed_policy.model = load_tdmpc_model(manifest)
    deployed_policy.model_target = None
    artifact_processors = load_tdmpc_processors(manifest)
    deployed = make_engine(deployed_policy, artifact_processors, args.checkpoint, args.revision)
    assert sum(parameter.numel() for parameter in deployed_policy.parameters()) == 0
    fresh = []
    for index in range(20):
        sample = clone_values(shared[0][0][args.capture_iterations + index])
        sample["observation.state" if index % 2 else "observation.environment_state"] += 7.0
        fresh.append(sample)
    numerical = compare_native_calls(native, deployed, fresh, seed=20_000, rtol=args.rtol, atol=args.atol)
    shared_parity = [
        compare_native_calls(
            native, deployed, observations, seed=30_000 + seed * 1000, rtol=args.rtol, atol=args.atol
        )
        for seed, (observations, _) in enumerate(shared)
    ]
    deployed_results = []
    for seed in range(args.n_episodes):
        result, _, _ = rollout(deployed, seed, output / "videos" / f"exported_seed{seed}.mp4")
        deployed_results.append(result)
        print(json.dumps({"exported_episode": result}), flush=True)
    counts = deployed_policy.model.call_counts
    assert all(count > 0 for count in counts.values())
    assert all(processor.call_count > 0 for processor in artifact_processors)
    report = {
        "qualified": True,
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        "strict_neural_state_keys": loaded_keys,
        "legacy_statistics_buffers": 8,
        "backend": args.backend,
        "manifest": str(manifest),
        "native_entrypoint": "SyncInferenceEngine.get_action",
        "capture_iterations": len(capture),
        "fresh_native_iteration_parity": numerical,
        "shared_rollout_parity": shared_parity,
        "native_episodes": native_results,
        "exported_episodes": deployed_results,
        "exported_neural_call_counts": counts,
        "exported_processor_call_counts": [processor.call_count for processor in artifact_processors],
        "remaining_eager_parameter_elements": 0,
        "native_actor_sampling": type(policy.model).pi is type(deployed_policy.model).pi,
        "host_owns": ["original_MPC", "warm_start", "queues", "original_RNG"],
        "unobserved": ["V"],
        "action_representation": "PushT target coordinates; no physical-unit conversion inferred",
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "leapp", "gym-pusht")},
        "elapsed_seconds": time.monotonic() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
