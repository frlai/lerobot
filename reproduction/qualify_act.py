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

"""Qualify ACT by capturing the original PolicyRunner inference path on PushT."""

import argparse
import importlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from lerobot.export.act import DEFAULT_ACT_CHECKPOINT, DEFAULT_ACT_REVISION
from lerobot.export.capture import record_inference
from lerobot.export.component import load_policy_runner
from lerobot.export.runtime import LeappRunner
from lerobot.export.values import clone_values
from lerobot.inference import ObservationSnapshot
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.scripts.lerobot_eval_leapp import LeappEvalConfig, evaluate, pusht_observation
from lerobot.scripts.lerobot_export_leapp import LeappExportConfig, export_main


def qualify(checkpoint_path: str, revision: str, output_dir: Path, n_episodes: int) -> dict:
    """Compare native and exported ACT predictions and evaluation episodes."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    torch.set_num_threads(1)
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = export_main(
        LeappExportConfig(
            checkpoint_path=checkpoint_path, revision=revision, output_dir=output_dir / "export"
        )
    )
    native = load_policy_runner(checkpoint_path, revision, fps=10.0)
    deployed = LeappRunner(bundle)
    importlib.import_module("gym_pusht")
    env = gym.make(
        "gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array", max_episode_steps=300
    )
    max_error, comparison_count = 0.0, 0

    def snapshot(raw, capture_time=0.0):
        values = pusht_observation(raw, input_format="raw")
        return ObservationSnapshot({name: value[0] for name, value in values.items()}, capture_time, "")

    def predict(observation):
        with record_inference(native) as record:
            chunk = native.predict(observation)
        return record, chunk

    def compare(actual, expected):
        nonlocal max_error, comparison_count
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        max_error = max(max_error, (actual - expected).abs().max().item())
        comparison_count += 1

    samples, snapshots, references = [], [], []
    try:
        for seed in range(100, 120):
            raw, _ = env.reset(seed=seed)
            if seed % 3 == 0:
                raw["pixels"] = np.clip(raw["pixels"].astype(np.int16) + 7, 0, 255).astype(np.uint8)
            elif seed % 3 == 1:
                raw["agent_pos"] = raw["agent_pos"] + np.array([5.0, -3.0], dtype=np.float32)
            observation = snapshot(raw)
            record, _ = predict(observation)
            compare(deployed.predict_action_chunk(record.inputs), record.outputs["action_chunk"])
            samples.append(record.inputs)
            snapshots.append(observation)
            references.append(record.outputs["action_chunk"])

        saved_observation = clone_values(samples[0])
        owned_chunk = deployed.predict_action_chunk(samples[0])
        saved_chunk = owned_chunk.clone()
        owned_action = deployed.select_action(samples[0])
        saved_action = owned_action.clone()
        deployed.predict_action_chunk(samples[1])
        deployed.reset()
        for key, expected in saved_observation.items():
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(samples[0][key], expected, rtol=0, atol=0)
        torch.testing.assert_close(owned_chunk, saved_chunk, rtol=0, atol=0)
        torch.testing.assert_close(owned_action, saved_action, rtol=0, atol=0)

        # Observe the native decoder's input, without reconstructing inference.
        model_actions = []

        def observe(index, transition):
            if index == 0:
                model_actions.append(transition["action"].detach().clone())

        native.postprocessor.before_step_hooks.append(observe)
        try:
            record, _ = predict(snapshots[0])
        finally:
            native.postprocessor.before_step_hooks.remove(observe)
        raw = model_actions[0]
        per_action = torch.stack([native.postprocessor(raw[:, i]) for i in range(raw.shape[1])], dim=1)
        torch.testing.assert_close(record.outputs["action_chunk"], per_action, rtol=0, atol=0)

        schedule_steps = 0
        for steps in (3 * native.capabilities.execution_steps + 1, native.capabilities.execution_steps + 1):
            native.reset()
            deployed.reset()
            queue = ActionQueue(RTCConfig(enabled=False))
            for step in range(steps):
                action = queue.get()
                if action is None:
                    record, chunk = predict(snapshots[step % len(snapshots)])
                    queue.merge(chunk.canonical_actions, chunk.canonical_actions, 0, task="")
                    action = queue.get()
                    inputs = record.inputs
                compare(deployed.select_action(inputs)[0], action)
                schedule_steps += 1

        torch.save(samples[:5], output_dir / "capture_inputs.pt")
        torch.save(references[:5], output_dir / "native_capture_actions.pt")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("replay_bundle.py")),
                "--bundle",
                str(bundle),
                "--captures",
                str(output_dir / "capture_inputs.pt"),
                "--references",
                str(output_dir / "native_capture_actions.pt"),
                "--output-dir",
                str(output_dir / "relocated"),
            ],
            check=True,
            timeout=120,
        )

        native_episodes, rollout_comparisons = [], 0
        for seed in range(n_episodes):
            native.reset()
            queue = ActionQueue(RTCConfig(enabled=False))
            raw, _ = env.reset(seed=seed)
            reward_sum, max_reward, success = 0.0, 0.0, False
            for step in range(300):
                action = queue.get()
                if action is None:
                    record, chunk = predict(snapshot(raw, step / 10))
                    compare(deployed.predict_action_chunk(record.inputs), record.outputs["action_chunk"])
                    rollout_comparisons += 1
                    queue.merge(chunk.canonical_actions, chunk.canonical_actions, 0, task="")
                    action = queue.get()
                raw, reward, terminated, truncated, info = env.step(action.cpu().numpy())
                reward_sum += float(reward)
                max_reward = max(max_reward, float(reward))
                success = success or bool(info.get("is_success", terminated))
                if terminated or truncated:
                    break
            native_episodes.append(
                {
                    "seed": seed,
                    "steps": step + 1,
                    "reward_sum": reward_sum,
                    "max_reward": max_reward,
                    "success": success,
                }
            )
            print(f"Native episode {seed + 1}/{n_episodes}", flush=True)
    finally:
        env.close()
    exported = evaluate(
        LeappEvalConfig(bundle_path=bundle, output_dir=output_dir / "deployment", n_episodes=n_episodes)
    )
    baseline = {
        "success_rate": float(np.mean([episode["success"] for episode in native_episodes])),
        "mean_reward_sum": float(np.mean([episode["reward_sum"] for episode in native_episodes])),
        "mean_max_reward": float(np.mean([episode["max_reward"] for episode in native_episodes])),
        "episodes": native_episodes,
    }
    report = {
        "qualified": True,
        "checkpoint": native.export_provenance,
        "capture_entrypoint": "lerobot.inference.policy_runner.PolicyRunner.predict",
        "torch_version": torch.__version__,
        "versions": {
            package: importlib.metadata.version(package)
            for package in (
                "lerobot",
                "leapp",
                "torchvision",
                "numpy",
                "onnx",
                "onnxscript",
                "onnxruntime",
                "gym-pusht",
            )
        },
        "bundle": str(bundle),
        "capture_samples": 5,
        "model_only": True,
        "input_format": "canonical",
        "fresh_samples": len(samples),
        "schedule_steps": schedule_steps,
        "shared_rollout_chunk_comparisons": rollout_comparisons,
        "numerical_comparisons": comparison_count,
        "max_absolute_error": max_error,
        "rtol": 1e-4,
        "atol": 1e-4,
        "inplace_relu_count": sum(
            isinstance(module, torch.nn.ReLU) and module.inplace for module in native.policy.modules()
        ),
        "relocated_policy_free_replay": True,
        "caller_buffer_ownership": True,
        "native": baseline,
        "deployed": exported,
        "elapsed_seconds": time.monotonic() - started,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    """Parse arguments and run ACT qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", default=DEFAULT_ACT_CHECKPOINT)
    parser.add_argument("--revision", default=DEFAULT_ACT_REVISION)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-episodes", type=int, default=50)
    args = parser.parse_args()
    result = qualify(args.checkpoint_path, args.revision, args.output_dir.resolve(), args.n_episodes)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in ("native", "deployed")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
