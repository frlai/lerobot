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

"""Qualify native pi0.5 inference capture on a real, fine-tuned LIBERO checkpoint.

The exported boundary receives canonical images/state, raw language, and explicit
sampled diffusion noise. Saved native processors remain inside that boundary.
LeRobot's PolicyRunner and ActionQueue own observation preparation and playback.
Use --collect-only to verify simulation without downloading a gated tokenizer.
"""

import argparse
import gc
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_task_env
from lerobot.export.capture import record_inference
from lerobot.export.component import load_policy_runner
from lerobot.export.exporter import export_pipeline
from lerobot.export.runtime import LeappRunner, make_identity_processors
from lerobot.inference import FeatureSpec, ObservationSnapshot, PolicyRunner
from lerobot.policies.common.flow_matching import sample_noise
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import TokenizerProcessorStep
from lerobot.utils.io_utils import write_video

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"
REVISION = "7152f13e34c6c115d808aea0e5d08aca74eac14b"
TOKENIZER_REVISION = "35e4f46485b4d07967e7e9935bc3786aad50687c"  # gitleaks:allow (public commit SHA)


def configure_libero(output_dir: Path) -> None:
    """Use installed LIBERO assets and avoid modifying an unrelated home configuration."""
    if os.environ.get("LIBERO_CONFIG_PATH"):
        return
    spec = importlib.util.find_spec("libero")
    if spec is None or spec.origin is None:
        raise ImportError("Install the LeRobot libero extra before collecting simulator samples.")
    package = Path(spec.origin).parent / "libero"
    config_dir = output_dir / "libero-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "benchmark_root": package,
        "bddl_files": package / "bddl_files",
        "init_states": package / "init_files",
        "datasets": package.parent / "datasets",
        "assets": package / "assets",
    }
    (config_dir / "config.yaml").write_text(yaml.safe_dump({key: str(path) for key, path in config.items()}))
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir.resolve())


def make_libero_env(suite: str, task_id: int):
    """Use native camera rotation, state construction, control mode, and episode limits."""
    config = LiberoEnvConfig(
        task=suite,
        task_ids=[task_id],
        observation_height=256,
        observation_width=256,
    )
    return make_task_env(config, task_group=suite, task_id=task_id, n_envs=1)


def observation_snapshot(raw: dict[str, np.ndarray], task: str, observation_id: str = ""):
    """Own raw simulator values; the native runner prepares its ordinary batch."""
    return ObservationSnapshot(
        {key: value[0] for key, value in raw.items()},
        capture_time=time.monotonic(),
        task=task,
        observation_id=observation_id,
    )


def collect_samples(suite: str, task_id: int, count: int = 5):
    """Collect actual simulator observations before any source tokenizer/model is needed."""
    env = make_libero_env(suite, task_id)
    try:
        samples = []
        for index in range(count):
            raw, _ = env.reset(seed=index)
            samples.append(observation_snapshot(raw, env.latest.task[0], str(index)))
        return samples, env.descriptor
    finally:
        env.close()


def fresh_cases(sample: ObservationSnapshot) -> dict[str, tuple[ObservationSnapshot, int]]:
    """Independently vary raw observations, prompt, and native diffusion RNG seed."""

    def changed(*, task=None, state_delta=0.0, image_scale=1.0):
        features = {key: value.copy() for key, value in sample.features.items()}
        features["observation.state"][:3] += state_delta
        camera = next(key for key in features if key.startswith("observation.images."))
        features[camera] = np.clip(features[camera] * image_scale, 0, 255).astype(np.uint8)
        return replace(sample, features=features, task=task if task is not None else sample.task)

    cases = {
        "held_out": (changed(), 2000),
        "prompt": (changed(task=sample.task + ". Move carefully."), 2000),
        "state": (changed(state_delta=0.01), 2000),
        "image": (changed(image_scale=0.9), 2000),
        "noise": (changed(), 2001),
    }
    for index, scale in enumerate((0.6, 0.7, 0.8, 0.85, 0.95)):
        cases[f"state_{index}"] = (changed(state_delta=0.02 + index * 0.01), 2000)
        cases[f"image_{index}"] = (changed(image_scale=scale), 2000)
        cases[f"noise_{index}"] = (changed(), 2002 + index)
    return cases


def native_record(host: PolicyRunner, snapshot: ObservationSnapshot, seed: int | None = None):
    """Observe native numerical boundaries without replacing inference or its RNG."""
    if seed is not None:
        torch.manual_seed(seed)
    with record_inference(host) as record:
        prediction = host.predict(snapshot)
    return record, prediction


def check_chunk_postprocessing(host: PolicyRunner, snapshot: ObservationSnapshot) -> None:
    """Verify saved native decoding is chunk-compatible using a native prediction."""
    actions = []

    def observe(index, transition):
        if index == 0:
            actions.append(transition["action"].detach().clone())

    host.postprocessor.before_step_hooks.append(observe)
    try:
        record, _ = native_record(host, snapshot, 999)
    finally:
        host.postprocessor.before_step_hooks.remove(observe)
    raw = actions[0]
    per_action = torch.stack([host.postprocessor(raw[:, index]) for index in range(raw.shape[1])], dim=1)
    torch.testing.assert_close(record.outputs["action_chunk"], per_action, rtol=0, atol=0)


def serving_contract(config, descriptor):
    """Bind artifact-owned external noise without changing the native policy contract."""
    serving = deepcopy(config)
    serving.input_features = {
        feature.name: serving.input_features[feature.name] for feature in descriptor.features
    }
    shape = (config.chunk_size, config.max_action_dim)
    serving.input_features["noise"] = PolicyFeature(type=FeatureType.STATE, shape=shape)
    features = (
        *descriptor.features,
        FeatureSpec("noise", shape, "float32", semantics="diffusion starting noise"),
    )
    return serving, features


def host_runner(policy, features, descriptor):
    """Build the native host runner for collected simulator observations."""
    return PolicyRunner(
        policy,
        *make_identity_processors(),
        action_interval=1 / descriptor.fps,
        features=features,
        action_feature=descriptor.action_feature,
        robot_type=descriptor.robot_type,
    )


def relocated_replay(bundle, output_dir, rtol, atol, *, source_policy=None):
    """Replay owned native boundary captures with original implementations blocked."""
    device = (
        next((parameter.device for parameter in source_policy.parameters()), torch.device("cpu"))
        if source_policy is not None
        else torch.device("cpu")
    )
    offload = device.type == "cuda"
    failure = None
    try:
        if offload:
            # Two parent models plus the isolated child otherwise exceed 24GB.
            source_policy.to(device="cpu")
            gc.collect()
            torch.cuda.empty_cache()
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
                "--rtol",
                str(rtol),
                "--atol",
                str(atol),
                "--device",
                str(device),
            ],
            check=True,
        )
    except BaseException as error:
        failure = error
        raise
    finally:
        if offload:
            try:
                source_policy.to(device=device)
            except Exception as restore_error:
                if failure is None:
                    raise
                failure.add_note(f"Restoring the native policy after replay also failed: {restore_error}")
                raise failure from restore_error
    return json.loads((output_dir / "relocated" / "report.json").read_text())


def play_episode(
    host,
    config,
    suite,
    task_id,
    seed,
    video_path,
    *,
    shadow=None,
    input_names=None,
):
    """Run until native termination/truncation, using the existing LeRobot action queue."""
    env = make_libero_env(suite, task_id)
    queue = ActionQueue(RTCConfig(enabled=False))
    host.reset()
    frames, comparisons = [], 0
    noise_seeds = []
    try:
        raw, _ = env.reset(seed=seed)
        camera = next(key for key in raw if key.startswith("observation.images."))
        frames.append(raw[camera][0].copy())
        reward_sum, success, done, refills = 0.0, False, False, 0
        for step in range(env.descriptor.max_episode_steps):
            if queue.empty():
                noise_seed = 1_000_000 + seed * 1000 + refills
                torch.manual_seed(noise_seed)
                names = input_names or {}
                features = {names.get(key, key): value[0] for key, value in raw.items()}
                # The native policy samples internally. Only the source-free
                # artifact receives a draw at its explicit external noise port.
                noise_feature = next(
                    (
                        feature
                        for feature in getattr(getattr(host, "capabilities", None), "features", ())
                        if feature.name == "noise"
                    ),
                    None,
                )
                if noise_feature is not None:
                    noise = sample_noise((1, *noise_feature.shape), config.device)
                    features["noise"] = noise[0].cpu().numpy()
                snapshot = ObservationSnapshot(
                    features,
                    capture_time=time.monotonic(),
                    task=env.latest.task[0],
                    observation_id=f"{seed}/{step}",
                )
                if shadow is not None:
                    with record_inference(host) as record:
                        prediction = host.predict(snapshot)
                    shadow(record.inputs, record.outputs["action_chunk"].cpu())
                    comparisons += 1
                else:
                    prediction = host.predict(snapshot)
                queue.merge(prediction.canonical_actions, prediction.canonical_actions, 0, task=snapshot.task)
                noise_seeds.append(noise_seed)
                refills += 1
            action = queue.get()
            if action is None:
                raise RuntimeError("The native playback queue unexpectedly returned no action.")
            raw, reward, terminated, truncated, info = env.step(action.cpu().numpy()[None].astype(np.float32))
            frames.append(raw[camera][0].copy())
            reward_sum += float(reward[0])
            success = success or bool(info["is_success"][0])
            done = bool(terminated[0] or truncated[0])
            if done:
                break
        if not done:
            raise RuntimeError("Simulation did not reach its native episode boundary.")
        write_video(video_path, frames, fps=int(env.descriptor.fps))
        return {
            "seed": seed,
            "steps": step + 1,
            "success": success,
            "reward_sum": reward_sum,
            "complete": done,
            "chunk_refills": refills,
            "noise_seeds": noise_seeds,
            "shared_chunk_comparisons": comparisons,
            "video": str(video_path),
        }
    except BaseException as error:
        if frames:
            diagnostic = video_path.with_name(f"{video_path.stem}-diagnostic{video_path.suffix}")
            try:
                write_video(diagnostic, frames, fps=int(env.descriptor.fps))
            except Exception as video_error:
                error.add_note(f"Saving partial diagnostic video also failed: {video_error}")
        raise
    finally:
        env.close()


def qualify(args) -> dict[str, Any]:
    """Export the native policy and compare predictions and complete episodes."""
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_libero(output_dir)
    started = time.monotonic()
    report: dict[str, Any] = {
        "checkpoint": args.checkpoint_path,
        "revision": args.revision,
        "suite": args.suite,
        "task_id": args.task_id,
        "command": sys.argv,
        "rendering": {
            key: os.environ.get(key) for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "LIBERO_CONFIG_PATH")
        },
        "stage": "collecting",
        "qualified": False,
        "noise_owner": "native policy RNG; artifact host supplies the same native distribution/device",
        "backend": args.backend,
        "device": args.device,
        "onnxruntime_version": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("lerobot", "leapp", "torch", "transformers", "hf-libero", "mujoco")
        },
        "rtol": args.rtol,
        "atol": args.atol,
    }

    def save(stage):
        report.update(stage=stage, elapsed_seconds=time.monotonic() - started)
        (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(stage, flush=True)

    save("collecting")
    try:
        config = PreTrainedConfig.from_pretrained(
            args.checkpoint_path, revision=args.revision, cli_overrides=[f"--device={args.device}"]
        )
        samples, descriptor = collect_samples(args.suite, args.task_id)
        report.update(capture_samples=len(samples), raw_instruction=samples[0].task)
        save("collected")
        if args.collect_only:
            return report
        source_host = load_policy_runner(
            args.checkpoint_path,
            args.revision,
            device=args.device,
            fps=descriptor.fps,
            features=descriptor.features,
            action_feature=descriptor.action_feature,
            robot_type=descriptor.robot_type,
        )
        # The saved checkpoint names a Hub tokenizer without a revision. Pin its
        # original native implementation independently of the model weights.
        from transformers import AutoTokenizer

        for step in source_host.preprocessor.steps:
            if isinstance(step, TokenizerProcessorStep):
                step.input_tokenizer = AutoTokenizer.from_pretrained(
                    step.tokenizer_name, revision=args.tokenizer_revision
                )
        report["tokenizers"] = [
            {
                "source": step.tokenizer_name,
                "revision": args.tokenizer_revision,
            }
            for step in source_host.preprocessor.steps
            if hasattr(step, "input_tokenizer")
        ]
        check_chunk_postprocessing(source_host, samples[0])
        report["chunk_postprocessing_parity"] = True
        source_host.reset()
        torch.manual_seed(1000)
        records = [native_record(source_host, sample)[0] for sample in samples]
        if any("noise" not in record.inputs for record in records):
            raise ValueError("Native diffusion noise must be observed as a live exported input")
        native = [record.outputs["action_chunk"].cpu() for record in records]
        torch.save([record.inputs for record in records], output_dir / "capture_inputs.pt")
        torch.save(native, output_dir / "native_capture_actions.pt")
        report["denoising_steps"] = config.num_inference_steps
        save("native_baseline")
        source_host.reset()
        torch.manual_seed(1000)
        bundle = args.bundle_path or export_pipeline(
            source_host.predict,
            samples,
            output_dir / "export",
            iterations=5,
            backend=args.backend,
            config={"provenance": {"checkpoint": args.checkpoint_path, "revision": args.revision}},
            rtol=args.rtol,
            atol=args.atol,
        )
        exported = LeappRunner(bundle, device=args.device)
        if not {"task[0]", "noise", "observation.state"} <= set(exported.input_ports):
            raise ValueError("The artifact must expose live raw language, state, and diffusion noise.")
        report["bundle"] = str(bundle)
        save("exported")
        cases = fresh_cases(samples[0])
        errors, references, fresh_inputs = {}, {}, {}
        for name, (snapshot, seed) in cases.items():
            record, _ = native_record(source_host, snapshot, seed)
            expected = record.outputs["action_chunk"].cpu()
            actual = exported.run(record.inputs)["action_chunk"].cpu()
            torch.testing.assert_close(actual, expected, rtol=args.rtol, atol=args.atol)
            references[name] = expected
            fresh_inputs[name] = record.inputs
            errors[name] = (actual - expected).abs().max().item()
        report["fresh_max_absolute_errors"] = errors
        report["native_input_sensitivity"] = {
            name: (value - references["held_out"]).abs().max().item()
            for name, value in references.items()
            if name != "held_out"
        }
        torch.save(fresh_inputs, output_dir / "fresh_inputs.pt")
        torch.save(references, output_dir / "fresh_native_actions.pt")
        report["relocated_policy_free_replay"] = relocated_replay(
            bundle, output_dir, args.rtol, args.atol, source_policy=source_host.policy
        )
        save("fresh_replay_passed")
        serving, features = serving_contract(config, descriptor)
        artifact_host = host_runner(exported.as_policy(serving), features, descriptor)

        # A callable with explicit tolerances keeps the same shared-observation check at every native refill.
        def shadow(inputs, expected):
            actual = exported.run(inputs)["action_chunk"].cpu()
            torch.testing.assert_close(actual, expected, rtol=args.rtol, atol=args.atol)

        report["native_episodes"], report["exported_episodes"] = [], []
        for seed in range(args.n_episodes):
            for label, host in (("native", source_host), ("exported", artifact_host)):
                episode = play_episode(
                    host,
                    config,
                    args.suite,
                    args.task_id,
                    seed,
                    output_dir / f"{label}-{seed}.mp4",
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
    """Parse arguments and run pi0.5 qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", default=CHECKPOINT)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--tokenizer-revision", default=TOKENIZER_REVISION)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pi05-simulation"))
    parser.add_argument("--bundle-path", type=Path)
    parser.add_argument("--backend", default="pt2", choices=("onnx", "pt2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--n-episodes", type=int, default=2)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    if len(args.revision) != 40 or any(char not in "0123456789abcdef" for char in args.revision):
        parser.error("--revision must be a full immutable Hub commit SHA")
    if args.n_episodes < 1:
        parser.error("--n-episodes must be at least one complete native/exported episode pair")
    qualify(args)


if __name__ == "__main__":
    main()
