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

"""Qualify the complete pi0.5 model component on a real, fine-tuned LIBERO checkpoint.

The exported boundary receives canonical images/state, raw language, and explicit
sampled diffusion noise. Saved native processors remain inside that boundary.
LeRobot's PolicyRunner and ActionQueue own observation preparation and playback.
Use --collect-only to verify simulation without downloading a gated tokenizer.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_task_env
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.export.annotations import discover_semantics
from lerobot.export.component import ModelComponent, load_model_component
from lerobot.export.exporter import export_pipeline
from lerobot.export.runtime import LeappRunner, make_identity_processors
from lerobot.export.values import clone_values
from lerobot.inference import FeatureSpec, ObservationSnapshot, PolicyRunner
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import TokenizerProcessorStep
from lerobot.utils.io_utils import write_video

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"
REVISION = "7152f13e34c6c115d808aea0e5d08aca74eac14b"
TOKENIZER_REVISION = "35e4f46485b4d07967e7e9935bc3786aad50687c"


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


def make_noise(config: Any, seed: int) -> torch.Tensor:
    """Sample explicit host-owned noise; never freeze a capture-time random draw."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((1, config.chunk_size, config.max_action_dim), generator=generator)


def model_inputs(raw: dict[str, np.ndarray], task: str, noise: torch.Tensor) -> dict[str, Any]:
    """Apply the ordinary LeRobot observation component, retaining raw task language."""
    return {**prepare_canonical_observation(raw), "task": [task], "noise": noise.clone()}


def collect_samples(config: Any, suite: str, task_id: int, count: int = 5):
    """Collect actual simulator observations before any source tokenizer/model is needed."""
    env = make_libero_env(suite, task_id)
    try:
        samples = []
        for index in range(count):
            raw, _ = env.reset(seed=index)
            samples.append(model_inputs(raw, env.latest.task[0], make_noise(config, 1000 + index)))
        return samples, env.descriptor
    finally:
        env.close()


def fresh_cases(sample: dict[str, Any], config: Any) -> dict[str, dict[str, Any]]:
    """Independently vary prompt, physical state, camera values, and diffusion noise."""
    cases = {name: clone_values(sample) for name in ("held_out", "prompt", "state", "image", "noise")}
    for value in cases.values():
        value["noise"] = make_noise(config, 2000)
    cases["prompt"]["task"] = [sample["task"][0] + ". Move carefully."]
    cases["state"]["observation.state"][:, :3] += 0.01
    camera = next(key for key in sample if key.startswith("observation.images."))
    cases["image"][camera] = cases["image"][camera] * 0.9
    cases["noise"]["noise"] = make_noise(config, 2001)
    for index, scale in enumerate((0.6, 0.7, 0.8, 0.85, 0.95)):
        for field in ("state", "image", "noise"):
            cases[f"{field}_{index}"] = clone_values(cases["held_out"])
        cases[f"state_{index}"]["observation.state"][:, :3] += 0.02 + index * 0.01
        cases[f"image_{index}"][camera] *= scale
        cases[f"noise_{index}"]["noise"] = make_noise(config, 2002 + index)
    return cases


class NativeComponentPolicy(PreTrainedPolicy):
    """Adapt native decoded component output to the same host contract as an artifact."""

    config_class = PreTrainedConfig
    name = "pi05_component_qualification"

    def __init__(self, component: ModelComponent, config: PreTrainedConfig):
        super().__init__(config)
        self.component = component

    def chunk_inference_spec(self):
        return self.component.chunk_spec

    def predict_action_chunk(self, batch, **kwargs):
        keys = set(self.component.policy.config.input_features) | {"task", "noise"}
        inputs = {key: value for key, value in batch.items() if key in keys}
        return self.component(inputs)["action_chunk"]

    def reset(self):
        self.component.reset()

    def select_action(self, batch, **kwargs):
        raise RuntimeError("Qualification playback belongs to the native ActionQueue.")

    def get_optim_params(self):
        raise RuntimeError("Qualification performs inference only.")

    def forward(self, batch):
        raise RuntimeError("Qualification performs inference only.")


def serving_contract(config, descriptor):
    """Keep internal empty-camera padding in the source model, outside the serving schema."""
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
    return PolicyRunner(
        policy,
        *make_identity_processors(),
        action_interval=1 / descriptor.fps,
        features=features,
        action_feature=descriptor.action_feature,
        robot_type=descriptor.robot_type,
    )


def play_episode(host, config, suite, task_id, seed, video_path, *, shadow=None):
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
                noise = make_noise(config, noise_seed)
                snapshot = ObservationSnapshot(
                    {**{key: value[0] for key, value in raw.items()}, "noise": noise[0].numpy()},
                    capture_time=time.monotonic(),
                    task=env.latest.task[0],
                    observation_id=f"{seed}/{step}",
                )
                prediction = host.predict(snapshot)
                if shadow is not None:
                    shadow(model_inputs(raw, snapshot.task, noise), prediction.canonical_actions)
                    comparisons += 1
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
        "noise_owner": "host explicit seeded float32 tensors",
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
        samples, descriptor = collect_samples(config, args.suite, args.task_id)
        torch.save(samples, output_dir / "capture_inputs.pt")
        report.update(capture_samples=len(samples), raw_instruction=samples[0]["task"][0])
        save("collected")
        if args.collect_only:
            return report
        component = load_model_component(
            args.checkpoint_path, args.revision, device=args.device, fps=descriptor.fps
        )
        component.semantics = discover_semantics(
            component.policy,
            component.preprocessor,
            features=(*descriptor.features, descriptor.action_feature),
            fps=descriptor.fps,
        )
        # The saved checkpoint names a Hub tokenizer without a revision. Pin its
        # original native implementation independently of the model weights.
        from transformers import AutoTokenizer

        for step in component.preprocessor.steps:
            if isinstance(step, TokenizerProcessorStep):
                step.input_tokenizer = AutoTokenizer.from_pretrained(
                    step.tokenizer_name, revision=args.tokenizer_revision
                )
        report["tokenizers"] = [
            {
                "source": step.tokenizer_name,
                "revision": args.tokenizer_revision,
            }
            for step in component.preprocessor.steps
            if hasattr(step, "input_tokenizer")
        ]
        if component.export_config.get("inference_inputs") != {"noise": "noise"}:
            raise ValueError("pi0.5 qualification requires an explicit exported noise input binding.")
        native = [component(clone_values(sample))["action_chunk"].cpu() for sample in samples]
        prepared = component.preprocessor({key: value for key, value in samples[0].items() if key != "noise"})
        raw_chunk = component.policy.predict_action_chunk(prepared, noise=samples[0]["noise"])
        per_action = torch.stack(
            [component.postprocessor(raw_chunk[:, index]) for index in range(raw_chunk.shape[1])], dim=1
        )
        torch.testing.assert_close(component.postprocessor(raw_chunk), per_action, rtol=0, atol=0)
        report["chunk_postprocessing_parity"] = True
        torch.save(native, output_dir / "native_capture_actions.pt")
        report["denoising_steps"] = config.num_inference_steps
        save("native_baseline")
        bundle = args.bundle_path or export_pipeline(
            component, samples, output_dir / "export", backend=args.backend, rtol=args.rtol, atol=args.atol
        )
        exported = LeappRunner(bundle)
        if not {"task[0]", "noise", "observation.state"} <= set(exported.input_ports):
            raise ValueError("The artifact must expose live raw language, state, and diffusion noise.")
        report["bundle"] = str(bundle)
        save("exported")
        cases = fresh_cases(samples[0], config)
        errors, references = {}, {}
        for name, sample in cases.items():
            expected = component(clone_values(sample))["action_chunk"].cpu()
            actual = exported.predict_action_chunk(clone_values(sample)).cpu()
            torch.testing.assert_close(actual, expected, rtol=args.rtol, atol=args.atol)
            references[name] = expected
            errors[name] = (actual - expected).abs().max().item()
        report["fresh_max_absolute_errors"] = errors
        report["native_input_sensitivity"] = {
            name: (value - references["held_out"]).abs().max().item()
            for name, value in references.items()
            if name != "held_out"
        }
        torch.save(cases, output_dir / "fresh_inputs.pt")
        torch.save(references, output_dir / "fresh_native_actions.pt")
        save("fresh_replay_passed")
        serving, features = serving_contract(config, descriptor)
        source_host = host_runner(NativeComponentPolicy(component, serving), features, descriptor)
        artifact_host = host_runner(exported.as_policy(serving), features, descriptor)

        # A callable with explicit tolerances keeps the same shared-observation check at every native refill.
        def shadow(inputs, expected):
            actual = exported.predict_action_chunk(inputs).cpu()[0, : len(expected)]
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
    parser.add_argument("--n-episodes", type=int, default=1)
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
