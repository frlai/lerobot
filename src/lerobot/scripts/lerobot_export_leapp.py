#!/usr/bin/env python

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

"""Export a checkpoint's model-owned processors, chunk inference, and predictions."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from lerobot.configs import parser
from lerobot.envs import EnvConfig, PushtEnvConfig, make_task_env
from lerobot.export.act import DEFAULT_ACT_CHECKPOINT, DEFAULT_ACT_REVISION
from lerobot.export.component import load_policy_runner
from lerobot.export.exporter import discover_component, export_pipeline
from lerobot.inference import ObservationSnapshot
from lerobot.utils.utils import init_logging


@dataclass
class LeappExportConfig:
    """Checkpoint export settings and a source of canonical model input examples."""

    checkpoint_path: str = DEFAULT_ACT_CHECKPOINT
    revision: str | None = None
    output_dir: Path = Path("outputs/export/model")
    samples_path: Path | None = None
    env: EnvConfig = field(default_factory=PushtEnvConfig)
    device: str = "cpu"
    fps: float | None = None
    backend: str = "onnx"
    rtol: float = 1e-4
    atol: float = 1e-4
    discover_only: bool = False
    iterations: int = 5

    def __post_init__(self) -> None:
        """Pin the example checkpoint without applying its revision to other models."""
        if self.revision is None and self.checkpoint_path == DEFAULT_ACT_CHECKPOINT:
            self.revision = DEFAULT_ACT_REVISION


def load_samples(path: Path) -> list[dict[str, Any]]:
    """Read safe NPZ examples with one leading sample dimension per external key.

    Numeric arrays contain native observation values, including HWC uint8
    images. Unicode/string arrays become ordinary Python strings/lists; object
    arrays and pickled values are never loaded.
    """
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if not arrays or any(value.ndim == 0 for value in arrays.values()):
        raise ValueError("Sample NPZ must contain arrays with a leading sample dimension")
    lengths = {len(value) for value in arrays.values()}
    if len(lengths) != 1 or next(iter(lengths)) == 0:
        raise ValueError("Sample NPZ arrays must have the same nonzero number of examples")
    return [
        {
            name: (
                np.char.decode(values[index], "utf-8") if values.dtype.kind == "S" else values[index]
            ).tolist()
            if values.dtype.kind in "US"
            else torch.from_numpy(np.array(values[index], copy=True))
            for name, values in arrays.items()
        }
        for index in range(next(iter(lengths)))
    ]


@parser.wrap()
def export_main(cfg: LeappExportConfig) -> Path:
    """Export the model component or write its input/output/state discovery template."""
    fps = cfg.fps if cfg.samples_path is not None else cfg.env.fps
    if fps is None:
        raise ValueError("An explicit control rate is required; supply --fps for observation samples")
    if cfg.samples_path is not None:
        runner = load_policy_runner(cfg.checkpoint_path, cfg.revision, device=cfg.device, fps=fps)
        samples = []
        for index, batch in enumerate(load_samples(cfg.samples_path)):
            task = batch.get("task", "")
            if isinstance(task, list):
                if len(task) != 1:
                    raise ValueError("The native runner requires one task per observation")
                task = task[0]
            features = {
                feature.name: np.asarray(batch[feature.name]) for feature in runner.capabilities.features
            }
            samples.append(ObservationSnapshot(features, index / fps, task))
    else:
        if not isinstance(cfg.env, PushtEnvConfig):
            raise ValueError(
                "Environment sampling currently qualifies PushT; supply --samples_path for other inputs"
            )
        env = make_task_env(cfg.env, n_envs=1)
        try:
            runner = load_policy_runner(
                cfg.checkpoint_path,
                cfg.revision,
                device=cfg.device,
                fps=fps,
                features=env.descriptor.features,
                action_feature=env.descriptor.action_feature,
                robot_type=env.descriptor.robot_type,
                descriptor=env.descriptor,
            )
            samples = []
            for seed in range(cfg.iterations):
                raw, _ = env.reset(seed=seed)
                features = {feature.name: raw[feature.name][0] for feature in env.descriptor.features}
                samples.append(ObservationSnapshot(features, seed / fps, env.latest.task[0]))
        finally:
            env.close()
    if cfg.discover_only:
        report = discover_component(runner.predict, samples)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        template = cfg.output_dir / "template.json"
        template.write_text(json.dumps(report, indent=2) + "\n")
        return template
    return export_pipeline(
        runner.predict,
        samples,
        cfg.output_dir,
        backend=cfg.backend,
        rtol=cfg.rtol,
        atol=cfg.atol,
        iterations=cfg.iterations,
    )


def main() -> None:
    """Run the command-line entry point."""
    init_logging()
    # parser.wrap supplies the configuration when the entry point has no arguments.
    cast(Callable[[], Path], export_main)()


if __name__ == "__main__":
    main()
