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
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.export.act import DEFAULT_ACT_CHECKPOINT, DEFAULT_ACT_REVISION
from lerobot.export.annotations import discover_semantics
from lerobot.export.component import load_model_component
from lerobot.export.exporter import discover_component, export_pipeline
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

    def __post_init__(self) -> None:
        """Pin the example checkpoint without applying its revision to other models."""
        if self.revision is None and self.checkpoint_path == DEFAULT_ACT_CHECKPOINT:
            self.revision = DEFAULT_ACT_REVISION


def load_samples(path: Path) -> list[dict[str, Any]]:
    """Read safe NPZ examples with one leading sample dimension per external key.

    Numeric arrays contain canonical model-facing values, including float BCHW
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
    component = load_model_component(cfg.checkpoint_path, cfg.revision, device=cfg.device, fps=fps)
    if cfg.samples_path is not None:
        samples = load_samples(cfg.samples_path)
    else:
        if not isinstance(cfg.env, PushtEnvConfig):
            raise ValueError(
                "Environment sampling currently qualifies PushT; supply --samples_path for other inputs"
            )
        env = make_task_env(cfg.env, n_envs=1)
        try:
            # Observation preparation remains LeRobot-owned, outside the exported model component.
            samples = [prepare_canonical_observation(env.reset(seed=seed)[0]) for seed in range(5)]
            component.semantics = discover_semantics(
                component.policy,
                component.preprocessor,
                features=(*env.descriptor.features, env.descriptor.action_feature),
                fps=fps,
            )
            component.provenance["environment_semantics"] = env.descriptor.semantics
        finally:
            env.close()
    if cfg.discover_only:
        report = discover_component(component, samples)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        template = cfg.output_dir / "template.json"
        template.write_text(json.dumps(report, indent=2) + "\n")
        return template
    return export_pipeline(
        component, samples, cfg.output_dir, backend=cfg.backend, rtol=cfg.rtol, atol=cfg.atol
    )


def main() -> None:
    """Run the command-line entry point."""
    init_logging()
    # parser.wrap supplies the configuration when the entry point has no arguments.
    cast(Callable[[], Path], export_main)()


if __name__ == "__main__":
    main()
