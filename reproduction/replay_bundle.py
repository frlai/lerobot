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

"""Relocate and replay a bundle in a fresh process without source policy/tokenizer imports."""

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
import time
from pathlib import Path


def main():
    """Replay a relocated bundle with source policy imports blocked."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "captures", "references", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    relocated = args.output_dir.resolve() / "bundle"
    shutil.copytree(args.bundle.resolve().parent, relocated)
    bundle = relocated / args.bundle.name
    blocked = ("leapp", "lerobot.policies", "lerobot.processor", "transformers", "tokenizers")
    for prefix in blocked:
        if any(name == prefix or name.startswith(prefix + ".") for name in sys.modules):
            raise RuntimeError(f"Run this CLI in a fresh process; source package already loaded: {prefix}")
        sys.modules[prefix] = None
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(args.output_dir.resolve() / "empty-hf-home"),
        HF_HUB_CACHE=str(args.output_dir.resolve() / "empty-hf-home" / "hub"),
    )
    os.environ.pop("LEAPP_OPERATOR_BUILD_DIR", None)
    # Import only after blocking original implementations and disabling Hub access.
    import torch
    import yaml

    from lerobot.export.runtime import LeappRunner
    from lerobot.export.values import clone_values, flatten_values

    def assert_unchanged(value, snapshot):
        actual, _ = flatten_values(value)
        expected, _ = flatten_values(snapshot)
        assert actual.keys() == expected.keys()
        for name, leaf in actual.items():
            if isinstance(leaf, torch.Tensor):
                torch.testing.assert_close(leaf, expected[name], rtol=0, atol=0)
            else:
                assert leaf == expected[name]

    started = time.monotonic()
    description = yaml.safe_load(bundle.read_text())
    for model in description["models"].values():
        path = Path(model["parameters"]["model_path"])
        assert not path.is_absolute() and (relocated / path).is_file(), path
        assert (relocated / path).resolve().is_relative_to(relocated), path
    samples = torch.load(args.captures, map_location="cpu", weights_only=True)
    references = torch.load(args.references, map_location="cpu", weights_only=True)
    assert samples and len(samples) == len(references), "Expected equally many nonempty captures/references."
    input_snapshots = clone_values(samples)
    runner = LeappRunner(bundle, device=args.device)
    maximum_error = 0.0
    with torch.inference_mode():
        for index, (sample, reference) in enumerate(zip(samples, references, strict=True)):
            outputs = runner.run(sample)
            flat, _ = flatten_values(outputs)
            action = flat[runner.config["action_output"]].detach().cpu()
            reference = reference.detach().cpu()
            torch.testing.assert_close(action, reference, rtol=args.rtol, atol=args.atol)
            maximum_error = max(maximum_error, (action - reference).abs().max().item())
            if index == 0:
                first_output, output_snapshot = outputs, clone_values(outputs)
    runner.reset()  # Host episode boundaries may be outside inference_mode.
    assert_unchanged(samples, input_snapshots)
    assert_unchanged(first_output, output_snapshot)
    assert all(sys.modules[prefix] is None for prefix in blocked)
    result = {
        "runtime": "leapp-rt",
        "runtime_version": importlib.metadata.version("leapp-rt"),
        "device": args.device,
        "relocated_bundle": str(bundle),
        "capture_samples_replayed": len(samples),
        "max_absolute_error": maximum_error,
        "rtol": args.rtol,
        "atol": args.atol,
        "input_storage_survives_replay_and_reset": True,
        "output_storage_survives_replay_and_reset": True,
        "blocked_source_packages": list(blocked),
        "hub_offline": True,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output_dir / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
