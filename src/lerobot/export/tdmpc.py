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

"""Export TD-MPC neural calls while keeping planning and sampling in native Python."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import nn

from .exporter import export_pipeline
from .runtime import LeappRunner

if TYPE_CHECKING:
    from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
    from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCTOLD, TDMPCPolicy


class _NeuralCall:
    def __init__(self, model: "TDMPCTOLD", operation: str, maximum_rows: int):
        self.model, self.operation = model, operation
        self.export_config: dict[str, Any] = {"component": "tdmpc_network", "operation": operation}
        self.semantics: dict[str, dict[str, Any]] = {"inputs": {}, "outputs": {}}
        if operation != "encoder":
            self.semantics["inputs"] = {
                name: {"axes": [{"size": (1, maximum_rows)}, None]}
                for name in (("latent_action",) if operation in ("transition", "critics") else ("latent",))
            }

    def __call__(self, values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.operation == "encoder":
            return {"latent": self.model.encode(dict(values))}
        if self.operation in ("transition", "critics"):
            # One candidate axis avoids claiming equality between independent LEAPP axes.
            joint = values["latent_action"]
            latent, action = (
                joint[:, : self.model.config.latent_dim],
                joint[:, self.model.config.latent_dim :],
            )
        else:
            latent = values["latent"]
        if self.operation == "transition":
            next_latent, reward = self.model.latent_dynamics_and_reward(latent, action)
            return {"latent": next_latent, "reward": reward}
        if self.operation == "actor":
            return {"action": self.model.pi(latent)}
        if self.operation == "critics":
            return {"values": self.model.Qs(latent, action)}
        return {"value": self.model.V(latent)}


def export_tdmpc(
    policy: "TDMPCPolicy",
    processors: tuple[Callable, Callable],
    observations: Sequence[Mapping[str, torch.Tensor]],
    output_dir: str | Path,
    *,
    backend: str = "pt2",
    provenance: Mapping[str, Any] | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> Path:
    """Export native processors and neural calls around the unchanged MPC planner.

    Observations use canonical keys before normalization. The encoder and
    processors keep their fixed batch size; neural calls support bounded candidate
    batches up to that batch size times the configured MPC sample count. Planner
    loops, warm starts, queues, and random sampling stay native.
    """
    if policy.training or not observations:
        raise ValueError("Export requires an evaluation-mode policy and nonempty observation samples.")
    config = cast("TDMPCConfig", policy.config)
    batch = next(iter(observations[0].values())).shape[0]
    maximum_rows = max(3, batch * (config.n_gaussian_samples + config.n_pi_samples))
    action_feature = config.action_feature
    assert action_feature is not None
    action_dim = action_feature.shape[0]
    calls = {}
    with torch.no_grad():
        preprocessor, postprocessor = processors

        def preprocess(values):
            batch = preprocessor(values["raw"])
            return {key: batch[key] for key in config.input_features}

        def postprocess(values):
            return {"action": postprocessor(values["normalized_action"])}

        raw_samples = [{"raw": dict(sample)} for sample in observations]
        prepared = [preprocess(sample) for sample in raw_samples]
        action_samples = [
            {
                "normalized_action": torch.full(
                    (batch, action_dim), 0.1 * index, device=next(iter(observation.values())).device
                )
            }
            for index, observation in enumerate(prepared)
        ]
        for name, component, samples in (
            ("preprocessor", preprocess, raw_samples),
            ("postprocessor", postprocess, action_samples),
        ):
            path = export_pipeline(
                component, samples, output_dir, name=name, backend=backend, rtol=rtol, atol=atol
            )
            calls[name] = str(path.relative_to(Path(output_dir).resolve()))
        latent_samples = []
        for index, observation in enumerate(prepared):
            latent = policy.model.encode(dict(observation))[:1].expand(3, -1).clone()
            action = torch.linspace(-0.8, 0.8, 3 * action_dim, device=latent.device).reshape(3, action_dim)
            latent_samples.append(
                {"latent": latent, "latent_action": torch.cat([latent, action + index * 0.01], dim=-1)}
            )
        for operation in ("encoder", "transition", "actor", "critics", "value"):
            component = _NeuralCall(policy.model, operation, maximum_rows)
            component.export_config["provenance"] = dict(provenance or {})
            samples = prepared if operation == "encoder" else latent_samples
            path = export_pipeline(
                component, samples, output_dir, name=operation, backend=backend, rtol=rtol, atol=atol
            )
            calls[operation] = str(path.relative_to(Path(output_dir).resolve()))
    manifest = Path(output_dir) / "tdmpc.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "components": calls,
                "latent_dim": config.latent_dim,
                "action_dim": action_dim,
                "q_ensemble_size": config.q_ensemble_size,
                "maximum_candidate_rows": maximum_rows,
                "provenance": dict(provenance or {}),
                "host_owns": ["planner", "warm_start", "queues", "random_sampling"],
            },
            indent=2,
        )
        + "\n"
    )
    return manifest


class ExportedTDMPCModel(nn.Module):
    """Drop-in neural model for an existing inference-only ``TDMPCPolicy``.

    Assign ``policy.model = ExportedTDMPCModel(manifest)``. Native ``select_action``,
    ``plan``, and ``estimate_value`` then invoke these exported networks without
    changing the MPC algorithm. Stochastic actor noise and critic subsampling
    deliberately use the same host RNG operations as the original model.
    """

    def __init__(self, manifest_path: str | Path):
        """Load the five native LEAPP bundles referenced by the manifest."""
        super().__init__()
        path = Path(manifest_path)
        self.description = json.loads(path.read_text())
        if self.description.get("schema_version") != 1:
            raise ValueError("Unsupported TD-MPC neural bundle schema.")
        self.runners = {
            name: LeappRunner(path.parent / relative)
            for name, relative in self.description["components"].items()
            if name not in ("preprocessor", "postprocessor")
        }
        self.call_counts = dict.fromkeys(self.runners, 0)
        device = next(iter(self.runners["encoder"]._input_devices.values()))
        self._device_anchor = nn.Parameter(torch.empty(0, device=device), requires_grad=False)
        self.eval()

    def _run(self, operation: str, **values: torch.Tensor) -> dict[str, torch.Tensor]:
        self.call_counts[operation] += 1
        return self.runners[operation].run(values)

    def encode(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode the native planner's processed observations."""
        self.call_counts["encoder"] += 1
        return self.runners["encoder"].run(observation)["latent"]

    def latent_dynamics_and_reward(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next latent states and rewards for arbitrary candidate dimensions."""
        shape = latent.shape[:-1]
        result = self._run(
            "transition",
            latent_action=torch.cat([latent, action], dim=-1).reshape(
                -1, latent.shape[-1] + action.shape[-1]
            ),
        )
        return result["latent"].reshape(*shape, -1), result["reward"].reshape(shape)

    def latent_dynamics(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next latent states for the native actor rollout."""
        return self.latent_dynamics_and_reward(latent, action)[0]

    def pi(self, latent: torch.Tensor, std: float = 0.0) -> torch.Tensor:
        """Predict actor means and apply the native host-side Gaussian sampling."""
        action = self._run("actor", latent=latent.reshape(-1, latent.shape[-1]))["action"]
        action = action.reshape(*latent.shape[:-1], -1)
        if std > 0:
            action += torch.randn_like(action) * (torch.ones_like(action) * std)
        return action

    def V(self, latent: torch.Tensor) -> torch.Tensor:  # noqa: N802
        """Predict state values using the exported value network."""
        return self._run("value", latent=latent.reshape(-1, latent.shape[-1]))["value"].reshape(
            latent.shape[:-1]
        )

    def Qs(self, latent: torch.Tensor, action: torch.Tensor, return_min: bool = False) -> torch.Tensor:  # noqa: N802
        """Evaluate the critic ensemble with native optional random subsampling."""
        result = self._run(
            "critics",
            latent_action=torch.cat([latent, action], dim=-1).reshape(
                -1, latent.shape[-1] + action.shape[-1]
            ),
        )["values"]
        values = result.reshape(self.description["q_ensemble_size"], *latent.shape[:-1])
        if return_min:
            if len(values) > 2:
                values = values[np.random.choice(len(values), size=2)]
            return values.min(dim=0)[0]
        return values


class _ProcessorAdapter:
    def __init__(self, bundle_path: Path, *, action: bool):
        self.runner, self.action = LeappRunner(bundle_path), action
        self.call_count = 0

    def __call__(self, values):
        self.call_count += 1
        if self.action:
            return self.runner.run({"normalized_action": values})["action"]
        return self.runner.run({"raw": values})

    def reset(self):
        self.runner.reset()


def load_tdmpc_processors(manifest_path: str | Path) -> tuple[Callable, Callable]:
    """Load exported preprocessing/action decoding without original processor code."""
    path = Path(manifest_path)
    components = json.loads(path.read_text())["components"]
    return (
        _ProcessorAdapter(path.parent / components["preprocessor"], action=False),
        _ProcessorAdapter(path.parent / components["postprocessor"], action=True),
    )
