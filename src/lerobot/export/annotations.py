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

"""Deferred metadata for external pipeline ports, using LEAPP's semantic vocabulary."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from keyword import iskeyword
from typing import TYPE_CHECKING, Any, Literal

from lerobot.utils.import_utils import require_package

if TYPE_CHECKING:
    from leapp import TensorSemantics

type SemanticFields = Mapping[str, Any]
type SemanticDeclaration = SemanticFields | Callable[[Any], SemanticFields]


def export_semantics[F: Callable[..., Any]](
    *,
    inputs: Mapping[str, SemanticDeclaration] | None = None,
    outputs: Mapping[str, SemanticDeclaration] | None = None,
) -> Callable[[F], F]:
    """Attach external-port semantics without importing LEAPP or wrapping the callable.

    Keys are the pipeline's original input/output names. Values contain LEAPP
    ``TensorSemantics`` fields, with ``axes`` expressed as dictionaries or ``None``.
    A callable value defers those fields until export and receives the actual tensor.
    Resolvers must only inspect metadata, such as its shape; they must not mutate
    values or derive a contract from the capture sample's numerical contents.
    ``name`` and ``ref`` are supplied by the exporter and must not be repeated.
    Declarations are stored on ``semantics``; ``_leapp_semantics`` remains an
    alias for integrations using the original decorator.

    For example, ``outputs={"actions": {"axes": [None, {"kind": "time",
    "period_ms": 100}, {"kind": "element", "names": ["x", "y"]}]}}``
    describes a batched action chunk without guessing its physical quantity.
    """
    metadata = {"inputs": deepcopy(dict(inputs or {})), "outputs": deepcopy(dict(outputs or {}))}

    def decorate(pipeline: F) -> F:
        pipeline.semantics = metadata  # type: ignore[attr-defined]
        pipeline._leapp_semantics = metadata  # type: ignore[attr-defined]
        return pipeline

    return decorate


def port_aliases(names: Iterable[str]) -> dict[str, str]:
    """Build aliases for legacy bundles; native LEAPP ports retain their original names."""
    aliases: dict[str, str] = {}
    external_by_alias: dict[str, str] = {}
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Pipeline port names must be nonempty strings")
        if name in aliases:
            raise ValueError(f"Duplicate pipeline port name: {name!r}")
        alias = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        if alias[0].isdigit() or iskeyword(alias) or alias == "self":
            alias = f"port_{alias}"
        if alias in external_by_alias:
            raise ValueError(
                f"Pipeline ports {external_by_alias[alias]!r} and {name!r} both map to {alias!r}; "
                "rename one external port"
            )
        aliases[name] = alias
        external_by_alias[alias] = name
    return aliases


def _declarations(pipeline: Callable[..., Any], direction: str) -> Mapping[str, SemanticDeclaration]:
    if direction not in {"inputs", "outputs"}:
        raise ValueError(f"Unknown semantic direction: {direction!r}")
    metadata = getattr(pipeline, "semantics", None)
    if metadata is None:
        metadata = getattr(pipeline, "_leapp_semantics", {})
    return metadata.get(direction, {})


def _semantic_fields(declaration: SemanticFields, direction: str) -> dict[str, Any]:
    # Descriptor construction is the optional export boundary.
    from leapp import Axis

    fields = dict(declaration)
    if fields.keys() & {"name", "ref"}:
        raise ValueError("Semantic fields must not override the external port's name or value")
    if fields.get("axes") is not None:
        axes = []
        for axis in fields["axes"]:
            if isinstance(axis, Mapping):
                axis_fields = dict(axis)
                if isinstance(axis_fields.get("size"), list):
                    axis_fields["size"] = tuple(axis_fields["size"])
                axis = Axis(**axis_fields)
            axes.append(axis)
        fields["axes"] = axes
    if direction == "outputs" and fields.get("is_setpoint"):
        raise ValueError("is_setpoint=True applies only to inputs")
    return fields


def semantic_descriptions(
    pipeline: Callable[..., Any],
    direction: Literal["inputs", "outputs"],
    values: Mapping[str, Any] | None = None,
) -> list[TensorSemantics]:
    """Create native, value-independent descriptors using original external names.

    Plain field declarations can be registered before tensors exist. Callable
    declarations are resolved only when their named value is available. The
    result never retains that value: shape validation belongs to LEAPP when
    the corresponding port is registered. A capture session should apply each
    imported description once, so subsequent native edits survive re-entry.
    """
    require_package("leapp", "leapp")
    from leapp import TensorSemantics

    descriptions = []
    for name, declaration in _declarations(pipeline, direction).items():
        if callable(declaration):
            if values is None or name not in values:
                continue
            declaration = declaration(values[name])
        descriptions.append(TensorSemantics(name=name, **_semantic_fields(declaration, direction)))
    return descriptions


def apply_semantics(
    pipeline: Callable[..., Any],
    node_name: str,
    *,
    directions: Iterable[Literal["inputs", "outputs"]] = ("inputs", "outputs"),
    values: Mapping[str, Any] | None = None,
) -> None:
    """Apply declarations through LEAPP's native semantic store before compilation.

    Use a single direction when supplying values for late resolvers. This helper
    performs an explicit metadata replacement; call it at first registration,
    rather than on every sample, to preserve later user metadata updates.
    """
    require_package("leapp", "leapp")
    from leapp import annotate

    descriptions = {direction: semantic_descriptions(pipeline, direction, values) for direction in directions}
    if any(descriptions.values()):
        annotate.set_semantics(node_name, **descriptions, allow_unregistered_ports=True)


def _source_feature_name(name: str, preprocessor: Any) -> str:
    for step in reversed(getattr(preprocessor, "steps", ())):
        renames = getattr(step, "rename_map", {})
        sources = [source for source, target in renames.items() if target == name]
        if len(sources) > 1:
            raise ValueError(f"Ambiguous input semantics for {name!r}: rename sources {sources}")
        if sources:
            name = sources[0]
        elif name in renames:
            raise ValueError(f"Cannot resolve raw input {name!r}: the preprocessor renames it away")
    return name


def discover_semantics(
    policy: Any,
    preprocessor: Any = None,
    features: Iterable[Any] = (),
    fps: float | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Describe known model inputs and action chunks without importing policy classes.

    PolicyFeature supplies model-facing shapes and visual roles; FeatureSpec can
    enrich vectors with their existing ordered labels. Normalized model features
    are not assigned physical quantity kinds. Image layouts remain unspecified
    because a modality alone cannot distinguish HWC from CHW. The leading batch
    dimension is never inferred to be a physical system.
    """
    if fps is not None and (isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0):
        raise ValueError("The control rate must be finite and positive")
    config = getattr(policy, "config", policy)
    known = (
        dict(features) if isinstance(features, Mapping) else {feature.name: feature for feature in features}
    )
    result: dict[str, dict[str, dict[str, Any]]] = {"inputs": {}, "outputs": {}}
    for name, feature in getattr(config, "input_features", {}).items():
        source = _source_feature_name(name, preprocessor)
        fields: dict[str, Any] = {}
        if getattr(feature, "type", None) == "VISUAL" or getattr(feature, "kind", None) == "rgb":
            fields["kind"] = "image"
        shape = tuple(getattr(feature, "shape", ()))
        names = list(getattr(known.get(source, known.get(name)), "names", ()))
        if len(shape) == 1 and names and len(names) == shape[0]:
            fields["axes"] = [None, {"kind": "element", "names": names}]
        result["inputs"][source] = fields
    outputs = getattr(config, "output_features", {})
    action_features = [
        (name, feature) for name, feature in outputs.items() if getattr(feature, "type", None) == "ACTION"
    ]
    if len(action_features) == 1:
        name, feature = action_features[0]
        shape = tuple(getattr(feature, "shape", ()))
        names = list(getattr(known.get(name), "names", ()))
        horizon = getattr(config, "chunk_size", getattr(config, "horizon", None))
        time_axis = {"kind": "time", "period_ms": 1000.0 / fps} if fps is not None and horizon else None
        axes: list[Any] = [None, time_axis, *([None] * len(shape))]
        if len(shape) == 1 and names and len(names) == shape[0]:
            axes[-1] = {"kind": "element", "names": names}
        result["outputs"]["action_chunk"] = {"axes": axes}
    return result


def resolve_semantics(
    pipeline: Callable[..., Any],
    direction: Literal["inputs", "outputs"],
    values: Mapping[str, Any],
    aliases: Mapping[str, str],
) -> list[TensorSemantics]:
    """Bind deferred metadata to actual values using released LEAPP descriptors.

    The returned homogeneous list includes unannotated values with empty semantics,
    preserving the order in ``values`` and avoiding mixed LEAPP/raw payloads.
    """
    require_package("leapp", "leapp")
    # Resolution is the optional export boundary; ordinary annotations never import LEAPP.
    from leapp import TensorSemantics

    declarations = _declarations(pipeline, direction)
    unknown = declarations.keys() - values.keys()
    if unknown:
        raise ValueError(f"Semantics refer to unknown {direction}: {sorted(unknown)}")
    semantics = []
    for name, value in values.items():
        declaration = declarations.get(name, {})
        fields = _semantic_fields(declaration(value) if callable(declaration) else declaration, direction)
        semantics.append(TensorSemantics(name=aliases[name], ref=value, **fields))
    return semantics
