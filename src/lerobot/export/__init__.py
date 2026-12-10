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

"""Optional model-component export. Annotation and state declarations are import-light."""

from typing import TYPE_CHECKING

from .annotations import export_boundary, export_semantics
from .state import StateBinding

if TYPE_CHECKING:
    from .exporter import export_pipeline

__all__ = ["StateBinding", "export_boundary", "export_pipeline", "export_semantics"]


def __getattr__(name: str):
    if name == "export_pipeline":
        from .exporter import export_pipeline

        return export_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
