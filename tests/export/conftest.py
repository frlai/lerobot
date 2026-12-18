# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Use integration compatibility when a test exercises the exporter directly."""

import pytest


@pytest.fixture
def leapp_compatibility():
    pytest.importorskip("leapp")
    from lerobot.export.patches._leapp090 import compatibility_context

    with compatibility_context():
        yield
