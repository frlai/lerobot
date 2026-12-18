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

"""Retain partial simulator video without hiding the original rollout failure."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("leapp")

from reproduction import qualify_pi05


@pytest.mark.parametrize("encoding_fails", [False, True])
def test_rollout_failure_keeps_partial_frames_and_original_error(tmp_path, monkeypatch, encoding_fails):
    """Preserve partial rollout frames and the original exception on failure."""
    raw = {"observation.images.image": np.zeros((1, 4, 4, 3), dtype=np.uint8)}

    class Environment:
        descriptor = SimpleNamespace(fps=10, max_episode_steps=3)
        latest = SimpleNamespace(task=["pick cup"])
        steps = 0
        closed = False

        def reset(self, seed):
            return raw, {}

        def step(self, action):
            self.steps += 1
            if self.steps == 2:
                raise RuntimeError("intentional simulation failure")
            return raw, np.zeros(1), np.array([False]), np.array([False]), {"is_success": np.array([False])}

        def close(self):
            self.closed = True

    environment = Environment()
    host = SimpleNamespace(
        reset=lambda: None, predict=lambda snapshot: SimpleNamespace(canonical_actions=torch.zeros(1, 2))
    )
    videos = []

    def write_video(path, frames, fps):
        videos.append((path, len(frames), fps))
        if encoding_fails:
            raise RuntimeError("intentional encoding failure")

    monkeypatch.setattr(qualify_pi05, "make_libero_env", lambda *args: environment)
    monkeypatch.setattr(qualify_pi05, "write_video", write_video)
    with pytest.raises(RuntimeError, match="intentional simulation failure") as raised:
        qualify_pi05.play_episode(
            host, SimpleNamespace(chunk_size=1, max_action_dim=2), "suite", 0, 0, tmp_path / "native-0.mp4"
        )
    assert environment.closed
    assert videos == [(tmp_path / "native-0-diagnostic.mp4", 2, 10)]
    if encoding_fails:
        assert any("encoding failure" in note for note in raised.value.__notes__)
