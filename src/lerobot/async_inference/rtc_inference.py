# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

from __future__ import annotations

import math

import torch

from lerobot.policies.rtc.latency_tracker import LatencyTracker


class RTCInferenceState:
    """Maintains RTC inference context across observations.

    Keeps track of the previous unprocessed action chunk and estimates inference
    delay in environment steps from measured latency.
    """

    def __init__(self):
        self._latency_tracker = LatencyTracker()
        self._previous_chunk: torch.Tensor | None = None
        self._previous_chunk_start_timestep: int | None = None

    def get_inference_kwargs(self, current_timestep: int, environment_dt: float) -> dict[str, object]:
        """Build kwargs forwarded to policy.predict_action_chunk for RTC-enabled policies."""
        delay_seconds = self._latency_tracker.max() or 0.0
        inference_delay = max(0, math.ceil(delay_seconds / environment_dt)) if environment_dt > 0 else 0

        prev_chunk_left_over = None
        if self._previous_chunk is not None and self._previous_chunk_start_timestep is not None:
            consumed_steps = max(0, current_timestep - self._previous_chunk_start_timestep)
            if consumed_steps < self._previous_chunk.shape[0]:
                prev_chunk_left_over = self._previous_chunk[consumed_steps:].clone()

        return {
            "inference_delay": inference_delay,
            "prev_chunk_left_over": prev_chunk_left_over,
        }

    def update(self, *, action_chunk: torch.Tensor, chunk_start_timestep: int, inference_time: float) -> None:
        """Update state using the latest unprocessed action chunk and latency."""
        self._latency_tracker.add(inference_time)

        if action_chunk.ndim == 3:
            # (B, chunk, dim) -> keep first batch element
            action_chunk = action_chunk[0]

        self._previous_chunk = action_chunk.detach().clone()
        self._previous_chunk_start_timestep = chunk_start_timestep

    def reset(self) -> None:
        self._latency_tracker.reset()
        self._previous_chunk = None
        self._previous_chunk_start_timestep = None
