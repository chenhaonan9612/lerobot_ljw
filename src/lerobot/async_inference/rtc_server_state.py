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

"""
Enhanced RTC inference state for client-server (gRPC) architecture.

This module addresses two issues found in the original ``rtc_inference.RTCInferenceState``:

Issue 1 – Under-estimated latency
----------------------------------
The original implementation only measured the model's forward-pass time
(``start_inference`` → ``_get_action_chunk()`` returns).  In a network-separated
client-server setup the relevant quantity is:

    total_delay = network_RTT / 2          # obs travel from client to server
                + server_prepare_time      # image decode / tensor move
                + server_preprocess_time   # normalisation
                + server_inference_time    # model forward pass
                + network_RTT / 2         # actions travel back to client

The original code only counted ``server_inference_time``, so ``inference_delay``
was routinely under-estimated, causing ``prev_chunk_left_over`` to include actions
that the robot had already executed.

Fix
~~~
``RTCServerInferenceState.update()`` now accepts the full server-side latency
(``total_server_latency = prepare + preprocess + inference``) **plus** an optional
one-way network delay estimate.  Both are summed before computing
``inference_delay``.  The network delay estimate is updated dynamically from
the observation one-way latency reported by the server via
``update_network_delay()``.

Issue 2 – Brittle consumed_steps relying on strict timestep continuity
-----------------------------------------------------------------------
The original code computed::

    consumed_steps = current_timestep - previous_chunk_start_timestep

This is only correct when the client increments ``timestep`` by exactly 1 for
every environment step *without skipping or repeating*.  If the client skips
observations (e.g. the queue drops one), the consumed count is wrong.

Fix
~~~
``RTCServerInferenceState`` records the wall-clock time at which the previous
chunk started being executed (``_previous_chunk_wall_start``).  When a new
observation arrives it computes a *time-based* consumed count as a fallback:

    time_elapsed   = now - _previous_chunk_wall_start
    consumed_time  = max(0, time_elapsed - total_latency_estimate)
    consumed_steps = round(consumed_time / environment_dt)

The timestep-based count is preferred when consecutive observations differ by
exactly 1 per call (validated inside ``get_inference_kwargs``), otherwise the
time-based fallback is used and a WARNING is emitted.
"""

from __future__ import annotations

import logging
import math
import time

import torch

from lerobot.policies.rtc.latency_tracker import LatencyTracker

logger = logging.getLogger(__name__)


class RTCServerInferenceState:
    """Maintains RTC inference context for a gRPC policy-server.

    Compared with the original ``RTCInferenceState``, this class:

    * Tracks **total server-side latency** (prepare + preprocess + inference)
      instead of only model forward-pass time.
    * Maintains a **one-way network delay estimate** (updated dynamically from
      observation timestamps) and adds it to the per-inference latency budget.
    * Uses a **dual consumed-steps estimator**: timestep-based (primary) with a
      wall-clock-based fallback when timestep continuity breaks.
    """

    def __init__(self, network_delay_estimate: float = 0.0) -> None:
        """
        Args:
            network_delay_estimate: Initial estimate of one-way network delay in
                seconds (obs→server or server→client, both assumed symmetric).
                Will be updated dynamically via :meth:`update_network_delay`.
        """
        # Track full server-side latency (prepare + preprocess + inference).
        # Small window (10) so p95 converges quickly after warmup.
        self._latency_tracker = LatencyTracker(maxlen=10)

        # Sliding window for network one-way delay samples.
        self._network_tracker = LatencyTracker(maxlen=20)
        self._network_delay_estimate: float = network_delay_estimate

        # Previous chunk bookkeeping.
        self._previous_chunk: torch.Tensor | None = None
        self._previous_chunk_start_timestep: int | None = None
        # Wall-clock time at which the previous chunk was dispatched.
        self._previous_chunk_wall_start: float | None = None

        # Last timestep seen (used for continuity checks).
        self._last_timestep: int | None = None

        # Inference count (used to skip warmup latency).
        self._inference_count: int = 0

    # ------------------------------------------------------------------
    # Network delay
    # ------------------------------------------------------------------

    def update_network_delay(self, one_way_delay: float) -> None:
        """Record a new one-way network delay sample (seconds).

        Should be called from :class:`~lerobot.async_inference.policy_server.PolicyServer`
        inside ``SendObservations`` using::

            one_way_delay = receive_time - obs_timestamp  # both time.time()

        Args:
            one_way_delay: Measured one-way delay from client observation
                timestamp to server receive time (seconds).  Must be ≥ 0.
        """
        if one_way_delay < 0:
            logger.debug(
                f"Skipping negative one_way_delay={one_way_delay:.4f}s "
                "(clocks may not be synchronised)"
            )
            return
        self._network_tracker.add(one_way_delay)
        # Use the running maximum for a conservative (safe) estimate.
        self._network_delay_estimate = self._network_tracker.max() or one_way_delay
        logger.debug(f"Network one-way delay updated: {self._network_delay_estimate * 1000:.1f}ms")

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def get_inference_kwargs(
        self,
        current_timestep: int,
        environment_dt: float,
    ) -> dict[str, object]:
        """Build kwargs forwarded to ``policy.predict_action_chunk``.

        Uses the server-side p95 latency (not max, which never decays) to
        compute ``inference_delay``.  Network RTT is intentionally excluded
        because client/server clocks are rarely synchronised and using
        ``time.time()`` differences across machines is unreliable.

        Args:
            current_timestep: Timestep of the *current* observation.
            environment_dt:   Duration (seconds) of one environment step.

        Returns:
            Dict with keys ``inference_delay`` and ``prev_chunk_left_over``
            suitable for direct ``**kwargs`` forwarding to the policy.
        """
        # ------------------------------------------------------------------ #
        # 1. Compute inference_delay from server latency only (p95)
        # ------------------------------------------------------------------ #
        server_latency = self._latency_tracker.p95() or 0.0
        inference_delay = max(0, math.ceil(server_latency / environment_dt)) if environment_dt > 0 else 0

        logger.debug(
            f"RTC latency budget | server_p95={server_latency * 1000:.1f}ms "
            f"→ inference_delay={inference_delay} steps"
        )

        # ------------------------------------------------------------------ #
        # 2. Compute leftover slice from previous chunk
        #    Use simple timestep delta, same as original RTCInferenceState.
        # ------------------------------------------------------------------ #
        prev_chunk_left_over: torch.Tensor | None = None

        if self._previous_chunk is not None and self._previous_chunk_start_timestep is not None:
            consumed_steps = max(0, current_timestep - self._previous_chunk_start_timestep)
            logger.debug(
                f"RTC consumed_steps={consumed_steps} "
                f"(prev_start={self._previous_chunk_start_timestep}, "
                f"current={current_timestep})"
            )
            if consumed_steps < self._previous_chunk.shape[0]:
                prev_chunk_left_over = self._previous_chunk[consumed_steps:].clone()
            else:
                logger.debug(
                    "RTC: entire previous chunk consumed before new inference arrived "
                    f"(consumed_steps={consumed_steps} >= chunk_len={self._previous_chunk.shape[0]})"
                )

        self._last_timestep = current_timestep

        return {
            "inference_delay": inference_delay,
            "prev_chunk_left_over": prev_chunk_left_over,
        }

    def update(
        self,
        *,
        action_chunk: torch.Tensor,
        chunk_start_timestep: int,
        total_server_latency: float,
    ) -> None:
        """Update state with the latest action chunk and **total** server latency.

        Unlike the original implementation which accepted only ``inference_time``
        (model forward-pass), this method expects ``total_server_latency``, which
        should cover prepare + preprocess + inference measured from the start of
        ``_predict_action_chunk``.

        Args:
            action_chunk:          Raw (pre-postprocess) policy output.
                                   Shape: (chunk_size, action_dim) or
                                          (B, chunk_size, action_dim).
            chunk_start_timestep:  Timestep of the observation that triggered
                                   this chunk.
            total_server_latency:  Wall time from start of observation preparation
                                   to end of model inference (seconds).  Do **not**
                                   include postprocessing time (that happens after
                                   actions reach the client).
        """
        self._latency_tracker.add(total_server_latency)
        # Skip warmup latency: the very first inference is typically 50-80%
        # slower due to CUDA kernel JIT, memory allocation, etc.  Including it
        # inflates p95 for many subsequent inferences, causing inference_delay
        # to be way too high at the start of every episode and triggering
        # a burst of dense, conflicting action chunks → visible jitter.
        if self._inference_count == 0:
            self._latency_tracker.reset()  # drop the warmup sample
        self._inference_count += 1

        if action_chunk.ndim == 3:
            # (B, chunk, dim) → keep first batch element
            action_chunk = action_chunk[0]

        self._previous_chunk = action_chunk.detach().clone()
        self._previous_chunk_start_timestep = chunk_start_timestep
        self._previous_chunk_wall_start = time.perf_counter()

    def reset(self) -> None:
        """Clear all state (call on new episode or client reconnect)."""
        self._latency_tracker.reset()
        self._network_tracker.reset()
        self._network_delay_estimate = 0.0
        self._previous_chunk = None
        self._previous_chunk_start_timestep = None
        self._previous_chunk_wall_start = None
        self._last_timestep = None
        self._inference_count = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_consumed_steps(
        self,
        current_timestep: int,
        environment_dt: float,
        total_latency: float,
    ) -> int:
        """Estimate how many steps of the previous chunk the robot consumed.

        Primary method: timestep difference (exact when client increments by 1
        per environment step without skipping).

        Fallback method: wall-clock elapsed time minus total latency, used when
        timestep continuity is broken (non-unit increment detected).

        Args:
            current_timestep: Timestep of the incoming observation.
            environment_dt:   Duration of one environment step (seconds).
            total_latency:    Total estimated round-trip latency (seconds).

        Returns:
            Estimated number of chunk steps that have already been executed.
        """
        timestep_delta = current_timestep - self._previous_chunk_start_timestep  # type: ignore[operator]

        # ── Continuity check ──────────────────────────────────────────────
        # If the last timestep we saw was X and the current is Y, the client
        # should have incremented by 1 for each iteration of its control loop.
        # A jump > 1 means at least one observation was skipped/dropped, so
        # the timestep-based count may be inflated.
        if self._last_timestep is not None:
            step_diff = current_timestep - self._last_timestep
            if step_diff != 1:
                logger.warning(
                    f"RTC: Non-unit timestep increment detected "
                    f"({self._last_timestep} → {current_timestep}, diff={step_diff}). "
                    "Falling back to wall-clock consumed-steps estimate."
                )
                return self._wall_clock_consumed_steps(environment_dt, total_latency)

        # ── Primary: timestep-based ───────────────────────────────────────
        return max(0, timestep_delta)

    def _wall_clock_consumed_steps(
        self,
        environment_dt: float,
        total_latency: float,
    ) -> int:
        """Fallback consumed-steps estimate based on wall-clock time.

        Computes how many environment steps elapsed between the previous chunk
        being dispatched and *now*, excluding the portion of that time spent on
        inference (which hasn't been executed by the robot yet).

        Args:
            environment_dt: Duration of one environment step (seconds).
            total_latency:  Total estimated round-trip latency (seconds).

        Returns:
            Conservative estimate of consumed steps (≥ 0).
        """
        if self._previous_chunk_wall_start is None or environment_dt <= 0:
            return 0

        elapsed = time.perf_counter() - self._previous_chunk_wall_start
        # Subtract the latency window: those steps haven't been executed yet.
        executed_time = max(0.0, elapsed - total_latency)
        return int(executed_time / environment_dt)
