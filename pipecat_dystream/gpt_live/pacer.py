"""Two-stage output staging ring and bounded 800ms realization pacer."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Callable

import numpy as np

from .duplex_fsm import DuplexState, DuplexStateMachine
from .metrics import DuplexMetrics


SAMPLE_RATE_16K = 16_000
HOP_SAMPLES_16K = 3_200     # 200 ms @ 16 kHz (aligned to DyStream hop_ms=200)
BLOCK_SAMPLES_16K = 12_800  # 800 ms @ 16 kHz (4 hops = 1 realization block)


class RealizationBlockPacer:
    """Decouples bursty cloud speech deltas from DyStream's real-time hop clock.

    Stage 1 (Pre-Commit Staging Ring): Absorbs >1.0x cloud bursts without ever
    dropping valid speech mid-sentence; cancellable in O(1) on barge-in.
    Stage 2 (Committed Avatar Horizon): Feeds 200ms hops to RealtimeMSEEngine
    only while unconsumed engine audio stays within commit_horizon_ms (<=800ms).
    """

    def __init__(
        self,
        engine,
        fsm: DuplexStateMachine,
        metrics: DuplexMetrics,
        log: Callable[[str], None],
        *,
        commit_horizon_ms: int = 600,
        max_total_inflight_ms: int = 1000,
        realization_block_ms: int = 800,
        start_cushion_ms: int = 320,
        conceal_wait_sec: float = 0.17,
        max_staging_sec: float = 12.0,
        tick_sec: float = 0.03,
    ):
        self._engine = engine
        self._fsm = fsm
        self._metrics = metrics
        self._log = log
        self._commit_horizon_ms = max(200, int(commit_horizon_ms))
        self._max_total_inflight_ms = max(self._commit_horizon_ms, int(max_total_inflight_ms))
        self._block_samples = max(HOP_SAMPLES_16K, int(round(realization_block_ms * SAMPLE_RATE_16K / 1000.0)))
        self._start_cushion_samples = max(
            HOP_SAMPLES_16K, int(round(start_cushion_ms * SAMPLE_RATE_16K / 1000.0))
        )
        self._conceal_wait_sec = float(conceal_wait_sec)
        self._max_staging_samples = int(round(max_staging_sec * SAMPLE_RATE_16K))
        self._tick_sec = float(tick_sec)

        self._staging: deque[np.ndarray] = deque()
        self._head_offset = 0
        self._staging_samples = 0
        self._generation = 0
        self._turn_open = False
        self._speech_ended = False
        self._block_id = 0
        self._block_committed_samples = 0
        self._turn_committed_samples = 0
        self._last_commit_at = 0.0
        self._need_fade_in = False
        self._closed = False
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def staging_ms(self) -> float:
        return self._staging_samples * 1000.0 / SAMPLE_RATE_16K

    @property
    def turn_open(self) -> bool:
        return self._turn_open

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._closed = False
        self._task = asyncio.create_task(self.run_loop(), name="gpt-live-realization-pacer")

    async def close(self) -> None:
        self._closed = True
        self._wake.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    def push_voiced(self, audio_16k: np.ndarray, generation: int) -> None:
        if generation != self._generation or audio_16k.size == 0:
            return
        chunk = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if self._staging_samples + chunk.size > self._max_staging_samples:
            overflow = (self._staging_samples + chunk.size) - self._max_staging_samples
            self._pop_samples(min(overflow, self._staging_samples))
        self._staging.append(chunk)
        self._staging_samples += int(chunk.size)
        self._speech_ended = False
        self._metrics.set_gauge("staging_depth_ms", self.staging_ms)
        self._wake.set()

    def mark_speech_ended(self, generation: int) -> None:
        if generation != self._generation:
            return
        self._speech_ended = True
        self._wake.set()

    def abort_and_flush(self) -> int:
        """Immediately cancel uncommitted staged speech and fast-fade engine."""
        self._generation += 1
        dropped_samples = self._staging_samples
        self._staging.clear()
        self._head_offset = 0
        self._staging_samples = 0
        self._speech_ended = False
        self._need_fade_in = False
        self._block_committed_samples = 0
        self._metrics.set_gauge("staging_depth_ms", 0.0)
        if self._turn_open:
            self._engine.interrupt_assistant()
            clear_pipes = getattr(self._engine, "clear_client_pipe_backlogs", None)
            if callable(clear_pipes):
                clear_pipes()
            self._turn_open = False
        self._wake.set()
        return dropped_samples

    def _pop_samples(self, count: int) -> np.ndarray:
        need = min(int(count), self._staging_samples)
        if need <= 0:
            return np.zeros(0, dtype=np.float32)
        pieces: list[np.ndarray] = []
        remaining = need
        while remaining > 0 and self._staging:
            head = self._staging[0]
            avail = head.size - self._head_offset
            take = min(remaining, avail)
            pieces.append(head[self._head_offset : self._head_offset + take])
            self._head_offset += take
            remaining -= take
            if self._head_offset >= head.size:
                self._staging.popleft()
                self._head_offset = 0
        self._staging_samples -= need
        self._metrics.set_gauge("staging_depth_ms", self.staging_ms)
        if len(pieces) == 1:
            return pieces[0].copy()
        return np.concatenate(pieces)

    def _engine_waterline_ms(self) -> tuple[float, float]:
        snap_fn = getattr(self._engine, "queued_audio_snapshot", None)
        if callable(snap_fn):
            snap = snap_fn()
            speaker_ms = float(snap.get("speaker_samples", 0)) * 1000.0 / SAMPLE_RATE_16K
            audio_q_ms = float(snap.get("audio_q_samples", 0)) * 1000.0 / SAMPLE_RATE_16K
            total_ms = float(snap.get("total_audio_ms", speaker_ms + audio_q_ms))
            pre_motion_ms = speaker_ms + audio_q_ms
            self._metrics.set_gauge("engine_speaker_ms", pre_motion_ms)
            self._metrics.set_gauge("engine_total_ms", total_ms)
            return pre_motion_ms, total_ms
        return 0.0, 0.0

    def step_once(self) -> bool:
        """Execute one deterministic pacing step; returns True if work was committed."""
        if not self._fsm.can_commit:
            return False

        committed_any = False
        pre_motion_ms, total_ms = self._engine_waterline_ms()

        # 0. Pre-roll jitter cushion on turn start: accumulate start_cushion_samples
        #    (default 320ms) before releasing hop #1 so staging retains ~120ms+ reserve
        #    against cloud jitter. Short already-ended utterances skip the wait.
        if (
            not self._turn_open
            and not self._speech_ended
            and self._staging_samples < self._start_cushion_samples
        ):
            return False

        # 1. Commit full 200ms hops while within the bounded commit horizon.
        #    The very first hop of a turn commits immediately (never blocked by idle audio_buf).
        while self._staging_samples >= HOP_SAMPLES_16K and self._fsm.can_commit:
            if self._turn_open:
                if pre_motion_ms + 200.0 > self._commit_horizon_ms:
                    break
                if total_ms + 200.0 > self._max_total_inflight_ms + 320.0:
                    break

            hop = self._pop_samples(HOP_SAMPLES_16K)
            is_first_hop = not self._turn_open
            if is_first_hop:
                self._engine.begin_assistant_turn()
                self._turn_open = True
                self._turn_committed_samples = 0
                self._block_committed_samples = 0

            if self._need_fade_in:
                fade_n = min(160, hop.size)  # 10 ms half-cosine fade-in after conceal
                if fade_n > 1:
                    env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                    hop = hop.copy()
                    hop[:fade_n] *= env
                self._need_fade_in = False
            self._engine.enqueue_speaker_audio(hop)
            self._last_commit_at = time.monotonic()
            self._turn_committed_samples += int(hop.size)
            self._block_committed_samples += int(hop.size)
            self._metrics.inc("hops_committed")
            committed_any = True

            if is_first_hop:
                self._fsm.on_first_hop_committed()
                self._metrics.mark_first_hop_commit(time.monotonic(), self.staging_ms, pre_motion_ms)

            if self._block_committed_samples >= self._block_samples:
                self._block_id += 1
                self._block_committed_samples = 0
                self._metrics.inc("realization_blocks_committed")
                self._log(
                    f"[GPT-LIVE REALIZATION] block={self._block_id} "
                    f"staging_ms={self.staging_ms:.1f} pre_motion_ms={pre_motion_ms:.1f} "
                    f"total_ms={total_ms:.1f}"
                )
                self._metrics.emit(
                    "realization_block",
                    block=self._block_id,
                    staging_ms=round(self.staging_ms, 1),
                    pre_motion_ms=round(pre_motion_ms, 1),
                    total_ms=round(total_ms, 1),
                )

            pre_motion_ms += 200.0
            total_ms += 200.0

        # 1b. Zero-gap underrun concealment: if cloud jitters mid-turn and engine
        #     is about to starve (speaker_samples < 1 hop), inject a smooth 200ms
        #     conceal hop so DyStream/ffmpeg NEVER stops producing frames (preventing
        #     Chrome MSE's 1.5s rebuffering stall).
        if (
            self._turn_open
            and not self._speech_ended
            and self._staging_samples < HOP_SAMPLES_16K
            and pre_motion_ms < 200.0
            and self._last_commit_at > 0.0
            and (time.monotonic() - self._last_commit_at) >= self._conceal_wait_sec
        ):
            conceal = np.zeros(HOP_SAMPLES_16K, dtype=np.float32)
            if self._staging_samples > 0:
                partial = self._pop_samples(self._staging_samples)
                fade_n = min(160, partial.size)  # 10 ms half-cosine fade out
                if fade_n > 1:
                    env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                    partial[-fade_n:] = partial[-fade_n:] * env
                conceal[: partial.size] = partial
            self._engine.enqueue_speaker_audio(conceal)
            self._need_fade_in = True
            self._last_commit_at = time.monotonic()
            self._turn_committed_samples += HOP_SAMPLES_16K
            self._metrics.inc("underrun_conceal_hops")
            self._log(
                f"[GPT-LIVE PACER] underrun concealed pre_motion_ms={pre_motion_ms:.1f} "
                f"total_ms={total_ms:.1f}"
            )
            committed_any = True

        # 2. Drain tail once cloud speech ended and staging is below one hop.
        if self._speech_ended and self._staging_samples < HOP_SAMPLES_16K and self._fsm.can_commit:
            if self._staging_samples > 0:
                tail = self._pop_samples(self._staging_samples)
                if not self._turn_open:
                    self._engine.begin_assistant_turn()
                    self._turn_open = True
                    self._fsm.on_first_hop_committed()
                self._engine.enqueue_speaker_audio(tail)
                self._turn_committed_samples += int(tail.size)
                committed_any = True
            if self._turn_open:
                self._engine.end_assistant_turn()
                self._turn_open = False
                self._metrics.inc("turns_completed")
                self._log(
                    f"[GPT-LIVE] assistant turn ended committed_ms="
                    f"{self._turn_committed_samples * 1000.0 / SAMPLE_RATE_16K:.1f}"
                )
            self._speech_ended = False
            self._fsm.on_turn_drained_to_idle()

        return committed_any

    async def run_loop(self) -> None:
        while not self._closed:
            self.step_once()
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self._tick_sec)
            except asyncio.TimeoutError:
                continue

    def snapshot(self) -> dict[str, object]:
        return {
            "generation": self._generation,
            "turn_open": self._turn_open,
            "staging_ms": round(self.staging_ms, 1),
            "commit_horizon_ms": self._commit_horizon_ms,
            "realization_block_id": self._block_id,
        }
