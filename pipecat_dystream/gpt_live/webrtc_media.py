"""Direct aiortc MediaStreamTracks & SDP relay helpers for RealtimeMSEEngine.

Implements a unified lockstep A/V timeline (`AVSyncTimeline`) so audio and video:
1. Compensate DyStream's fixed feature_lag_frames visual delay via a sample-accurate
   16kHz audio delay line (default 160 ms = 4 frames @ 25fps).
2. Share ONE single wallclock epoch and ONE atomic paired `(rgb, audio_chunks)` slot
   queue — eliminating server-side A/V queue drift on underrun, overflow, or barge-in.
"""

from __future__ import annotations

import asyncio
import audioop
import fractions
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import av
import numpy as np
from aiortc import MediaStreamTrack


_CANDIDATE_RE = re.compile(
    r"^(a=candidate:\S+\s+\d+\s+)(udp|UDP)(\s+\d+\s+)(\S+)(\s+)(\d+)(\s+typ\s+host.*)$"
)


def extract_udp_host_ports(sdp: str, *, target_ip: str) -> list[int]:
    """Return unique UDP host candidate ports matching target_ip in an SDP."""
    ports: list[int] = []
    seen: set[int] = set()
    for line in sdp.splitlines():
        m = _CANDIDATE_RE.match(line.strip())
        if m and m.group(4) == target_ip:
            port = int(m.group(6))
            if port not in seen:
                seen.add(port)
                ports.append(port)
    return ports


def rewrite_sdp_candidates(
    sdp: str,
    *,
    target_ip: str,
    public_ip: str,
    port_map: dict[int, int],
) -> str:
    """Rewrite GPU-node UDP host candidates to the login-node public IP/port.

    Drops unreachable private/loopback/IPv6 host candidates so the browser's ICE
    agent connects directly to public_ip on the very first STUN check.
    """
    out_lines: list[str] = []
    line_sep = "\r\n" if "\r\n" in sdp else "\n"
    for raw in sdp.splitlines():
        m = _CANDIDATE_RE.match(raw.strip())
        if m:
            ip = m.group(4)
            port = int(m.group(6))
            if ip == target_ip and port in port_map:
                rewritten = (
                    f"{m.group(1)}{m.group(2)}{m.group(3)}"
                    f"{public_ip}{m.group(5)}{port_map[port]}{m.group(7)}"
                )
                out_lines.append(rewritten)
            continue
        if raw.startswith("c=IN IP4 ") and target_ip in raw:
            out_lines.append(f"c=IN IP4 {public_ip}")
            continue
        out_lines.append(raw)
    return line_sep.join(out_lines) + line_sep


@dataclass
class _AVSlot:
    """One atomic video frame paired with its exact sub-frames of 20ms 48kHz PCM."""

    rgb: np.ndarray
    audio_chunks: list[bytes]


class AVSyncTimeline:
    """Shared lockstep A/V clock and paired slot buffer for aiortc audio + video tracks."""

    AUDIO_SAMPLE_RATE = 48_000
    AUDIO_SAMPLES_PER_FRAME = 960  # 20 ms @ 48 kHz
    AUDIO_BYTES_PER_FRAME = AUDIO_SAMPLES_PER_FRAME * 2
    AUDIO_FRAME_SEC = 0.020
    SILENCE_20MS = bytes(AUDIO_BYTES_PER_FRAME)

    def __init__(
        self,
        *,
        fps: float = 12.5,
        max_slots: int = 6,
        audio_sync_delay_ms: float = 160.0,
        initial_rgb: np.ndarray | None = None,
    ):
        self.fps = float(fps)
        self.slot_sec = 1.0 / self.fps
        self.audio_frames_per_slot = max(1, int(round(self.slot_sec / self.AUDIO_FRAME_SEC)))
        self.video_pts_step = int(round(90_000 / self.fps))
        self._max_slots = max(2, int(max_slots))

        # Fixed sample-accurate 16kHz delay line to align audio with DyStream visual lag.
        self.audio_sync_delay_ms = max(0.0, float(audio_sync_delay_ms))
        self._delay_samples_16k = int(round(self.audio_sync_delay_ms * 16.0))
        self._audio_delay_buf = np.zeros(self._delay_samples_16k, dtype=np.float32)

        self._lock = threading.Lock()
        self._slots: deque[_AVSlot] = deque()
        self._pending_video: deque[np.ndarray] = deque()
        self._pending_audio_20ms: deque[bytes] = deque()
        self._pcm48_buf = bytearray()
        # Stateful 3x polyphase Kaiser-windowed sinc low-pass upsampler (16kHz -> 48kHz,
        # exact 3*N samples, >60 dB stopband attenuation above 7.2 kHz, zero aliasing pops).
        self._up_taps_per_phase = 16
        self._up_phases = self._design_polyphase_3x(self._up_taps_per_phase)
        self._up_hist = np.zeros(self._up_taps_per_phase - 1, dtype=np.float32)
        self._last_audio_emitted = -1
        self._in_underrun = True
        self._last_48k_sample = 0
        # 5 ms (240 samples @ 48 kHz) half-cosine ramps for click-free underrun transitions.
        self._fade_len = 240
        self._fade_out_env = (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, self._fade_len, dtype=np.float32)))
        )
        self._fade_in_env = 1.0 - self._fade_out_env

        self._last_rgb = (
            np.asarray(initial_rgb, dtype=np.uint8).copy()
            if initial_rgb is not None
            else np.zeros((512, 512, 3), dtype=np.uint8)
        )

        # Shared monotonic wallclock epoch (initialized once on first recv() of either track).
        self._start_mono: float | None = None
        self._next_slot_id = 0
        self._slot_cache: dict[int, _AVSlot] = {}

        self.dropped_slots = 0
        self.underrun_slots = 0

    @staticmethod
    def _design_polyphase_3x(taps_per_phase: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = 3 * taps_per_phase
        n = np.arange(total, dtype=np.float64) - (total - 1) / 2.0
        # Cutoff at 7.2 kHz (fs_out = 48 kHz -> normalized fc = 7200 / 48000 = 0.15)
        fc = 0.15
        h = 2.0 * fc * np.sinc(2.0 * fc * n) * np.kaiser(total, 6.0)
        phases: list[np.ndarray] = []
        for p in range(3):
            hp = h[p::3].copy()
            hp /= np.sum(hp)
            # np.convolve(padded, hp, mode='valid')[m] = sum_k x[m-k] * h[3k+p]
            phases.append(hp.astype(np.float32))
        return (phases[0], phases[1], phases[2])

    def ensure_start_mono(self) -> float:
        with self._lock:
            if self._start_mono is None:
                self._start_mono = time.monotonic()
            return self._start_mono

    def push_segment(self, sampled_frames: np.ndarray, audio_16k: np.ndarray) -> None:
        arr = np.asarray(sampled_frames, dtype=np.uint8)
        aud = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] == 0:
            return

        with self._lock:
            # 1. Apply fixed audio sync delay (compensates DyStream feature_lag_frames).
            if self._delay_samples_16k > 0 and aud.size > 0:
                combined = np.concatenate((self._audio_delay_buf, aud))
                delayed_aud = combined[: aud.size]
                self._audio_delay_buf = combined[aud.size :].copy()
            else:
                delayed_aud = aud

            # 2. Exact 3x polyphase FIR low-pass upsample (16kHz -> 48kHz, zero sample deficit).
            if delayed_aud.size > 0:
                padded = np.concatenate((self._up_hist, delayed_aud))
                self._up_hist = padded[-(self._up_taps_per_phase - 1) :].copy()
                up = np.empty(delayed_aud.size * 3, dtype=np.float32)
                for p in range(3):
                    up[p::3] = np.convolve(padded, self._up_phases[p], mode="valid")
                pcm48 = np.clip(up * 32767.0, -32768, 32767).astype("<i2").tobytes()
                self._pcm48_buf.extend(pcm48)
                while len(self._pcm48_buf) >= self.AUDIO_BYTES_PER_FRAME:
                    chunk = bytes(self._pcm48_buf[: self.AUDIO_BYTES_PER_FRAME])
                    del self._pcm48_buf[: self.AUDIO_BYTES_PER_FRAME]
                    self._pending_audio_20ms.append(chunk)

            # 3. Buffer video frames and pair atomically with exact N 20ms audio frames.
            for idx in range(arr.shape[0]):
                self._pending_video.append(arr[idx].copy())

            n_aud = self.audio_frames_per_slot
            while self._pending_video and len(self._pending_audio_20ms) >= n_aud:
                rgb = self._pending_video.popleft()
                chunks = [self._pending_audio_20ms.popleft() for _ in range(n_aud)]
                if len(self._slots) >= self._max_slots:
                    self._slots.popleft()
                    self.dropped_slots += 1
                self._slots.append(_AVSlot(rgb=rgb, audio_chunks=chunks))

    def _materialize_slot_unlocked(self, slot_id: int) -> _AVSlot:
        while self._next_slot_id <= slot_id:
            if self._slots:
                slot = self._slots.popleft()
                self._last_rgb = slot.rgb
                if self._in_underrun and slot.audio_chunks:
                    # Smooth 5 ms fade-in when resuming speech after an underrun silence gap.
                    first = np.frombuffer(slot.audio_chunks[0], dtype="<i2").astype(np.float32)
                    if np.max(np.abs(first[: self._fade_len])) > 0.0:
                        first[: self._fade_len] *= self._fade_in_env
                        slot.audio_chunks[0] = np.clip(first, -32768, 32767).astype("<i2").tobytes()
                self._in_underrun = False
                if slot.audio_chunks:
                    self._last_48k_sample = int(np.frombuffer(slot.audio_chunks[-1], dtype="<i2")[-1])
            else:
                chunks = [self.SILENCE_20MS] * self.audio_frames_per_slot
                if not self._in_underrun and self._last_48k_sample != 0:
                    # Smooth 5 ms fade-out from last speech sample to zero (no step click!).
                    lead = np.zeros(self.AUDIO_SAMPLES_PER_FRAME, dtype=np.float32)
                    lead[: self._fade_len] = float(self._last_48k_sample) * self._fade_out_env
                    chunks[0] = np.clip(lead, -32768, 32767).astype("<i2").tobytes()
                self._in_underrun = True
                self._last_48k_sample = 0
                slot = _AVSlot(rgb=self._last_rgb, audio_chunks=chunks)
                self.underrun_slots += 1
            self._slot_cache[self._next_slot_id] = slot
            self._next_slot_id += 1
            # Retain only the most recent 8 slots for lockstep cross-track reads.
            stale = self._next_slot_id - 9
            if stale in self._slot_cache:
                del self._slot_cache[stale]
        return self._slot_cache[slot_id]

    def get_video_rgb(self, slot_id: int) -> np.ndarray:
        with self._lock:
            slot = self._slot_cache.get(slot_id)
            if slot is None:
                slot = self._materialize_slot_unlocked(slot_id)
            return slot.rgb

    def get_audio_20ms(self, audio_frame_idx: int) -> bytes:
        slot_id = audio_frame_idx // self.audio_frames_per_slot
        sub_idx = audio_frame_idx % self.audio_frames_per_slot
        with self._lock:
            self._last_audio_emitted = max(self._last_audio_emitted, audio_frame_idx)
            slot = self._slot_cache.get(slot_id)
            if slot is None:
                slot = self._materialize_slot_unlocked(slot_id)
            return slot.audio_chunks[sub_idx]

    def clear_backlog(self) -> int:
        with self._lock:
            dropped_slots = len(self._slots)
            dropped_pending_v = len(self._pending_video)
            dropped_pending_a = len(self._pending_audio_20ms)
            self._slots.clear()
            self._pending_video.clear()
            self._pending_audio_20ms.clear()
            self._pcm48_buf.clear()
            self._up_hist.fill(0.0)
            self._in_underrun = True
            self._last_48k_sample = 0
            if self._delay_samples_16k > 0:
                self._audio_delay_buf = np.zeros(self._delay_samples_16k, dtype=np.float32)
            # Silence any unplayed audio sub-frames in cached active slots for instant barge-in.
            silenced_cached = 0
            for sid, slot in self._slot_cache.items():
                base_idx = sid * self.audio_frames_per_slot
                for i in range(len(slot.audio_chunks)):
                    if base_idx + i > self._last_audio_emitted:
                        slot.audio_chunks[i] = self.SILENCE_20MS
                        silenced_cached += 1
            return dropped_slots * (1 + self.audio_frames_per_slot) + dropped_pending_v + dropped_pending_a + silenced_cached

    def queued_slots(self) -> int:
        with self._lock:
            return len(self._slots)


class DyStreamAudioTrack(MediaStreamTrack):
    """20ms Opus-aligned 48kHz mono PCM audio track locked to AVSyncTimeline."""

    kind = "audio"
    SAMPLE_RATE = AVSyncTimeline.AUDIO_SAMPLE_RATE
    SAMPLES_PER_FRAME = AVSyncTimeline.AUDIO_SAMPLES_PER_FRAME

    def __init__(self, timeline: AVSyncTimeline):
        super().__init__()
        self._timeline = timeline
        self._pts = 0
        self._emitted = 0

    @property
    def dropped_frames(self) -> int:
        return self._timeline.dropped_slots * self._timeline.audio_frames_per_slot

    @property
    def silence_fills(self) -> int:
        return self._timeline.underrun_slots * self._timeline.audio_frames_per_slot

    async def recv(self) -> av.AudioFrame:
        start = self._timeline.ensure_start_mono()
        if self._emitted > 0:
            target = start + self._emitted * self._timeline.AUDIO_FRAME_SEC
            wait = target - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)

        payload = self._timeline.get_audio_20ms(self._emitted)
        frame = av.AudioFrame(format="s16", layout="mono", samples=self.SAMPLES_PER_FRAME)
        frame.sample_rate = self.SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, self.SAMPLE_RATE)
        frame.planes[0].update(payload)
        self._pts += self.SAMPLES_PER_FRAME
        self._emitted += 1
        return frame


class DyStreamVideoTrack(MediaStreamTrack):
    """Low-latency RGB24 video track locked to the exact same AVSyncTimeline."""

    kind = "video"

    def __init__(self, timeline: AVSyncTimeline):
        super().__init__()
        self._timeline = timeline
        self._pts = 0
        self._emitted = 0

    @property
    def dropped_frames(self) -> int:
        return self._timeline.dropped_slots

    @property
    def repeated_frames(self) -> int:
        return self._timeline.underrun_slots

    async def recv(self) -> av.VideoFrame:
        start = self._timeline.ensure_start_mono()
        if self._emitted > 0:
            target = start + self._emitted * self._timeline.slot_sec
            wait = target - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)

        rgb = self._timeline.get_video_rgb(self._emitted)
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, 90_000)
        self._pts += self._timeline.video_pts_step
        self._emitted += 1
        return frame


class DyStreamWebRTCClient:
    """Duck-typed RealtimeMSEEngine media client pushing straight into lockstep aiortc tracks."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        stride: int = 2,
        audio_sync_delay_ms: float = 160.0,
        max_slots: int = 6,
        initial_rgb: np.ndarray | None = None,
    ):
        self.loop = loop
        self._stride = max(1, int(stride))
        self.output_fps = 25.0 / self._stride
        self.timeline = AVSyncTimeline(
            fps=self.output_fps,
            max_slots=max_slots,
            audio_sync_delay_ms=audio_sync_delay_ms,
            initial_rgb=initial_rgb,
        )
        self.video_track = DyStreamVideoTrack(self.timeline)
        self.audio_track = DyStreamAudioTrack(self.timeline)
        self._datachannel: Any = None
        self._accepted_generation = 0

    def attach_datachannel(self, dc: Any) -> None:
        self._datachannel = dc

    def set_accepted_generation(self, generation: int) -> None:
        self._accepted_generation = int(generation)

    def push_segment(
        self,
        frames: np.ndarray,
        audio: np.ndarray,
        generation: int | None = None,
        audio_frame_meta: list[dict[str, Any]] | None = None,
    ) -> bool:
        sampled_frames = frames[:: self._stride]
        self.timeline.push_segment(sampled_frames, audio)
        return True

    def clear_backlog(self) -> int:
        return self.timeline.clear_backlog()

    def request_stream_reset(self) -> int:
        return self.clear_backlog()

    def notify_stream_reset(self, *_args, **_kwargs) -> None:
        return None

    def put_text(self, text: str) -> None:
        dc = self._datachannel
        if dc is None or getattr(dc, "readyState", "") != "open":
            return

        def _send() -> None:
            if getattr(dc, "readyState", "") == "open":
                try:
                    dc.send(text)
                except Exception:
                    pass

        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(_send)

    def stats(self) -> dict[str, int | float]:
        return {
            "fps": self.output_fps,
            "audio_sync_delay_ms": self.timeline.audio_sync_delay_ms,
            "queued_slots": self.timeline.queued_slots(),
            "dropped_slots": self.timeline.dropped_slots,
            "underrun_slots": self.timeline.underrun_slots,
            "video_dropped": self.video_track.dropped_frames,
            "video_repeated": self.video_track.repeated_frames,
            "audio_dropped": self.audio_track.dropped_frames,
            "audio_silence_fills": self.audio_track.silence_fills,
        }
