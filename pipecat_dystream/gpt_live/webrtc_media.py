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
import concurrent.futures
import fractions
import math
import os
import re
import struct
import threading
import time
import traceback
import uuid
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import av
import numpy as np
from aiortc import MediaStreamTrack, clock, rtp
from aiortc.codecs import h264 as aiortc_h264
from aiortc.codecs.h264 import H264Encoder
from aiortc.mediastreams import MediaStreamError, convert_timebase
from aiortc.rtcrtpsender import RTCEncodedFrame, RTCRtpSender
from aiortc.rtp import RTP_HISTORY_SIZE, RtpPacket
from aiortc.utils import random16, random32, uint16_add, uint32_add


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
    unified_stream_id: str | None = None,
) -> str:
    """Rewrite GPU-node UDP host candidates to the login-node public IP/port
    and enforce one unified a=msid stream ID across audio and video sections
    so the browser WebRTC lip-sync synchronizer locks both tracks together.
    """
    raw_lines = sdp.splitlines()
    stream_id = unified_stream_id
    if not stream_id:
        for line in raw_lines:
            if line.startswith("a=msid:"):
                parts = line[len("a=msid:"):].strip().split()
                if parts:
                    stream_id = parts[0]
                    break
    if not stream_id:
        stream_id = str(uuid.uuid4())

    out_lines: list[str] = []
    line_sep = "\r\n" if "\r\n" in sdp else "\n"
    in_av_section = False
    for raw in raw_lines:
        if raw.startswith("m="):
            in_av_section = raw.startswith("m=audio ") or raw.startswith("m=video ")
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
        if raw.startswith("a=msid-semantic:"):
            out_lines.append(f"a=msid-semantic: WMS {stream_id}")
            continue
        if in_av_section and raw.startswith("a=msid:"):
            parts = raw[len("a=msid:"):].strip().split()
            track_id = parts[1] if len(parts) > 1 else str(uuid.uuid4())
            out_lines.append(f"a=msid:{stream_id} {track_id}")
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
        max_slots: int = 10,
        preroll_slots: int = 0,
        audio_sync_delay_ms: float = 160.0,
        initial_rgb: np.ndarray | None = None,
    ):
        self.fps = float(fps)
        self.slot_sec = 1.0 / self.fps
        self.audio_frames_per_slot = max(1, int(round(self.slot_sec / self.AUDIO_FRAME_SEC)))
        self.video_pts_step = int(round(90_000 / self.fps))
        self._max_slots = max(3, int(max_slots))
        self._preroll_slots = max(0, min(int(preroll_slots), self._max_slots - 1))
        self._preroll_waits = 0
        self._awaiting_initial_preroll = self._preroll_slots > 1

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
            ready = bool(self._slots)
            # Only apply optional preroll at initial connect / post-bargein; NEVER delay
            # mid-stream recovery after an underrun (which amplifies jitter into choppy gaps).
            if ready and self._awaiting_initial_preroll and self._preroll_slots > 1:
                if len(self._slots) < self._preroll_slots and self._preroll_waits < self._preroll_slots:
                    self._preroll_waits += 1
                    ready = False
            if ready:
                self._preroll_waits = 0
                self._awaiting_initial_preroll = False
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
        slot = self._slot_cache.get(slot_id)
        if slot is not None:
            return slot
        if self._slot_cache:
            return self._slot_cache[self._next_slot_id - 1]
        return _AVSlot(rgb=self._last_rgb, audio_chunks=[self.SILENCE_20MS] * self.audio_frames_per_slot)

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
            self._preroll_waits = 0
            self._awaiting_initial_preroll = self._preroll_slots > 1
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
            now = time.monotonic()
            wall_slot = int((now - start) / self._timeline.slot_sec)
            if wall_slot > self._emitted + 1:
                self._emitted = wall_slot
                self._pts = self._emitted * self._timeline.video_pts_step
            target = start + self._emitted * self._timeline.slot_sec
            wait = target - now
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
        max_slots: int = 10,
        preroll_slots: int = 0,
        initial_rgb: np.ndarray | None = None,
    ):
        self.loop = loop
        self._stride = max(1, int(stride))
        self.output_fps = 25.0 / self._stride
        self.timeline = AVSyncTimeline(
            fps=self.output_fps,
            max_slots=max_slots,
            preroll_slots=preroll_slots,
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


class FastH264Encoder(H264Encoder):
    """Zero-delay hardware H.264 (NVENC) encoder with ultrafast libx264 fallback.

    Tuned for 512x512 talking-head WebRTC over constrained/VPN links:
    1. Compact default bitrate (650 kbps, clamped 350k-1000k) and 8s GOP to avoid
       periodic 40 KB keyframe bursts (while Chrome PLI still triggers instant IDR).
    2. Safe MTU packetization (default 1050 bytes) to avoid MTU=1400 VPN fragmentation.
    3. Clean SPS+PPS+IDR on every init/reinit and monotonic encoder PTS.
    """

    VIDEO_TIME_BASE = fractions.Fraction(1, 90_000)

    def __init__(
        self,
        *,
        fps: float = 12.5,
        width: int = 512,
        height: int = 512,
        bitrate: int = 650_000,
        gop_sec: float = 8.0,
        packet_max: int = 1050,
        preferred: str = "nvenc",
    ):
        super().__init__()
        self._fps = max(1.0, float(fps))
        self._fps_frac = fractions.Fraction(self._fps).limit_denominator(1000)
        self._gop_sec = max(1.0, float(gop_sec))
        self._gop = max(5, int(round(self._fps * self._gop_sec)))
        self._packet_max = max(512, min(1300, int(packet_max)))
        self._configured_bitrate = max(350_000, min(1_000_000, int(bitrate)))
        self._target_bitrate = self._configured_bitrate
        self._preferred = preferred.strip().lower()
        self._codec_lock = threading.Lock()
        self._closed = False
        self.backend = "uninitialized"
        self._width = int(width)
        self._height = int(height)
        self._frame_idx = 0
        self._force_next_keyframe = True
        self._last_reinit_mono = 0.0
        self._init_and_warm(self._width, self._height, self._target_bitrate, warm=True)

    @property
    def gop_sec(self) -> float:
        return self._gop_sec

    @property
    def packet_max(self) -> int:
        return self._packet_max

    @property
    def target_bitrate(self) -> int:
        return self._target_bitrate

    @target_bitrate.setter
    def target_bitrate(self, bitrate: int) -> None:
        # Keep 512x512 talking-head stream lean (350k-1000k) so REMB cannot burst the VPN tunnel.
        clamped = max(350_000, min(1_000_000, int(bitrate)))
        self._target_bitrate = clamped

    def _open_nvenc(self, width: int, height: int, bitrate: int) -> av.CodecContext:
        ctx = av.CodecContext.create("h264_nvenc", "w")
        ctx.width = width
        ctx.height = height
        ctx.pix_fmt = "yuv420p"
        ctx.bit_rate = bitrate
        ctx.framerate = self._fps_frac
        ctx.time_base = fractions.Fraction(self._fps_frac.denominator, self._fps_frac.numerator)
        ctx.gop_size = self._gop
        ctx.max_b_frames = 0
        # Tight VBV buffer (~165ms) keeps IDR keyframes compact (~12-18 KB) to avoid UDP bursts.
        bufsize = max(120_000, int(bitrate // 6))
        ctx.options = {
            "preset": "p1",
            "tune": "ull",
            "zerolatency": "1",
            "delay": "0",
            "rc-lookahead": "0",
            "rc": "vbr",
            "maxrate": str(bitrate),
            "bufsize": str(bufsize),
            "profile": "baseline",
            "forced-idr": "1",
            "strict_gop": "1",
            "no-scenecut": "1",
            "aud": "0",
        }
        ctx.open()
        return ctx

    def _open_libx264(self, width: int, height: int, bitrate: int) -> av.CodecContext:
        ctx = av.CodecContext.create("libx264", "w")
        ctx.width = width
        ctx.height = height
        ctx.pix_fmt = "yuv420p"
        ctx.bit_rate = bitrate
        ctx.framerate = self._fps_frac
        ctx.time_base = fractions.Fraction(self._fps_frac.denominator, self._fps_frac.numerator)
        ctx.gop_size = self._gop
        ctx.max_b_frames = 0
        bufsize = max(120_000, int(bitrate // 6))
        ctx.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "level": "31",
            "threads": "2",
            "g": str(self._gop),
            "keyint_min": str(self._gop),
            "maxrate": str(bitrate),
            "bufsize": str(bufsize),
            "slice-max-size": str(self._packet_max),
            "repeat-headers": "1",
        }
        ctx.profile = "Baseline"
        ctx.open()
        return ctx

    def _close_codec_unlocked(self) -> None:
        self.codec = None

    def _init_and_warm(self, width: int, height: int, bitrate: int, *, warm: bool = False) -> None:
        self._close_codec_unlocked()
        self._frame_idx = 0
        self._force_next_keyframe = True
        self._last_reinit_mono = time.monotonic()

        if self._preferred == "nvenc":
            try:
                ctx = self._open_nvenc(width, height, bitrate)
                if warm:
                    warm_frame = av.VideoFrame.from_ndarray(
                        np.zeros((height, width, 3), dtype=np.uint8),
                        format="rgb24",
                    ).reformat(format="yuv420p")
                    warm_frame.pts = 0
                    warm_frame.time_base = ctx.time_base
                    warm_frame.pict_type = av.video.frame.PictureType.I
                    _ = list(ctx.encode(warm_frame))
                    self._frame_idx = 1
                self.codec = ctx
                self._width = width
                self._height = height
                self._configured_bitrate = bitrate
                self.backend = "h264_nvenc"
                return
            except Exception:
                self._close_codec_unlocked()
                self._preferred = "libx264"

        ctx = self._open_libx264(width, height, bitrate)
        self.codec = ctx
        self._width = width
        self._height = height
        self._configured_bitrate = bitrate
        self.backend = "libx264_ultrafast"

    @staticmethod
    def _packetize_fu_a_sized(data: bytes, packet_max: int) -> list[bytes]:
        available_size = packet_max - aiortc_h264.FU_A_HEADER_SIZE
        payload_size = len(data) - aiortc_h264.NAL_HEADER_SIZE
        num_packets = math.ceil(payload_size / available_size)
        num_larger_packets = payload_size % num_packets
        package_size = payload_size // num_packets

        f_nri = data[0] & (0x80 | 0x60)
        nal = data[0] & 0x1F
        fu_indicator = f_nri | aiortc_h264.NAL_TYPE_FU_A
        fu_header_end = bytes([fu_indicator, nal | 0x40])
        fu_header_middle = bytes([fu_indicator, nal])
        fu_header = bytes([fu_indicator, nal | 0x80])

        packages: list[bytes] = []
        offset = aiortc_h264.NAL_HEADER_SIZE
        while offset < len(data):
            if num_larger_packets > 0:
                num_larger_packets -= 1
                chunk = data[offset : offset + package_size + 1]
                offset += package_size + 1
            else:
                chunk = data[offset : offset + package_size]
                offset += package_size
            if offset == len(data):
                fu_header = fu_header_end
            packages.append(fu_header + chunk)
            fu_header = fu_header_middle
        return packages

    @staticmethod
    def _packetize_stap_a_sized(
        data: bytes, packages_iterator: Iterator[bytes], packet_max: int
    ) -> tuple[bytes, bytes | None]:
        counter = 0
        available_size = packet_max - aiortc_h264.STAP_A_HEADER_SIZE
        stap_header = aiortc_h264.NAL_TYPE_STAP_A | (data[0] & 0xE0)
        payload = bytearray()
        nalu: bytes | None = data
        try:
            while nalu is not None and len(nalu) <= available_size and counter < 9:
                stap_header |= nalu[0] & 0x80
                nri = nalu[0] & 0x60
                if (stap_header & 0x60) < nri:
                    stap_header = (stap_header & 0x9F) | nri
                available_size -= aiortc_h264.LENGTH_FIELD_SIZE + len(nalu)
                counter += 1
                payload.extend(struct.pack("!H", len(nalu)))
                payload.extend(nalu)
                nalu = next(packages_iterator)
            if counter == 0:
                nalu = next(packages_iterator)
        except StopIteration:
            nalu = None

        if counter <= 1:
            return data, nalu
        return bytes([stap_header]) + bytes(payload), nalu

    @classmethod
    def _packetize_sized(cls, packages: Iterable[bytes], packet_max: int) -> list[bytes]:
        out: list[bytes] = []
        it = iter(packages)
        pkg = next(it, None)
        while pkg is not None:
            if len(pkg) > packet_max:
                out.extend(cls._packetize_fu_a_sized(pkg, packet_max))
                pkg = next(it, None)
            else:
                packed, pkg = cls._packetize_stap_a_sized(pkg, it, packet_max)
                out.append(packed)
        return out

    def _encode_frame(self, frame: av.VideoFrame, force_keyframe: bool):
        with self._codec_lock:
            if self._closed:
                return
            geom_changed = (
                self.codec is None
                or frame.width != self._width
                or frame.height != self._height
            )
            bitrate_changed = (
                abs(self._target_bitrate - self._configured_bitrate)
                / max(1, self._configured_bitrate)
                > 0.35
                and (time.monotonic() - self._last_reinit_mono) >= 3.0
            )
            if geom_changed or bitrate_changed:
                self._init_and_warm(
                    frame.width,
                    frame.height,
                    self._target_bitrate,
                    warm=False,
                )

            yuv = frame.reformat(format="yuv420p") if frame.format.name != "yuv420p" else frame
            yuv.pts = self._frame_idx
            yuv.time_base = self.codec.time_base
            self._frame_idx += 1

            need_idr = force_keyframe or self._force_next_keyframe
            self._force_next_keyframe = False
            yuv.pict_type = av.video.frame.PictureType.I if need_idr else av.video.frame.PictureType.NONE
            data_to_send = b"".join(bytes(pkg) for pkg in self.codec.encode(yuv))
            if data_to_send:
                yield from self._split_bitstream(data_to_send)

    def encode(self, frame: av.VideoFrame, force_keyframe: bool = False) -> tuple[list[bytes], int]:
        packages = self._encode_frame(frame, force_keyframe)
        timestamp = convert_timebase(frame.pts, frame.time_base, self.VIDEO_TIME_BASE)
        return self._packetize_sized(packages, self._packet_max), timestamp

    def close(self) -> None:
        with self._codec_lock:
            self._closed = True
            self._close_codec_unlocked()


def bind_dedicated_video_encoder(
    sender: RTCRtpSender,
    encoder: FastH264Encoder,
    *,
    pace_step_sec: float = 0.0018,
    max_pace_span_sec: float = 0.044,
) -> concurrent.futures.ThreadPoolExecutor:
    """Attach FastH264Encoder on a dedicated single-thread executor with software RTP pacing."""
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="webrtc-h264",
    )
    sender._RTCRtpSender__encoder = encoder

    async def _next_encoded_frame_isolated(codec):
        track = sender._RTCRtpSender__track
        data = await track.recv()
        if not sender._enabled:
            return None
        audio_level = None
        if isinstance(data, av.frame.Frame):
            if isinstance(data, av.AudioFrame):
                audio_level = rtp.compute_audio_level_dbov(data)
            force_keyframe = sender._RTCRtpSender__force_keyframe
            sender._RTCRtpSender__force_keyframe = False
            loop = sender._RTCRtpSender__loop
            payloads, timestamp = await loop.run_in_executor(
                executor, encoder.encode, data, force_keyframe
            )
        else:
            payloads, timestamp = encoder.pack(data)
        if not payloads:
            return None
        return RTCEncodedFrame(payloads, timestamp, audio_level)

    async def _run_rtp_paced(codec) -> None:
        sender._RTCRtpSender__log_debug("- RTP started (paced)")
        sender._RTCRtpSender__rtp_started.set()

        sequence_number = random16()
        timestamp_origin = random32()
        try:
            while True:
                if not sender._RTCRtpSender__track:
                    await asyncio.sleep(0.02)
                    continue

                enc_frame = await sender._next_encoded_frame(codec)
                if enc_frame is None:
                    continue

                timestamp = uint32_add(timestamp_origin, enc_frame.timestamp)
                n_pkts = len(enc_frame.payloads)
                if n_pkts > 2 and pace_step_sec > 0.0:
                    span = min(max_pace_span_sec, (n_pkts - 1) * pace_step_sec)
                    step = span / (n_pkts - 1)
                    pace_t0 = time.monotonic()
                else:
                    step = 0.0
                    pace_t0 = 0.0

                for i, payload in enumerate(enc_frame.payloads):
                    if step > 0.0 and i > 0:
                        wait = (pace_t0 + i * step) - time.monotonic()
                        if wait > 0.0005:
                            await asyncio.sleep(wait)

                    packet = RtpPacket(
                        payload_type=codec.payloadType,
                        sequence_number=sequence_number,
                        timestamp=timestamp,
                    )
                    packet.ssrc = sender._ssrc
                    packet.payload = payload
                    packet.marker = 1 if (i == n_pkts - 1) else 0

                    packet.extensions.abs_send_time = (
                        clock.current_ntp_time() >> 14
                    ) & 0x00FFFFFF
                    packet.extensions.mid = sender._RTCRtpSender__mid
                    if enc_frame.audio_level is not None:
                        packet.extensions.audio_level = (False, -enc_frame.audio_level)

                    sender._RTCRtpSender__log_debug("> %s", packet)
                    sender._RTCRtpSender__rtp_history[
                        packet.sequence_number % RTP_HISTORY_SIZE
                    ] = packet
                    packet_bytes = packet.serialize(
                        sender._RTCRtpSender__rtp_header_extensions_map
                    )
                    await sender.transport._send_rtp(packet_bytes)

                    sender._RTCRtpSender__ntp_timestamp = clock.current_ntp_time()
                    sender._RTCRtpSender__rtp_timestamp = packet.timestamp
                    sender._RTCRtpSender__octet_count += len(payload)
                    sender._RTCRtpSender__packet_count += 1
                    sequence_number = uint16_add(sequence_number, 1)
        except (asyncio.CancelledError, ConnectionError, MediaStreamError):
            pass
        except Exception:
            tb = traceback.format_exc()
            sender._RTCRtpSender__log_warning(tb)
            print(f"[WEBRTC VIDEO RTP ERROR]\n{tb}", flush=True)

        if sender._RTCRtpSender__track:
            sender._RTCRtpSender__track.stop()
            sender._RTCRtpSender__track = None

        sender._RTCRtpSender__encoder = None
        sender._RTCRtpSender__log_debug("- RTP finished (paced)")
        sender._RTCRtpSender__rtp_exited.set()

    sender._next_encoded_frame = _next_encoded_frame_isolated
    sender._run_rtp = _run_rtp_paced
    return executor
