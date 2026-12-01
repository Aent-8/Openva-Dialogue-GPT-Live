"""Acoustic + Silero VAD gating for full-duplex GPT-Live output and mic input."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np


FRAME_SAMPLES_16K = 512  # 32 ms @ 16 kHz (Silero ONNX native frame size)
SAMPLE_RATE_16K = 16_000


def _rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float32))))


def build_silero_scorer() -> Callable[[np.ndarray], float]:
    """Load a dedicated Silero ONNX instance (independent RNN state per stream)."""
    from importlib import resources
    from pipecat.audio.vad.silero import SileroOnnxModel

    model_path = str(resources.files("pipecat.audio.vad.data").joinpath("silero_vad.onnx"))
    model = SileroOnnxModel(model_path, force_onnx_cpu=True)

    def score(frame_f32: np.ndarray) -> float:
        return float(model(frame_f32, SAMPLE_RATE_16K))

    return score


@dataclass(frozen=True)
class GateEvent:
    kind: str  # "speech_start" | "speech_audio" | "speech_end" | "silence"
    audio: np.ndarray | None = None
    rms: float = 0.0
    prob: float = 0.0


class OutputSpeechGate:
    """Separates GPT-Live's continuous duplex silence stream from actual speech.

    GPT-Live streams audio deltas continuously even while listening (near-zero
    silence). Only confirmed voiced frames emit speech_start/speech_audio; pure
    silence never opens an assistant turn on DyStream.
    """

    def __init__(
        self,
        *,
        scorer: Callable[[np.ndarray], float] | None = None,
        use_silero: bool = True,
        onset_frames: int = 2,
        hangover_frames: int = 10,
        onset_prob: float = 0.40,
        sustain_prob: float = 0.22,
        min_rms: float = 0.0025,
        energy_override_rms: float = 0.015,
    ):
        self._scorer = scorer if scorer is not None else (build_silero_scorer() if use_silero else None)
        self._onset_frames = max(1, int(onset_frames))
        self._hangover_frames = max(1, int(hangover_frames))
        self._onset_prob = float(onset_prob)
        self._sustain_prob = float(sustain_prob)
        self._min_rms = float(min_rms)
        self._energy_override_rms = float(energy_override_rms)

        self._remainder = np.zeros(0, dtype=np.float32)
        self._preroll: deque[np.ndarray] = deque(maxlen=1)
        self._onset_buf: list[np.ndarray] = []
        self._speaking = False
        self._silent_frames = 0
        self._recent_rms = 0.0
        self._fast_onset_until = 0.0

    @property
    def speaking(self) -> bool:
        return self._speaking

    @property
    def consecutive_silent_ms(self) -> float:
        return self._silent_frames * (FRAME_SAMPLES_16K * 1000.0 / SAMPLE_RATE_16K)

    @property
    def recent_output_rms(self) -> float:
        return self._recent_rms

    def hint_cloud_speech_intent(self, now: float, window_sec: float = 0.6) -> None:
        """Allow 1-frame (32ms) fast onset when GPT-Live emits output_transcript.delta."""
        self._fast_onset_until = max(self._fast_onset_until, now + window_sec)

    def reset_for_bargein(self) -> None:
        """Reset local speaking state when entering barge-in drain."""
        self._speaking = False
        self._onset_buf.clear()
        self._preroll.clear()
        self._silent_frames = 0
        self._recent_rms = 0.0

    def process(self, audio_16k: np.ndarray) -> list[GateEvent]:
        """Ingest 16kHz float32 audio and yield frame-level gate events."""
        chunk = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return []
        if self._remainder.size > 0:
            chunk = np.concatenate((self._remainder, chunk))

        events: list[GateEvent] = []
        offset = 0
        total = chunk.size
        while offset + FRAME_SAMPLES_16K <= total:
            frame = chunk[offset : offset + FRAME_SAMPLES_16K]
            offset += FRAME_SAMPLES_16K
            events.extend(self._process_frame(frame))

        self._remainder = chunk[offset:].copy() if offset < total else np.zeros(0, dtype=np.float32)
        return events

    def _is_voiced(self, frame: np.ndarray, rms_val: float, prob: float) -> bool:
        if rms_val < self._min_rms:
            return False
        if self._scorer is None:
            return True
        threshold = self._sustain_prob if self._speaking else self._onset_prob
        return prob >= threshold or rms_val >= self._energy_override_rms

    def _process_frame(self, frame: np.ndarray) -> list[GateEvent]:
        rms_val = _rms(frame)
        prob = self._scorer(frame) if (self._scorer is not None and rms_val >= self._min_rms * 0.5) else 0.0
        voiced = self._is_voiced(frame, rms_val, prob)

        if voiced:
            self._silent_frames = 0
            self._recent_rms = 0.7 * self._recent_rms + 0.3 * rms_val
            if not self._speaking:
                self._onset_buf.append(frame.copy())
                import time as _time
                needed = 1 if _time.monotonic() <= self._fast_onset_until else self._onset_frames
                if len(self._onset_buf) >= needed:
                    lead = list(self._preroll) + self._onset_buf
                    self._preroll.clear()
                    self._onset_buf.clear()
                    self._speaking = True
                    return [GateEvent("speech_start", np.concatenate(lead), rms=rms_val, prob=prob)]
                return []
            return [GateEvent("speech_audio", frame.copy(), rms=rms_val, prob=prob)]

        # Non-voiced frame
        self._silent_frames += 1
        self._recent_rms *= 0.8
        if self._speaking:
            if self._silent_frames >= self._hangover_frames:
                self._speaking = False
                self._preroll.clear()
                self._preroll.append(frame.copy())
                return [GateEvent("speech_end", None, rms=rms_val, prob=prob)]
            # Keep short intra-word pauses intact inside speech stream
            return [GateEvent("speech_audio", frame.copy(), rms=rms_val, prob=prob)]

        if self._onset_buf:
            self._preroll.clear()
            self._preroll.append(self._onset_buf[-1])
            self._onset_buf.clear()
        self._preroll.append(frame.copy())
        return [GateEvent("silence", None, rms=rms_val, prob=prob)]


@dataclass(frozen=True)
class UserAudioAnalysis:
    user_speaking: bool
    user_just_stopped: bool
    bargein_confirmed: bool
    rms: float
    prob: float


class UserSpeechDetector:
    """Echo-resistant user speech & sustained barge-in detector (32ms frames)."""

    def __init__(
        self,
        *,
        scorer: Callable[[np.ndarray], float] | None = None,
        use_silero: bool = True,
        speech_prob: float = 0.50,
        speech_min_rms: float = 0.005,
        stop_hangover_frames: int = 8,
        bargein_prob: float = 0.72,
        bargein_min_rms: float = 0.012,
        bargein_echo_ratio: float = 0.35,
        bargein_onset_ms: int = 192,
    ):
        self._scorer = scorer if scorer is not None else (build_silero_scorer() if use_silero else None)
        self._speech_prob = float(speech_prob)
        self._speech_min_rms = float(speech_min_rms)
        self._stop_hangover_frames = max(1, int(stop_hangover_frames))
        self._bargein_prob = float(bargein_prob)
        self._bargein_min_rms = float(bargein_min_rms)
        self._bargein_echo_ratio = float(bargein_echo_ratio)
        self._bargein_target_frames = max(1, int(round(bargein_onset_ms / 32.0)))

        self._remainder = np.zeros(0, dtype=np.float32)
        self._user_speaking = False
        self._silent_frames = 0
        self._bargein_score = 0

    def reset_bargein(self) -> None:
        self._bargein_score = 0

    def process_pcm16(
        self,
        pcm16: bytes,
        *,
        assistant_active: bool,
        assistant_rms: float,
    ) -> UserAudioAnalysis:
        if not pcm16:
            return UserAudioAnalysis(self._user_speaking, False, False, 0.0, 0.0)
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if self._remainder.size > 0:
            samples = np.concatenate((self._remainder, samples))

        just_stopped = False
        bargein_confirmed = False
        last_rms = 0.0
        last_prob = 0.0
        offset = 0
        total = samples.size

        while offset + FRAME_SAMPLES_16K <= total:
            frame = samples[offset : offset + FRAME_SAMPLES_16K]
            offset += FRAME_SAMPLES_16K
            last_rms = _rms(frame)
            last_prob = (
                self._scorer(frame)
                if (self._scorer is not None and last_rms >= self._speech_min_rms * 0.5)
                else 0.0
            )
            voiced = last_rms >= self._speech_min_rms and (
                self._scorer is None or last_prob >= self._speech_prob
            )
            if voiced:
                self._user_speaking = True
                self._silent_frames = 0
            else:
                self._silent_frames += 1
                if self._user_speaking and self._silent_frames >= self._stop_hangover_frames:
                    self._user_speaking = False
                    just_stopped = True

            if assistant_active:
                echo_floor = max(self._bargein_min_rms, self._bargein_echo_ratio * assistant_rms)
                strong_user = last_rms >= echo_floor and (
                    self._scorer is None or last_prob >= self._bargein_prob
                )
                if strong_user:
                    self._bargein_score = min(self._bargein_target_frames, self._bargein_score + 1)
                    if self._bargein_score >= self._bargein_target_frames:
                        bargein_confirmed = True
                        self._bargein_score = 0
                else:
                    self._bargein_score = max(0, self._bargein_score - 1)
            else:
                self._bargein_score = 0

        self._remainder = samples[offset:].copy() if offset < total else np.zeros(0, dtype=np.float32)
        return UserAudioAnalysis(
            user_speaking=self._user_speaking,
            user_just_stopped=just_stopped,
            bargein_confirmed=bargein_confirmed,
            rms=last_rms,
            prob=last_prob,
        )
