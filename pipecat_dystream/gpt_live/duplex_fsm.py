"""Four-state full-duplex intent and realization state machine for GPT-Live."""

from __future__ import annotations

import time
from enum import Enum
from typing import Callable


class DuplexState(str, Enum):
    LISTEN = "listen"
    RESPOND_START = "respond_start"
    RESPOND_CONTINUE = "respond_continue"
    BARGEIN_DRAIN = "bargein_drain"


class DuplexIntent(str, Enum):
    LISTEN = "listen"
    RESPOND_START = "respond_start"
    RESPOND_CONTINUE = "respond_continue"
    STOP = "stop"


class DuplexStateMachine:
    """Coordinates GPT-Live native turn-taking with local avatar realization."""

    def __init__(
        self,
        log: Callable[[str], None],
        *,
        drain_silence_ms: float = 128.0,
        max_drain_ms: float = 550.0,
    ):
        self._log = log
        self._drain_silence_ms = float(drain_silence_ms)
        self._max_drain_ms = float(max_drain_ms)
        self._state = DuplexState.LISTEN
        self._intent = DuplexIntent.LISTEN
        self._drain_started_at = 0.0
        self._drain_user_last_spoke_at = 0.0
        self._turn_seq = 0
        self._last_bargein_source: str | None = None

    @property
    def state(self) -> DuplexState:
        return self._state

    @property
    def intent(self) -> DuplexIntent:
        return self._intent

    @property
    def assistant_active(self) -> bool:
        return self._state in (DuplexState.RESPOND_START, DuplexState.RESPOND_CONTINUE)

    @property
    def can_commit(self) -> bool:
        return self._state in (DuplexState.RESPOND_START, DuplexState.RESPOND_CONTINUE)

    def on_model_speech_start(self, now: float | None = None, *, user_speaking: bool = False) -> bool:
        """Accept cloud speech onset unless draining an interrupted turn."""
        now = time.monotonic() if now is None else now
        if self._state == DuplexState.BARGEIN_DRAIN:
            if user_speaking:
                self._drain_user_last_spoke_at = now
                return False
            anchor = max(self._drain_started_at, self._drain_user_last_spoke_at)
            if (now - anchor) * 1000.0 < self._max_drain_ms:
                return False
            self._finish_drain(now, reason="max_drain_timeout")

        if self._state == DuplexState.LISTEN:
            self._turn_seq += 1
            self._state = DuplexState.RESPOND_START
            self._intent = DuplexIntent.RESPOND_START
            self._log(f"[GPT-LIVE FSM] LISTEN -> RESPOND_START turn={self._turn_seq}")
            return True
        return True

    def on_first_hop_committed(self) -> None:
        if self._state == DuplexState.RESPOND_START:
            self._state = DuplexState.RESPOND_CONTINUE
            self._intent = DuplexIntent.RESPOND_CONTINUE
            self._log(f"[GPT-LIVE FSM] RESPOND_START -> RESPOND_CONTINUE turn={self._turn_seq}")

    def on_turn_drained_to_idle(self) -> None:
        if self._state in (DuplexState.RESPOND_START, DuplexState.RESPOND_CONTINUE):
            self._state = DuplexState.LISTEN
            self._intent = DuplexIntent.LISTEN
            self._log(f"[GPT-LIVE FSM] SPEAKING -> LISTEN turn={self._turn_seq}")

    def on_bargein(self, *, source: str, now: float | None = None) -> bool:
        """Trigger fast local stop + drain window. Never permanently mutes output."""
        now = time.monotonic() if now is None else now
        if not self.assistant_active:
            return False
        self._state = DuplexState.BARGEIN_DRAIN
        self._intent = DuplexIntent.STOP
        self._drain_started_at = now
        self._drain_user_last_spoke_at = now if source == "voice_bargein" else 0.0
        self._last_bargein_source = source
        self._log(f"[GPT-LIVE FSM] SPEAKING -> BARGEIN_DRAIN source={source} turn={self._turn_seq}")
        return True

    def on_downlink_silence(
        self,
        consecutive_silent_ms: float,
        now: float | None = None,
        *,
        user_speaking: bool = False,
    ) -> float | None:
        """Release BARGEIN_DRAIN as soon as cloud confirms silence or post-speech timeout elapses."""
        if self._state != DuplexState.BARGEIN_DRAIN:
            return None
        now = time.monotonic() if now is None else now
        if consecutive_silent_ms >= self._drain_silence_ms:
            return self._finish_drain(now, reason="cloud_silence")
        if user_speaking:
            self._drain_user_last_spoke_at = now
            return None
        anchor = max(self._drain_started_at, self._drain_user_last_spoke_at)
        if (now - anchor) * 1000.0 >= self._max_drain_ms:
            return self._finish_drain(now, reason="max_drain_timeout")
        return None

    def _finish_drain(self, now: float, *, reason: str) -> float:
        elapsed_ms = max(0.0, (now - self._drain_started_at) * 1000.0)
        self._state = DuplexState.LISTEN
        self._intent = DuplexIntent.LISTEN
        self._log(
            f"[GPT-LIVE FSM] BARGEIN_DRAIN -> LISTEN reason={reason} drain_ms={elapsed_ms:.1f}"
        )
        return elapsed_ms

    def snapshot(self) -> dict[str, object]:
        return {
            "state": self._state.value,
            "intent": self._intent.value,
            "turn_seq": self._turn_seq,
            "last_bargein_source": self._last_bargein_source,
        }
