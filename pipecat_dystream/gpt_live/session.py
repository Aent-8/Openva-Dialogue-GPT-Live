"""Top-level GPT-Live full-duplex session wiring transport, gate, FSM, and pacer."""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from typing import Callable

from .duplex_fsm import DuplexState, DuplexStateMachine
from .metrics import DuplexMetrics
from .pacer import RealizationBlockPacer
from .speech_gate import OutputSpeechGate, UserSpeechDetector
from .transport import AsyncGPTLiveTransport, GPTLiveConfig


class GPTLiveDuplexSession:
    """Drop-in full-duplex GPT-Live backend for RealtimeMSEEngine."""

    def __init__(
        self,
        engine,
        log: Callable[[str], None],
        *,
        config: GPTLiveConfig | None = None,
        instructions: str | None = None,
        use_silero: bool = True,
        metrics: DuplexMetrics | None = None,
        voice_cloner=None,
    ):
        self._engine = engine
        self._log = log
        self._cfg = config or GPTLiveConfig.from_env(instructions_override=instructions)
        self._metrics = metrics or DuplexMetrics()
        self._fsm = DuplexStateMachine(log)
        self._output_gate = OutputSpeechGate(
            use_silero=use_silero,
            hangover_frames=max(4, int(round(self._cfg.output_hangover_ms / 32.0))),
        )
        self._user_detector = UserSpeechDetector(
            use_silero=use_silero,
            bargein_onset_ms=self._cfg.bargein_onset_ms,
            bargein_min_rms=self._cfg.bargein_min_rms,
            bargein_prob=self._cfg.bargein_prob,
            bargein_echo_ratio=self._cfg.bargein_echo_ratio,
        )
        self._pacer = RealizationBlockPacer(
            engine,
            self._fsm,
            self._metrics,
            log,
            commit_horizon_ms=self._cfg.commit_horizon_ms,
            realization_block_ms=self._cfg.realization_block_ms,
            start_cushion_ms=self._cfg.start_cushion_ms,
            conceal_wait_sec=self._cfg.conceal_wait_sec,
        )
        self._transport = AsyncGPTLiveTransport(
            self._cfg,
            self._metrics,
            log,
            on_event=self._handle_server_event,
            on_closed=self._handle_transport_closed,
        )

        self._ready = asyncio.Event()
        self._closed = asyncio.Event()
        self._session_id: str | None = None
        self._last_error: str | None = None
        self._seen_event_types: set[str] = set()
        self._start_task: asyncio.Task | None = None
        self._user_speaking: bool = False
        self._voice_cloner = voice_cloner
        self._vc_q: asyncio.Queue[tuple[str, object, int]] | None = asyncio.Queue() if voice_cloner is not None else None
        self._vc_task: asyncio.Task | None = None
        self._vc_turn_start_mono: float = 0.0
        self._vc_first_emitted: bool = False

    @property
    def closed(self) -> asyncio.Event:
        return self._closed

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and not self._closed.is_set()

    def start(self) -> None:
        if self._start_task is not None and not self._start_task.done():
            return
        self._closed.clear()
        self._ready.clear()
        self._pacer.start()
        if self._voice_cloner is not None and (self._vc_task is None or self._vc_task.done()):
            self._voice_cloner.reset()
            self._vc_task = asyncio.create_task(self._vc_worker_loop(), name="gpt-live-vc-worker")
        self._start_task = asyncio.create_task(self._connect_transport(), name="gpt-live-connect")

    async def _connect_transport(self) -> None:
        try:
            await self._transport.start()
        except Exception as exc:
            self._last_error = repr(exc)
            self._log(f"[GPT-LIVE ERROR] connect failed: {self._last_error}")
            await self._handle_transport_closed(self._last_error)

    async def wait_ready(self, timeout: float | None = None) -> None:
        timeout_sec = timeout or self._cfg.connect_timeout_sec
        ready_wait = asyncio.create_task(self._ready.wait())
        closed_wait = asyncio.create_task(self._closed.wait())
        try:
            done, pending = await asyncio.wait(
                {ready_wait, closed_wait},
                timeout=timeout_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if not done:
                raise RuntimeError("GPT-Live startup timed out waiting for session.started")
            if not self._ready.is_set():
                detail = self._last_error or self._transport.last_error or "connection closed before session.started"
                raise RuntimeError(f"GPT-Live startup failed: {detail}")
        finally:
            for task in (ready_wait, closed_wait):
                if not task.done():
                    task.cancel()

    async def send_audio(self, pcm16: bytes) -> bool:
        if not pcm16:
            return True
        if self._closed.is_set():
            return False

        # 1. Always forward raw mic audio immediately to GPT-Live (never blocked by VAD).
        ok = self._transport.enqueue_mic_16k(pcm16)

        # 2. Run echo-resistant user VAD to track turn-end timestamps & fast barge-in.
        analysis = self._user_detector.process_pcm16(
            pcm16,
            assistant_active=self._fsm.assistant_active,
            assistant_rms=self._output_gate.recent_output_rms,
        )
        now = time.monotonic()
        self._user_speaking = analysis.user_speaking
        if analysis.user_just_stopped:
            # Subtract Silero stop_hangover (8 * 32ms = 256ms) for true acoustic voice end.
            true_end = now - 0.256
            self._metrics.mark_user_voice_end(true_end)
            self._metrics.emit("user_voice_end", true_mono=round(true_end, 4))
        if analysis.bargein_confirmed:
            await self.interrupt(reason="voice_bargein")
        return ok

    async def interrupt(self, *, reason: str = "manual") -> int:
        triggered = self._fsm.on_bargein(source=reason)
        if not triggered and reason != "manual":
            return 0
        self._output_gate.reset_for_bargein()
        self._user_detector.reset_bargein()
        dropped = self._pacer.abort_and_flush()
        if self._vc_q is not None:
            while not self._vc_q.empty():
                try:
                    self._vc_q.get_nowait()
                except asyncio.QueueEmpty:
                    break
            self._vc_q.put_nowait(("reset", None, self._pacer.generation))
        if reason == "voice_bargein":
            self._metrics.inc("bargein_voice_count")
        else:
            self._metrics.inc("bargein_manual_count")
            # Manual UI button click has no user voice on the uplink, so inform GPT-Live explicitly.
            self._transport.enqueue_control({
                "type": "session.instructions.append",
                "event_id": f"interrupt_{uuid.uuid4().hex}",
                "delegation_id": None,
                "content": "用户点击了停止按钮。请立即停止当前回答并保持安静聆听。",
            })
        self._metrics.emit("bargein", reason=reason, dropped_staging_samples=dropped)
        self._log(f"[GPT-LIVE] interrupt reason={reason} dropped_staging_samples={dropped}")
        return dropped

    def record_client_telemetry(self, payload: dict[str, object]) -> None:
        buffered_ms = payload.get("buffered_ahead_ms")
        if isinstance(buffered_ms, (int, float)):
            self._metrics.set_gauge("client_buffered_ahead_ms", float(buffered_ms))
        self._metrics.emit("client_telemetry", **{k: v for k, v in payload.items() if k != "type"})

    async def _handle_server_event(self, event: dict[str, object]) -> None:
        event_type = str(event.get("type", ""))
        if event_type not in self._seen_event_types:
            self._seen_event_types.add(event_type)
            self._log(f"[GPT-LIVE EVENT] first seen type={event_type}")

        if event_type == "session.started":
            session = event.get("session") or {}
            self._session_id = session.get("id") if isinstance(session, dict) else None
            rtt_ms = None
            if self._transport.session_start_sent_at > 0.0:
                rtt_ms = round((time.monotonic() - self._transport.session_start_sent_at) * 1000.0, 1)
                self._metrics.set_gauge("cloud_ws_rtt_ms", rtt_ms)
                self._metrics.emit("cloud_handshake_rtt", cloud_ws_rtt_ms=rtt_ms)
            self._ready.set()
            self._log(f"[GPT-LIVE] session.started id={self._session_id} cloud_ws_rtt_ms={rtt_ms}")
            return

        if event_type == "session.output_audio.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                self._metrics.inc("downlink_deltas")
                pcm_model = base64.b64decode(delta)
                audio_16k = self._transport.decode_model_to_16k(pcm_model)
                self._process_output_audio(audio_16k)
            return

        if event_type == "session.output_transcript.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                self._output_gate.hint_cloud_speech_intent(time.monotonic())
                self._metrics.emit("output_transcript_delta", delta=delta)
            return

        if event_type == "session.input_transcript.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                self._metrics.emit("input_transcript_delta", delta=delta)
            return

        if event_type == "error":
            error = event.get("error") or event
            self._last_error = str(error)
            self._log(f"[GPT-LIVE ERROR] server error: {self._last_error}")
            return

        if event_type == "session.closed":
            await self._handle_transport_closed("server sent session.closed")

    def _process_output_audio(self, audio_16k) -> None:
        now = time.monotonic()
        for ev in self._output_gate.process(audio_16k):
            if ev.kind == "silence":
                self._metrics.inc("downlink_silence_frames")
                drain_ms = self._fsm.on_downlink_silence(
                    self._output_gate.consecutive_silent_ms, now, user_speaking=self._user_speaking
                )
                if drain_ms is not None:
                    self._metrics.set_gauge("last_bargein_drain_ms", drain_ms)
                    self._metrics.emit("bargein_drain_done", drain_ms=round(drain_ms, 1))
            elif ev.kind == "speech_start":
                self._metrics.inc("downlink_voiced_frames")
                if self._fsm.on_model_speech_start(now, user_speaking=self._user_speaking):
                    self._metrics.mark_cloud_speech_start(now)
                    if ev.audio is not None:
                        if self._vc_q is not None:
                            self._vc_turn_start_mono = now
                            self._vc_first_emitted = False
                            self._vc_q.put_nowait(("start_chunk", ev.audio, self._pacer.generation))
                        else:
                            self._pacer.push_voiced(ev.audio, self._pacer.generation)
                else:
                    # Still draining interrupted old turn; reset gate to detect next silence gap.
                    self._output_gate.reset_for_bargein()
            elif ev.kind == "speech_audio":
                self._metrics.inc("downlink_voiced_frames")
                if self._fsm.can_commit and ev.audio is not None:
                    if self._vc_q is not None:
                        self._vc_q.put_nowait(("chunk", ev.audio, self._pacer.generation))
                    else:
                        self._pacer.push_voiced(ev.audio, self._pacer.generation)
            elif ev.kind == "speech_end":
                if self._fsm.state == DuplexState.BARGEIN_DRAIN:
                    drain_ms = self._fsm.on_downlink_silence(999.0, now)
                    if drain_ms is not None:
                        self._metrics.set_gauge("last_bargein_drain_ms", drain_ms)
                elif self._fsm.can_commit:
                    if self._vc_q is not None:
                        self._vc_q.put_nowait(("flush", None, self._pacer.generation))
                    else:
                        self._pacer.mark_speech_ended(self._pacer.generation)

    async def _handle_transport_closed(self, reason: str | None) -> None:
        self._ready.clear()
        self._closed.set()
        if reason:
            self._last_error = reason
            self._log(f"[GPT-LIVE] session closed reason={reason}")

    async def _vc_worker_loop(self) -> None:
        assert self._vc_q is not None and self._voice_cloner is not None
        try:
            while not self._closed.is_set():
                kind, payload, gen = await self._vc_q.get()
                if kind == "reset":
                    await asyncio.to_thread(self._voice_cloner.reset)
                    continue
                if gen != self._pacer.generation:
                    continue
                if kind == "start_chunk":
                    await asyncio.to_thread(self._voice_cloner.reset)
                    if gen != self._pacer.generation:
                        continue
                    out, compute_ms = await asyncio.to_thread(self._voice_cloner.process_chunk, payload)
                elif kind == "chunk":
                    out, compute_ms = await asyncio.to_thread(self._voice_cloner.process_chunk, payload)
                elif kind == "flush":
                    out, compute_ms = await asyncio.to_thread(self._voice_cloner.flush)
                else:
                    continue

                if gen != self._pacer.generation or not self._fsm.can_commit:
                    continue

                if out is not None and len(out) > 0:
                    if not self._vc_first_emitted and self._vc_turn_start_mono > 0.0:
                        self._vc_first_emitted = True
                        vc_delay_ms = round((time.monotonic() - self._vc_turn_start_mono) * 1000.0, 1)
                        self._metrics.set_gauge("last_vc_first_audio_ms", vc_delay_ms)
                        self._metrics.emit(
                            "vc_first_audio",
                            vc_first_audio_ms=vc_delay_ms,
                            vc_compute_ms=round(compute_ms, 1),
                            out_ms=round(len(out) * 1000.0 / 16000.0, 1),
                        )
                    self._pacer.push_voiced(out, gen)
                if kind == "flush":
                    self._pacer.mark_speech_ended(gen)
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        self._ready.clear()
        self._closed.set()
        if self._vc_task is not None and not self._vc_task.done():
            self._vc_task.cancel()
            try:
                await self._vc_task
            except asyncio.CancelledError:
                pass
            self._vc_task = None
        await self._pacer.close()
        await self._transport.close()
        self._metrics.close()

    def health_snapshot(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "model": self._cfg.model,
            "voice": self._cfg.voice,
            "voice_id": self._cfg.voice_id or None,
            "vc_enabled": self._voice_cloner is not None,
            "audio_rate": self._cfg.audio_rate,
            "session_id": self._session_id,
            "last_error": self._last_error,
            "fsm": self._fsm.snapshot(),
            "pacer": self._pacer.snapshot(),
            "metrics": self._metrics.snapshot(),
        }
