"""Deterministic unit tests for the GPT-Live full-duplex engine."""

from __future__ import annotations

import asyncio
import base64
import unittest

import numpy as np

from pipecat_dystream.gpt_live.duplex_fsm import DuplexIntent, DuplexState, DuplexStateMachine
from pipecat_dystream.gpt_live.metrics import DuplexMetrics
from pipecat_dystream.gpt_live.pacer import HOP_SAMPLES_16K, RealizationBlockPacer
from pipecat_dystream.gpt_live.session import GPTLiveDuplexSession
from pipecat_dystream.gpt_live.speech_gate import (
    FRAME_SAMPLES_16K,
    OutputSpeechGate,
    UserSpeechDetector,
)
from pipecat_dystream.gpt_live.transport import GPTLiveConfig


class FakeEngine:
    def __init__(self, *, idle_feed_buf_samples: int = 5120):
        self.begin_calls = 0
        self.end_calls = 0
        self.interrupt_calls = 0
        self.clear_pipe_calls = 0
        self.enqueued: list[np.ndarray] = []
        self.speaker_samples = 0
        self.audio_q_samples = 0
        self.feed_audio_buf_samples = idle_feed_buf_samples

    def begin_assistant_turn(self):
        self.begin_calls += 1

    def enqueue_speaker_audio(self, x16: np.ndarray):
        arr = np.asarray(x16, dtype=np.float32).copy()
        self.enqueued.append(arr)
        self.speaker_samples += int(arr.size)

    def end_assistant_turn(self):
        self.end_calls += 1

    def interrupt_assistant(self) -> int:
        self.interrupt_calls += 1
        dropped = self.speaker_samples
        self.speaker_samples = 0
        return dropped

    def clear_client_pipe_backlogs(self) -> int:
        self.clear_pipe_calls += 1
        return 1

    def consume_hop(self, samples: int = HOP_SAMPLES_16K) -> None:
        self.speaker_samples = max(0, self.speaker_samples - samples)

    def queued_audio_snapshot(self):
        total = self.speaker_samples + self.feed_audio_buf_samples + self.audio_q_samples
        return {
            "speaker_samples": self.speaker_samples,
            "feed_audio_buf_samples": self.feed_audio_buf_samples,
            "audio_q_samples": self.audio_q_samples,
            "total_audio_samples": total,
            "total_audio_ms": total * 1000.0 / 16000.0,
        }


def make_sine_f32(samples: int, amp: float = 0.15, freq: float = 440.0) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32) / 16000.0
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def make_pcm16(samples: int, amp: float = 0.15, freq: float = 300.0) -> bytes:
    x = make_sine_f32(samples, amp=amp, freq=freq)
    return np.clip(x * 32767.0, -32768, 32767).astype("<i2").tobytes()


def energy_scorer(frame: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float32))))
    return 0.95 if rms >= 0.01 else 0.02


class GPTLiveDuplexTests(unittest.TestCase):
    def make_config(self) -> GPTLiveConfig:
        return GPTLiveConfig(
            api_key="test-key",
            base_url="https://api.openai.com/v1",
            model="gpt-live-1.1",
            voice="marin",
            voice_id="",
            audio_rate=16_000,
            instructions="test",
            proxy_url="",
            connect_host="",
            connect_port=0,
            connect_timeout_sec=5.0,
            commit_horizon_ms=400,
            realization_block_ms=800,
            start_cushion_ms=200,
            bargein_onset_ms=192,
            bargein_min_rms=0.012,
            bargein_prob=0.72,
            bargein_echo_ratio=0.35,
            output_hangover_ms=320,
        )

    def test_continuous_silence_never_opens_assistant_turn(self):
        engine = FakeEngine()
        logs: list[str] = []
        session = GPTLiveDuplexSession(
            engine,
            logs.append,
            config=self.make_config(),
            use_silero=False,
            metrics=DuplexMetrics(log_path=""),
        )
        session._output_gate = OutputSpeechGate(scorer=energy_scorer)

        # Simulate 5 seconds of GPT-Live near-zero duplex silence deltas (rms ~ 1e-6)
        silence = np.full(1600, 1e-6, dtype=np.float32)
        for _ in range(50):
            session._process_output_audio(silence)
            session._pacer.step_once()

        self.assertEqual(engine.begin_calls, 0)
        self.assertEqual(session._fsm.state, DuplexState.LISTEN)
        self.assertGreater(session._metrics.counters["downlink_silence_frames"], 100)

    def test_bursty_2400ms_speech_zero_drops_and_bounded_horizon(self):
        engine = FakeEngine(idle_feed_buf_samples=5120)  # 320ms idle buffer
        logs: list[str] = []
        metrics = DuplexMetrics(log_path="")
        fsm = DuplexStateMachine(logs.append)
        pacer = RealizationBlockPacer(
            engine,
            fsm,
            metrics,
            logs.append,
            commit_horizon_ms=400,
            realization_block_ms=800,
        )

        # Cloud delivers 2.4 seconds of voiced speech in one burst (38,400 samples)
        burst = make_sine_f32(38_400, amp=0.2)
        self.assertTrue(fsm.on_model_speech_start(1.0))
        pacer.push_voiced(burst, pacer.generation)
        pacer.mark_speech_ended(pacer.generation)

        # Step 1: must immediately commit first hop despite idle_feed_buf_samples=5120,
        # and stop at commit_horizon_ms=400 (2 hops = 6400 samples).
        pacer.step_once()
        self.assertEqual(engine.begin_calls, 1)
        self.assertEqual(engine.speaker_samples, 6400)
        self.assertEqual(fsm.state, DuplexState.RESPOND_CONTINUE)
        self.assertAlmostEqual(pacer.staging_ms, 2000.0, delta=1.0)

        # Drain hop by hop at real-time cadence; verify zero samples dropped
        steps = 0
        while engine.end_calls == 0 and steps < 50:
            engine.consume_hop(HOP_SAMPLES_16K)
            pacer.step_once()
            self.assertLessEqual(engine.speaker_samples, 6400)
            steps += 1

        self.assertEqual(engine.end_calls, 1)
        self.assertEqual(fsm.state, DuplexState.LISTEN)
        total_committed = sum(arr.size for arr in engine.enqueued)
        self.assertEqual(total_committed, 38_400)
        self.assertEqual(metrics.counters["realization_blocks_committed"], 3)

    def test_echo_rejected_and_real_bargein_flushes_without_permanent_mute(self):
        async def run():
            engine = FakeEngine(idle_feed_buf_samples=0)
            logs: list[str] = []
            session = GPTLiveDuplexSession(
                engine,
                logs.append,
                config=self.make_config(),
                use_silero=False,
                metrics=DuplexMetrics(log_path=""),
            )
            session._output_gate = OutputSpeechGate(scorer=energy_scorer)
            session._user_detector = UserSpeechDetector(
                scorer=energy_scorer,
                bargein_onset_ms=192,
                bargein_min_rms=0.012,
                bargein_echo_ratio=0.35,
            )

            # 1. Model bursts 1.6s of speech (rms ~ 0.14)
            session._process_output_audio(make_sine_f32(25_600, amp=0.2))
            session._pacer.step_once()
            self.assertEqual(engine.begin_calls, 1)
            self.assertEqual(session._fsm.state, DuplexState.RESPOND_CONTINUE)
            self.assertGreater(session._pacer.staging_ms, 900.0)

            # 2. Low-level speaker echo (amp=0.04, rms~0.028 < 0.35 * 0.14 = 0.049) must NOT barge in
            echo_pcm = make_pcm16(FRAME_SAMPLES_16K * 8, amp=0.04)
            await session.send_audio(echo_pcm)
            self.assertEqual(engine.interrupt_calls, 0)
            self.assertEqual(session._fsm.state, DuplexState.RESPOND_CONTINUE)

            # 3. Loud sustained user speech (256ms = 8 frames, amp=0.25) triggers voice_bargein
            user_pcm = make_pcm16(FRAME_SAMPLES_16K * 8, amp=0.25)
            await session.send_audio(user_pcm)
            self.assertEqual(engine.interrupt_calls, 1)
            self.assertEqual(engine.clear_pipe_calls, 1)
            self.assertEqual(session._pacer.staging_ms, 0.0)
            self.assertEqual(session._fsm.state, DuplexState.BARGEIN_DRAIN)
            # Voice barge-in must NOT spam session.instructions.append
            self.assertTrue(session._transport._control_q.empty())

            # 4. Stale in-flight voiced deltas during drain are ignored
            session._process_output_audio(make_sine_f32(FRAME_SAMPLES_16K * 4, amp=0.2))
            self.assertEqual(session._pacer.staging_ms, 0.0)

            # 5. Once cloud yields (>= 128ms silence), FSM returns to LISTEN cleanly
            session._process_output_audio(np.zeros(FRAME_SAMPLES_16K * 5, dtype=np.float32))
            self.assertEqual(session._fsm.state, DuplexState.LISTEN)

            # 6. Next assistant reply starts immediately (proves no permanent mute bug!)
            session._process_output_audio(make_sine_f32(6400, amp=0.2))
            session._pacer.step_once()
            self.assertEqual(engine.begin_calls, 2)
            self.assertEqual(session._fsm.state, DuplexState.RESPOND_CONTINUE)

        asyncio.run(run())

    def test_manual_interrupt_sends_control_instruction(self):
        async def run():
            engine = FakeEngine(idle_feed_buf_samples=0)
            session = GPTLiveDuplexSession(
                engine,
                lambda _: None,
                config=self.make_config(),
                use_silero=False,
                metrics=DuplexMetrics(log_path=""),
            )
            session._output_gate = OutputSpeechGate(scorer=energy_scorer)
            session._process_output_audio(make_sine_f32(6400, amp=0.2))
            session._pacer.step_once()
            await session.interrupt(reason="manual")
            self.assertEqual(engine.interrupt_calls, 1)
            self.assertFalse(session._transport._control_q.empty())
            ctrl = session._transport._control_q.get_nowait()
            self.assertEqual(ctrl["type"], "session.instructions.append")

        asyncio.run(run())

    def test_bargein_drain_stays_latched_while_user_still_speaking(self):
        fsm = DuplexStateMachine(lambda _: None, drain_silence_ms=128.0, max_drain_ms=550.0)
        self.assertTrue(fsm.on_model_speech_start(1.0))
        self.assertTrue(fsm.on_bargein(source="voice_bargein", now=1.2))
        # Even 1.5s later, if user is still speaking and cloud hasn't sent silence, stay in BARGEIN_DRAIN
        self.assertFalse(fsm.on_model_speech_start(2.7, user_speaking=True))
        self.assertEqual(fsm.state, DuplexState.BARGEIN_DRAIN)
        # Once cloud emits 128ms silence, immediately return to LISTEN even if user is still finishing
        drain_ms = fsm.on_downlink_silence(128.0, now=2.8, user_speaking=True)
        self.assertIsNotNone(drain_ms)
        self.assertEqual(fsm.state, DuplexState.LISTEN)

    def test_start_cushion_and_underrun_concealment(self):
        engine = FakeEngine(idle_feed_buf_samples=0)
        metrics = DuplexMetrics(log_path="")
        fsm = DuplexStateMachine(lambda _: None)
        pacer = RealizationBlockPacer(
            engine,
            fsm,
            metrics,
            lambda _: None,
            commit_horizon_ms=600,
            start_cushion_ms=320,
            conceal_wait_sec=0.0,
        )
        self.assertTrue(fsm.on_model_speech_start(1.0))
        pacer.push_voiced(make_sine_f32(3200, amp=0.2), pacer.generation)
        self.assertFalse(pacer.step_once())
        self.assertEqual(engine.begin_calls, 0)
        pacer.push_voiced(make_sine_f32(2560, amp=0.2), pacer.generation)
        self.assertTrue(pacer.step_once())
        self.assertEqual(engine.begin_calls, 1)
        self.assertEqual(engine.speaker_samples, 3200)
        self.assertAlmostEqual(pacer.staging_ms, 160.0, delta=1.0)
        engine.consume_hop(3200)
        self.assertTrue(pacer.step_once())
        self.assertEqual(engine.speaker_samples, 3200)
        self.assertEqual(metrics.counters.get("underrun_conceal_hops"), 1)

    def test_silero_onnx_loads_and_rejects_silence(self):
        gate = OutputSpeechGate(use_silero=True)
        detector = UserSpeechDetector(use_silero=True)
        events = gate.process(np.full(FRAME_SAMPLES_16K * 4, 1e-5, dtype=np.float32))
        self.assertTrue(all(ev.kind == "silence" for ev in events))
        analysis = detector.process_pcm16(
            bytes(FRAME_SAMPLES_16K * 2 * 4),
            assistant_active=True,
            assistant_rms=0.0,
        )
        self.assertFalse(analysis.user_speaking)
        self.assertFalse(analysis.bargein_confirmed)


if __name__ == "__main__":
    unittest.main()

    def test_voice_cloner_streaming_and_bargein_isolation(self):
        class FakeCloner:
            def __init__(self):
                self.buf = []
                self.resets = 0
                self.flushes = 0

            def reset(self):
                self.buf.clear()
                self.resets += 1

            def process_chunk(self, samples):
                # Emits scaled copy once >= 3200 samples accumulated
                self.buf.append(samples.copy())
                cat = np.concatenate(self.buf)
                if cat.size >= 3200:
                    self.buf.clear()
                    return (cat * 0.5).astype(np.float32), 12.0
                return None, 1.0

            def flush(self):
                self.flushes += 1
                if not self.buf:
                    return None, 0.5
                cat = np.concatenate(self.buf)
                self.buf.clear()
                return (cat * 0.5).astype(np.float32), 5.0

        async def run():
            engine = FakeEngine()
            metrics = DuplexMetrics(log_path="")
            cloner = FakeCloner()
            sess = GPTLiveDuplexSession(
                engine,
                lambda _: None,
                config=self.make_config(),
                use_silero=False,
                metrics=metrics,
                voice_cloner=cloner,
            )
            sess._pacer.start()
            sess._vc_task = asyncio.create_task(sess._vc_worker_loop())
            try:
                # Feed 320ms voiced audio -> should convert and commit 1 hop
                voiced = make_sine_f32(5120, amp=0.2)
                sess._process_output_audio(voiced)
                await asyncio.sleep(0.15)
                self.assertGreaterEqual(engine.turn_begins, 1)
                self.assertGreaterEqual(len(engine.speaker_chunks), 1)
                # Barge-in must reset cloner and flush pacer cleanly
                resets_before = cloner.resets
                await sess.interrupt(reason="manual")
                await asyncio.sleep(0.08)
                self.assertGreater(cloner.resets, resets_before)
            finally:
                await sess.close()

        asyncio.run(run())
