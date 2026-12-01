"""Full-duplex asyncio WebSocket transport for OpenAI GPT-Live."""

from __future__ import annotations

import asyncio
import audioop
import base64
import json
import os
import socket
import time
import uuid
from dataclasses import dataclass
from typing import Awaitable, Callable
from urllib.parse import urlparse, urlunparse

import numpy as np

from .metrics import DuplexMetrics


APP_SAMPLE_RATE = 16_000
UPLINK_FRAME_MS = 40
UPLINK_FRAME_BYTES_16K = APP_SAMPLE_RATE * 2 * UPLINK_FRAME_MS // 1000  # 1280 bytes
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-live-1.1"
DEFAULT_VOICE = "marin"
DEFAULT_INSTRUCTIONS = (
    "你是中文课堂讲解助手，处于自然的全双工语音对话中。"
    "在用户说话时安静聆听；判断用户已经表达完核心问题时迅速自然地回应。"
    "一旦用户继续补充或中途打断你，立刻停止当前回答并优先听取用户最新内容。"
    "只使用简洁自然的口语，不朗读 JSON、Markdown 或控制协议。"
)


@dataclass(frozen=True)
class GPTLiveConfig:
    api_key: str
    base_url: str
    model: str
    voice: str
    voice_id: str
    audio_rate: int
    instructions: str
    proxy_url: str
    connect_host: str
    connect_port: int
    connect_timeout_sec: float
    commit_horizon_ms: int
    realization_block_ms: int
    start_cushion_ms: int
    bargein_onset_ms: int
    bargein_min_rms: float
    bargein_prob: float
    bargein_echo_ratio: float
    output_hangover_ms: int
    conceal_wait_sec: float = 0.24

    @classmethod
    def from_env(cls, *, instructions_override: str | None = None) -> "GPTLiveConfig":
        api_key = (os.getenv("OPENAI_API_KEY") or os.getenv("GPT_LIVE_API_KEY", "")).strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY or GPT_LIVE_API_KEY is required")
        base_url = (
            os.getenv("GPT_LIVE_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_BASE_URL
        ).strip().rstrip("/") or DEFAULT_BASE_URL
        audio_rate = int(os.getenv("GPT_LIVE_AUDIO_RATE", "24000"))
        if audio_rate not in {16_000, 24_000}:
            raise ValueError("GPT_LIVE_AUDIO_RATE must be 16000 or 24000")
        connect_port_raw = os.getenv("GPT_LIVE_CONNECT_PORT", "").strip()
        instructions = (
            (instructions_override or "").strip()
            or os.getenv("GPT_LIVE_INSTRUCTIONS", DEFAULT_INSTRUCTIONS).strip()
            or DEFAULT_INSTRUCTIONS
        )
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("GPT_LIVE_MODEL", DEFAULT_MODEL).strip(),
            voice=os.getenv("GPT_LIVE_VOICE", DEFAULT_VOICE).strip(),
            voice_id=os.getenv("GPT_LIVE_VOICE_ID", "").strip(),
            audio_rate=audio_rate,
            instructions=instructions,
            proxy_url=(
                os.getenv("GPT_LIVE_PROXY_URL")
                or os.getenv("HTTPS_PROXY")
                or os.getenv("https_proxy", "")
            ).strip(),
            connect_host=os.getenv("GPT_LIVE_CONNECT_HOST", "").strip(),
            connect_port=int(connect_port_raw) if connect_port_raw else 0,
            connect_timeout_sec=float(os.getenv("GPT_LIVE_CONNECT_TIMEOUT_SEC", "10")),
            commit_horizon_ms=int(os.getenv("GPT_LIVE_COMMIT_HORIZON_MS", "600")),
            realization_block_ms=int(os.getenv("GPT_LIVE_REALIZATION_BLOCK_MS", "800")),
            start_cushion_ms=int(os.getenv("GPT_LIVE_START_CUSHION_MS", "320")),
            conceal_wait_sec=float(os.getenv("GPT_LIVE_CONCEAL_WAIT_SEC", "0.24")),
            bargein_onset_ms=int(os.getenv("GPT_LIVE_BARGEIN_ONSET_MS", "192")),
            bargein_min_rms=float(os.getenv("GPT_LIVE_BARGEIN_MIN_RMS", "0.012")),
            bargein_prob=float(os.getenv("GPT_LIVE_BARGEIN_PROB", "0.72")),
            bargein_echo_ratio=float(os.getenv("GPT_LIVE_BARGEIN_ECHO_RATIO", "0.35")),
            output_hangover_ms=int(os.getenv("GPT_LIVE_OUTPUT_HANGOVER_MS", "320")),
        )

    def live_ws_url(self) -> str:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https", "ws", "wss"} or not parsed.netloc:
            raise ValueError("GPT_LIVE_BASE_URL must be an http(s) or ws(s) URL")
        scheme = {"http": "ws", "https": "wss"}.get(parsed.scheme, parsed.scheme)
        path = parsed.path.rstrip("/") + "/live/sessions"
        return urlunparse((scheme, parsed.netloc, path, "", "", ""))

    def session_start_event(self) -> dict[str, object]:
        voice: object = {"id": self.voice_id} if self.voice_id else self.voice
        return {
            "type": "session.start",
            "event_id": f"start_{uuid.uuid4().hex}",
            "session": {
                "model": self.model,
                "instructions": self.instructions,
                "audio": {
                    "format": {"type": "audio/pcm", "rate": self.audio_rate},
                    "output": {"voice": voice},
                },
            },
        }


class AsyncGPTLiveTransport:
    """Concurrent asyncio uplink/downlink WebSocket client for GPT-Live."""

    def __init__(
        self,
        cfg: GPTLiveConfig,
        metrics: DuplexMetrics,
        log: Callable[[str], None],
        *,
        on_event: Callable[[dict[str, object]], Awaitable[None]],
        on_closed: Callable[[str | None], Awaitable[None]],
    ):
        self.cfg = cfg
        self._metrics = metrics
        self._log = log
        self._on_event = on_event
        self._on_closed = on_closed

        self._ws = None
        self._closing = False
        self._uplink_buf = bytearray()
        self._uplink_max_bytes = APP_SAMPLE_RATE * 2 * 320 // 1000  # 320 ms cap
        self._uplink_wake = asyncio.Event()
        self._control_q: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=16)
        self._in_resample_state = None
        self._out_resample_state = None
        self._up_task: asyncio.Task | None = None
        self._down_task: asyncio.Task | None = None
        self._last_error: str | None = None
        self.session_start_sent_at: float = 0.0

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def start(self) -> None:
        from websockets.asyncio.client import connect

        self._closing = False
        self._in_resample_state = None
        self._out_resample_state = None
        ws_url = self.cfg.live_ws_url()

        options: dict[str, object] = {
            "additional_headers": {"Authorization": f"Bearer {self.cfg.api_key}"},
            "compression": None,
            "open_timeout": self.cfg.connect_timeout_sec,
            "close_timeout": 2.0,
            "ping_interval": 20.0,
            "ping_timeout": None,
            "max_size": None,
        }
        if self.cfg.connect_host:
            parsed = urlparse(self.cfg.base_url)
            port = self.cfg.connect_port or (443 if parsed.scheme in {"https", "wss"} else 80)
            sock = await asyncio.to_thread(
                socket.create_connection,
                (self.cfg.connect_host, port),
                self.cfg.connect_timeout_sec,
            )
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setblocking(False)
            options["sock"] = sock
            options["server_hostname"] = parsed.hostname or "api.openai.com"
        elif self.cfg.proxy_url:
            options["proxy"] = self.cfg.proxy_url

        self._ws = await connect(ws_url, **options)
        sock = self._ws.transport.get_extra_info("socket") if self._ws.transport else None
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        self.session_start_sent_at = time.monotonic()
        await self._ws.send(json.dumps(self.cfg.session_start_event(), ensure_ascii=False))
        self._log(f"[GPT-LIVE] async websocket connected model={self.cfg.model} rate={self.cfg.audio_rate}")
        self._up_task = asyncio.create_task(self._uplink_loop(), name="gpt-live-uplink")
        self._down_task = asyncio.create_task(self._downlink_loop(), name="gpt-live-downlink")

    def enqueue_mic_16k(self, pcm16_16k: bytes) -> bool:
        if self._closing or not pcm16_16k:
            return not self._closing
        self._uplink_buf.extend(pcm16_16k)
        if len(self._uplink_buf) > self._uplink_max_bytes:
            trim = len(self._uplink_buf) - self._uplink_max_bytes
            trim -= trim % 2
            del self._uplink_buf[:trim]
            self._metrics.inc("uplink_trim_events")
            self._metrics.inc("uplink_trim_bytes", trim)
            self._log(f"[GPT-LIVE WARN] uplink backlog trimmed bytes={trim}")
        if len(self._uplink_buf) >= UPLINK_FRAME_BYTES_16K:
            self._uplink_wake.set()
        return True

    def enqueue_control(self, event: dict[str, object]) -> None:
        if self._closing:
            return
        try:
            self._control_q.put_nowait(event)
            self._uplink_wake.set()
        except asyncio.QueueFull:
            self._log("[GPT-LIVE WARN] control queue full")

    def encode_16k_to_model(self, pcm16_16k: bytes) -> bytes:
        if self.cfg.audio_rate == APP_SAMPLE_RATE:
            return pcm16_16k
        converted, self._in_resample_state = audioop.ratecv(
            pcm16_16k, 2, 1, APP_SAMPLE_RATE, self.cfg.audio_rate, self._in_resample_state
        )
        return converted

    def decode_model_to_16k(self, pcm16_model: bytes) -> np.ndarray:
        if self.cfg.audio_rate == APP_SAMPLE_RATE:
            return np.frombuffer(pcm16_model, dtype="<i2").astype(np.float32) / 32768.0
        converted, self._out_resample_state = audioop.ratecv(
            pcm16_model, 2, 1, self.cfg.audio_rate, APP_SAMPLE_RATE, self._out_resample_state
        )
        return np.frombuffer(converted, dtype="<i2").astype(np.float32) / 32768.0

    def reset_output_resampler(self) -> None:
        self._out_resample_state = None

    async def _uplink_loop(self) -> None:
        frame_sec = UPLINK_FRAME_MS / 1000.0
        # Strict token bucket: refills at 1.02x real time with max 0.08s burst,
        # NEVER resetting on empty buffer -> mathematically guarantees <= 1.02x
        # average rate (well below GPT-Live's 1.2x input_audio_rate_limit).
        refill_rate = 1.08
        max_burst_sec = 0.12
        tokens = frame_sec
        last_refill = time.monotonic()
        try:
            while not self._closing and self._ws is not None:
                while not self._control_q.empty():
                    ctrl = self._control_q.get_nowait()
                    await self._ws.send(json.dumps(ctrl, ensure_ascii=False))

                if len(self._uplink_buf) < UPLINK_FRAME_BYTES_16K:
                    self._uplink_wake.clear()
                    await self._uplink_wake.wait()
                    continue

                now = time.monotonic()
                tokens = min(max_burst_sec, tokens + (now - last_refill) * refill_rate)
                last_refill = now
                if tokens < frame_sec:
                    wait_sec = (frame_sec - tokens) / refill_rate
                    await asyncio.sleep(wait_sec)
                    now = time.monotonic()
                    tokens = min(max_burst_sec, tokens + (now - last_refill) * refill_rate)
                    last_refill = now

                chunk_16k = bytes(self._uplink_buf[:UPLINK_FRAME_BYTES_16K])
                del self._uplink_buf[:UPLINK_FRAME_BYTES_16K]
                chunk_model = self.encode_16k_to_model(chunk_16k)
                payload = {
                    "type": "session.input_audio.append",
                    "audio": base64.b64encode(chunk_model).decode("ascii"),
                }
                await self._ws.send(json.dumps(payload))
                tokens = max(0.0, tokens - frame_sec)
                self._metrics.inc("uplink_frames_sent")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._last_error = f"uplink failed: {exc!r}"
            self._log(f"[GPT-LIVE ERROR] {self._last_error}")
            await self._notify_closed(self._last_error)

    async def _downlink_loop(self) -> None:
        reason: str | None = None
        try:
            assert self._ws is not None
            async for raw in self._ws:
                if self._closing:
                    break
                text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                event = json.loads(text)
                await self._on_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason = f"downlink failed: {exc!r}"
            self._last_error = reason
            self._log(f"[GPT-LIVE ERROR] {reason}")
        finally:
            await self._notify_closed(reason)

    async def _notify_closed(self, reason: str | None) -> None:
        if not self._closing:
            self._closing = True
            self._uplink_wake.set()
            await self._on_closed(reason)

    async def close(self) -> None:
        self._closing = True
        self._uplink_wake.set()
        for task in (self._up_task, self._down_task):
            if task is not None and not task.done():
                task.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        for task in (self._up_task, self._down_task):
            if task is not None:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._up_task = None
        self._down_task = None
