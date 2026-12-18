"""Single-GPU SmallWebRTC (UDP) server for GPT-Live + DyStream."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import av
import uvicorn
from aiortc import RTCPeerConnection, RTCSessionDescription, codecs
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipecat_dystream.gpt_live import GPTLiveDuplexSession
from pipecat_dystream.gpt_live.voice_cloner import StreamingVoiceCloner
from pipecat_dystream.gpt_live.webrtc_media import (
    DyStreamWebRTCClient,
    FastH264Encoder,
    bind_dedicated_video_encoder,
    extract_udp_host_ports,
    rewrite_sdp_candidates,
)
from server_mse import RealtimeMSEEngine


ROOT_DIR = Path(__file__).resolve().parent


class OfferPayload(BaseModel):
    sdp: str
    type: str
    instruction: str | None = None


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def build_engine_args(port: int) -> SimpleNamespace:
    return SimpleNamespace(
        port=port,
        sample=_env_int("SAMPLE", 1),
        hop_ms=_env_int("HOP_MS", 200),
        denoising_steps=_env_int("DENOISING_STEPS", 1),
        motion_gpu=_env_int("MOTION_GPU", 0),
        render_gpu=_env_int("RENDER_GPU", 0),
        feature_lag_frames=_env_int("FEATURE_LAG_FRAMES", 3),
        segment_frames=_env_int("SEGMENT_FRAMES", 4),
    )


async def _register_udp_ports(
    relay_url: str,
    target_ip: str,
    ports: list[int],
) -> dict[int, int]:
    port_map: dict[int, int] = {}
    if not relay_url or not ports:
        return {p: p for p in ports}
    async with aiohttp.ClientSession(trust_env=False) as http:
        for port in ports:
            async with http.post(
                f"{relay_url.rstrip('/')}/register",
                json={"target_host": target_ip, "target_port": port},
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                resp.raise_for_status()
                body = await resp.json()
                port_map[port] = int(body["public_port"])
    return port_map


async def _unregister_udp_ports(relay_url: str, target_ip: str, ports: list[int]) -> None:
    if not relay_url or not ports:
        return
    try:
        async with aiohttp.ClientSession(trust_env=False) as http:
            for port in ports:
                await http.post(
                    f"{relay_url.rstrip('/')}/unregister",
                    json={"target_host": target_ip, "target_port": port},
                    timeout=aiohttp.ClientTimeout(total=2.0),
                )
    except Exception:
        pass


class ActiveWebRTCSession:
    def __init__(
        self,
        engine: RealtimeMSEEngine,
        pc: RTCPeerConnection,
        media_client: DyStreamWebRTCClient,
        gpt_live: GPTLiveDuplexSession,
        relay_url: str,
        target_ip: str,
        relay_ports: list[int],
        video_encoder: FastH264Encoder | None = None,
        video_executor: Any = None,
    ):
        self.engine = engine
        self.pc = pc
        self.media_client = media_client
        self.gpt_live = gpt_live
        self.relay_url = relay_url
        self.target_ip = target_ip
        self.relay_ports = relay_ports
        self.video_encoder = video_encoder
        self.video_executor = video_executor
        self.inbound_task: asyncio.Task | None = None
        self._closed = False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.engine.media_clients.discard(self.media_client)
        if self.inbound_task is not None and not self.inbound_task.done():
            self.inbound_task.cancel()
            try:
                await self.inbound_task
            except asyncio.CancelledError:
                pass
        try:
            await self.gpt_live.interrupt(reason="manual")
        except Exception:
            pass
        await self.gpt_live.close()
        try:
            await self.pc.close()
        except Exception:
            pass
        if self.video_encoder is not None:
            self.video_encoder.close()
            self.video_encoder = None
        if self.video_executor is not None:
            self.video_executor.shutdown(wait=False)
            self.video_executor = None
        await _unregister_udp_ports(self.relay_url, self.target_ip, self.relay_ports)
        self.engine.reset_listener_self_loop()
        self.engine.log(f"[WEBRTC] session closed cleanly av_stats={self.media_client.stats()}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    port = int(getattr(app.state, "port", _env_int("PORT", 7862)))
    engine = RealtimeMSEEngine(build_engine_args(port), loop)
    app.state.engine = engine
    app.state.session_lock = asyncio.Lock()
    app.state.active_session = None
    app.state.voice_cloner = None
    if os.getenv("GPT_LIVE_VC_ENABLED", "0").strip() == "1":
        vc_root = os.getenv("GPT_LIVE_VC_ROOT", str(ROOT_DIR.parent / "third_party/MeanVC2")).strip()
        vc_emb = os.getenv("GPT_LIVE_VC_SPK_EMB_PATH", str(ROOT_DIR / "assets_vc/voice_reference_spk_emb.pt")).strip()
        vc_model = os.getenv("GPT_LIVE_VC_MODEL", "120ms").strip()
        vc_steps = _env_int("GPT_LIVE_VC_STEPS", 2)
        vc_gain = float(os.getenv("GPT_LIVE_VC_OUTPUT_GAIN", "0.72"))
        app.state.voice_cloner = StreamingVoiceCloner(
            meanvc2_root=vc_root,
            spk_emb_path=vc_emb,
            model_kind=vc_model,
            n_steps=vc_steps,
            device=os.getenv("GPT_LIVE_VC_DEVICE", "cuda").strip() or "cuda",
            output_gain=vc_gain,
            log=engine.log,
        )
    engine.log(f"[WEBRTC SERVER] initialized port={port} stride={_env_int('PIPE_FRAME_STRIDE', 2)} vc_enabled={app.state.voice_cloner is not None}")
    try:
        yield
    finally:
        active = app.state.active_session
        app.state.active_session = None
        if active is not None:
            await active.close()
        engine.shutdown()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT_DIR / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT_DIR / "static" / "gptlive_webrtc.html")


@app.get("/health")
async def health():
    engine: RealtimeMSEEngine = app.state.engine
    snap = engine.health_snapshot()
    snap["transport"] = "smallwebrtc_udp"
    snap["dialog_backend"] = "gpt_live"
    active: ActiveWebRTCSession | None = app.state.active_session
    if active is not None:
        snap["webrtc"] = {
            "connection_state": active.pc.connectionState,
            "ice_connection_state": active.pc.iceConnectionState,
            "video_encoder": active.video_encoder.backend if active.video_encoder else "default",
            "media": active.media_client.stats(),
        }
        snap["dialog_session"] = active.gpt_live.health_snapshot()
    return JSONResponse(snap, status_code=200 if snap["status"] == "ok" else 503)


@app.post("/api/interrupt")
async def api_interrupt():
    active: ActiveWebRTCSession | None = app.state.active_session
    if active is None:
        return {"dropped": 0}
    dropped = await active.gpt_live.interrupt(reason="manual")
    return {"dropped": dropped}


@app.post("/api/offer")
async def api_offer(payload: OfferPayload):
    engine: RealtimeMSEEngine = app.state.engine
    loop = asyncio.get_running_loop()
    relay_url = os.getenv("WEBRTC_UDP_RELAY_URL", "http://127.0.0.1:18999").strip()
    target_ip = os.getenv("WEBRTC_LOCAL_IP", "127.0.0.1").strip()
    public_ip = os.getenv("WEBRTC_PUBLIC_IP", "127.0.0.1").strip()
    stride = _env_int("PIPE_FRAME_STRIDE", 2)

    async with app.state.session_lock:
        old: ActiveWebRTCSession | None = app.state.active_session
        app.state.active_session = None
        if old is not None:
            await old.close()

        pc = RTCPeerConnection()
        audio_sync_delay_ms = float(os.getenv("WEBRTC_AUDIO_SYNC_DELAY_MS", "160"))
        media_client = DyStreamWebRTCClient(
            loop,
            stride=stride,
            audio_sync_delay_ms=audio_sync_delay_ms,
            max_slots=_env_int("WEBRTC_AV_MAX_SLOTS", 10),
            preroll_slots=_env_int("WEBRTC_AV_PREROLL_SLOTS", 0),
            initial_rgb=engine.latest_frame,
        )
        gpt_live = GPTLiveDuplexSession(
            engine,
            engine.log,
            instructions=payload.instruction,
            voice_cloner=app.state.voice_cloner,
        )
        gpt_live.start()

        pc.addTrack(media_client.audio_track)
        video_sender = pc.addTrack(media_client.video_track)

        # Prefer H.264 over VP8 and bind isolated NVENC / ultrafast libx264 encoder.
        h264_codecs = [
            c for c in codecs.get_capabilities("video").codecs if c.mimeType.lower() == "video/h264"
        ]
        if h264_codecs:
            for tr in pc.getTransceivers():
                if tr.sender is video_sender:
                    tr.setCodecPreferences(h264_codecs)
                    break

        video_encoder = FastH264Encoder(
            fps=media_client.output_fps,
            bitrate=_env_int("WEBRTC_VIDEO_BITRATE", 650_000),
            gop_sec=float(os.getenv("WEBRTC_VIDEO_GOP_SEC", "8.0")),
            packet_max=_env_int("WEBRTC_VIDEO_PACKET_MAX", 1050),
            preferred=os.getenv("WEBRTC_H264_ENCODER", "nvenc"),
        )
        pace_step_ms = float(os.getenv("WEBRTC_VIDEO_PACE_STEP_MS", "1.8"))
        pace_max_ms = float(os.getenv("WEBRTC_VIDEO_PACE_MAX_MS", "44.0"))
        video_executor = bind_dedicated_video_encoder(
            video_sender,
            video_encoder,
            pace_step_sec=pace_step_ms / 1000.0,
            max_pace_span_sec=pace_max_ms / 1000.0,
        )

        session = ActiveWebRTCSession(
            engine=engine,
            pc=pc,
            media_client=media_client,
            gpt_live=gpt_live,
            relay_url=relay_url,
            target_ip=target_ip,
            relay_ports=[],
            video_encoder=video_encoder,
            video_executor=video_executor,
        )

        @pc.on("datachannel")
        def on_datachannel(dc):
            media_client.attach_datachannel(dc)
            engine.log(f"[WEBRTC] datachannel opened label={dc.label}")

            @dc.on("message")
            def on_message(message):
                try:
                    obj = json.loads(message)
                except Exception:
                    return
                typ = obj.get("type")
                if typ == "interrupt":
                    loop.create_task(gpt_live.interrupt(reason="manual"))
                elif typ == "client_telemetry":
                    gpt_live.record_client_telemetry(obj)

        @pc.on("track")
        def on_track(track):
            if track.kind != "audio":
                return
            engine.log("[WEBRTC] inbound browser audio track attached")

            async def consume_mic():
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16_000)
                try:
                    while True:
                        frame = await track.recv()
                        for out in resampler.resample(frame):
                            nbytes = out.samples * 2
                            pcm16 = bytes(out.planes[0])[:nbytes]
                            if pcm16:
                                engine.enqueue_user_audio(pcm16)
                                await gpt_live.send_audio(pcm16)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    engine.log(f"[WEBRTC] inbound audio ended: {exc!r}")

            session.inbound_task = loop.create_task(consume_mic(), name="webrtc-mic-in")

        @pc.on("connectionstatechange")
        async def on_state_change():
            state = pc.connectionState
            engine.log(f"[WEBRTC] connectionState={state}")
            if state in {"failed", "closed"}:
                if app.state.active_session is session:
                    app.state.active_session = None
                await session.close()

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=payload.sdp, type=payload.type))
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
            await gpt_live.wait_ready(timeout=12.0)

            raw_sdp = pc.localDescription.sdp
            udp_ports = extract_udp_host_ports(raw_sdp, target_ip=target_ip)
            port_map = await _register_udp_ports(relay_url, target_ip, udp_ports)
            session.relay_ports = udp_ports
            rewritten_sdp = rewrite_sdp_candidates(
                raw_sdp,
                target_ip=target_ip,
                public_ip=public_ip,
                port_map=port_map,
            )
            engine.media_clients.add(media_client)
            app.state.active_session = session
            engine.log(
                f"[WEBRTC] offer answered udp_ports={port_map} public_ip={public_ip} "
                f"fps={media_client.output_fps:g} encoder={video_encoder.backend} "
                f"bitrate={video_encoder.target_bitrate} gop_sec={video_encoder.gop_sec:g} "
                f"mtu={video_encoder.packet_max} pace_ms={pace_step_ms:g}/{pace_max_ms:g} "
                f"preroll={media_client.timeline._preroll_slots}/{media_client.timeline._max_slots}"
            )
            return {"sdp": rewritten_sdp, "type": pc.localDescription.type}
        except Exception as exc:
            await session.close()
            raise HTTPException(status_code=500, detail=repr(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-Live + DyStream SmallWebRTC (UDP) server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=_env_int("PORT", 7862))
    args = parser.parse_args()
    app.state.port = args.port
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
