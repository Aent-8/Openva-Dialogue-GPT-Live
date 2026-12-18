# OpenVA-Dialogue-GPT-Live

**English** | [简体中文](README_zh-CN.md)

Full-duplex real-time audio-visual dialogue system integrating **OpenAI GPT-Live** realtime audio transport, **DyStream/LIA** neural avatar rendering, **SmallWebRTC (UDP)** lockstep A/V streaming, optional **Step-1500** listener adapter, and optional **MeanVC2** streaming voice conversion on single-GPU or dual-GPU setups.

## Highlights

- **GPT-Live Full-Duplex Dialogue (`pipecat_dystream/gpt_live/`)**
  - `transport.py`: Async WebSocket transport for GPT-Live realtime audio streaming.
  - `speech_gate.py`: Acoustic + Silero VAD gating for both inbound microphone audio and outbound model speech.
  - `duplex_fsm.py`: Four-state full-duplex state machine (`listen` / `respond_start` / `respond_continue` / `bargein_drain`) supporting responsive barge-in.
  - `pacer.py`: Two-stage output staging ring and bounded realization pacer.
  - `session.py` & `metrics.py`: Session orchestration and structured JSONL latency telemetry.
- **Lockstep SmallWebRTC UDP Streaming (`gptlive_webrtc_server.py`, `webrtc_media.py`)**
  - Unified `AVSyncTimeline` compensating DyStream's `feature_lag_frames` visual delay via a sample-accurate 16 kHz audio delay line (default `160 ms`), with evicted-slot safety fallback and wallclock catch-up.
  - Dedicated `FastH264Encoder` (`h264_nvenc` with automatic lock-in fallback to `libx264`), clean IDR/SPS+PPS reinitialization without white-flash frames, software video RTP pacing, and VPN-friendly MTU packet caps (`1050 B`, `650 kbps`, `8 s` GOP).
  - Unified `a=msid` SDP rewriting and browser-side `jitterBufferTarget` capping (`60 ms`) for tight A/V lip-sync, plus click-free polyphase 3× audio resampling (16 kHz → 48 kHz) with underrun fade transitions.
- **Rootless Cluster UDP Relay (`tools/webrtc_udp_relay.py`)**
  - Lightweight symmetric UDP relay with 2 MB socket buffers for dual-homed login-node / GPU-node clusters, registering ephemeral `aiortc` UDP ports dynamically over a private HTTP control port without `coturn` or root privileges.
- **Optional Step-1500 Listener Adapter & Hot Turn Preemption (`dual_gpu_step1500.py`, `research/listener/step1500/`, `server_mse.py`)**
  - Rank-8 residual listener projection adapter kit (`research/listener/step1500/`) automatically enabled when `weights/step_001500.pt` is present (or `OPENVA_LISTENER_STEP1500=1`).
  - Assistant turn hot preemption in `server_mse.py` eliminates idle hop-grid wait on first speech hop, plus optional listener self-voice loop conditioning.
- **Optional Zero-Shot Streaming Voice Conversion (`pipecat_dystream/gpt_live/voice_cloner.py`)**
  - Plugs between `OutputSpeechGate` and `RealizationBlockPacer` using [ASLP-lab/MeanVC2](https://github.com/ASLP-lab/MeanVC2) with pre-extracted speaker embeddings, multi-GPU device placement (`GPT_LIVE_VC_DEVICE=cuda:N`), and O(1) cache reset on barge-in.

## Repository Layout

```text
├── gptlive_webrtc_server.py       # FastAPI + aiortc SmallWebRTC server (single/dual GPU)
├── server_mse.py                  # MSE streaming server with GPT-Live & hot turn preemption
├── dual_gpu_step1500.py           # Step-1500 listener-enabled DyStream motion/render worker
├── research/listener/step1500/    # Rank-8 listener adapter, engine patcher & verifier
├── pipecat_dystream/gpt_live/     # Duplex transport, FSM, VAD gate, pacer, WebRTC H.264/RTP, VC
├── tools/webrtc_udp_relay.py      # Symmetric UDP relay for login-node <-> GPU-node WebRTC
├── static/gptlive_webrtc.html     # Browser WebRTC client UI with mic & A/V telemetry
├── scripts/
│   ├── start_gptlive_webrtc_gpu01.sh  # Dual-GPU split launcher (motion=0, render+VC=1)
│   ├── start_gptlive_webrtc_gpu02.sh  # Single-GPU launcher
│   ├── start_gptlive_gpu02.sh
│   ├── start_gptlive_relay_gpu02.sh
│   ├── start_webrtc_udp_relay.sh
│   └── install_pipecat_env.aliyun.sh
└── tests/
    ├── test_gpt_live_duplex.py    # Duplex FSM / gate / pacer tests
    └── test_webrtc_udp_stack.py   # UDP relay, SDP rewrite, A/V sync & resampling tests
```

## Quick Start

### 1. Configure Environment

Copy `.env.example` to `.env` and fill in your API key and network parameters:

```bash
cp .env.example .env
```

Key environment variables:

```dotenv
DIALOG_BACKEND=gpt_live
OPENAI_API_KEY=<your-api-key>

# WebRTC & UDP relay (set to your cluster/public IPs for remote deployment)
WEBRTC_UDP_RELAY_URL=http://127.0.0.1:18999
WEBRTC_LOCAL_IP=127.0.0.1
WEBRTC_PUBLIC_IP=127.0.0.1
WEBRTC_AUDIO_SYNC_DELAY_MS=160

# Optional streaming voice conversion (MeanVC2)
GPT_LIVE_VC_ENABLED=0
GPT_LIVE_VC_ROOT=../third_party/MeanVC2
GPT_LIVE_VC_SPK_EMB_PATH=assets_vc/voice_reference_spk_emb.pt
GPT_LIVE_VC_MODEL=120ms
GPT_LIVE_VC_STEPS=2
```

### 2. Start Services

1. **(Optional, multi-node cluster)** Start the symmetric UDP relay on the login node:
   ```bash
   WEBRTC_RELAY_CONTROL_HOST=<internal-ip> bash scripts/start_webrtc_udp_relay.sh
   ```
2. Start the SmallWebRTC server on the GPU node:
   ```bash
   ENV_FILE=.env PIPECAT_PYTHON=/path/to/python bash scripts/start_gptlive_webrtc_gpu02.sh
   ```
   Or run directly:
   ```bash
   python gptlive_webrtc_server.py --host 127.0.0.1 --port 7862
   ```
3. Open `http://127.0.0.1:7862/` in a browser (via SSH port-forwarding if running on a remote node).

### 3. Optional MeanVC2 Setup

To enable real-time voice conversion (`GPT_LIVE_VC_ENABLED=1`), clone [ASLP-lab/MeanVC2](https://github.com/ASLP-lab/MeanVC2), download its checkpoints, pre-extract your target speaker embedding `.pt` file, and point `GPT_LIVE_VC_ROOT` and `GPT_LIVE_VC_SPK_EMB_PATH` to them in `.env`.

### 4. Run Unit Tests

```bash
python -m unittest tests/test_gpt_live_duplex.py tests/test_webrtc_udp_stack.py
```

## Acknowledgements

Built upon the DyStream/LIA real-time rendering runtime from [OpenVA-Dialogue](https://github.com/XinchengSun/OpenVA-Dialogue), with optional voice conversion support via [MeanVC2](https://github.com/ASLP-lab/MeanVC2). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `LICENSES/` for third-party component notices.
