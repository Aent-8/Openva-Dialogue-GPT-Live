# OpenVA-Dialogue-GPT-Live

[English](README.md) | **简体中文**

单卡 / 双卡实时全双工音视频对话系统，融合 **OpenAI GPT-Live** 实时语音传输、**DyStream/LIA** 神经虚拟人渲染、**SmallWebRTC (UDP)** 锁步音画同步推流、可选 **Step-1500** 倾听适配器，以及可选 **MeanVC2** 实时零样本音色转换。

## 核心特性

- **GPT-Live 全双工对话模块（`pipecat_dystream/gpt_live/`）**
  - `transport.py`：面向 GPT-Live 的异步 WebSocket 实时音频传输层。
  - `speech_gate.py`：面向麦克风输入与模型输出的声学 + Silero VAD 双重门控。
  - `duplex_fsm.py`：四状态全双工状态机（`listen` / `respond_start` / `respond_continue` / `bargein_drain`），支持低延迟打断（Barge-in）。
  - `pacer.py`：两级输出缓存环与有界实现节拍器（Realization Pacer）。
  - `session.py` 与 `metrics.py`：全双工会话编排与结构化 JSONL 延迟遥测记录。
- **锁步 SmallWebRTC UDP 推流（`gptlive_webrtc_server.py`、`webrtc_media.py`）**
  - 统一 `AVSyncTimeline` 时间轴，通过采样级 16 kHz 音频延迟线（默认 `160 ms`）补偿 DyStream 视觉渲染延迟，并内置欠载安全回退与墙钟追帧防漂移机制。
  - 独立 `FastH264Encoder`（`h264_nvenc` 与无 NVENC 环境下自动锁定的 `libx264` 回退），支持干净的 IDR/SPS+PPS 重建（消除白屏闪帧）、视频软件 RTP Pacing 与抗 VPN 分片配置（`1050 B` MTU、`650 kbps`、`8 s` GOP）。
  - 统一 `a=msid` SDP 重写配合浏览器端 `jitterBufferTarget`（`60 ms`）上限，保持紧耦合唇形同步，同时在 16 kHz → 48 kHz 多相 3× 重采样中加入欠载淡入淡出消爆音。
- **无 Root 权限的集群 UDP 中继（`tools/webrtc_udp_relay.py`）**
  - 轻量级对称 UDP 中继（内置 2 MB 收发缓冲区），运行于双网卡登录节点，通过内网 HTTP 控制端口动态注册 GPU 节点的 `aiortc` 临时 UDP 端口，无需 `coturn` 或 root 权限。
- **可选 Step-1500 倾听适配器与说话首跳热抢占（`dual_gpu_step1500.py`、`research/listener/step1500/`、`server_mse.py`）**
  - 提供 rank-8 残差倾听投影适配器工具包（`research/listener/step1500/`）；放置本地权重 `weights/step_001500.pt`（或设置 `OPENVA_LISTENER_STEP1500=1`）即可自动启用。
  - `server_mse.py` 新增说话首跳热抢占以消除空闲节拍网格等待，并支持可选自声循环倾听条件音频。
- **可选零样本流式变声（`pipecat_dystream/gpt_live/voice_cloner.py`）**
  - 位于 `OutputSpeechGate` 与 `RealizationBlockPacer` 之间，基于 [ASLP-lab/MeanVC2](https://github.com/ASLP-lab/MeanVC2) 与离线提取的说话人向量（Speaker Embedding），支持双卡指定推理设备（`GPT_LIVE_VC_DEVICE=cuda:N`）与打断时 O(1) 缓存清空。

## 目录结构

```text
├── gptlive_webrtc_server.py       # FastAPI + aiortc SmallWebRTC 服务端（支持单卡/双卡）
├── server_mse.py                  # 支持 GPT-Live 与首跳热抢占的 MSE 推流服务端
├── dual_gpu_step1500.py           # 集成 Step-1500 倾听适配器的 DyStream 实时工作进程
├── research/listener/step1500/    # Rank-8 倾听适配器、引擎补丁与校验脚本
├── pipecat_dystream/gpt_live/     # 全双工传输、状态机、VAD 门控、节拍器、H.264/RTP 与变声
├── tools/webrtc_udp_relay.py      # 登录节点 <-> GPU 节点对称 UDP 中继
├── static/gptlive_webrtc.html     # 浏览器端 WebRTC 交互页面（含麦克风与音画遥测）
├── scripts/
│   ├── start_gptlive_webrtc_gpu01.sh  # 双卡拆分启动脚本（motion=0, render+VC=1）
│   ├── start_gptlive_webrtc_gpu02.sh  # 单卡启动脚本
│   ├── start_gptlive_gpu02.sh
│   ├── start_gptlive_relay_gpu02.sh
│   ├── start_webrtc_udp_relay.sh
│   └── install_pipecat_env.aliyun.sh
└── tests/
    ├── test_gpt_live_duplex.py    # 全双工状态机 / 门控 / 节拍器单元测试
    └── test_webrtc_udp_stack.py   # UDP 中继、SDP 重写、音画同步与重采样测试
```

## 快速开始

### 1. 配置环境变量

将 `.env.example` 复制为 `.env` 并填写 API Key 与网络参数：

```bash
cp .env.example .env
```

核心配置项：

```dotenv
DIALOG_BACKEND=gpt_live
OPENAI_API_KEY=<your-api-key>

# WebRTC 与 UDP 中继配置（远程/集群部署时填写实际内网与公网 IP）
WEBRTC_UDP_RELAY_URL=http://127.0.0.1:18999
WEBRTC_LOCAL_IP=127.0.0.1
WEBRTC_PUBLIC_IP=127.0.0.1
WEBRTC_AUDIO_SYNC_DELAY_MS=160

# 可选流式变声配置（MeanVC2）
GPT_LIVE_VC_ENABLED=0
GPT_LIVE_VC_ROOT=../third_party/MeanVC2
GPT_LIVE_VC_SPK_EMB_PATH=assets_vc/voice_reference_spk_emb.pt
GPT_LIVE_VC_MODEL=120ms
GPT_LIVE_VC_STEPS=2
```

### 2. 启动服务

1. **（可选，多节点集群）** 在登录节点启动对称 UDP 中继：
   ```bash
   WEBRTC_RELAY_CONTROL_HOST=<internal-ip> bash scripts/start_webrtc_udp_relay.sh
   ```
2. 在 GPU 节点启动 SmallWebRTC 服务：
   ```bash
   ENV_FILE=.env PIPECAT_PYTHON=/path/to/python bash scripts/start_gptlive_webrtc_gpu02.sh
   ```
   或直接运行：
   ```bash
   python gptlive_webrtc_server.py --host 127.0.0.1 --port 7862
   ```
3. 在浏览器打开 `http://127.0.0.1:7862/`（远程节点可通过 SSH 端口转发访问）。

### 3. 可选：启用 MeanVC2 实时变声

如需开启实时音色转换（`GPT_LIVE_VC_ENABLED=1`），请克隆 [ASLP-lab/MeanVC2](https://github.com/ASLP-lab/MeanVC2) 并下载其权重，离线提取目标说话人的 `.pt` 嵌入文件，然后在 `.env` 中配置 `GPT_LIVE_VC_ROOT` 和 `GPT_LIVE_VC_SPK_EMB_PATH`。

### 4. 运行单元测试

```bash
python -m unittest tests/test_gpt_live_duplex.py tests/test_webrtc_udp_stack.py
```

## 致谢

本项目基于 [OpenVA-Dialogue](https://github.com/XinchengSun/OpenVA-Dialogue) 的 DyStream/LIA 实时渲染运行时构建，并集成 [MeanVC2](https://github.com/ASLP-lab/MeanVC2) 作为可选流式变声方案。第三方组件许可与声明详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 `LICENSES/` 目录。
