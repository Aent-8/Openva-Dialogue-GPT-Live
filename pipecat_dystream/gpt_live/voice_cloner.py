"""Low-latency streaming zero-shot voice conversion backed by ASLP-lab/MeanVC2.

Sits between OutputSpeechGate and RealizationBlockPacer:
- Target speaker embedding is pre-extracted offline (zero WavLM runtime VRAM).
- Live VRAM footprint is ~116 MB on RTX 4090; 120ms/2-step compute is ~30 ms (RTF ~0.21).
- O(1) reset() clears all streaming ASR/DiT/Vocos caches cleanly on barge-in.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np


class StreamingVoiceCloner:
    """Thread-safe streaming zero-shot voice cloner using MeanVC2."""

    def __init__(
        self,
        *,
        meanvc2_root: str | Path,
        spk_emb_path: str | Path,
        model_kind: str = "120ms",
        n_steps: int = 2,
        device: str = "cuda",
        output_gain: float = 0.72,
        log: Callable[[str], None] = print,
    ):
        if model_kind not in {"40ms", "120ms"}:
            raise ValueError(f"Unsupported MeanVC2 model_kind={model_kind!r}; expected '40ms' or '120ms'")

        self._root = Path(meanvc2_root)
        self._runtime_dir = self._root / "runtime"
        if str(self._runtime_dir) not in sys.path:
            sys.path.insert(0, str(self._runtime_dir))

        import torch
        from safetensors.torch import load_file
        from src.dit import DiT

        self._torch = torch
        self._device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self._model_kind = model_kind
        self._n_steps = max(1, int(n_steps))
        self._output_gain = float(output_gain)
        self._log = log
        self._lock = threading.Lock()

        if model_kind == "40ms":
            cfg_p = self._root / "src/config/config_40ms_40ms.json"
            ckpt_p = self._root / "ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors"
            asr_p = self._root / "preprocess/ckpts/fastu2pp_80ms.pt"
            self._bn_win = 11
            self._bn_stride = 8
            self._req_cache = 4
            self._off_init = 4
            self._off_step = 2
            self._chunk_size = 4
            self._block_size = 4
        else:
            cfg_p = self._root / "src/config/config_120ms_40ms.json"
            ckpt_p = self._root / "ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors"
            asr_p = self._root / "preprocess/ckpts/fastu2pp_160ms.pt"
            self._bn_win = 19
            self._bn_stride = 16
            self._req_cache = 8
            self._off_init = 8
            self._off_step = 4
            self._chunk_size = 12
            self._block_size = 4

        self._min_bn = self._chunk_size + self._block_size
        self._down_lin = np.linspace(1.0, 0.0, 160, dtype=np.float32)
        self._up_lin = np.linspace(0.0, 1.0, 160, dtype=np.float32)

        t0 = time.perf_counter()
        with cfg_p.open("r", encoding="utf-8") as f:
            mc = json.load(f)
        self._vc = DiT(**mc["model"]).to(self._device)
        self._vc.load_state_dict(load_file(str(ckpt_p)), strict=False)
        self._vc.float().eval()

        # Keep Fast-U2++ JIT on CPU with single thread to avoid OpenMP contention.
        torch.set_num_threads(1)
        self._asr = torch.jit.load(str(asr_p)).eval()
        self._vocoder = torch.jit.load(str(self._root / "ckpts/vocos/vocos.pt")).to(self._device).eval()

        emb_obj = torch.load(str(spk_emb_path), map_location="cpu", weights_only=False)
        spk_emb = emb_obj["spk_emb"] if isinstance(emb_obj, dict) else emb_obj
        self._spk_emb = spk_emb.float().to(self._device)
        with torch.backends.cudnn.flags(enabled=False), torch.no_grad():
            self._gtm_kv = self._vc.gtm(self._spk_emb)

        self._init_cache_unlocked()
        self._warmup_unlocked()
        self._init_cache_unlocked()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._log(
            f"[GPT-LIVE VC] MeanVC2 ready model={self._model_kind} steps={self._n_steps} "
            f"device={self._device} load_ms={dt_ms:.0f} spk_emb={Path(spk_emb_path).name}"
        )

    @property
    def model_kind(self) -> str:
        return self._model_kind

    @property
    def n_steps(self) -> int:
        return self._n_steps

    def _init_cache_unlocked(self) -> None:
        torch = self._torch
        self._samples_cache = np.zeros(0, dtype=np.float32)
        self._frame_cache = None
        self._enc_out_cache = None
        self._asr_offset = self._off_init
        self._asr_att = torch.zeros(6, 4, self._req_cache, 128)
        self._asr_cnn = torch.zeros(6, 1, 256, 8)
        self._vc_kv = None
        self._vc_offset = 0
        self._noise_cache = None
        self._voc_cache = None
        self._last_wav: np.ndarray | None = None
        self._bn_buf = None
        self._emitted_in_turn = False

    def _warmup_unlocked(self) -> None:
        # Warm up CUDA kernels with 400ms of silence so turn #1 has zero JIT overhead.
        silence = np.zeros(6400, dtype=np.float32)
        self._process_unlocked(silence)
        if self._device.startswith("cuda"):
            self._torch.cuda.synchronize(self._device)

    def reset(self) -> None:
        with self._lock:
            self._init_cache_unlocked()

    def _vc_step_unlocked(self, cond):
        torch = self._torch
        x = torch.randn(1, cond.shape[1], 80, device=self._device, dtype=cond.dtype)
        if self._noise_cache is not None:
            x[:, : self._block_size, :] = self._noise_cache
        self._noise_cache = x[:, -self._block_size :, :].clone()

        if self._vc_offset >= 4000:
            self._vc_offset = 0
            self._vc_kv = None

        pre_kv = self._vc_kv
        dt = 1.0 / self._n_steps
        for si in range(self._n_steps):
            t_v = 1.0 - si * dt
            r_v = max(0.0, t_v - dt)
            u, tmp_kv = self._vc(
                x,
                torch.full((1,), t_v, device=self._device),
                torch.full((1,), r_v, device=self._device),
                cache=None,
                cond=cond,
                spks=self._spk_emb,
                offset=self._vc_offset,
                is_inference=True,
                kv_cache=pre_kv,
                gtm_kv=self._gtm_kv,
            )
            x = x - dt * u
            if si == self._n_steps - 1:
                self._vc_kv = tmp_kv

        self._vc_offset += self._chunk_size
        return x[:, : self._chunk_size, :].transpose(1, 2)

    def _decode_mel_unlocked(self, mel) -> np.ndarray:
        torch = self._torch
        if self._voc_cache is not None:
            mel = torch.cat([self._voc_cache, mel], dim=-1)
        self._voc_cache = mel[:, :, -2:]
        w = self._vocoder.decode((mel + 1.0) / 2.0).squeeze().detach().cpu().numpy().astype(np.float32)
        if self._last_wav is not None:
            front = w[:160]
            nw = np.concatenate([self._last_wav * self._down_lin + front * self._up_lin, w[160:-160]])
        else:
            nw = w[:-160]
        self._last_wav = w[-160:].copy()
        return nw

    def _postprocess(self, wav: np.ndarray, *, fade_in: bool = False, fade_out: bool = False) -> np.ndarray:
        if wav.size == 0:
            return wav
        scaled = (wav * self._output_gain).astype(np.float32, copy=True)
        if fade_in:
            n = min(80, scaled.size)  # 5 ms @ 16 kHz
            if n > 1:
                env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
                scaled[:n] *= env
        if fade_out:
            n = min(80, scaled.size)  # 5 ms @ 16 kHz
            if n > 1:
                env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
                scaled[-n:] *= env
        return np.clip(scaled, -0.95, 0.95).astype(np.float32, copy=False)

    def _process_unlocked(self, samples: np.ndarray) -> np.ndarray | None:
        import torch.nn.functional as F
        import torchaudio.compliance.kaldi as kaldi

        torch = self._torch
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return None

        with torch.backends.cudnn.flags(enabled=False), torch.no_grad():
            padded = np.concatenate((self._samples_cache, chunk)) if self._samples_cache.size else chunk
            if len(padded) < 400:
                self._samples_cache = padded
                return None

            fb = kaldi.fbank(
                torch.from_numpy(padded * 32768.0).unsqueeze(0),
                frame_length=25,
                frame_shift=10,
                snip_edges=True,
                num_mel_bins=80,
                energy_floor=0.0,
                dither=0.0,
                sample_frequency=16000,
            )
            self._samples_cache = padded[160 * fb.shape[0] :]
            if self._frame_cache is not None:
                fb = torch.cat([self._frame_cache, fb], dim=0)

            if self._asr_offset >= 4000:
                cache_t = self._asr_att.size(2) if self._asr_att.dim() > 0 else 0
                self._asr_offset = max(cache_t, self._asr_offset - 4000)

            bns = []
            i = 0
            while i + self._bn_win <= fb.shape[0]:
                out, self._asr_att, self._asr_cnn = self._asr(
                    fb[i : i + self._bn_win].unsqueeze(0),
                    torch.tensor(self._asr_offset, dtype=torch.int64),
                    torch.tensor(self._req_cache, dtype=torch.int64),
                    self._asr_att,
                    self._asr_cnn,
                )
                bns.append(out.squeeze(0).detach())
                self._asr_offset += self._off_step
                i += self._bn_stride
            self._frame_cache = fb[i:]
            if not bns:
                return None

            bn = torch.cat(bns, dim=0).unsqueeze(0)
            if self._enc_out_cache is not None:
                bn = torch.cat([self._enc_out_cache, bn], dim=1)
            self._enc_out_cache = bn[:, -1:, :]
            if bn.shape[1] < 2:
                return None

            vc_len = 4 * (bn.shape[1] - 1)
            bn_up = (
                F.interpolate(bn.transpose(1, 2), size=vc_len + 1, mode="linear", align_corners=True)
                .transpose(1, 2)[:, 1:, :]
                .to(self._device)
            )
            self._bn_buf = bn_up if self._bn_buf is None else torch.cat([self._bn_buf, bn_up], dim=1)
            if self._bn_buf.shape[1] < self._min_bn:
                return None

            wav_parts = []
            while self._bn_buf.shape[1] >= self._min_bn:
                cond = self._bn_buf[:, : self._min_bn, :]
                self._bn_buf = self._bn_buf[:, self._chunk_size :, :]
                mel = self._vc_step_unlocked(cond)
                wav_parts.append(self._decode_mel_unlocked(mel))

            if not wav_parts:
                return None
            is_first = not self._emitted_in_turn
            self._emitted_in_turn = True
            return self._postprocess(np.concatenate(wav_parts), fade_in=is_first)

    def process_chunk(self, samples: np.ndarray) -> tuple[np.ndarray | None, float]:
        t0 = time.perf_counter()
        with self._lock:
            out = self._process_unlocked(samples)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms

    def flush(self) -> tuple[np.ndarray | None, float]:
        """Flush buffered BN tail and trailing vocoder overlap at utterance end."""
        t0 = time.perf_counter()
        torch = self._torch
        with self._lock:
            out_parts: list[np.ndarray] = []
            with torch.backends.cudnn.flags(enabled=False), torch.no_grad():
                while self._bn_buf is not None and self._bn_buf.shape[1] >= self._chunk_size:
                    pad_cur = self._bn_buf[:, : self._chunk_size, :]
                    if self._bn_buf.shape[1] > self._chunk_size:
                        pad_fut = self._bn_buf[:, self._chunk_size : self._min_bn, :]
                        if pad_fut.shape[1] < self._block_size:
                            last_f = self._bn_buf[:, -1:, :]
                            need = self._block_size - pad_fut.shape[1]
                            pad_fut = torch.cat([pad_fut, last_f.repeat(1, need, 1)], dim=1)
                    else:
                        last_f = self._bn_buf[:, -1:, :]
                        pad_fut = last_f.repeat(1, self._block_size, 1)
                    cond = torch.cat([pad_cur, pad_fut], dim=1)
                    self._bn_buf = self._bn_buf[:, self._chunk_size :, :]
                    if self._bn_buf.shape[1] == 0:
                        self._bn_buf = None
                    mel = self._vc_step_unlocked(cond)
                    out_parts.append(self._decode_mel_unlocked(mel))

                if self._bn_buf is not None and self._bn_buf.shape[1] > 0:
                    n_rem = self._bn_buf.shape[1]
                    last_f = self._bn_buf[:, -1:, :]
                    pad_cur = last_f.repeat(1, self._chunk_size, 1)
                    pad_cur[:, :n_rem, :] = self._bn_buf
                    pad_fut = last_f.repeat(1, self._block_size, 1)
                    cond = torch.cat([pad_cur, pad_fut], dim=1)
                    self._bn_buf = None
                    mel = self._vc_step_unlocked(cond)
                    out_parts.append(self._decode_mel_unlocked(mel))

                if self._last_wav is not None:
                    out_parts.append(self._last_wav)
                    self._last_wav = None

            is_first = not self._emitted_in_turn
            self._init_cache_unlocked()
            out = (
                self._postprocess(np.concatenate(out_parts), fade_in=is_first, fade_out=True)
                if out_parts
                else None
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms
