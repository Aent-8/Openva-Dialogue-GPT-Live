"""Structured JSONL telemetry and latency ledger for GPT-Live duplex sessions."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class DuplexMetrics:
    """Records turn-level latency breakdowns and stream health counters."""

    def __init__(self, log_path: str | Path | None = None):
        env_path = os.getenv("GPT_LIVE_METRICS_PATH", "logs/gpt_live_duplex.jsonl").strip()
        resolved = log_path if log_path is not None else (env_path or None)
        self._path = Path(resolved) if resolved else None
        self._fp = None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self._path.open("a", encoding="utf-8", buffering=1)

        self.counters: dict[str, int] = {
            "uplink_frames_sent": 0,
            "uplink_trim_events": 0,
            "uplink_trim_bytes": 0,
            "downlink_deltas": 0,
            "downlink_silence_frames": 0,
            "downlink_voiced_frames": 0,
            "turns_started": 0,
            "turns_completed": 0,
            "bargein_voice_count": 0,
            "bargein_manual_count": 0,
            "realization_blocks_committed": 0,
            "hops_committed": 0,
        }
        self.gauges: dict[str, float] = {
            "staging_depth_ms": 0.0,
            "staging_peak_ms": 0.0,
            "engine_speaker_ms": 0.0,
            "engine_total_ms": 0.0,
            "last_cloud_ttfa_ms": 0.0,
            "last_commit_ttfa_ms": 0.0,
            "last_bargein_drain_ms": 0.0,
            "client_buffered_ahead_ms": 0.0,
        }
        self._last_user_voice_end_mono: float = 0.0
        self._turn_seq: int = 0

    def inc(self, key: str, delta: int = 1) -> None:
        self.counters[key] = self.counters.get(key, 0) + int(delta)

    def set_gauge(self, key: str, value: float) -> None:
        val = float(value)
        self.gauges[key] = val
        if key == "staging_depth_ms" and val > self.gauges["staging_peak_ms"]:
            self.gauges["staging_peak_ms"] = val

    def mark_user_voice_end(self, now: float) -> None:
        self._last_user_voice_end_mono = now

    def mark_cloud_speech_start(self, now: float) -> float | None:
        self._turn_seq += 1
        self.inc("turns_started")
        ttfa_ms = None
        if self._last_user_voice_end_mono > 0.0:
            delta_ms = (now - self._last_user_voice_end_mono) * 1000.0
            if -2000.0 <= delta_ms <= 15000.0:
                ttfa_ms = round(delta_ms, 1)
                self.set_gauge("last_cloud_ttfa_ms", ttfa_ms)
        self.emit("cloud_speech_start", turn=self._turn_seq, cloud_ttfa_ms=ttfa_ms)
        return ttfa_ms

    def mark_first_hop_commit(self, now: float, staging_ms: float, inflight_ms: float) -> float | None:
        commit_ms = None
        if self._last_user_voice_end_mono > 0.0:
            delta_ms = (now - self._last_user_voice_end_mono) * 1000.0
            if -2000.0 <= delta_ms <= 15000.0:
                commit_ms = round(delta_ms, 1)
                self.set_gauge("last_commit_ttfa_ms", commit_ms)
        self.emit(
            "first_hop_commit",
            turn=self._turn_seq,
            commit_ttfa_ms=commit_ms,
            staging_ms=round(staging_ms, 1),
            inflight_ms=round(inflight_ms, 1),
        )
        return commit_ms

    def emit(self, kind: str, **fields: Any) -> None:
        if self._fp is None:
            return
        record = {"ts": round(time.time(), 4), "mono": round(time.monotonic(), 4), "kind": kind}
        record.update(fields)
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fp.flush()

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": dict(self.counters),
            "gauges": {k: round(v, 1) for k, v in self.gauges.items()},
        }

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None
