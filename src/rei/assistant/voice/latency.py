"""Per-turn voice latency tracing and CPU-load contamination detection."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config.paths import ensure_private_dir


@dataclass
class VoiceTurnTrace:
    turn_id: str
    t_ptt: float | None = None
    t_speech_start: float | None = None
    t_speech_end: float | None = None
    t_endpoint: float | None = None
    t_stt_done: float | None = None
    t_reply_ready: float | None = None
    t_tts_first_audio: float | None = None
    t_audio_done: float | None = None
    cpu_load_1m: float | None = None
    cpu_count: int = 1
    contaminated: bool = False

    def capture_cpu_load(self) -> None:
        try:
            load1, _, _ = os.getloadavg()
            cpus = os.cpu_count() or 1
            self.cpu_load_1m = round(load1, 3)
            self.cpu_count = cpus
            self.contaminated = (load1 / cpus) > 0.25
        except OSError:
            self.cpu_load_1m = None
            self.contaminated = False

    def stage_ms(self) -> dict[str, float | None]:
        def _diff(a: float | None, b: float | None) -> float | None:
            if a is None or b is None:
                return None
            return round((b - a) * 1000.0, 2)

        return {
            "endpoint_ms": _diff(self.t_speech_end, self.t_endpoint),
            "stt_ms": _diff(self.t_endpoint, self.t_stt_done),
            "llm_ms": _diff(self.t_stt_done, self.t_reply_ready),
            "tts_first_audio_ms": _diff(self.t_reply_ready, self.t_tts_first_audio),
            "end_to_end_ms": _diff(self.t_speech_end, self.t_tts_first_audio),
            "total_turn_ms": _diff(self.t_ptt, self.t_audio_done),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "stages_ms": self.stage_ms()}


def append_trace(trace: VoiceTurnTrace, path: Path) -> None:
    path = Path(path)
    ensure_private_dir(path.parent)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(trace.to_dict()) + "\n")


def summarize_traces(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"count": 0, "contaminated_count": 0, "stages": {}}
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    stages: dict[str, dict[str, float | int | None]] = {}
    keys = (
        "endpoint_ms",
        "stt_ms",
        "llm_ms",
        "tts_first_audio_ms",
        "end_to_end_ms",
        "total_turn_ms",
    )
    for k in keys:
        vals = [r["stages_ms"][k] for r in rows if r.get("stages_ms", {}).get(k) is not None]
        if not vals:
            stages[k] = {"count": 0, "p50": None, "p95": None}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            stages[k] = {
                "count": int(arr.size),
                "p50": round(float(np.percentile(arr, 50)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
            }
    return {
        "count": len(rows),
        "contaminated_count": sum(1 for r in rows if r.get("contaminated")),
        "stages": stages,
    }
