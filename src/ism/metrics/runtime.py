"""처리 속도 지표 — 실시간 모니터링 가능 여부(목표: 입력 FPS 이상) 판단용."""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np


class LatencyRecorder:
    """with rec.measure(): process(frame) 형태로 프레임별 처리 시간을 기록."""

    def __init__(self):
        self.samples_ms: list[float] = []

    @contextmanager
    def measure(self):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.samples_ms.append((time.perf_counter() - t0) * 1000.0)

    def summary(self, warmup: int = 5, input_fps: float | None = None) -> dict:
        return summarize_latency(self.samples_ms[warmup:] or self.samples_ms, input_fps)


def summarize_latency(samples_ms, input_fps: float | None = None) -> dict:
    s = np.asarray(samples_ms, float)
    if s.size == 0:
        return {"n": 0}
    mean = float(s.mean())
    out = {"n": int(s.size), "mean_ms": mean,
           "p50_ms": float(np.percentile(s, 50)), "p95_ms": float(np.percentile(s, 95)),
           "p99_ms": float(np.percentile(s, 99)), "max_ms": float(s.max()),
           "throughput_fps": 1000.0 / mean if mean > 0 else float("inf")}
    if input_fps:
        out["realtime_factor"] = out["throughput_fps"] / input_fps  # ≥1 이면 실시간 가능
    return out
