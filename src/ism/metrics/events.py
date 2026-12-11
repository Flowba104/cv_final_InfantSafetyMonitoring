"""이상 상황 경고(alarm) 지표.

모니터링 시스템은 '프레임을 맞혔나'보다 '사건을 제때 잡았나, 헛경보가 얼마나 잦나'가 중요하다.
그래서 프레임 단위 + 사건(event) 단위 + 운영 지표(시간당 오경보, 감지 지연)를 같이 본다.

입력: 프레임별 0/1 배열 (1 = 이상 상황 / 경보 ON), fps.
"""
from __future__ import annotations

import numpy as np


def frame_metrics(pred, gt) -> dict:
    pred, gt = np.asarray(pred, bool).ravel(), np.asarray(gt, bool).ravel()
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum()); tn = int((~pred & ~gt).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "accuracy": (tp + tn) / max(pred.size, 1)}


def to_segments(binary) -> list[tuple[int, int]]:
    """0/1 배열 → [(시작, 끝(exclusive)), ...] 구간 목록."""
    b = np.concatenate([[0], np.asarray(binary, int).ravel(), [0]])
    d = np.diff(b)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def event_metrics(pred, gt, fps: float, tolerance_s: float = 0.0) -> dict:
    """사건 단위 지표.

    - GT 사건이 '감지됨' = 사건 구간(+ 뒤로 tolerance) 안에 경보가 1프레임이라도 켜짐
    - 경보 구간이 '오경보' = 어떤 GT 사건(± tolerance)과도 겹치지 않음
    - 감지 지연 = 사건 시작 → 그 사건 안에서 첫 경보까지 시간(초)
    """
    pred, gt = np.asarray(pred, bool).ravel(), np.asarray(gt, bool).ravel()
    tol = int(round(tolerance_s * fps))
    gsegs, psegs = to_segments(gt), to_segments(pred)
    latencies, detected = [], 0
    for s, e in gsegs:
        hits = np.where(pred[s:min(e + tol, pred.size)])[0]
        if hits.size:
            detected += 1
            latencies.append(hits[0] / fps)
    false_alarms = sum(
        1 for s, e in psegs
        if not gt[max(0, s - tol):min(gt.size, e + tol)].any()
    )
    hours = pred.size / fps / 3600.0
    n_g, n_p = len(gsegs), len(psegs)
    ev_p = (n_p - false_alarms) / n_p if n_p else 0.0
    ev_r = detected / n_g if n_g else 0.0
    return {
        "n_gt_events": n_g, "n_alarms": n_p, "detected_events": detected,
        "missed_events": n_g - detected, "false_alarms": false_alarms,
        "event_precision": ev_p, "event_recall": ev_r,
        "event_f1": 2 * ev_p * ev_r / (ev_p + ev_r) if ev_p + ev_r else 0.0,
        "false_alarms_per_hour": false_alarms / hours if hours > 0 else float("nan"),
        "mean_latency_s": float(np.mean(latencies)) if latencies else float("nan"),
        "median_latency_s": float(np.median(latencies)) if latencies else float("nan"),
        "max_latency_s": float(np.max(latencies)) if latencies else float("nan"),
    }


def event_cases(pred, gt, fps: float, tolerance_s: float = 0.0) -> list[dict]:
    """`event_metrics`와 같은 규칙으로 사건을 하나씩 나열 (앱 Alert Cases 탭, 사례 분석용).

    - kind "detected": GT 사건 구간(+ 뒤로 tolerance) 안에 경보가 켜짐. latency_s = 사건 시작 → 첫 경보
    - kind "missed":   GT 사건인데 경보가 한 번도 안 켜짐
    - kind "false_alarm": 어떤 GT 사건(± tolerance)과도 겹치지 않는 경보 구간
    start/end는 프레임 (end exclusive). GT 사건이면 GT 구간, 헛경보면 경보 구간.
    개수는 event_metrics의 detected_events / missed_events / false_alarms와 같다.
    """
    pred, gt = np.asarray(pred, bool).ravel(), np.asarray(gt, bool).ravel()
    tol = int(round(tolerance_s * fps))
    out = []
    for s, e in to_segments(gt):
        hits = np.where(pred[s:min(e + tol, pred.size)])[0]
        out.append({"kind": "detected" if hits.size else "missed", "start": s, "end": e,
                    "latency_s": float(hits[0] / fps) if hits.size else float("nan")})
    for s, e in to_segments(pred):
        if not gt[max(0, s - tol):min(gt.size, e + tol)].any():
            out.append({"kind": "false_alarm", "start": s, "end": e, "latency_s": float("nan")})
    return sorted(out, key=lambda d: d["start"])
