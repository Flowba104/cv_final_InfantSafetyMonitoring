"""ROI crop에서만 Farneback optical flow → ROI별 평균 움직임 (Step 4, #13).

원리
- Farneback: 각 픽셀 주변 밝기를 2차 다항식 f(x) ≈ xᵀAx + bᵀx + c로 근사하고, 두 프레임의 다항식 계수 차이로 변위 d를 푼다
  (A d = −½Δb). 피라미드(levels)로 큰 움직임, winsize로 잡음 평균. 밝기 항상성 가정 → IR 노출 변화·압축 잡음에 약하다
- 호흡은 가슴·배가 작게 오르내리는 움직임 → ROI 평균 flow(fx, fy)가 호흡 주기로 진동한다

계산 방식 (exp000 + #13 메모: 시간이 픽셀 수에 비례)
- 프레임 전체를 먼저 scale(기본 480/1920 = 0.25)로 줄인 gray로 만들고, 그 좌표에서 **body box crop 하나**에만 flow 계산
- torso / official 평균은 body crop flow 안의 부분 사각형에서 읽는다 (둘 다 body box 안에 있음) → flow는 body 1번 + bg 1번
- 프레임 t의 box로 t−1과 t를 같은 위치에서 자른다 (box가 조금씩 움직여도 한 쌍 안에서는 같은 위치)
- 출력 단위: px/frame, **축소 좌표 기준** (원본 px로는 ÷scale)
"""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
MIN_CROP = 16   # px (축소 좌표). 이보다 작으면 flow를 계산하지 않음 (NaN)


def _scaled_box(box, scale: float, shape_s) -> tuple[int, int, int, int] | None:
    if box is None or np.isnan(np.asarray(box, float)).any():
        return None
    h, w = shape_s
    x1, y1, x2, y2 = (np.asarray(box, float) * scale).tolist()
    x1, y1 = int(np.clip(np.floor(x1), 0, w)), int(np.clip(np.floor(y1), 0, h))
    x2, y2 = int(np.clip(np.ceil(x2), 0, w)), int(np.clip(np.ceil(y2), 0, h))
    if x2 - x1 < MIN_CROP or y2 - y1 < MIN_CROP:
        return None
    return x1, y1, x2, y2


def _mean_in(flow, crop, sub) -> tuple[float, float]:
    """crop 좌표계 flow에서 sub 사각형(축소 좌표) 평균. 겹침이 없으면 NaN."""
    cx1, cy1, cx2, cy2 = crop
    sx1, sy1, sx2, sy2 = max(sub[0], cx1), max(sub[1], cy1), min(sub[2], cx2), min(sub[3], cy2)
    if sx2 - sx1 < 2 or sy2 - sy1 < 2:
        return float("nan"), float("nan")
    f = flow[sy1 - cy1:sy2 - cy1, sx1 - cx1:sx2 - cx1]
    return float(f[..., 0].mean()), float(f[..., 1].mean())


def roi_motion(frames: Iterable[np.ndarray], rois: dict, n_frames: int, scale: float = 0.25,
               farneback: dict | None = None, latency=None) -> dict:
    """프레임 이터레이터(BGR 또는 gray uint8, 원본 해상도) + ROI → ROI별 평균 flow.

    rois: {"body": (n,4), "torso": (n,4), "official": (n,4), "bg": (4,) 고정 또는 (n,4)} — 원본 xyxy
    반환: {"<roi>_fx": (n,), "<roi>_fy": (n,)} float32, 프레임 0은 0 (이전 프레임 없음), 계산 못 한 프레임은 NaN
    latency: LatencyRecorder면 프레임당 flow 계산 시간(축소·crop·flow·평균)을 기록
    """
    fb = {**FARNEBACK, **(farneback or {})}
    names = ["body", "torso", "official", "bg"]
    out = {f"{k}_{a}": np.zeros(n_frames, np.float32) for k in names for a in ("fx", "fy")}

    def box_at(k, i):
        b = np.asarray(rois[k], float)
        return b if b.ndim == 1 else b[i]

    prev = None
    for i, fr in enumerate(frames):
        if i >= n_frames:
            break
        t0 = None
        if latency is not None:
            import time; t0 = time.perf_counter()
        g = fr if fr.ndim == 2 else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        gs = cv2.resize(g, (int(round(g.shape[1] * scale)), int(round(g.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        if prev is not None:
            body = _scaled_box(box_at("body", i), scale, gs.shape)
            if body is None:
                for k in ("body", "torso", "official"):
                    out[f"{k}_fx"][i] = out[f"{k}_fy"][i] = np.nan
            else:
                x1, y1, x2, y2 = body
                flow = cv2.calcOpticalFlowFarneback(prev[y1:y2, x1:x2], gs[y1:y2, x1:x2], None, **fb)
                out["body_fx"][i], out["body_fy"][i] = flow[..., 0].mean(), flow[..., 1].mean()
                for k in ("torso", "official"):
                    sb = _scaled_box(box_at(k, i), scale, gs.shape)
                    fx, fy = _mean_in(flow, body, sb) if sb else (np.nan, np.nan)
                    out[f"{k}_fx"][i], out[f"{k}_fy"][i] = fx, fy
            bg = _scaled_box(box_at("bg", i), scale, gs.shape)
            if bg is None:
                out["bg_fx"][i] = out["bg_fy"][i] = np.nan
            else:
                x1, y1, x2, y2 = bg
                f2 = cv2.calcOpticalFlowFarneback(prev[y1:y2, x1:x2], gs[y1:y2, x1:x2], None, **fb)
                out["bg_fx"][i], out["bg_fy"][i] = f2[..., 0].mean(), f2[..., 1].mean()
        prev = gs
        if t0 is not None and i > 0:
            import time; latency.samples_ms.append((time.perf_counter() - t0) * 1000)
    return out
