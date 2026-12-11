"""프레임 위 ROI 박스·얼굴 블러·optical flow 표시 (앱 영상 탭, #18).

모든 함수는 RGB uint8 (H, W, 3) 이미지를 받아 새 이미지를 돌려준다 (입력은 바꾸지 않음).
박스는 xyxy, 이미지 좌표(표시 해상도 기준). 원본 1920x1080 좌표는 `scale_box`로 줄여서 넘긴다.
로컬 화면 표시 전용 — 이 결과를 파일로 저장하거나 외부로 보내지 않는다 (AGENTS.md §6).
"""
from __future__ import annotations

import cv2
import numpy as np

from ism.motion.flow import FARNEBACK

# RGB. 몸 = 파랑, 얼굴 = 노랑, torso = 초록, 배경 = 회색
COLORS = {"body": (40, 110, 255), "face": (255, 215, 0), "torso": (0, 200, 80), "bg": (170, 170, 170),
          "official": (230, 60, 200)}


def scale_box(box, s: float):
    """원본 좌표 box × s. None이나 NaN이 있으면 None."""
    if box is None:
        return None
    b = np.asarray(box, float)
    if b.shape != (4,) or np.isnan(b).any():
        return None
    return b * s


def _int_box(box, shape) -> tuple[int, int, int, int] | None:
    h, w = shape[:2]
    x1, y1, x2, y2 = np.round(np.asarray(box, float)).astype(int)
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def draw_boxes(img, boxes: dict, thickness: int = 2):
    """boxes = {"body"|"face"|"torso"|"bg"|"official": box 또는 None} → 색 박스 + 이름표."""
    out = img.copy()
    for name in ("bg", "body", "official", "torso", "face"):
        b = boxes.get(name)
        ib = None if b is None else _int_box(b, out.shape)
        if ib is None:
            continue
        x1, y1, x2, y2 = ib
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), COLORS[name], thickness)
        cv2.putText(out, name, (x1 + 2, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLORS[name], 1, cv2.LINE_AA)
    return out


def blur_box(img, box, expand: float = 0.3):
    """box를 각 변 expand 비율만큼 넓힌 영역을 모자이크(1/12 축소 후 확대) + 가우시안 블러. 발표용 얼굴 가림."""
    out = img.copy()
    if box is None:
        return out
    b = np.asarray(box, float)
    w, h = b[2] - b[0], b[3] - b[1]
    ib = _int_box([b[0] - expand * w, b[1] - expand * h, b[2] + expand * w, b[3] + expand * h], out.shape)
    if ib is None:
        return out
    x1, y1, x2, y2 = ib
    roi = out[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, roi.shape[1] // 12), max(1, roi.shape[0] // 12)), interpolation=cv2.INTER_AREA)
    mosaic = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = max(3, (min(roi.shape[:2]) // 4) | 1)
    out[y1:y2, x1:x2] = cv2.GaussianBlur(mosaic, (k, k), 0)
    return out


def flow_in_box(prev_gray, gray, box, farneback: dict | None = None):
    """두 gray 프레임의 box 영역에서 Farneback dense flow (h, w, 2) float32 px/frame. 너무 작으면 None."""
    if box is None:
        return None
    ib = _int_box(box, gray.shape)
    if ib is None:
        return None
    x1, y1, x2, y2 = ib
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return cv2.calcOpticalFlowFarneback(prev_gray[y1:y2, x1:x2], gray[y1:y2, x1:x2], None, **(farneback or FARNEBACK))


def flow_to_hsv_rgb(flow, max_mag: float | None = None):
    """flow → RGB 색 이미지. 방향 = 색상(hue), 크기 = 밝기(value), 채도 최대.
    max_mag: 이 크기 이상은 최대 밝기. None이면 이 patch의 크기 99백분위(최소 0.02 px, 호흡 움직임은 매우 작음)."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    if max_mag is None:
        max_mag = max(float(np.percentile(mag, 99)), 0.02)
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang / 2).astype(np.uint8)              # OpenCV hue 0~179
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max_mag * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def paste_patch(img, patch, box, alpha: float = 0.6):
    """patch(box 크기)를 img의 box 위치에 alpha로 섞는다."""
    out = img.copy()
    ib = None if box is None else _int_box(box, out.shape)
    if ib is None or patch is None:
        return out
    x1, y1, x2, y2 = ib
    p = patch[: y2 - y1, : x2 - x1]
    out[y1:y1 + p.shape[0], x1:x1 + p.shape[1]] = cv2.addWeighted(out[y1:y1 + p.shape[0], x1:x1 + p.shape[1]], 1 - alpha,
                                                                    p, alpha, 0)
    return out


def draw_flow_arrows(img, flow, box, step: int = 8, gain: float | None = None, color=(255, 60, 200)):
    """box 안에 step px 격자마다 flow 화살표. 호흡 flow는 0.1 px 이하라 gain배로 늘려 그린다.
    gain None이면 크기 95백분위가 step px 길이가 되게 자동 (화살표 길이는 상대값만 의미)."""
    out = img.copy()
    ib = None if box is None or flow is None else _int_box(box, out.shape)
    if ib is None:
        return out, 0.0
    x1, y1 = ib[:2]
    mag = np.hypot(flow[..., 0], flow[..., 1])
    if gain is None:
        gain = step / max(float(np.percentile(mag, 95)), 1e-3)
    h, w = flow.shape[:2]
    for yy in range(step // 2, h, step):
        for xx in range(step // 2, w, step):
            dx, dy = flow[yy, xx] * gain
            p0 = (x1 + xx, y1 + yy)
            p1 = (int(round(p0[0] + dx)), int(round(p0[1] + dy)))
            if p0 != p1:
                cv2.arrowedLine(out, p0, p1, color, 1, cv2.LINE_AA, tipLength=0.35)
    return out, float(gain)
