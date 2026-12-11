"""영유아 ROI: YOLO body/face 검출 → torso ROI(우리 규칙) · official ROI(AIR-400 공식) · 배경 ROI.

box 형식: xyxy float [x1, y1, x2, y2], 원본 프레임 픽셀 좌표. frame_shape = (H, W).

검출 (Step 3, D015)
- body: COCO yolov8m (AIR-400 제공 파일 = Ultralytics 공식 COCO 가중치와 sha256 동일), class 0 `person`, conf ≥ 0.25
- face: yolov8n-face, conf ≥ 0.5, 0/90/180/270° 회전해 재검출 (누운 아기의 얼굴 방향이 제각각)
- 설정값은 AIR-400 공식 코드(processors/pre_processor.py, MIT)와 같다
- 1초에 1번 검출 → box 좌표 시간 median → 프레임 사이 선형 보간 (`smooth_track`)

ROI 규칙 (순수 함수, tests/test_roi.py)
- `torso_roi`: 얼굴 위치로 머리 방향 판단 → 몸 box에서 머리 쪽(얼굴의 몸 쪽 끝까지)을 빼고, 남은 길이의 앞 60%(가슴·배) × 폭 가운데 70%. 얼굴이 없으면 몸 box 가운데 50%×50%
- `official_roi`: AIR-400 공식 `_derive_chest_box` — 한 변 = 몸 box 짧은 변인 정사각형, 몸 중심에서 얼굴 중심 쪽으로 alpha(0.2)만큼 이동 (긴 축 방향만), 몸 box·프레임 안으로 제한. 비교 기준선 (D016)
- `background_roi`: torso와 같은 크기, 몸 box 밖에서 여유가 가장 큰 쪽 빈 공간 가운데. 2 s 주기 잡음 확인용 (#12)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

Box = np.ndarray  # (4,) float xyxy


def _b(box) -> np.ndarray:
    return np.asarray(box, float).reshape(4)


def center(box) -> np.ndarray:
    b = _b(box)
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def clip_box(box, frame_shape) -> np.ndarray:
    h, w = frame_shape[:2]
    b = _b(box).copy()
    b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
    b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
    return b


def is_full_frame(box, frame_shape, frac: float = 0.98) -> bool:
    """공식 코드와 같은 기준: 화면 거의 전체를 덮는 box는 검출 실패로 본다."""
    h, w = frame_shape[:2]
    b = _b(box)
    return b[0] <= 1e-3 and b[1] <= 1e-3 and (b[2] - b[0]) >= frac * w and (b[3] - b[1]) >= frac * h


def head_direction(body, face) -> str:
    """머리 방향 "up"/"down"/"left"/"right" = (얼굴 중심 − 몸 중심)의 큰 축 성분 부호. 영상 좌표(y 아래로 증가)."""
    d = center(face) - center(body)
    if abs(d[0]) > abs(d[1]):
        return "right" if d[0] > 0 else "left"
    return "down" if d[1] > 0 else "up"


def _center_frac(body, frac: float) -> np.ndarray:
    b = _b(body); c = center(b); hw, hh = (b[2] - b[0]) * frac / 2, (b[3] - b[1]) * frac / 2
    return np.array([c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh])


def torso_roi(body, face=None, frame_shape=None, keep_len: float = 0.6, keep_width: float = 0.7,
              fallback_frac: float = 0.5, min_len_frac: float = 0.2) -> tuple[np.ndarray, str]:
    """가슴·배 ROI. 반환 (box, rule) — rule: "face-up/down/left/right" 또는 "fallback".

    - 머리 쪽 경계 = 얼굴 box의 몸 쪽 끝 (예: 머리가 위면 face.y2). 그 바깥(머리)을 몸 box에서 뺀다
    - 남은 길이 L 중 목 쪽부터 keep_len(0.6)만 → 가슴·배, 다리 제외
    - 폭 방향은 몸 box 중심 기준 keep_width(0.7) → 팔·이불 가장자리 제외
    - 얼굴이 없거나, 머리를 빼고 남은 길이가 몸 길이의 min_len_frac(0.2) 미만이면 몸 box 가운데 fallback_frac(0.5)
    """
    b = _b(body)
    if face is None:
        out, rule = _center_frac(b, fallback_frac), "fallback"
    else:
        f = _b(face); d = head_direction(b, f)
        bw, bh = b[2] - b[0], b[3] - b[1]; c = center(b)
        if d in ("up", "down"):
            neck = max(b[1], f[3]) if d == "up" else min(b[3], f[1])
            L = (b[3] - neck) if d == "up" else (neck - b[1])
            if L < min_len_frac * bh:
                out, rule = _center_frac(b, fallback_frac), "fallback"
            else:
                y1, y2 = (neck, neck + keep_len * L) if d == "up" else (neck - keep_len * L, neck)
                out, rule = np.array([c[0] - keep_width * bw / 2, y1, c[0] + keep_width * bw / 2, y2]), f"face-{d}"
        else:
            neck = max(b[0], f[2]) if d == "left" else min(b[2], f[0])
            L = (b[2] - neck) if d == "left" else (neck - b[0])
            if L < min_len_frac * bw:
                out, rule = _center_frac(b, fallback_frac), "fallback"
            else:
                x1, x2 = (neck, neck + keep_len * L) if d == "left" else (neck - keep_len * L, neck)
                out, rule = np.array([x1, c[1] - keep_width * bh / 2, x2, c[1] + keep_width * bh / 2]), f"face-{d}"
    return (clip_box(out, frame_shape) if frame_shape is not None else out), rule


def official_roi(body, face=None, frame_shape=None, alpha: float = 0.2) -> np.ndarray:
    """AIR-400 공식 chest box (`_derive_chest_box`, xywh → xyxy로 옮김).

    - 한 변 = 몸 box 짧은 변
    - 가로로 긴 몸 box: cy = 몸 중심, cx = 몸 cx + (얼굴 cx − 몸 cx)·alpha. 세로로 긴 box는 x/y를 바꿔서
    - 얼굴이 없으면 공식 코드처럼 face = body → 이동 0 (몸 중심 정사각형)
    - 몸 box 안으로, 그다음 프레임 안으로 위치를 제한 (크기는 유지)
    """
    b = _b(body); f = b if face is None else _b(face)
    bc, fc = center(b), center(f)
    bw, bh = b[2] - b[0], b[3] - b[1]
    if bw >= bh:
        cx, cy = bc[0] + (fc[0] - bc[0]) * alpha, bc[1]
    else:
        cx, cy = bc[0], bc[1] + (fc[1] - bc[1]) * alpha
    side = max(1.0, min(bw, bh))
    x, y = cx - side / 2, cy - side / 2
    x = max(b[0], min(x, b[2] - side)); y = max(b[1], min(y, b[3] - side))
    if frame_shape is not None:
        H, W = frame_shape[:2]
        x = max(0.0, min(x, W - side)); y = max(0.0, min(y, H - side))
    return np.array([x, y, x + side, y + side])


def background_roi(body, size_wh: Sequence[float], frame_shape) -> tuple[np.ndarray, bool]:
    """몸 box 밖 배경 기준 ROI. 반환 (box, ok).

    후보 4개(몸 box의 왼/오/위/아래 빈 공간). 빈 공간이 ROI보다 큰 쪽 중 여유(빈 공간 − ROI 크기)가 가장 큰 쪽을 골라
    그 빈 공간의 가운데에 놓는다 (몸 가장자리·이불 경계에서 떨어지게). 다른 축은 몸 중심에 맞추고 프레임 안으로 제한.
    들어갈 쪽이 없으면 몸 box와 겹침이 가장 적은 프레임 모서리 → ok=False
    """
    H, W = frame_shape[:2]
    b = _b(body); c = center(b)
    w, h = float(min(size_wh[0], W)), float(min(size_wh[1], H))
    gaps = {"left": b[0], "right": W - b[2], "up": b[1], "down": H - b[3]}
    need = {"left": w, "right": w, "up": h, "down": h}
    ok_sides = {s: gaps[s] - need[s] for s in gaps if gaps[s] >= need[s]}
    if ok_sides:
        s = max(ok_sides, key=ok_sides.get)
        if s in ("left", "right"):
            gx = b[0] / 2 if s == "left" else (b[2] + W) / 2
            x1 = gx - w / 2; y1 = min(max(c[1] - h / 2, 0.0), H - h)
        else:
            gy = b[1] / 2 if s == "up" else (b[3] + H) / 2
            y1 = gy - h / 2; x1 = min(max(c[0] - w / 2, 0.0), W - w)
        return np.array([x1, y1, x1 + w, y1 + h]), True
    corners = [np.array([x, y, x + w, y + h]) for x in (0.0, W - w) for y in (0.0, H - h)]
    return min(corners, key=lambda r: box_overlap_area(r, b)), False


def box_overlap_area(a, b) -> float:
    a, b = _b(a), _b(b)
    return float(max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def smooth_track(det_frames, boxes, n_frames: int, median_k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """드문드문한 검출 box → 프레임별 box.

    1) 검출에 성공한 시점(NaN 아님)만 모아 좌표별 시간 median (창 median_k, 홀수, 가장자리는 끝 값 반복) → 튀는 검출 제거
    2) 프레임 0..n−1로 좌표별 선형 보간 (np.interp, 처음·끝 바깥은 가장 가까운 값 유지)
    반환 (boxes (n,4), valid (n,) bool = 가장 가까운 검출 시점이 성공이었는지). 성공이 하나도 없으면 전부 NaN, valid 전부 False
    """
    t = np.asarray(det_frames, float); B = np.asarray(boxes, float).reshape(-1, 4)
    ok = ~np.isnan(B).any(axis=1)
    frames = np.arange(n_frames)
    nearest = np.abs(frames[:, None] - t[None, :]).argmin(axis=1) if t.size else np.zeros(n_frames, int)
    valid = ok[nearest] if t.size else np.zeros(n_frames, bool)
    if not ok.any():
        return np.full((n_frames, 4), np.nan), valid
    tv, Bv = t[ok], B[ok]
    r = median_k // 2
    # 가장자리는 끝 값을 반복해 창 크기를 유지 (창이 짝수로 줄면 median이 튄 값과의 평균이 되어 버린다)
    P = np.concatenate([np.repeat(Bv[:1], r, axis=0), Bv, np.repeat(Bv[-1:], r, axis=0)])
    Bm = np.array([np.median(P[i:i + 2 * r + 1], axis=0) for i in range(len(Bv))])
    out = np.stack([np.interp(frames, tv, Bm[:, k]) for k in range(4)], axis=1)
    return out, valid


# ---------------- 검출 (ultralytics 필요, 지연 import) ----------------


def _rotate(img, ang):
    import cv2
    return {0: img, 90: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 180: cv2.rotate(img, cv2.ROTATE_180),
            270: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)}[ang]


def rot_box_to_orig(xyxy, ang: int, frame_shape) -> np.ndarray:
    """회전한 이미지의 box → 원본 좌표 (네 꼭짓점 변환 후 외접 box). 공식 코드 `_rot_to_orig`와 같은 식."""
    H, W = frame_shape[:2]
    x1, y1, x2, y2 = _b(xyxy)
    pts = []
    for xr, yr in ((x1, y1), (x1, y2), (x2, y1), (x2, y2)):
        if ang == 0:
            pts.append((xr, yr))
        elif ang == 90:
            pts.append((yr, H - 1 - xr))
        elif ang == 180:
            pts.append((W - 1 - xr, H - 1 - yr))
        elif ang == 270:
            pts.append((W - 1 - yr, xr))
        else:
            raise ValueError(ang)
    p = np.array(pts)
    return clip_box([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], frame_shape)


def load_detectors(body_weights, face_weights):
    from ultralytics import YOLO
    return YOLO(str(body_weights)), YOLO(str(face_weights))


def detect_frame(frame_bgr, body_model, face_model, conf_body=0.25, conf_face=0.5, iou=0.7, imgsz=640,
                 rotations=(0, 90, 180, 270)) -> dict:
    """프레임 한 장 → {body, body_conf, face, face_conf, face_rot}. 없으면 None / 0.

    body: person(class 0) 중 conf 최대, 화면 전체 box는 실패로 처리
    face: 모든 회전의 후보 중 **중심이 몸 box 안에 있는 것**을 우선, 그 안에서 conf 최대 (다른 사람 얼굴 방지)
    """
    shape = frame_bgr.shape
    out = {"body": None, "body_conf": 0.0, "face": None, "face_conf": 0.0, "face_rot": None}
    r = body_model(frame_bgr, conf=conf_body, iou=iou, imgsz=imgsz, classes=[0], verbose=False, device="cpu")[0]
    if len(r.boxes):
        i = int(r.boxes.conf.argmax())
        bb = clip_box(r.boxes.xyxy[i].tolist(), shape)
        if not is_full_frame(bb, shape):
            out["body"], out["body_conf"] = bb, float(r.boxes.conf[i])
    cands = []
    for ang in rotations:
        rf = face_model(_rotate(frame_bgr, ang), conf=conf_face, iou=iou, imgsz=imgsz, verbose=False, device="cpu")[0]
        for k in range(len(rf.boxes)):
            fb = rot_box_to_orig(rf.boxes.xyxy[k].tolist(), ang, shape)
            if (fb[2] - fb[0]) > 0 and (fb[3] - fb[1]) > 0:
                cands.append((fb, float(rf.boxes.conf[k]), ang))
    if cands:
        if out["body"] is not None:
            b = out["body"]
            inside = [c for c in cands if b[0] <= center(c[0])[0] <= b[2] and b[1] <= center(c[0])[1] <= b[3]]
            cands = inside or cands
        fb, fc, ang = max(cands, key=lambda c: c[1])
        out.update(face=fb, face_conf=fc, face_rot=ang)
    return out


def build_rois(det_frames, dets: list[dict], n_frames: int, frame_shape, p: dict) -> dict:
    """프레임별 body/face/torso/official + 클립 고정 배경 ROI. p = configs/default.yaml `roi` 섹션."""
    nan4 = [np.nan] * 4
    body_raw = [d["body"] if d["body"] is not None else nan4 for d in dets]
    face_raw = [d["face"] if d["face"] is not None else nan4 for d in dets]
    body, body_ok = smooth_track(det_frames, body_raw, n_frames, p["median_k"])
    face, face_ok = smooth_track(det_frames, face_raw, n_frames, p["median_k"])
    has_body, has_face = not np.isnan(body).all(), not np.isnan(face).all()
    H, W = frame_shape[:2]
    if not has_body:                     # 몸을 한 번도 못 찾음 → 화면 전체를 몸으로 (공식 코드와 같은 대체), 표시는 body_ok=False
        body = np.tile([0.0, 0.0, W, H], (n_frames, 1))
    torso, rules, official = [], [], []
    for i in range(n_frames):
        f = face[i] if has_face else None
        tb, rule = torso_roi(body[i], f, frame_shape, p["torso_keep_len"], p["torso_keep_width"], p["fallback_frac"])
        torso.append(tb); rules.append(rule)
        official.append(official_roi(body[i], f, frame_shape, p["official_alpha"]))
    torso = np.array(torso)
    body_med = np.median(body, axis=0); tsz = np.median(torso[:, 2:] - torso[:, :2], axis=0)
    bg, bg_ok = background_roi(body_med, tsz, frame_shape)
    return {"body": body, "body_ok": body_ok, "face": face, "face_ok": face_ok, "torso": torso, "torso_rule": rules,
            "official": np.array(official), "bg": bg, "bg_ok": bg_ok, "has_body": has_body, "has_face": has_face}
