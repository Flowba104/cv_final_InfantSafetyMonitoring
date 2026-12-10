"""단일 객체 추적 지표 (OTB 벤치마크 방식).

pred_boxes[t] 가 None 이면 그 프레임에서 추적기가 대상을 놓쳤다는 뜻.
gt_boxes[t]   가 None 이면 그 프레임엔 GT가 없음(대상이 화면 밖 등) → 평가 제외.
"""
from __future__ import annotations

import numpy as np

from .detection import iou


def _center(b):
    b = np.asarray(b, float)
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def tracking_metrics(pred_boxes, gt_boxes, center_thr_px: float = 20.0,
                     iou_thresholds=np.linspace(0, 1, 21)) -> dict:
    ious, cerrs, lost = [], [], 0
    failures, prev_ok = 0, True
    for p, g in zip(pred_boxes, gt_boxes):
        if g is None:
            continue
        if p is None:
            lost += 1
            ious.append(0.0)
            cerrs.append(np.inf)
            ok = False
        else:
            v = iou(p, g)
            ious.append(v)
            cerrs.append(float(np.linalg.norm(_center(p) - _center(g))))
            ok = v > 0
        if prev_ok and not ok:
            failures += 1  # 추적 성공 → 실패로 넘어간 횟수
        prev_ok = ok
    n = len(ious)
    if n == 0:
        return {"n_frames": 0}
    ious, cerrs = np.array(ious), np.array(cerrs)
    success_curve = np.array([np.mean(ious > t) for t in iou_thresholds])
    finite = np.isfinite(cerrs)
    return {
        "n_frames": n,
        "mean_iou": float(ious.mean()),
        "success_auc": float(success_curve.mean()),  # OTB success plot AUC
        "success_rate_iou50": float(np.mean(ious > 0.5)),
        f"precision_at_{center_thr_px:g}px": float(np.mean(cerrs <= center_thr_px)),
        "mean_center_error_px": float(cerrs[finite].mean()) if finite.any() else float("nan"),
        "lost_frame_ratio": lost / n,
        "failure_count": failures,
        "success_curve": success_curve,
    }
