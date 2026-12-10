"""자세 추정(keypoint) 지표.

pred, gt: (N_frames, K_joints, 2) 픽셀 좌표.
visible : (N_frames, K_joints) bool — GT가 있는 관절만 평가.
일반 성인 모델(COCO 17 keypoints)을 영유아에게 적용했을 때 얼마나 맞는지 확인하는 용도.
"""
from __future__ import annotations

import numpy as np


def keypoint_metrics(pred, gt, visible=None, ref_length=None, alphas=(0.05, 0.1, 0.2)) -> dict:
    """PCK@α: 관절 오차가 α × 기준길이 이하인 비율. 기준길이 기본값은 GT 관절들의 bbox 대각선.
    MPJPE: 평균 관절 위치 오차(px). 관절별 PCK도 반환해서 어떤 관절이 약한지 본다."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    if visible is None:
        visible = ~np.isnan(gt).any(-1)
    visible = np.asarray(visible, bool) & ~np.isnan(pred).any(-1)
    if ref_length is None:
        g = np.where(visible[..., None], gt, np.nan)
        span = np.nanmax(g, axis=1) - np.nanmin(g, axis=1)
        ref_length = np.linalg.norm(span, axis=-1)
    ref = np.broadcast_to(np.asarray(ref_length, float).reshape(-1, 1), visible.shape)
    dist = np.linalg.norm(pred - gt, axis=-1)
    out = {"n_eval_joints": int(visible.sum()),
           "mpjpe_px": float(dist[visible].mean()) if visible.any() else float("nan")}
    for a in alphas:
        hit = (dist <= a * ref) & visible
        out[f"pck@{a:g}"] = float(hit.sum() / visible.sum()) if visible.any() else float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"per_joint_pck@{a:g}"] = hit.sum(0) / visible.sum(0)
    return out
