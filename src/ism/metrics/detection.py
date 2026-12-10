"""객체 검출 성능 지표 (영유아 bounding box).

박스 형식: [x1, y1, x2, y2] (픽셀, 좌상단/우하단).
데이터 형식 (이미지 i 마다):
    gts[i]   : (N_i, 4) 배열
    preds[i] : ((M_i, 4) 박스 배열, (M_i,) score 배열)
"""
from __future__ import annotations

import numpy as np


def iou(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def iou_matrix(boxes_a, boxes_b) -> np.ndarray:
    A = np.asarray(boxes_a, float).reshape(-1, 4)
    B = np.asarray(boxes_b, float).reshape(-1, 4)
    out = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            out[i, j] = iou(a, b)
    return out


def _match_image(gt_boxes, pred_boxes, scores, iou_thr):
    """score 높은 예측부터 아직 안 짝지어진 GT 중 IoU 최대인 것과 매칭 (VOC/COCO 방식).
    반환: 예측별 TP 여부(bool 배열), score, 매칭된 IoU 목록."""
    order = np.argsort(-np.asarray(scores, float))
    M = iou_matrix(pred_boxes, gt_boxes)
    used = np.zeros(M.shape[1], bool)
    tp = np.zeros(len(order), bool)
    matched_ious = []
    for k, p in enumerate(order):
        if M.shape[1] == 0:
            break
        cand = np.where(used, -1.0, M[p])
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            used[j] = True
            tp[k] = True
            matched_ious.append(M[p, j])
    return tp, np.asarray(scores, float)[order], matched_ious


def precision_recall_f1(gts, preds, iou_thr: float = 0.5, score_thr: float = 0.0) -> dict:
    """특정 confidence threshold에서의 Precision / Recall / F1 / 평균 IoU."""
    TP = FP = FN = 0
    ious = []
    for g, (pb, ps) in zip(gts, preds):
        pb, ps = np.asarray(pb, float).reshape(-1, 4), np.asarray(ps, float).ravel()
        keep = ps >= score_thr
        tp, _, mi = _match_image(g, pb[keep], ps[keep], iou_thr)
        TP += int(tp.sum())
        FP += int((~tp).sum())
        FN += len(np.asarray(g).reshape(-1, 4)) - int(tp.sum())
        ious += mi
    p = TP / (TP + FP) if TP + FP else 0.0
    r = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": TP, "fp": FP, "fn": FN, "precision": p, "recall": r, "f1": f1,
            "mean_matched_iou": float(np.mean(ious)) if ious else float("nan")}


def average_precision(gts, preds, iou_thr: float = 0.5) -> dict:
    """AP (all-point interpolation, VOC2010+ 방식). PR 곡선도 같이 반환."""
    all_tp, all_scores, n_gt = [], [], 0
    for g, (pb, ps) in zip(gts, preds):
        tp, sc, _ = _match_image(g, pb, ps, iou_thr)
        all_tp.append(tp)
        all_scores.append(sc)
        n_gt += len(np.asarray(g).reshape(-1, 4))
    if n_gt == 0:
        return {"ap": float("nan"), "precision": np.array([]), "recall": np.array([])}
    tp = np.concatenate(all_tp) if all_tp else np.array([], bool)
    sc = np.concatenate(all_scores) if all_scores else np.array([])
    order = np.argsort(-sc, kind="stable")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]  # precision envelope
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"ap": ap, "precision": precision, "recall": recall}


def count_errors(pred_counts, gt_counts) -> dict:
    """프레임별 '보이는 아이 수' 비교 (다인원 낮잠 모니터링에서 사각지대/누락 감지용)."""
    p, g = np.asarray(pred_counts, float).ravel(), np.asarray(gt_counts, float).ravel()
    d = p - g
    return {"count_mae": float(np.mean(np.abs(d))), "count_exact_acc": float(np.mean(d == 0)),
            "undercount_ratio": float(np.mean(d < 0)), "overcount_ratio": float(np.mean(d > 0))}


def map_coco(gts, preds, thresholds=np.arange(0.5, 0.96, 0.05)) -> dict:
    """COCO 스타일 mAP@[.5:.95] (클래스 1개 = 영유아). AP50, AP75도 함께."""
    aps = {round(float(t), 2): average_precision(gts, preds, t)["ap"] for t in thresholds}
    return {"map_50_95": float(np.nanmean(list(aps.values()))),
            "ap50": aps.get(0.5, float("nan")), "ap75": aps.get(0.75, float("nan")), "per_threshold": aps}
