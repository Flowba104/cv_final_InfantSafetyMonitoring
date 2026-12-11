"""Demo Reel 장면 1~3 클립 선택 (#26). 수치 기준만으로 고른다 (화면을 보고 고르지 않음).

    python scripts/select_demo_clips.py

입력: outputs/metrics/step5_failure_analysis.json (클립별 MAE·숨 F1·얼굴 검출률·2 s 잡음 지표, 선택 설정)
     + 움직임 캐시로 속도 신호(적분 전) MAE를 다시 계산
기준
  1 낮(RGB) / 2 밤(IR): 얼굴 검출률 ≥ 90% 중 MAE 순위 + 숨 F1 순위(높을수록 좋음)의 합이 가장 작은 클립 (동률이면 MAE)
  3 잡음: 2 s 잡음 지표(torso 신호의 0.5 Hz 빗살 파워 비율)가 상위 25%인 클립 중 적분 전(속도) → 후(변위) MAE 감소가 가장 큰 클립
출력: outputs/metrics/step6_demo_clips.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ism.config import ROOT, load_config
from ism.io.air import load_gt
from ism.respiration.rr import analyze_clip


def rank(v, reverse=False):
    order = np.argsort(-np.asarray(v) if reverse else np.asarray(v), kind="stable")
    r = np.empty(len(v), int); r[order] = np.arange(len(v)); return r


def main() -> int:
    cfg = load_config(); cache = Path(cfg["paths"]["cache"]); root = Path(cfg["paths"]["air125"]) / "AIR_125"
    rows = json.loads((ROOT / "outputs/metrics/step5_failure_analysis.json").read_text(encoding="utf-8"))["clips"]
    out = {}
    for scene, mod in (("day", "RGB"), ("night", "IR")):
        c = [r for r in rows if r["modality"] == mod and r["face_rate"] >= 0.9 and r["mae_bpm"] is not None]
        score = rank([r["mae_bpm"] for r in c]) + rank([r["breath_f1"] for r in c], reverse=True)
        best = min(range(len(c)), key=lambda k: (score[k], c[k]["mae_bpm"]))
        out[scene] = {"clip": c[best]["clip"], "modality": mod, "mae_bpm": c[best]["mae_bpm"], "breath_f1": c[best]["breath_f1"],
                      "face_rate": c[best]["face_rate"], "n_candidates": len(c), "rank_sum": int(score[best])}
    thr = float(np.nanpercentile([r["comb2s_torso"] for r in rows], 75))
    noisy = [r for r in rows if r["comb2s_torso"] >= thr]
    for r in noisy:
        s, c = r["clip"].split("/")
        m = dict(np.load(cache / "motion" / f"air125_{s}_{c}.npz")); imp, _, _ = load_gt(root / s / f"{c}.hdf5")
        fs, n = float(m["fps"]), int(m["n_frames"])
        r["vel_mae"] = analyze_clip(m, np.flatnonzero(imp), fs, n, "torso", False, "fft", 30.0, signal="vel")["rate"]["mae_bpm"]
    b = max(noisy, key=lambda r: r["vel_mae"] - r["mae_bpm"])
    out["noise"] = {"clip": b["clip"], "modality": b["modality"], "mae_vel_bpm": b["vel_mae"], "mae_disp_bpm": b["mae_bpm"],
                    "comb2s_torso": b["comb2s_torso"], "comb2s_threshold_p75": thr, "n_candidates": len(noisy),
                    "breath_f1": b["breath_f1"], "face_rate": b["face_rate"]}
    (ROOT / "outputs/metrics/step6_demo_clips.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
