"""숨 간격 > 4 s 경보 사례 목록 (#21): 전체 클립을 선택 설정으로 분석해 사건마다 맞게 울림/놓침/헛경보로 분류.

    python scripts/list_alert_cases.py

규칙은 event_metrics와 같음 (`ism.metrics.event_cases`, tolerance 2 s). 출력: outputs/metrics/step5_alert_cases.json (수치만)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ism.config import ROOT, load_config
from ism.io.air import load_gt
from ism.metrics import event_cases
from ism.respiration.rr import analyze_clip

GAP_S, TOL_S = 4.0, 2.0


def main() -> int:
    cfg = load_config(); cache = Path(cfg["paths"]["cache"]); root = Path(cfg["paths"]["air125"]) / "AIR_125"
    res = json.loads((ROOT / "outputs/metrics/step4_rr_results.json").read_text(encoding="utf-8"))
    cc = {"roi": "torso", "bg": False, "method": "fft", "win_s": 30.0, **res["chosen"]}
    cases = []
    for mp in sorted((cache / "motion").glob("air125_*.npz")):
        _, s, c = mp.stem.split("_")
        roi = json.loads((cache / "roi" / f"{mp.stem}.json").read_text(encoding="utf-8"))
        m = dict(np.load(mp)); imp, _, _ = load_gt(root / s / f"{c}.hdf5")
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, np.flatnonzero(imp), fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"],
                         alarm_gap_s=GAP_S, event_tol_s=TOL_S)
        face = float(np.mean(~np.isnan(np.array(roi["face"], float)).any(axis=1)))
        for e in event_cases(r["alarm_pred"], r["alarm_gt"], fs, TOL_S):
            cases.append({"clip": f"{s}/{c}", "split": "test" if s == "S05" else "dev", "modality": roi["modality"],
                          "kind": e["kind"], "gap_start_s": round(e["start"] / fs - GAP_S, 2),
                          "gap_s": round((e["end"] - e["start"]) / fs + GAP_S, 2),
                          "latency_s": None if np.isnan(e["latency_s"]) else round(e["latency_s"], 2),
                          "face_rate": round(face, 3)})
    reps = {}
    for kind in ("detected", "missed", "false_alarm"):           # 앱 대표 사례와 같은 규칙
        sub = [x for x in cases if x["kind"] == kind]
        good = [x for x in sub if x["face_rate"] >= 0.5] or sub
        if good:
            reps[kind] = max(good, key=lambda x: x["gap_s"])
    count = {sp: dict(Counter(x["kind"] for x in cases if x["split"] == sp)) for sp in ("dev", "test")}
    out = {"config": cc, "gap_s": GAP_S, "tolerance_s": TOL_S, "counts": count, "representatives": reps, "cases": cases}
    (ROOT / "outputs/metrics/step5_alert_cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("counts", count)
    for k, v in reps.items():
        print("rep", k, v)
    for x in sorted(cases, key=lambda x: (x["kind"], -x["gap_s"])):
        print(f"{x['kind']:12} {x['clip']:8} {x['split']:4} {x['modality']:3} start {x['gap_start_s']:5.1f}s gap {x['gap_s']:5.1f}s "
              f"lat {x['latency_s']} face {x['face_rate']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
