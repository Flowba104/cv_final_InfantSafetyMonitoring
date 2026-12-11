"""exp006 — 긴 호흡 간격 경보(> 4 s)의 사건 단위 평가 (Step 5, #13, D018).

    python experiments/exp006_alarm.py

설정: exp002~005에서 dev로 고른 ROI·bg (step4_rr_results.json의 chosen). 호흡수 방식·창은 경보와 무관
     (경보는 대역통과 신호의 숨 피크 간격만 쓴다).
경보 규칙 (`long_gap_alarm`): 마지막 숨 이후 4 s가 지나도 다음 숨이 없으면 그때부터 다음 숨까지 켬. 클립 양 끝은 판단 안 함
GT 사건: GT impulse 간격 > 4 s 구간에 같은 규칙을 적용한 것
지표 (`event_metrics`, tolerance 2 s): 사건 감지율(recall), 경보 precision, 오경보/시간, 감지 지연
- dev(S01~S04) GT 사건 12개 중 11개 클립, test(S05)는 GT 사건 0개 → test는 오경보/시간만 의미 있음 (D018)
- 보조: 숨 검출 민감도 prominence_k ∈ {0.5(기본), 1.0} 의 오경보/감지 변화 (튜닝 아님, dev에서만 경향 보기)
출력: outputs/metrics/exp006_alarm.json, outputs/figures/sig_step5_alarm_timeline.png
"""
from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np

from ism.config import ROOT, load_config
from ism.metrics import save_metrics, to_segments
from ism.respiration.rr import analyze_clip

spec = importlib.util.spec_from_file_location("exp002", ROOT / "experiments/exp002_rr_experiments.py")
exp002 = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp002)
FIXED, load_clips = exp002.FIXED, exp002.load_clips


def run(clips, chosen, prominence_k):
    per, events = {}, []
    tot = {"n_gt_events": 0, "detected_events": 0, "n_alarms": 0, "false_alarms": 0}
    hours, lat = 0.0, []
    for c in clips:
        r = analyze_clip(c["m"], c["impulse"], c["fps"], c["n"], chosen["roi"], chosen["bg"], "fft", 30.0,
                         FIXED["step_s"], FIXED["band_hz"], prominence_k, FIXED["alarm_gap_s"], FIXED["event_tol_s"])
        ev = r["ev"]; per[c["clip"]] = {k: ev[k] for k in ("n_gt_events", "detected_events", "n_alarms", "false_alarms")}
        for k in tot:
            tot[k] += ev[k]
        hours += c["n"] / c["fps"] / 3600
        tol = int(round(FIXED["event_tol_s"] * c["fps"]))
        for s, e in to_segments(r["alarm_gt"]):
            hit = np.flatnonzero(r["alarm_pred"][s:min(e + tol, c["n"])])
            prev = c["impulse"][c["impulse"] < s]
            gap = float((e + 1 - prev[-1]) / c["fps"]) if prev.size else float("nan")     # 구간 = [앞 숨 + 4 s, 다음 숨)
            events.append({"clip": c["clip"], "modality": c["modality"], "start_s": s / c["fps"], "gt_gap_s": gap,
                           "detected": bool(hit.size), "latency_s": float(hit[0] / c["fps"]) if hit.size else None})
            if hit.size:
                lat.append(hit[0] / c["fps"])
        per[c["clip"]]["_r"] = r
    prec = (tot["n_alarms"] - tot["false_alarms"]) / tot["n_alarms"] if tot["n_alarms"] else float("nan")
    rec = tot["detected_events"] / tot["n_gt_events"] if tot["n_gt_events"] else float("nan")
    summary = {**tot, "event_recall": rec, "event_precision": prec, "hours": hours,
               "false_alarms_per_hour": tot["false_alarms"] / hours if hours else float("nan"),
               "mean_latency_s": float(np.mean(lat)) if lat else float("nan"),
               "clips_with_false_alarm": sum(v["false_alarms"] > 0 for v in per.values()), "n_clips": len(clips)}
    return summary, events, per


def plot_timeline(clips, per, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sel = [c for c in clips if per[c["clip"]]["n_gt_events"] > 0 or per[c["clip"]]["false_alarms"] > 0]
    sel = sorted(sel, key=lambda c: (-per[c["clip"]]["n_gt_events"], c["clip"]))[:16]
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(sel) + 1.2), dpi=130)
    for y, c in enumerate(sel):
        r = per[c["clip"]]["_r"]; fs = c["fps"]
        for s, e in to_segments(r["alarm_gt"]):
            ax.broken_barh([(s / fs, (e - s + 1) / fs)], (y - 0.38, 0.34), color="#f47230")
        for s, e in to_segments(r["alarm_pred"]):
            ax.broken_barh([(s / fs, (e - s + 1) / fs)], (y + 0.04, 0.34), color="#257de0")
    ax.set_yticks(range(len(sel)), [f"{c['clip']} {c['modality']}" for c in sel], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("time (s)"); ax.set_xlim(0, 61)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#f47230", label="GT: breath gap > 4 s"), Patch(color="#257de0", label="alarm (pred)")],
              frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.12), ncol=2)
    ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> int:
    import yaml
    cfg = load_config()
    sp = yaml.safe_load((ROOT / "configs/splits.yaml").read_text(encoding="utf-8"))
    dev = [s.split("/")[1] for s in sp["dev"]]; test = [s.split("/")[1] for s in sp["test_final"]]
    chosen = json.loads((ROOT / "outputs/metrics/step4_rr_results.json").read_text(encoding="utf-8"))["chosen"]
    out = {"params": {**FIXED, "device": cfg.get("device"), "roi": chosen["roi"], "bg": chosen["bg"]}}
    for split, subs in (("dev", dev), ("test", test)):
        clips = load_clips(cfg, subs)
        for k in (FIXED["prominence_k"], 1.0):
            summ, events, per = run(clips, chosen, k)
            key = f"{split}_k{k:g}"
            out[key] = {"summary": summ, "events": events,
                        "per_clip": {c: {kk: vv for kk, vv in v.items() if kk != "_r"} for c, v in per.items()}}
            print(f"{key}: GT events {summ['n_gt_events']} detected {summ['detected_events']} "
                  f"(recall {summ['event_recall']:.2f}) alarms {summ['n_alarms']} false {summ['false_alarms']} "
                  f"({summ['false_alarms_per_hour']:.1f}/h, {summ['clips_with_false_alarm']}/{summ['n_clips']} clips) "
                  f"latency {summ['mean_latency_s']:.2f} s", flush=True)
            if k == FIXED["prominence_k"]:
                plot_timeline(clips, per, ROOT / f"outputs/figures/sig_step5_alarm_timeline_{split}.png",
                              f"{split}: long breath-gap alarm (> 4 s), ROI {chosen['roi']}, bg {'on' if chosen['bg'] else 'off'}")
                save_metrics(f"exp006_alarm_{split}", summ, out["params"])
    (ROOT / "outputs/metrics/exp006_alarm.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
