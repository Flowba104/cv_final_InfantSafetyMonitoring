"""exp002~005 — 호흡수 추정 실험 4개 (Step 4, #13, D018 축소 범위).

    python experiments/exp002_rr_experiments.py            # dev(S01~S04) 실험 4개 → 최종 설정 선택
    python experiments/exp002_rr_experiments.py --final    # 선택된 설정으로 test(S05) 1회 평가

실험 (한 번에 변수 하나, 앞 실험에서 고른 값을 다음 실험에 이어서 씀 = 좌표 하강):
  exp002 ROI 3종: torso / official / body       (기준: bg off, FFT, 30 s)
  exp003 bg 보정: off / on
  exp004 방식:    FFT / 피크 간격
  exp005 창 길이: 10 / 20 / 30 s
선택 기준: 피험자 평균 MAE (METRICS 집계 규칙: 피험자별로 창을 모아 rate_errors → 피험자 평균). 동률이면 Acc@3
경보: 숨 간격 > 4 s (`long_gap_alarm`), 예측 숨 = 대역통과 신호 피크, GT = impulse. event_metrics(tolerance 2 s)

출력: outputs/metrics/exp002..005_*.json + step4_rr_results.json (+ --final: step4_test_S05.json)
신호 그래프: outputs/figures/sig_step4_*.png (프레임 없음)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from ism.config import ROOT, load_config
from ism.io.air import load_gt
from ism.metrics import breath_matching, event_metrics, rate_errors, save_metrics, windowed_rates_from_events
from ism.respiration.rr import bandpass, estimate_rr, long_gap_alarm, principal_signal, subtract_reference

BASE = {"roi": "torso", "bg": False, "method": "fft", "win_s": 30.0}
GRID = [("exp002_roi", "roi", ["torso", "official", "body"]),
        ("exp003_bg", "bg", [False, True]),
        ("exp004_method", "method", ["fft", "peak"]),
        ("exp005_window", "win_s", [10.0, 20.0, 30.0])]
FIXED = {"band_hz": [0.25, 1.5], "step_s": 1.0, "prominence_k": 0.5, "alarm_gap_s": 4.0, "event_tol_s": 2.0,
         "breath_tol_s": 0.5, "scale": 0.25}


def load_clips(cfg, subjects) -> list[dict]:
    cache = Path(cfg["paths"]["cache"]); root = Path(cfg["paths"]["air125"]) / "AIR_125"
    clips = []
    for mp in sorted((cache / "motion").glob("air125_*.npz")):
        _, s, c = mp.stem.split("_")
        if s not in subjects:
            continue
        roi = json.loads((cache / "roi" / f"{mp.stem}.json").read_text(encoding="utf-8"))
        m = dict(np.load(mp))
        imp, _, _ = load_gt(root / s / f"{c}.hdf5")
        clips.append({"clip": f"{s}/{c}", "subject": s, "modality": roi["modality"], "fps": float(m["fps"]),
                      "n": int(m["n_frames"]), "m": m, "impulse": np.flatnonzero(imp)})
    return clips


def run_clip(c, cfg_run) -> dict:
    fs, n, m = c["fps"], c["n"], c["m"]; band = FIXED["band_hz"]
    x = principal_signal(m[f"{cfg_run['roi']}_fx"], m[f"{cfg_run['roi']}_fy"])
    alpha = 0.0
    if cfg_run["bg"]:
        x, alpha = subtract_reference(x, principal_signal(m["bg_fx"], m["bg_fy"]))
    xf = bandpass(x, fs, band)
    cen, pred, peaks = estimate_rr(xf, fs, cfg_run["method"], cfg_run["win_s"], FIXED["step_s"], band, FIXED["prominence_k"])
    _, gt = windowed_rates_from_events(c["impulse"], fs, n, cfg_run["win_s"], FIXED["step_s"])
    a_pred = long_gap_alarm(peaks, n, fs, FIXED["alarm_gap_s"]); a_gt = long_gap_alarm(c["impulse"], n, fs, FIXED["alarm_gap_s"])
    return {"pred": pred, "gt": gt, "centers": cen, "signal": xf, "peaks": peaks, "alpha": alpha,
            "bm": breath_matching(peaks / fs, c["impulse"] / fs, FIXED["breath_tol_s"]),
            "ev": event_metrics(a_pred, a_gt, fs, FIXED["event_tol_s"])}


def evaluate(clips, cfg_run) -> dict:
    res = {c["clip"]: run_clip(c, cfg_run) for c in clips}
    def pooled(sel):
        p = np.concatenate([res[c["clip"]]["pred"] for c in sel]); g = np.concatenate([res[c["clip"]]["gt"] for c in sel])
        e = rate_errors(p, g)
        bm = [res[c["clip"]]["bm"] for c in sel]
        tp, fp, fn = sum(b["tp"] for b in bm), sum(b["fp"] for b in bm), sum(b["fn"] for b in bm)
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        ev = [res[c["clip"]]["ev"] for c in sel]; hours = sum(c["n"] / c["fps"] for c in sel) / 3600
        n_gt = sum(v["n_gt_events"] for v in ev); det = sum(v["detected_events"] for v in ev); fa = sum(v["false_alarms"] for v in ev)
        return {"n_clips": len(sel), "mae_bpm": e.get("mae_bpm"), "rmse_bpm": e.get("rmse_bpm"), "bias_bpm": e.get("bias_bpm"),
                "acc_within_3bpm": e.get("acc_within_3bpm"), "coverage": e.get("coverage"), "n_windows": e.get("n_windows"),
                "breath_precision": pr, "breath_recall": rc, "breath_f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                "breath_mean_abs_dt_s": float(np.nanmean([b["mean_abs_dt_s"] for b in bm])),
                "alarm_gt_events": n_gt, "alarm_detected": det, "alarm_false": fa,
                "alarm_false_per_hour": fa / hours if hours else None}
    subs = sorted({c["subject"] for c in clips})
    per_sub = {s: pooled([c for c in clips if c["subject"] == s]) for s in subs}
    maes = [v["mae_bpm"] for v in per_sub.values() if v["mae_bpm"] is not None]
    accs = [v["acc_within_3bpm"] for v in per_sub.values() if v["acc_within_3bpm"] is not None]
    by_mod = {mod: pooled([c for c in clips if c["modality"] == mod]) for mod in ("IR", "RGB") if any(c["modality"] == mod for c in clips)}
    return {"config": cfg_run, "subject_mean_mae": float(np.mean(maes)), "subject_sd_mae": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
            "subject_mean_acc3": float(np.mean(accs)), "all": pooled(clips), "by_modality": by_mod, "by_subject": per_sub,
            "bg_alpha_median": float(np.median([r["alpha"] for r in res.values()])), "_res": res}


def plot_example(clips, ev, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    c = clips[0]; r = ev["_res"][c["clip"]]; fs = c["fps"]; t = np.arange(c["n"]) / fs
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), dpi=130)
    ax[0].plot(t, r["signal"], color="#257de0", lw=1, label="band-passed motion")
    ax[0].plot(r["peaks"] / fs, r["signal"][r["peaks"]], "o", ms=3, color="#191919", label="detected breaths")
    for s in c["impulse"] / fs:
        ax[0].axvline(s, color="#f47230", lw=0.8, alpha=0.7)
    ax[0].set_title(f"{c['clip']} {c['modality']} — {title} (orange = GT impulse)", loc="left", fontsize=10); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(r["centers"], r["gt"], color="#f47230", lw=2, label="GT RR (D012)")
    ax[1].plot(r["centers"], r["pred"], color="#257de0", lw=1.5, label="predicted RR")
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("bpm"); ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _strip(ev):
    return {k: v for k, v in ev.items() if k != "_res"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true"); a = ap.parse_args()
    cfg = load_config()
    sp = yaml.safe_load((ROOT / "configs/splits.yaml").read_text(encoding="utf-8"))
    dev = [s.split("/")[1] for s in sp["dev"]]; test = [s.split("/")[1] for s in sp["test_final"]]
    out_m = ROOT / "outputs/metrics"; out_f = ROOT / "outputs/figures"; out_f.mkdir(parents=True, exist_ok=True)
    params = {**FIXED, "device": cfg.get("device")}
    if a.final:
        chosen = json.loads((out_m / "step4_rr_results.json").read_text(encoding="utf-8"))["chosen"]
        clips = load_clips(cfg, test)
        ev = evaluate(clips, chosen)
        (out_m / "step4_test_S05.json").write_text(json.dumps({"params": params, "split": test, **_strip(ev)}, ensure_ascii=False,
                                                              indent=2, default=float), encoding="utf-8")
        save_metrics("step4_test_S05", {"subject_mean_mae": ev["subject_mean_mae"], **ev["all"]}, {**params, **chosen})
        plot_example(clips, ev, out_f / "sig_step4_test_example.png", "test S05, chosen config")
        print("TEST S05", chosen, json.dumps(ev["all"], default=float))
        for k, v in ev["by_modality"].items():
            print(f"  {k}: MAE {v['mae_bpm']:.2f} Acc@3 {v['acc_within_3bpm']:.1%} breath F1 {v['breath_f1']:.2f}")
        return 0

    clips = load_clips(cfg, dev)
    print(f"dev clips with motion cache: {len(clips)} ({', '.join(dev)})")
    cur = dict(BASE); results = {}
    for exp_id, key, values in GRID:
        rows = {}
        for v in values:
            ev = evaluate(clips, {**cur, key: v}); rows[str(v)] = ev
            al = ev["all"]
            print(f"{exp_id} {key}={v!s:8} subjMAE {ev['subject_mean_mae']:.2f}±{ev['subject_sd_mae']:.2f} "
                  f"pooled MAE {al['mae_bpm']:.2f} Acc@3 {al['acc_within_3bpm']:.1%} cov {al['coverage']:.0%} "
                  f"breathF1 {al['breath_f1']:.2f} | IR {ev['by_modality'].get('IR', {}).get('mae_bpm', float('nan')):.2f} "
                  f"RGB {ev['by_modality'].get('RGB', {}).get('mae_bpm', float('nan')):.2f} | "
                  f"alarm {al['alarm_detected']}/{al['alarm_gt_events']} FA/h {al['alarm_false_per_hour']:.1f}", flush=True)
        best = min(values, key=lambda v: (rows[str(v)]["subject_mean_mae"], -rows[str(v)]["subject_mean_acc3"]))
        cur[key] = best
        results[exp_id] = {"variable": key, "chosen": best, "rows": {k: _strip(v) for k, v in rows.items()}}
        save_metrics(exp_id, {f"{v}_subject_mean_mae": rows[str(v)]["subject_mean_mae"] for v in values}
                     | {f"{v}_acc3": rows[str(v)]["all"]["acc_within_3bpm"] for v in values}, {**params, "base": dict(cur), "variable": key})
        plot_example(clips, rows[str(best)], out_f / f"sig_step4_{exp_id}_best.png", f"{key}={best}")
        print(f"  → {key} = {best}")
    (out_m / "step4_rr_results.json").write_text(json.dumps({"params": params, "dev": dev, "chosen": cur, **results},
                                                            ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("CHOSEN", cur)
    return 0


if __name__ == "__main__":
    sys.exit(main())
