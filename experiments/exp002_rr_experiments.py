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
신호: flow 주성분의 누적합(변위, D019). 실험 전 dev 점검에서 속도 신호는 S01에서 호흡수 2배(고조파)를 골라 고정 수정함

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
from ism.metrics import rate_errors, save_metrics
from ism.respiration.rr import analyze_clip

BASE = {"roi": "torso", "bg": False, "method": "fft", "win_s": 30.0}
GRID = [("exp002_roi", "roi", ["torso", "official", "body"]),
        ("exp003_bg", "bg", [False, True]),
        ("exp004_method", "method", ["fft", "peak"]),
        ("exp005_window", "win_s", [10.0, 20.0, 30.0])]
FIXED = {"signal": "disp", "band_hz": [0.25, 1.5], "step_s": 1.0, "prominence_k": 0.5, "alarm_gap_s": 4.0, "event_tol_s": 2.0,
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
    return analyze_clip(c["m"], c["impulse"], c["fps"], c["n"], cfg_run["roi"], cfg_run["bg"], cfg_run["method"],
                        cfg_run["win_s"], FIXED["step_s"], FIXED["band_hz"], FIXED["prominence_k"], FIXED["alarm_gap_s"],
                        FIXED["event_tol_s"], FIXED["breath_tol_s"], cfg_run.get("signal", FIXED["signal"]))


def evaluate(clips, cfg_run, cache: dict | None = None) -> dict:
    """cache: {(설정 key, clip): analyze_clip 결과}. 주면 같은 (설정, 클립)을 다시 계산하지 않는다 (exp007 LOSO용)."""
    if cache is None:
        res = {c["clip"]: run_clip(c, cfg_run) for c in clips}
    else:
        key = tuple(sorted(cfg_run.items()))
        res = {}
        for c in clips:
            if (key, c["clip"]) not in cache:              # 메모리 절약: 프레임 길이 배열(신호·경보)은 버림
                cache[(key, c["clip"])] = {k: v for k, v in run_clip(c, cfg_run).items()
                                           if k not in ("signal", "alarm_pred", "alarm_gt")}
            res[c["clip"]] = cache[(key, c["clip"])]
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
            "bg_alpha_median": float(np.median([r["alpha"] for r in res.values()])),
            "per_clip": {c["clip"]: {"modality": c["modality"], "mae_bpm": res[c["clip"]]["rate"].get("mae_bpm"),
                                     "acc_within_3bpm": res[c["clip"]]["rate"].get("acc_within_3bpm"),
                                     "bias_bpm": res[c["clip"]]["rate"].get("bias_bpm"), "breath_f1": res[c["clip"]]["bm"]["f1"],
                                     "n_pred_breaths": int(len(res[c["clip"]]["peaks"])), "n_gt_breaths": int(len(c["impulse"])),
                                     "bg_alpha": res[c["clip"]]["alpha"]} for c in clips},
            "_res": res}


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


SUBJ_COLORS = {"S01": "#257de0", "S02": "#f47230", "S03": "#2a9d8f", "S04": "#8e5bd8", "S05": "#191919"}


def plot_experiments(results, path):
    """실험 4개: 값마다 피험자별 MAE(색 = 피험자, 선으로 연결) + 피험자 평균(검은 막대)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(GRID), figsize=(4 * len(GRID), 3.6), dpi=130, sharey=True)
    for ax, (exp_id, key, values) in zip(axes, GRID):
        rows = results[exp_id]["rows"]; xs = np.arange(len(values)); labels = [str(v) for v in values]
        subs = sorted(rows[labels[0]]["by_subject"])
        for s in subs:
            ys = [rows[l]["by_subject"][s]["mae_bpm"] for l in labels]
            ax.plot(xs, ys, "-o", color=SUBJ_COLORS.get(s, "#888"), lw=1, ms=4, alpha=0.8, label=s)
        means = [rows[l]["subject_mean_mae"] for l in labels]
        ax.scatter(xs, means, marker="_", s=600, color="#191919", lw=2.5, zorder=5, label="subject mean")
        for x, m in zip(xs, means):
            ax.annotate(f"{m:.2f}", (x, m), textcoords="offset points", xytext=(8, 4), fontsize=8)
        ch = str(results[exp_id]["chosen"])
        ax.set_xticks(xs, [f"{l}{' *' if l == ch else ''}" for l in labels])
        ax.set_title(f"{exp_id.split('_')[0]} · {key}", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("MAE (bpm), lower is better"); axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("dev (S01–S04) respiration-rate experiments  (* = chosen, carried to the next experiment)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_test(clips, ev, path):
    """test: 창별 예측 vs GT 산점도 + Bland-Altman (IR/RGB 구분)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from ism.metrics import bland_altman
    col = {"IR": "#257de0", "RGB": "#f47230"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), dpi=130)
    P, G = [], []
    for mod in ("IR", "RGB"):
        sel = [c for c in clips if c["modality"] == mod]
        if not sel:
            continue
        p = np.concatenate([ev["_res"][c["clip"]]["pred"] for c in sel]); g = np.concatenate([ev["_res"][c["clip"]]["gt"] for c in sel])
        ok = np.isfinite(p) & np.isfinite(g); P.append(p[ok]); G.append(g[ok])
        ax[0].scatter(g[ok], p[ok], s=6, alpha=0.35, color=col[mod], label=f"{mod} ({len(sel)} clips)")
        ax[1].scatter((p[ok] + g[ok]) / 2, p[ok] - g[ok], s=6, alpha=0.35, color=col[mod], label=mod)
    P, G = np.concatenate(P), np.concatenate(G)
    lo, hi = min(P.min(), G.min()) - 2, max(P.max(), G.max()) + 2
    ax[0].plot([lo, hi], [lo, hi], color="#888", lw=1); ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi)
    ax[0].set_xlabel("GT RR (bpm)"); ax[0].set_ylabel("predicted RR (bpm)"); ax[0].legend(frameon=False, fontsize=8)
    ba = bland_altman(P, G)
    for y, ls in ((ba["bias"], "-"), (ba["loa_low"], "--"), (ba["loa_high"], "--")):
        ax[1].axhline(y, color="#191919", lw=1, ls=ls)
    ax[1].annotate(f"bias {ba['bias']:.2f}, LoA [{ba['loa_low']:.1f}, {ba['loa_high']:.1f}]", (0.02, 0.95),
                   xycoords="axes fraction", fontsize=8, va="top")
    ax[1].set_xlabel("mean of pred and GT (bpm)"); ax[1].set_ylabel("pred − GT (bpm)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("test air125/S05 — 1 s step windows (overlapping, not independent)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return ba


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
        save_metrics("step4_test_S05_summary", {"subject_mean_mae": ev["subject_mean_mae"], **ev["all"]}, {**params, **chosen})
        plot_example(clips, ev, out_f / "sig_step4_test_example.png", "test S05, chosen config")
        ba = plot_test(clips, ev, out_f / "sig_step4_test_bland_altman.png")
        print("Bland-Altman", {k: round(v, 2) for k, v in ba.items()})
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
    plot_experiments(results, out_f / "sig_step4_experiments.png")
    print("CHOSEN", cur)
    return 0


if __name__ == "__main__":
    sys.exit(main())
