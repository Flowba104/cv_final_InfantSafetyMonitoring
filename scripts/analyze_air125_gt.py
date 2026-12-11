"""AIR-125 dev GT 분석 (Step 2, #6): impulse 의미 확인, D012 GT 호흡수 분포, 긴 호흡 간격 통계.

    python scripts/analyze_air125_gt.py

출력 (모두 git 커밋 가능 — 프레임 없음, AGENTS.md §6):
- outputs/metrics/step2_gt_stats.json      전체·IR/RGB·피험자·클립별 수치
- outputs/figures/sig_step2_gt_rr_hist.png       창별 RR_gt 분포 (IR/RGB, 15 bpm 기준선)
- outputs/figures/sig_step2_gt_intervals.png     impulse 간격 분포 (3/4/5 s 기준선)
- outputs/figures/sig_step2_gt_impulse_resp.png  respiration 파형 + impulse 위치 (RGB 1, IR 1)

집계 규칙 (METRICS.md): 피험자 단위 평균을 먼저 내고 전체 평균. 창 단위 비율은 풀링 값도 함께 보고한다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.signal import find_peaks

from ism.config import ROOT, load_config
from ism.io.air import list_clips, load_clip
from ism.metrics import windowed_rates_from_events

PARAMS = {"win_s": 30.0, "step_s": 1.0, "slow_bpm": 15.0, "long_gap_s": [3.0, 4.0, 5.0]}
COLORS = {"IR": "#257de0", "RGB": "#f47230"}   # dataviz 기본 팔레트 slot 1, 2 (검증 통과)
INK, INK2 = "#191919", "#666666"
EXAMPLES = ["S01/001", "S02/008"]               # RGB 1, IR 1 (S02/008은 #13 메모의 불규칙 예)


def clip_stats(c) -> dict:
    f = c.impulse_frames
    gaps = np.diff(f) / c.fps
    _, rr = windowed_rates_from_events(f, c.fps, c.n_frames, PARAMS["win_s"], PARAMS["step_s"])
    # 기각한 개수 방식과의 차이 (D012 근거 수치)
    win = int(round(PARAMS["win_s"] * c.fps)); step = int(round(PARAMS["step_s"] * c.fps))
    starts = np.arange(0, c.n_frames - win + 1, step)
    cnt = np.array([((f >= s) & (f < s + win)).sum() for s in starts]) * 60.0 / PARAMS["win_s"]
    # impulse = respiration 극대인지 (경계 프레임은 이웃이 한쪽뿐이라 값으로 확인)
    pk, _ = find_peaks(c.respiration)
    inner = f[(f > 0) & (f < c.n_frames - 1)]
    edge = f[(f == 0) | (f == c.n_frames - 1)]
    return {
        "clip": c.clip_id, "subject": c.clip_id.split("/")[0], "modality": c.modality, "fps": c.fps,
        "duration_s": c.duration_s, "n_impulse": int(f.size),
        "clip_rr_bpm": float(60 * c.fps * (f.size - 1) / (f[-1] - f[0])) if f.size >= 2 else None,
        "rr_windows": rr, "count_minus_interval": cnt - rr,
        "gaps_s": gaps,
        "impulse_on_resp_peak": int(np.isin(inner, pk).sum()), "impulse_inner": int(inner.size),
        "impulse_edge": int(edge.size),
        "edge_resp_is_max": bool(np.all(np.isclose(c.respiration[edge], c.respiration.max()))) if edge.size else True,
        "resp_peaks_not_impulse": int((~np.isin(pk, f)).sum()),
    }


def summarize(rows: list[dict]) -> dict:
    rr = np.concatenate([r["rr_windows"] for r in rows])
    ok = rr[~np.isnan(rr)]
    gaps = np.concatenate([r["gaps_s"] for r in rows])
    dur_h = sum(r["duration_s"] for r in rows) / 3600
    diff = np.concatenate([r["count_minus_interval"] for r in rows]); diff = diff[~np.isnan(diff)]
    out = {
        "n_clips": len(rows), "n_windows": int(rr.size), "n_windows_nan": int(np.isnan(rr).sum()),
        "rr_bpm": {"min": float(ok.min()), "p5": float(np.percentile(ok, 5)), "median": float(np.median(ok)),
                   "p95": float(np.percentile(ok, 95)), "max": float(ok.max())},
        "clip_rr_bpm_max": max(r["clip_rr_bpm"] for r in rows),
        "clip_rr_bpm_min": min(r["clip_rr_bpm"] for r in rows),
        f"frac_windows_below_{PARAMS['slow_bpm']:g}bpm": float(np.mean(ok < PARAMS["slow_bpm"])),
        "n_gaps": int(gaps.size), "gap_s": {"median": float(np.median(gaps)), "max": float(gaps.max())},
        "count_method_abs_diff_bpm": {"mean": float(np.mean(np.abs(diff))), "max": float(np.max(np.abs(diff)))},
    }
    for t in PARAMS["long_gap_s"]:
        n = int((gaps > t).sum())
        out[f"gaps_over_{t:g}s"] = {"n": n, "frac_of_gaps": float(n / gaps.size), "per_hour": n / dur_h,
                                    "clips_with_any": int(sum((r["gaps_s"] > t).any() for r in rows))}
    return out


def subject_mean(rows: list[dict]) -> dict:
    """피험자별 클립 RR 평균·15 bpm 미만 창 비율·5 s 초과 간격 수 → 피험자 평균 ± SD."""
    subs = sorted({r["subject"] for r in rows})
    per = {}
    for s in subs:
        rs = [r for r in rows if r["subject"] == s]
        sm = summarize(rs)
        per[s] = {"n_clips": len(rs), "modalities": sorted({r["modality"] for r in rs}),
                  "rr_median_bpm": sm["rr_bpm"]["median"],
                  "frac_below": sm[f"frac_windows_below_{PARAMS['slow_bpm']:g}bpm"],
                  **{f"gaps_over_{t:g}s": sm[f"gaps_over_{t:g}s"]["n"] for t in PARAMS["long_gap_s"]}}
    keys = ["rr_median_bpm", "frac_below"]
    agg = {k: {"mean": float(np.mean([v[k] for v in per.values()])),
               "sd": float(np.std([v[k] for v in per.values()], ddof=1))} for k in keys}
    return {"per_subject": per, "subject_mean": agg}


def _style(ax, xlabel, ylabel):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10); ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)


def plot_rr_hist(rows, path):
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    bins = np.arange(8, 50, 1.0)
    for m in ("IR", "RGB"):
        rr = np.concatenate([r["rr_windows"] for r in rows if r["modality"] == m]); rr = rr[~np.isnan(rr)]
        ax.hist(rr, bins=bins, density=True, histtype="step", linewidth=2, color=COLORS[m],
                label=f"{m} ({sum(r['modality'] == m for r in rows)} clips, {rr.size} windows)")
    ax.axvline(PARAMS["slow_bpm"], color=INK2, linestyle="--", linewidth=1)
    ax.text(PARAMS["slow_bpm"] + 0.3, ax.get_ylim()[1] * 0.92, f"{PARAMS['slow_bpm']:g} bpm", color=INK2, fontsize=9)
    _style(ax, "GT respiratory rate per 30 s window (bpm, D012)", "density")
    ax.set_title("AIR-125 dev: window GT RR distribution", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_gaps(rows, path):
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    bins = np.arange(0, 12.25, 0.25)
    for m in ("IR", "RGB"):
        g = np.concatenate([r["gaps_s"] for r in rows if r["modality"] == m])
        ax.hist(g, bins=bins, histtype="step", linewidth=2, color=COLORS[m], label=f"{m} ({g.size} intervals)")
    ax.set_yscale("log")
    for t in PARAMS["long_gap_s"]:
        ax.axvline(t, color=INK2, linestyle="--", linewidth=1)
        ax.text(t + 0.08, ax.get_ylim()[1] * 0.5, f"{t:g} s", color=INK2, fontsize=9)
    _style(ax, "interval between consecutive impulses (s)", "count (log)")
    ax.set_title("AIR-125 dev: breath interval distribution", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_examples(clips, path):
    fig, axes = plt.subplots(len(clips), 1, figsize=(10, 2.6 * len(clips)), dpi=150)
    for ax, c in zip(np.atleast_1d(axes), clips):
        t = np.arange(c.n_frames) / c.fps
        ax.plot(t, c.respiration, color=COLORS[c.modality], linewidth=1.5, label="respiration (GT waveform)")
        ft = c.impulse_times_s
        ax.plot(ft, c.respiration[c.impulse_frames], "o", markersize=4, markerfacecolor="white",
                markeredgecolor=INK, markeredgewidth=1.2, label="impulse = 1")
        _style(ax, "time (s)", "respiration")
        ax.set_title(f"{c.clip_id}  {c.modality} {c.fps:g} fps  ({c.impulse.sum()} impulses)",
                     color=INK, fontsize=10, loc="left")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> int:
    cfg = load_config()
    root = Path(cfg["paths"]["air125"]) / "AIR_125"
    dev = [s.split("/")[1] for s in yaml.safe_load((ROOT / "configs/splits.yaml").read_text(encoding="utf-8"))["dev"]]
    clips = [load_clip(v, h, cid) for cid, v, h in list_clips(root, dev)]
    rows = [clip_stats(c) for c in clips]

    peak = {"impulse_inner_on_resp_peak": f"{sum(r['impulse_on_resp_peak'] for r in rows)}/{sum(r['impulse_inner'] for r in rows)}",
            "impulse_on_edge_frames": sum(r["impulse_edge"] for r in rows),
            "edge_impulses_at_resp_max": all(r["edge_resp_is_max"] for r in rows),
            "resp_peaks_without_impulse": sum(r["resp_peaks_not_impulse"] for r in rows)}
    result = {"impulse_vs_respiration": peak, "all": summarize(rows),
              "IR": summarize([r for r in rows if r["modality"] == "IR"]),
              "RGB": summarize([r for r in rows if r["modality"] == "RGB"]),
              **subject_mean(rows)}
    T = max(PARAMS["long_gap_s"])
    result["clips"] = [{"clip": r["clip"], "modality": r["modality"], "fps": r["fps"], "n_impulse": r["n_impulse"],
                        "clip_rr_bpm": r["clip_rr_bpm"],
                        "frac_below": float(np.nanmean(r["rr_windows"] < PARAMS["slow_bpm"])) if np.isfinite(r["rr_windows"]).any() else None,
                        "max_gap_s": float(r["gaps_s"].max()),
                        **{f"gaps_over_{t:g}s": int((r["gaps_s"] > t).sum()) for t in PARAMS["long_gap_s"]}}
                       for r in rows]
    top = sorted(result["clips"], key=lambda d: -d["max_gap_s"])[:8]

    out_m = ROOT / "outputs/metrics"; out_f = ROOT / "outputs/figures"
    out_m.mkdir(parents=True, exist_ok=True); out_f.mkdir(parents=True, exist_ok=True)
    clean = json.loads(json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out_m / "step2_gt_stats.json").write_text(json.dumps({"params": {**PARAMS, "device": cfg.get("device")}, **clean},
                                                          ensure_ascii=False, indent=2), encoding="utf-8")
    plot_rr_hist(rows, out_f / "sig_step2_gt_rr_hist.png")
    plot_gaps(rows, out_f / "sig_step2_gt_intervals.png")
    plot_examples([c for c in clips if c.clip_id in EXAMPLES], out_f / "sig_step2_gt_impulse_resp.png")

    print("impulse vs respiration:", peak)
    for k in ("all", "IR", "RGB"):
        s = result[k]
        print(f"[{k}] clips {s['n_clips']} windows {s['n_windows']} (NaN {s['n_windows_nan']}) "
              f"RR min/med/max {s['rr_bpm']['min']:.1f}/{s['rr_bpm']['median']:.1f}/{s['rr_bpm']['max']:.1f} "
              f"clipRR {s['clip_rr_bpm_min']:.1f}~{s['clip_rr_bpm_max']:.1f} "
              f"<15bpm {s['frac_windows_below_15bpm']:.1%}  gaps {s['n_gaps']} "
              + " ".join(f">{t:g}s {s[f'gaps_over_{t:g}s']['n']} ({s[f'gaps_over_{t:g}s']['frac_of_gaps']:.2%}, "
                         f"{s[f'gaps_over_{t:g}s']['per_hour']:.1f}/h, {s[f'gaps_over_{t:g}s']['clips_with_any']} clips)"
                         for t in PARAMS["long_gap_s"])
              + f"  count-vs-interval |diff| mean {s['count_method_abs_diff_bpm']['mean']:.2f} max {s['count_method_abs_diff_bpm']['max']:.2f}")
    print("subject mean:", {k: f"{v['mean']:.3f}±{v['sd']:.3f}" for k, v in result["subject_mean"].items()})
    for s, v in result["per_subject"].items():
        print(" ", s, v)
    print(f"longest gaps (top 8, >{T:g}s count):")
    for d in top:
        print(f"  {d['clip']} {d['modality']} max_gap {d['max_gap_s']:.1f}s  clipRR {d['clip_rr_bpm']:.1f}  "
              f"<15bpm {d['frac_below']:.0%}  >3/4/5s {d['gaps_over_3s']}/{d['gaps_over_4s']}/{d['gaps_over_5s']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
