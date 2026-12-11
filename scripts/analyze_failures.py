"""Step 5 실패 분석: 어떤 클립에서 호흡수 오차가 큰가, 무엇과 관련 있는가 (#13).

    python scripts/analyze_failures.py

설정: dev에서 고른 chosen (step4_rr_results.json). dev(S01~S04)와 test(S05)를 따로 표시 (test로 아무것도 고르지 않음)
클립별 특징:
- mae_bpm, bias_bpm (chosen 설정), modality, subject
- face_rate, torso fallback 비율, body_rate (exp001 step3_roi_stats.json)
- comb2s_torso / comb2s_bg: 2 s 주기 잡음 지표 = 대역통과 전 주성분 신호의 파워 중 0.5 Hz 배수(±0.02 Hz) 비율 (0.1 Hz 이상 대비).
  2 s 주기 스파이크가 있으면 0.5·k Hz에 에너지가 몰린다 (DATASET 한계 2 s 아티팩트, #12 배경 ROI 메모 확인용)
- breath_ratio = 검출한 숨 / GT 숨
출력: outputs/metrics/step5_failure_analysis.json, outputs/figures/sig_step5_failure.png
"""
from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np

from ism.config import ROOT, load_config
from ism.respiration.rr import periodic_comb_ratio as comb_ratio, principal_signal

spec = importlib.util.spec_from_file_location("exp002", ROOT / "experiments/exp002_rr_experiments.py")
exp002 = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp002)


def flipped_f1(c, chosen) -> float:
    """진단 전용(GT 사용, 예측에 쓰지 않음): 신호 부호를 뒤집었을 때 숨 매칭 F1.
    PCA 주성분은 부호가 임의라(fy와 같은 방향으로만 고정) 숨 피크가 GT의 반대 위상(골)에 잡힐 수 있다."""
    from ism.metrics import breath_matching
    from ism.respiration.rr import bandpass, detect_breaths, to_displacement
    m, fs = c["m"], c["fps"]
    x = -bandpass(to_displacement(principal_signal(m[f"{chosen['roi']}_fx"], m[f"{chosen['roi']}_fy"])), fs, exp002.FIXED["band_hz"])
    pk = detect_breaths(x, fs, exp002.FIXED["band_hz"], exp002.FIXED["prominence_k"])
    return breath_matching(pk / fs, c["impulse"] / fs, exp002.FIXED["breath_tol_s"])["f1"]


def main() -> int:
    import yaml
    cfg = load_config()
    sp = yaml.safe_load((ROOT / "configs/splits.yaml").read_text(encoding="utf-8"))
    dev = [s.split("/")[1] for s in sp["dev"]]; test = [s.split("/")[1] for s in sp["test_final"]]
    chosen = json.loads((ROOT / "outputs/metrics/step4_rr_results.json").read_text(encoding="utf-8"))["chosen"]
    roi_stats = {c["clip"]: c for c in json.loads((ROOT / "outputs/metrics/step3_roi_stats.json").read_text(encoding="utf-8"))["clips"]}
    rows = []
    for split, subs in (("dev", dev), ("test", test)):
        clips = exp002.load_clips(cfg, subs)
        if not clips:
            continue
        ev = exp002.evaluate(clips, chosen)
        for c in clips:
            pc = ev["per_clip"][c["clip"]]; rs = roi_stats.get(c["clip"], {}); m = c["m"]
            rows.append({"clip": c["clip"], "split": split, "subject": c["subject"], "modality": c["modality"],
                         "mae_bpm": pc["mae_bpm"], "bias_bpm": pc["bias_bpm"], "acc_within_3bpm": pc["acc_within_3bpm"],
                         "breath_f1": pc["breath_f1"], "breath_ratio": pc["n_pred_breaths"] / max(pc["n_gt_breaths"], 1),
                         "face_rate": rs.get("face_rate"), "body_rate": rs.get("body_rate"), "frac_fallback": rs.get("frac_fallback"),
                         "bg_ok": rs.get("bg_ok"),
                         "comb2s_torso": comb_ratio(principal_signal(m[f"{chosen['roi']}_fx"], m[f"{chosen['roi']}_fy"]), c["fps"]),
                         "comb2s_bg": comb_ratio(principal_signal(m["bg_fx"], m["bg_fy"]), c["fps"]),
                         "breath_f1_flipped": flipped_f1(c, chosen)})
    mae = np.array([r["mae_bpm"] for r in rows], float)

    def corr(key, sel=None):
        idx = [i for i, r in enumerate(rows) if (sel is None or sel(r)) and r[key] is not None and np.isfinite(r[key]) and np.isfinite(mae[i])]
        if len(idx) < 4:
            return None
        from scipy.stats import spearmanr
        rho, p = spearmanr([rows[i][key] for i in idx], mae[idx])
        return {"spearman_rho": float(rho), "p": float(p), "n": len(idx)}

    is_dev = lambda r: r["split"] == "dev"
    summary = {"config": chosen,
               "dev_spearman_vs_mae": {k: corr(k, is_dev) for k in ("comb2s_torso", "comb2s_bg", "face_rate", "frac_fallback", "breath_ratio")},
               "by_group": {}}
    for split in ("dev", "test"):
        for mod in ("IR", "RGB"):
            g = [r for r in rows if r["split"] == split and r["modality"] == mod]
            if g:
                summary["by_group"][f"{split}_{mod}"] = {
                    "n": len(g), "mae_median": float(np.nanmedian([r["mae_bpm"] for r in g])),
                    "clips_mae_gt_3": int(sum(r["mae_bpm"] > 3 for r in g if r["mae_bpm"] is not None)),
                    "comb2s_torso_median": float(np.nanmedian([r["comb2s_torso"] for r in g])),
                    "comb2s_bg_median": float(np.nanmedian([r["comb2s_bg"] for r in g]))}
    by_sub = {}
    for s in sorted({r["subject"] for r in rows}):
        for mod in ("IR", "RGB"):
            g = [r for r in rows if r["subject"] == s and r["modality"] == mod]
            if g:
                by_sub[f"{s}-{mod}"] = {"n": len(g), "comb2s_bg_median": float(np.nanmedian([r["comb2s_bg"] for r in g])),
                                        "comb2s_torso_median": float(np.nanmedian([r["comb2s_torso"] for r in g])),
                                        "mae_median": float(np.nanmedian([r["mae_bpm"] for r in g]))}
    summary["by_subject_modality"] = by_sub
    f1 = np.array([r["breath_f1"] for r in rows]); f1f = np.array([r["breath_f1_flipped"] for r in rows])
    summary["breath_sign"] = {"clips": len(rows), "f1_lt_0.3": int((f1 < 0.3).sum()), "f1_gt_0.7": int((f1 > 0.7).sum()),
                              "f1_lt_0.3_and_flipped_gt_0.7": int(((f1 < 0.3) & (f1f > 0.7)).sum()),
                              "f1_mean": float(f1.mean()), "f1_best_of_two_signs_mean": float(np.maximum(f1, f1f).mean())}
    worst = sorted([r for r in rows if r["mae_bpm"] is not None], key=lambda r: -r["mae_bpm"])[:8]
    summary["worst"] = worst
    out = {"summary": summary, "clips": rows}
    (ROOT / "outputs/metrics/step5_failure_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                                                       encoding="utf-8")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"IR": "#257de0", "RGB": "#f47230"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), dpi=130)
    order = sorted(range(len(rows)), key=lambda i: mae[i])
    ax[0].bar(range(len(order)), [mae[i] for i in order], color=[col[rows[i]["modality"]] for i in order], width=0.8,
              edgecolor=["#191919" if rows[i]["split"] == "test" else "none" for i in order], lw=0.8)
    ax[0].axhline(3, color="#888", lw=0.8, ls="--"); ax[0].set_xlabel("clips (sorted)"); ax[0].set_ylabel("clip MAE (bpm)")
    ax[0].set_title("per-clip MAE (outlined = test S05)", loc="left", fontsize=10)
    for k, (key, lab) in enumerate((("comb2s_torso", "2 s comb power share — torso signal"), ("face_rate", "face detection rate"))):
        a = ax[k + 1]
        for mod in ("IR", "RGB"):
            g = [(r[key], r["mae_bpm"]) for r in rows if r["modality"] == mod and r[key] is not None]
            a.scatter(*zip(*g), s=16, alpha=0.7, color=col[mod], label=mod)
        cr = summary["dev_spearman_vs_mae"].get(key)
        a.set_title(f"MAE vs {lab}" + (f"\n(dev Spearman ρ {cr['spearman_rho']:.2f}, p {cr['p']:.3f})" if cr else ""), loc="left", fontsize=9)
        a.set_xlabel(lab); a.set_ylabel("clip MAE (bpm)"); a.legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/sig_step5_failure.png"); plt.close(fig)

    print("config", chosen)
    print("dev spearman vs MAE:", {k: (round(v["spearman_rho"], 2), round(v["p"], 3)) if v else None for k, v in summary["dev_spearman_vs_mae"].items()})
    for k, v in summary["by_group"].items():
        print(f"  {k}: n {v['n']} MAE med {v['mae_median']:.2f} (>3: {v['clips_mae_gt_3']}) comb torso {v['comb2s_torso_median']:.3f} bg {v['comb2s_bg_median']:.3f}")
    for k, v in by_sub.items():
        print(f"  {k}: n {v['n']} comb bg {v['comb2s_bg_median']:.3f} torso {v['comb2s_torso_median']:.3f} MAE med {v['mae_median']:.2f}")
    print("breath sign:", summary["breath_sign"])
    print("worst:")
    for r in worst:
        print(f"  {r['clip']} {r['split']} {r['modality']} MAE {r['mae_bpm']:.2f} bias {r['bias_bpm']:+.2f} face {r['face_rate']} "
              f"comb torso {r['comb2s_torso']:.3f} bg {r['comb2s_bg']:.3f} breaths x{r['breath_ratio']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
