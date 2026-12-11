"""exp007 — AIR-125 5명 leave-one-subject-out (LOSO) 교차검증 (#20).

    python experiments/exp007_loso.py

fold마다 아기 1명을 test로 빼고, 나머지 4명으로 실험 4개를 좌표 하강(exp002와 같은 방식)으로 돌려 설정을 고른 뒤
빠진 1명을 평가한다. 5번 반복 → 설정 선택까지 포함한 성능을 아기 5명 각각에 대해 얻는다.
  실험 순서: ROI 3종(torso/official/body) → 적분(변위 disp / 속도 vel, D019) → FFT vs 피크 간격 → 창 10/20/30 s
  시작점: torso, disp, FFT, 30 s, bg 보정 off (exp003에서 효과 없음 → 이번 탐색에서 제외)
  선택 기준: 학습 4명의 피험자 평균 MAE, 동률이면 Acc@3 (exp002와 같음)
새 데이터 없이 기존 움직임 캐시만 사용. 출력: outputs/metrics/exp007_loso.json, outputs/figures/sig_step6_loso.png
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from ism.config import ROOT, load_config
from ism.metrics import rate_errors, save_metrics

sys.path.insert(0, str(ROOT / "experiments"))
from exp002_rr_experiments import FIXED, evaluate, load_clips  # noqa: E402

SUBJECTS = ["S01", "S02", "S03", "S04", "S05"]
BASE = {"roi": "torso", "bg": False, "signal": "disp", "method": "fft", "win_s": 30.0}
GRID = [("roi", ["torso", "official", "body"]), ("signal", ["disp", "vel"]),
        ("method", ["fft", "peak"]), ("win_s", [10.0, 20.0, 30.0])]
DEV_CHOSEN = {"roi": "torso", "bg": False, "signal": "disp", "method": "fft", "win_s": 30.0}   # exp002~005 결과 (참고용)


def select(train, cache) -> tuple[dict, list]:
    cur = dict(BASE); trace = []
    for key, values in GRID:
        scores = {}
        for v in values:
            ev = evaluate(train, {**cur, key: v}, cache)
            scores[v] = (ev["subject_mean_mae"], -ev["subject_mean_acc3"])
        best = min(values, key=lambda v: scores[v])
        trace.append({"variable": key, "scores": {str(v): round(scores[v][0], 3) for v in values}, "chosen": best})
        cur[key] = best
    return cur, trace


def pooled_rate(res: dict, clips) -> dict:
    p = np.concatenate([res[c["clip"]]["pred"] for c in clips]); g = np.concatenate([res[c["clip"]]["gt"] for c in clips])
    return rate_errors(p, g)


def plot(folds, summary, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    subs = [f["test_subject"] for f in folds]
    mae = [f["test"]["mae_bpm"] for f in folds]; ref = [f["dev_chosen_mae_bpm"] for f in folds]
    x = np.arange(len(subs))
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=130)
    ax.bar(x, mae, width=0.55, color="#257de0", label="LOSO test MAE (config chosen on other 4)")
    ax.scatter(x, ref, marker="_", s=500, color="#191919", lw=2, zorder=5, label="fixed config (torso·disp·FFT·30 s)")
    for xi, f in zip(x, folds):
        c = f["chosen"]
        ax.annotate(f"{f['test']['mae_bpm']:.2f}\n{c['roi']}·{c['signal']}·{c['method']}·{c['win_s']:g}s",
                    (xi, f["test"]["mae_bpm"]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)
    m, s = summary["mae_mean"], summary["mae_sd"]
    ax.axhline(m, color="#d62728", lw=1, ls="--", label=f"mean {m:.2f} ± {s:.2f} bpm")
    ax.set_xticks(x, [f"{sb} (test)" for sb in subs]); ax.set_ylabel("MAE (bpm), lower is better")
    ax.set_ylim(0, max(mae + ref) * 1.35)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("AIR-125 leave-one-subject-out (5 folds): held-out infant MAE and chosen config", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> int:
    t0 = time.time()
    cfg = load_config()
    clips = load_clips(cfg, SUBJECTS)
    print(f"clips {len(clips)} loaded in {time.time() - t0:.1f}s", flush=True)
    cache: dict = {}
    folds = []
    test_res = {}                                    # 각 클립의 held-out 예측 (fold마다 1번씩)
    for s in SUBJECTS:
        train = [c for c in clips if c["subject"] != s]; test = [c for c in clips if c["subject"] == s]
        chosen, trace = select(train, cache)
        ev = evaluate(test, chosen, cache)
        ref = evaluate(test, DEV_CHOSEN, cache)
        test_res.update(ev["_res"])
        al = ev["all"]
        fold = {"test_subject": s, "n_test_clips": len(test), "chosen": chosen, "trace": trace,
                "test": {k: al[k] for k in ("mae_bpm", "rmse_bpm", "bias_bpm", "acc_within_3bpm", "breath_f1", "n_windows")},
                "test_by_modality": {k: {"n_clips": v["n_clips"], "mae_bpm": v["mae_bpm"], "acc_within_3bpm": v["acc_within_3bpm"]}
                                     for k, v in ev["by_modality"].items()},
                "dev_chosen_mae_bpm": ref["all"]["mae_bpm"]}
        folds.append(fold)
        bm = " ".join(f"{k} {v['mae_bpm']:.2f}" for k, v in fold["test_by_modality"].items())
        print(f"fold test={s}: chosen {chosen['roi']}/{chosen['signal']}/{chosen['method']}/{chosen['win_s']:g}s | "
              f"test MAE {al['mae_bpm']:.2f} Acc@3 {al['acc_within_3bpm']:.1%} F1 {al['breath_f1']:.2f} | {bm} | "
              f"fixed-config MAE {ref['all']['mae_bpm']:.2f} | {time.time() - t0:.0f}s", flush=True)
        for t in trace:
            print(f"    {t['variable']:7} {t['scores']} -> {t['chosen']}", flush=True)

    maes = np.array([f["test"]["mae_bpm"] for f in folds]); accs = np.array([f["test"]["acc_within_3bpm"] for f in folds])
    by_mod = {}
    for mod in ("IR", "RGB"):
        sel = [c for c in clips if c["modality"] == mod]
        e = pooled_rate(test_res, sel)
        per_sub = [f["test_by_modality"][mod]["mae_bpm"] for f in folds if mod in f["test_by_modality"]]
        by_mod[mod] = {"n_clips": len(sel), "pooled_mae_bpm": e["mae_bpm"], "pooled_acc_within_3bpm": e["acc_within_3bpm"],
                       "subject_mean_mae": float(np.mean(per_sub)), "subject_sd_mae": float(np.std(per_sub, ddof=1)),
                       "n_subjects": len(per_sub)}
    e_all = pooled_rate(test_res, clips)
    summary = {"mae_mean": float(maes.mean()), "mae_sd": float(maes.std(ddof=1)),
               "acc3_mean": float(accs.mean()), "acc3_sd": float(accs.std(ddof=1)),
               "pooled_mae_bpm": e_all["mae_bpm"], "pooled_acc_within_3bpm": e_all["acc_within_3bpm"],
               "by_modality": by_mod, "n_unique_configs_evaluated": len({k for k, _ in cache}),
               "runtime_s": round(time.time() - t0, 1)}
    params = {**FIXED, "grid": {k: v for k, v in GRID}, "base": BASE, "selection": "train subject-mean MAE, tie → Acc@3"}
    (ROOT / "outputs/metrics/exp007_loso.json").write_text(
        json.dumps({"params": params, "summary": summary, "folds": folds}, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8")
    save_metrics("exp007_loso_summary", {k: v for k, v in summary.items() if not isinstance(v, dict)}, params)
    plot(folds, summary, ROOT / "outputs/figures/sig_step6_loso.png")
    print(f"LOSO test MAE {summary['mae_mean']:.2f} ± {summary['mae_sd']:.2f} bpm, Acc@3 {summary['acc3_mean']:.1%} ± "
          f"{summary['acc3_sd']:.1%} | pooled MAE {summary['pooled_mae_bpm']:.2f}")
    for mod, v in by_mod.items():
        print(f"  {mod}: clips {v['n_clips']} pooled MAE {v['pooled_mae_bpm']:.2f} Acc@3 {v['pooled_acc_within_3bpm']:.1%} | "
              f"subject mean {v['subject_mean_mae']:.2f} ± {v['subject_sd_mae']:.2f} (n={v['n_subjects']})")
    print(f"configs evaluated {summary['n_unique_configs_evaluated']}, runtime {summary['runtime_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
