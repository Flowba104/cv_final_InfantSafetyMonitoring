"""Step 2 동기 시각화 (#8): 영상 움직임 신호와 GT(impulse·파형)를 같은 시간축에, 키프레임 위치와 함께.

    python scripts/plot_sync_step2.py                 # 기본 S01/001(RGB), S02/008(IR)
    python scripts/plot_sync_step2.py S01/007 S04/010

움직임 신호 두 가지 (Step 3 baseline 전의 '날 신호' 확인용, 필터 없음):
- diff  : 중앙 ROI 평균 |I_t − I_{t−1}| (gray). 코덱이 프레임을 실제로 바꿨는지 보는 데 좋음
- flow_y: 240x135 Farneback 중앙 ROI 평균 세로 flow (#12 코멘트의 check_gt_vs_motion.py 설정 재현)
중앙 ROI = 가로·세로 가운데 50%. 프레임은 메모리에서만 쓰고 그림에는 넣지 않는다 (sig_ 규칙, AGENTS.md §6).

출력: outputs/figures/sig_step2_sync_<S01_001>.png, outputs/metrics/step2_sync.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ism.config import ROOT, load_config
from ism.io.air import load_clip
from ism.io.video import iter_frames, keyframe_indices
from ism.metrics import estimate_rate_fft

PARAMS = {"size": (240, 135), "roi_frac": 0.5,
          "farneback": dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0),
          "band_hz": (0.25, 2.6)}   # 60 bpm와 GOP 주파수(최대 75 bpm)까지 보이도록 넓게
COLORS = {"IR": "#257de0", "RGB": "#f47230"}
INK, INK2, KEY = "#191919", "#666666", "#9c9c9c"


def motion_signals(path) -> tuple[np.ndarray, np.ndarray]:
    w, h = PARAMS["size"]; f = PARAMS["roi_frac"]
    ys, xs = slice(int(h * (1 - f) / 2), int(h * (1 + f) / 2)), slice(int(w * (1 - f) / 2), int(w * (1 + f) / 2))
    prev, diff, fy = None, [0.0], [0.0]
    for _, g in iter_frames(path, gray=True, resize=(w, h)):
        if prev is not None:
            diff.append(float(np.abs(g[ys, xs].astype(np.int16) - prev[ys, xs]).mean()))
            flow = cv2.calcOpticalFlowFarneback(prev, g, None, **PARAMS["farneback"])
            fy.append(float(flow[ys, xs, 1].mean()))
        prev = g
    return np.array(diff), np.array(fy)


def spectrum(x, fs):
    x = x - x.mean(); n = 8 * x.size
    return np.fft.rfftfreq(n, 1 / fs) * 60, np.abs(np.fft.rfft(x * np.hanning(x.size), n))


def style(ax, xl, yl):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=8); ax.set_xlabel(xl, color=INK2, fontsize=9); ax.set_ylabel(yl, color=INK2, fontsize=9)


def main(clip_ids: list[str]) -> int:
    root = Path(load_config()["paths"]["air125"]) / "AIR_125"
    out = {}
    for cid in clip_ids:
        c = load_clip(root / f"{cid}.mp4", clip_id=cid)
        kf = keyframe_indices(c.video_path) or []
        gop = int(np.median(np.diff(kf))) if len(kf) > 1 else None
        diff, fy = motion_signals(c.video_path)
        t = np.arange(c.n_frames) / c.fps
        gt_rr = 60 * c.fps * (c.impulse.sum() - 1) / (c.impulse_frames[-1] - c.impulse_frames[0])
        kf_set = np.zeros(c.n_frames, bool); kf_set[kf] = True
        rec = {"modality": c.modality, "fps": c.fps, "gt_clip_rr_bpm": gt_rr, "gop_frames": gop,
               "gop_bpm": 60 * c.fps / gop if gop else None,
               "diff_at_keyframes_mean": float(diff[kf_set][1:].mean()), "diff_elsewhere_mean": float(diff[~kf_set][1:].mean()),
               "fft_peak_bpm": {"diff": estimate_rate_fft(diff, c.fps, PARAMS["band_hz"]),
                                "flow_y": estimate_rate_fft(fy, c.fps, PARAMS["band_hz"]),
                                "flow_y_band_0.25_1.5": estimate_rate_fft(fy, c.fps, (0.25, 1.5))}}
        out[cid] = rec
        print(cid, json.dumps(rec, ensure_ascii=False))

        col = COLORS[c.modality]
        fig, axes = plt.subplots(4, 1, figsize=(11, 8.5), dpi=150, gridspec_kw={"height_ratios": [1, 1.3, 1.3, 1.4]})
        a0, a1, a2, a3 = axes
        a0.plot(t, c.respiration, color=INK2, linewidth=1.2, label="GT respiration")
        a0.plot(c.impulse_times_s, c.respiration[c.impulse_frames], "o", ms=3.5, mfc="white", mec=INK, label="GT impulse")
        style(a0, "", "GT"); a0.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
        for ax, sig, name in ((a1, diff, "center |frame diff| (gray)"), (a2, fy, "center mean flow_y (px/frame)")):
            ax.plot(t, sig, color=col, linewidth=1.1, label=name)
            for k in kf:
                ax.axvline(k / c.fps, color=KEY, linewidth=0.5, zorder=0)
            for s in c.impulse_times_s:
                ax.axvline(s, ymin=0.92, ymax=1.0, color=INK, linewidth=1.2)
            style(ax, "", name.split(" (")[0]); ax.legend(frameon=False, fontsize=8, loc="upper right")
        a2.set_xlabel("time (s)   gray lines = keyframes (stss), black ticks = GT impulses", color=INK2, fontsize=9)
        for sig, name, ls in ((diff, "|frame diff|", "-"), (fy, "flow_y", "--")):
            f, p = spectrum(sig, c.fps); m = (f >= 10) & (f <= 160)
            a3.plot(f[m], p[m] / p[m].max(), color=col, linestyle=ls, linewidth=1.3, label=name)
        marks = [(gt_rr, f"GT {gt_rr:.1f}"), (60, "60")] + ([(rec["gop_bpm"], f"GOP {rec['gop_bpm']:.0f}")] if gop else [])
        for x, lab in marks:
            a3.axvline(x, color=INK2, linestyle=":", linewidth=1); a3.text(x + 1, 0.92, lab, color=INK2, fontsize=8)
        style(a3, "frequency (bpm = cycles/min)", "norm. power"); a3.legend(frameon=False, fontsize=8, loc="upper right")
        fig.suptitle(f"{cid}  {c.modality} {c.fps:g} fps · GOP {gop} frames · motion vs GT (raw, unfiltered)",
                     x=0.01, ha="left", color=INK, fontsize=11)
        fig.tight_layout(); fig.savefig(ROOT / f"outputs/figures/sig_step2_sync_{cid.replace('/', '_')}.png"); plt.close(fig)

    (ROOT / "outputs/metrics/step2_sync.json").write_text(
        json.dumps({"params": {**PARAMS, "device": load_config().get("device")}, "clips": out}, ensure_ascii=False, indent=2,
                   default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["S01/001", "S02/008"]))
