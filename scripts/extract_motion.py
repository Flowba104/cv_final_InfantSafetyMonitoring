"""ROI 캐시 → ROI crop Farneback 움직임 캐시 (Step 4, #13).

    python scripts/extract_motion.py                  # ROI 캐시가 있는 모든 클립 (motion 캐시가 있으면 건너뜀)
    python scripts/extract_motion.py S01/001 --force

입력: <cache>/roi/air125_<S>_<clip>.json (exp001). 출력: <cache>/motion/air125_<S>_<clip>.npz
  keys: body/torso/official/bg × fx/fy (n,), fps, n_frames, scale, flow_ms (프레임당 flow 계산 시간)
처리 시간 요약: outputs/metrics/step4_motion_timing.json (기기 포함, #13 ROI crop 시간 재측정)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ism.config import ROOT, load_config
from ism.io.video import iter_frames
from ism.metrics import LatencyRecorder
from ism.motion.flow import roi_motion

SCALE = 480 / 1920   # D013 후보 480x270 기준 (#13 메모: ROI crop이면 960x540도 후보지만 마감으로 480x270 하나만, D019)


def motion_path(cfg, cid):
    s, c = cid.split("/")
    return Path(cfg["paths"]["cache"]) / "motion" / f"air125_{s}_{c}.npz"


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("clips", nargs="*"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); cache = Path(cfg["paths"]["cache"])
    root = Path(cfg["paths"]["air125"]) / "AIR_125"
    roi_files = sorted((cache / "roi").glob("air125_*.json"))
    timing = {}
    for k, rf in enumerate(roi_files, 1):
        c = json.loads(rf.read_text(encoding="utf-8")); cid = c["clip"]
        if a.clips and cid not in a.clips:
            continue
        out = motion_path(cfg, cid)
        if out.exists() and not a.force:
            continue
        n = c["n_frames"]
        rois = {"body": np.array(c["body"], float), "torso": np.array(c["torso"], float),
                "official": np.array(c["official"], float), "bg": np.array(c["bg"], float)}
        rec = LatencyRecorder()
        frames = (f for _, f in iter_frames(root / f"{cid}.mp4", gray=True))
        m = roi_motion(frames, rois, n, scale=SCALE, latency=rec)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **m, fps=c["fps"], n_frames=n, scale=SCALE, flow_ms=np.array(rec.samples_ms, np.float32))
        s = rec.summary(warmup=2)
        bw = np.nanmedian(np.array(c["body"], float)[:, 2:] - np.array(c["body"], float)[:, :2], axis=0) * SCALE
        timing[cid] = {"modality": c["modality"], "fps": c["fps"], "flow_mean_ms": s["mean_ms"], "flow_p95_ms": s["p95_ms"],
                       "body_crop_px": [float(bw[0]), float(bw[1])]}
        print(f"[{k}/{len(roi_files)}] {cid} {c['modality']} flow {s['mean_ms']:.1f} ms/frame (p95 {s['p95_ms']:.1f}) "
              f"body crop {bw[0]:.0f}x{bw[1]:.0f}px", flush=True)
    if timing and not a.clips:
        tp = ROOT / "outputs/metrics/step4_motion_timing.json"
        old = json.loads(tp.read_text(encoding="utf-8")).get("clips", {}) if tp.exists() else {}
        old.update(timing)
        ms = np.array([v["flow_mean_ms"] for v in old.values()])
        tp.write_text(json.dumps({"device": cfg.get("device"), "scale": SCALE, "n_clips": len(old),
                                  "flow_mean_ms_median": float(np.median(ms)), "flow_mean_ms_max": float(ms.max()),
                                  "clips": old}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
