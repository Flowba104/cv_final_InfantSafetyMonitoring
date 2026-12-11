"""exp000 — Farneback 처리 해상도별 속도 (D013 후보 결정용, #12·#13).

질문: 1080p 원본, 960x540, 480x270, 240x135에서 Farneback 1프레임 처리 시간(ms)은? 입력 fps(IR 10 / RGB 15)를
실시간으로 따라가는가 (realtime factor ≥ 1)?
측정 범위: 미리 디코딩한 BGR 프레임 → resize(INTER_AREA) → gray → calcOpticalFlowFarneback (디코딩 시간은 따로 측정)
정확도는 여기서 보지 않는다 → Step 4(#13)에서 같은 후보로 MAE 비교 후 D013 확정.
기기 의존 수치이므로 EXPERIMENTS.md 기기 컬럼과 json params.device에 기록한다.

    python experiments/exp000_flow_resolution_speed.py
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ism.config import load_config
from ism.io.air import load_clip
from ism.io.video import iter_frames
from ism.metrics import LatencyRecorder, save_metrics

PARAMS = {
    "clips": ["S01/001", "S02/008"],          # RGB 15 fps, IR 10 fps
    "sizes": [[1920, 1080], [960, 540], [480, 270], [240, 135]],
    "n_frames": 120, "warmup": 5,
    "farneback": dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0),
    "cv2_threads": cv2.getNumThreads(),
}


def main() -> int:
    cfg = load_config()
    root = Path(cfg["paths"]["air125"]) / "AIR_125"
    PARAMS.update(device=cfg.get("device"), cpu=platform.processor(), opencv=cv2.__version__)
    metrics = {}
    for cid in PARAMS["clips"]:
        clip = load_clip(root / f"{cid}.mp4", clip_id=cid)
        t0 = time.perf_counter()
        frames = [f for _, f in iter_frames(clip.video_path, max_frames=PARAMS["n_frames"] + 1)]
        dec_ms = (time.perf_counter() - t0) * 1000 / len(frames)
        metrics[f"{cid}_decode_ms"] = dec_ms
        print(f"{cid} {clip.modality} {clip.fps:g} fps  decode 1080p {dec_ms:.1f} ms/frame")
        for w, h in PARAMS["sizes"]:
            rec = LatencyRecorder()
            prev = None
            for f in frames:
                with rec.measure():
                    g = cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) if (w, h) != f.shape[1::-1] else f,
                                     cv2.COLOR_BGR2GRAY)
                    if prev is not None:
                        cv2.calcOpticalFlowFarneback(prev, g, None, **PARAMS["farneback"])
                prev = g
            s = rec.summary(warmup=PARAMS["warmup"], input_fps=clip.fps)
            s_total = 1000.0 / (s["mean_ms"] + dec_ms)   # 디코딩까지 포함한 처리량
            key = f"{cid}_{w}x{h}"
            metrics.update({f"{key}_mean_ms": s["mean_ms"], f"{key}_p95_ms": s["p95_ms"],
                            f"{key}_fps": s["throughput_fps"], f"{key}_rtf": s["realtime_factor"],
                            f"{key}_rtf_with_decode": s_total / clip.fps})
            print(f"  {w:>4}x{h:<4} mean {s['mean_ms']:7.1f} ms  p95 {s['p95_ms']:7.1f} ms  {s['throughput_fps']:6.1f} fps  "
                  f"RTF {s['realtime_factor']:5.2f}  (+decode RTF {s_total / clip.fps:5.2f})")
    path = save_metrics("exp000_flow_resolution_speed", metrics, PARAMS)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
