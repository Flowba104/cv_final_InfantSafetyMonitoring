"""exp001 — 영유아 ROI 검출 (Step 3, #12): dev 99개 body/face 검출률, conf, box 떨림, 처리 시간 + 육안 검수 자료.

    python experiments/exp001_roi_detection.py                 # 전체 (캐시가 있으면 검출 생략)
    python experiments/exp001_roi_detection.py S01/001 --force # 일부, 캐시 무시

출력
- 캐시 (git 제외): <paths.cache>/roi/air125_<S01>_<001>.json — 프레임별 body/face/torso/official box, 검출 여부, 클립 고정 bg box
- outputs/metrics/step3_roi_stats.json (커밋) — 클립별·IR/RGB·피험자별 수치, 처리 시간
- outputs/figures/overlay_step3_grid_<S01>.png (git 제외, **프레임 포함 → 사람만 본다**, AGENTS.md §6)
- outputs/logs/step3_roi_review.csv (git 제외) — 육안 검수표 (ok/note는 사람이 채움)

box 떨림 = 검출 시점 body box 중심의 표준편차 (px, 원본 1920x1080 기준). raw는 검출 그대로, smooth는 평활화 후 프레임별
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from ism.config import ROOT, load_config
from ism.detection.roi import build_rois, center, detect_frame, load_detectors
from ism.io.air import list_clips, load_clip
from ism.metrics import LatencyRecorder, save_metrics

COL = {"body": (80, 200, 80), "face": (60, 60, 230), "torso": (230, 140, 40), "official": (40, 200, 230), "bg": (255, 255, 255)}


def cache_path(cfg, cid: str) -> Path:
    s, c = cid.split("/")
    return Path(cfg["paths"]["cache"]) / "roi" / f"air125_{s}_{c}.json"


def _r(a):
    return None if a is None else np.round(np.asarray(a, float), 1).tolist()


def run_clip(clip, models, p, rec: LatencyRecorder) -> dict:
    every_n = max(1, int(round(clip.fps * p["every_s"])))
    want = set(range(0, clip.n_frames, every_n)) | {clip.n_frames - 1}
    cap = cv2.VideoCapture(str(clip.video_path)); det_frames, dets, i, shape = [], [], 0, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            shape = fr.shape[:2]
            with rec.measure():
                d = detect_frame(fr, *models, p["conf_body"], p["conf_face"], p["iou"], p["imgsz"])
            det_frames.append(i); dets.append(d)
            if len(dets) % 10 == 0:
                print(f"    {clip.clip_id} sample {len(dets)}/{len(want)} last {rec.samples_ms[-1]:.0f} ms", flush=True)
        i += 1
    cap.release()
    R = build_rois(det_frames, dets, clip.n_frames, shape, p)
    return {"clip": clip.clip_id, "modality": clip.modality, "fps": clip.fps, "n_frames": clip.n_frames,
            "frame_shape": list(shape), "every_n": every_n, "params": p,
            "det_frames": det_frames,
            "dets": [{"body": _r(d["body"]), "body_conf": round(d["body_conf"], 4), "face": _r(d["face"]),
                      "face_conf": round(d["face_conf"], 4), "face_rot": d["face_rot"]} for d in dets],
            "has_body": R["has_body"], "has_face": R["has_face"],
            "body": _r(R["body"]), "body_ok": R["body_ok"].tolist(), "face": _r(R["face"]), "face_ok": R["face_ok"].tolist(),
            "torso": _r(R["torso"]), "torso_rule": R["torso_rule"], "official": _r(R["official"]),
            "bg": _r(R["bg"]), "bg_ok": bool(R["bg_ok"])}


def clip_stats(c: dict) -> dict:
    d = c["dets"]; n = len(d)
    bodies = [x for x in d if x["body"]]; faces = [x for x in d if x["face"]]
    bc = np.array([center(x["body"]) for x in bodies]) if bodies else np.zeros((0, 2))
    sm = np.array(c["body"], float); smc = (sm[:, :2] + sm[:, 2:]) / 2
    H, W = c["frame_shape"]
    body_med = np.median(sm, axis=0)
    rules = c["torso_rule"]
    return {"clip": c["clip"], "modality": c["modality"], "n_det": n,
            "body_rate": len(bodies) / n, "face_rate": len(faces) / n,
            "body_conf_mean": float(np.mean([x["body_conf"] for x in bodies])) if bodies else None,
            "face_conf_mean": float(np.mean([x["face_conf"] for x in faces])) if faces else None,
            "jitter_raw_px": float(np.hypot(*bc.std(axis=0))) if len(bc) > 1 else None,
            "jitter_smooth_px": float(np.hypot(*smc.std(axis=0))) if c["has_body"] else None,
            "body_area_frac": float((body_med[2] - body_med[0]) * (body_med[3] - body_med[1]) / (W * H)),
            "body_center_norm": [float((body_med[0] + body_med[2]) / 2 / W), float((body_med[1] + body_med[3]) / 2 / H)],
            "body_aspect_w_over_h": float((body_med[2] - body_med[0]) / max(body_med[3] - body_med[1], 1)),
            "face_rot_counts": {str(k): sum(1 for x in faces if x["face_rot"] == k) for k in (0, 90, 180, 270)},
            "torso_rule_major": max(set(rules), key=rules.count), "frac_fallback": rules.count("fallback") / len(rules),
            "bg_ok": c["bg_ok"]}


def group(rows, key=None) -> dict:
    def agg(rs):
        f = lambda k: [r[k] for r in rs if r[k] is not None]
        return {"n_clips": len(rs), "body_rate_mean": float(np.mean(f("body_rate"))), "face_rate_mean": float(np.mean(f("face_rate"))),
                "clips_body_rate_lt_0.9": sum(r["body_rate"] < 0.9 for r in rs),
                "clips_face_rate_lt_0.5": sum(r["face_rate"] < 0.5 for r in rs),
                "body_conf_mean": float(np.mean(f("body_conf_mean"))) if f("body_conf_mean") else None,
                "face_conf_mean": float(np.mean(f("face_conf_mean"))) if f("face_conf_mean") else None,
                "jitter_raw_px_median": float(np.median(f("jitter_raw_px"))) if f("jitter_raw_px") else None,
                "jitter_smooth_px_median": float(np.median(f("jitter_smooth_px"))) if f("jitter_smooth_px") else None,
                "frac_fallback_mean": float(np.mean(f("frac_fallback"))), "bg_ok": sum(r["bg_ok"] for r in rs)}
    if key is None:
        return agg(rows)
    return {k: agg([r for r in rows if key(r) == k]) for k in sorted({key(r) for r in rows})}


def draw_grid(cfg, subject: str, caches: list[dict], out: Path, tile=(480, 270)) -> None:
    """클립당 처음·중간·끝 프레임에 box를 그린 그리드. 프레임 포함 → overlay_ 이름, git 제외, 사람만 확인."""
    root = Path(cfg["paths"]["air125"]) / "AIR_125"
    rows = []
    for c in caches:
        n = c["n_frames"]; idxs = [0, n // 2, n - 1]
        cap = cv2.VideoCapture(str(root / f"{c['clip']}.mp4")); tiles = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
            if not ok:
                fr = np.zeros((*c["frame_shape"], 3), np.uint8)
            for name in ("body", "face", "torso", "official"):
                b = c[name][i]
                if b and not any(v is None for v in b) and not np.isnan(b).any():
                    cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL[name], 6 if name != "face" else 4)
            b = c["bg"]
            cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL["bg"], 4, lineType=cv2.LINE_4)
            t = cv2.resize(fr, tile, interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"{c['clip']} f{i} {c['modality']}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(t, f"{c['clip']} f{i} {c['modality']}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            tiles.append(t)
        cap.release(); rows.append(np.hstack(tiles))
    legend = np.full((40, tile[0] * 3, 3), 30, np.uint8); x = 10
    for name in ("body", "face", "torso", "official", "bg"):
        cv2.rectangle(legend, (x, 12), (x + 26, 28), COL[name], -1)
        cv2.putText(legend, name, (x + 32, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1); x += 150
    cv2.imwrite(str(out), np.vstack([legend, *rows]))


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("clips", nargs="*"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-grid", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); p = dict(cfg["roi"])
    root = Path(cfg["paths"]["air125"]) / "AIR_125"
    dev = [s.split("/")[1] for s in yaml.safe_load((ROOT / "configs/splits.yaml").read_text(encoding="utf-8"))["dev"]]
    todo = [(cid, v, h) for cid, v, h in list_clips(root, dev) if not a.clips or cid in a.clips]
    models = None; rec = LatencyRecorder(); caches = []
    for k, (cid, v, h) in enumerate(todo, 1):
        cp = cache_path(cfg, cid)
        if cp.exists() and not a.force:
            c = json.loads(cp.read_text(encoding="utf-8"))
        else:
            if models is None:
                m = Path(cfg["paths"]["models"])
                models = load_detectors(m / p["body_weights"], m / p["face_weights"])
            clip = load_clip(v, h, cid)
            c = run_clip(clip, models, p, rec)
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
        caches.append(c)
        s = clip_stats(c)
        print(f"[{k}/{len(todo)}] {cid} {c['modality']} body {s['body_rate']:.0%} face {s['face_rate']:.0%} "
              f"conf {s['body_conf_mean'] or 0:.2f}/{s['face_conf_mean'] or 0:.2f} jitter {s['jitter_raw_px'] or 0:.1f}px "
              f"rule {s['torso_rule_major']} bg_ok {s['bg_ok']}", flush=True)

    rows = [clip_stats(c) for c in caches]
    lat = rec.summary(warmup=2) if rec.samples_ms else {"n": 0, "note": "전부 캐시 사용"}
    result = {"all": group(rows), "by_modality": group(rows, lambda r: r["modality"]),
              "by_subject": group(rows, lambda r: r["clip"].split("/")[0]),
              "latency_detect_ms_per_sample": lat, "clips": rows,
              "low_body_rate": [r["clip"] for r in rows if r["body_rate"] < 0.9],
              "low_face_rate": [r["clip"] for r in rows if r["face_rate"] < 0.5]}
    params = {**p, "device": cfg.get("device"), "n_clips": len(rows)}
    if not a.clips:
        out = ROOT / "outputs/metrics/step3_roi_stats.json"
        out.write_text(json.dumps({"params": params, **result}, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        save_metrics("exp001_roi_detection", {**{f"all_{k}": v for k, v in result["all"].items()},
                                              **({"detect_mean_ms": lat.get("mean_ms"), "detect_p95_ms": lat.get("p95_ms")}
                                                 if rec.samples_ms else {})}, params)
        rev = ROOT / "outputs/logs/step3_roi_review.csv"; rev.parent.mkdir(parents=True, exist_ok=True)
        if not rev.exists():   # 사람이 채운 검수표를 덮어쓰지 않는다
            with rev.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f); w.writerow(["clip_id", "modality", "body_rate", "face_rate", "ok", "note"])
                for r in rows:
                    w.writerow([r["clip"], r["modality"], f"{r['body_rate']:.2f}", f"{r['face_rate']:.2f}", "", ""])
    if not a.no_grid:
        figs = ROOT / "outputs/figures"; figs.mkdir(parents=True, exist_ok=True)
        for s in sorted({c["clip"].split("/")[0] for c in caches}):
            draw_grid(cfg, s, [c for c in caches if c["clip"].startswith(s + "/")], figs / f"overlay_step3_grid_{s}.png")
    print("latency (detect per sample):", {k: round(v, 1) if isinstance(v, float) else v for k, v in lat.items()})
    print("all:", {k: round(v, 3) if isinstance(v, float) else v for k, v in result["all"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
