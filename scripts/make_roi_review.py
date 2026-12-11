"""ROI 육안 검수 샘플 15개 (Step 3, #12, D018 축소 범위).

    python scripts/make_roi_review.py

고르는 규칙 (seed 42, 수치만 보고 고름 — 프레임은 보지 않는다):
1) 얼굴 검출률이 가장 낮은 4개, 2) body 검출률이 가장 낮은 2개 (중복 제외)
3) 나머지는 IR/RGB가 대략 반반(RGB 7 / IR 8), 피험자 S01~S05가 모두 들어가게 무작위
출력 (둘 다 git 제외):
- outputs/figures/overlay_step3_grid_sample15.png — 클립당 처음·중간·끝 프레임 + body/face/torso/official/bg box. **사람만 본다**
- outputs/logs/step3_roi_review.csv — clip_id, modality, body_rate, face_rate, ok, note (ok/note는 사람이 채움). 이미 채운 파일은 덮어쓰지 않음
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ism.config import ROOT, load_config

COL = {"body": (80, 200, 80), "face": (60, 60, 230), "torso": (230, 140, 40), "official": (40, 200, 230), "bg": (255, 255, 255)}
N = 15


def pick(rows: list[dict], seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    chosen = sorted(rows, key=lambda r: r["face_rate"])[:4]
    chosen += [r for r in sorted(rows, key=lambda r: r["body_rate"]) if r not in chosen][:2]
    need = {"RGB": 7, "IR": 8}
    for mod in need:
        need[mod] -= sum(c["modality"] == mod for c in chosen)
    rest = [r for r in rows if r not in chosen]
    for s in sorted({r["clip"].split("/")[0] for r in rows}):          # 피험자마다 최소 1개
        if not any(c["clip"].startswith(s) for c in chosen):
            cand = [r for r in rest if r["clip"].startswith(s) and need[r["modality"]] > 0] or [r for r in rest if r["clip"].startswith(s)]
            r = cand[rng.integers(len(cand))]; chosen.append(r); rest.remove(r); need[r["modality"]] -= 1
    for mod in ("RGB", "IR"):
        cand = [r for r in rest if r["modality"] == mod]
        for i in rng.permutation(len(cand))[:max(0, need[mod])]:
            chosen.append(cand[i])
    return sorted(chosen[:N], key=lambda r: r["clip"])


def tile(cfg, c: dict, i: int, size=(480, 270)) -> np.ndarray:
    root = Path(cfg["paths"]["air125"]) / "AIR_125"
    cap = cv2.VideoCapture(str(root / f"{c['clip']}.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read(); cap.release()
    if not ok:
        fr = np.zeros((*c["frame_shape"], 3), np.uint8)
    for k in ("body", "face", "torso", "official"):
        b = np.array(c[k][i], float)
        if not np.isnan(b).any():
            cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL[k], 4 if k == "face" else 6)
    b = c["bg"]; cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL["bg"], 4)
    t = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
    for color, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(t, f"{c['clip']} {c['modality']} f{i}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, th)
    return t


def main() -> int:
    cfg = load_config()
    stats = json.loads((ROOT / "outputs/metrics/step3_roi_stats.json").read_text(encoding="utf-8"))
    rows = pick(stats["clips"])
    cache = Path(cfg["paths"]["cache"]) / "roi"
    grid = []
    for r in rows:
        s, cl = r["clip"].split("/")
        c = json.loads((cache / f"air125_{s}_{cl}.json").read_text(encoding="utf-8")); n = c["n_frames"]
        grid.append(np.hstack([tile(cfg, c, i) for i in (0, n // 2, n - 1)]))
    legend = np.full((40, 480 * 3, 3), 30, np.uint8); x = 10
    for k in COL:
        cv2.rectangle(legend, (x, 12), (x + 26, 28), COL[k], -1)
        cv2.putText(legend, k, (x + 32, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1); x += 150
    out = ROOT / "outputs/figures/overlay_step3_grid_sample15.png"
    cv2.imwrite(str(out), np.vstack([legend, *grid]))
    rev = ROOT / "outputs/logs/step3_roi_review.csv"; rev.parent.mkdir(parents=True, exist_ok=True)
    filled = rev.exists() and any(row.get("ok") for row in csv.DictReader(rev.open(encoding="utf-8-sig")))
    if not filled:
        with rev.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["clip_id", "modality", "body_rate", "face_rate", "ok", "note"])
            for r in rows:
                w.writerow([r["clip"], r["modality"], f"{r['body_rate']:.2f}", f"{r['face_rate']:.2f}", "", ""])
    print("grid:", out); print("review csv:", rev, "(기존 검수 내용 유지)" if filled else "")
    for r in rows:
        print(f"  {r['clip']} {r['modality']} body {r['body_rate']:.2f} face {r['face_rate']:.2f} rule {r['torso_rule_major']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
