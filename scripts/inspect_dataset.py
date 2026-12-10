"""데이터셋 폴더를 '가정 없이' 훑어서 실제 구조를 보고서로 만든다 (읽기 전용).

    python scripts/inspect_dataset.py E:/Datasets/AIR125 --max-videos 5 --max-h5 5

출력: 확장자별 개수/용량, 폴더 트리(깊이 제한), 영상 메타데이터 샘플, HDF5 key/shape/dtype/attrs 샘플.
결과는 outputs/logs/inspect_<폴더명>.md 로 저장 → 확인 후 docs/DATASET.md 에 요약 반영.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def h5_tree(path: Path, max_items: int = 60) -> list[str]:
    import h5py  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    lines: list[str] = []
    with h5py.File(path, "r") as f:
        if f.attrs:
            lines.append(f"  (root attrs) {dict(f.attrs)}")

        def visit(name, obj):
            if len(lines) >= max_items:
                return
            if isinstance(obj, h5py.Dataset):
                info = f"  {name}: shape={obj.shape} dtype={obj.dtype}"
                if obj.size and obj.size <= 1_000_000 and np.issubdtype(obj.dtype, np.number):
                    a = obj[()]
                    info += f" min={np.min(a):.4g} max={np.max(a):.4g} mean={np.mean(a):.4g}"
                lines.append(info)
            else:
                lines.append(f"  {name}/ (group)")
            if obj.attrs:
                lines.append(f"    attrs: {dict(obj.attrs)}")
        f.visititems(visit)
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--max-videos", type=int, default=5)
    ap.add_argument("--max-h5", type=int, default=5)
    ap.add_argument("--tree-depth", type=int, default=3)
    a = ap.parse_args()
    if not a.root.exists():
        sys.exit(f"경로 없음: {a.root}")

    files = [p for p in a.root.rglob("*") if p.is_file()]
    count, size = Counter(), defaultdict(int)
    for p in files:
        ext = p.suffix.lower() or "(none)"
        count[ext] += 1
        size[ext] += p.stat().st_size

    L = [f"# Inspect: {a.root}", "", f"총 파일 {len(files)}개, {sum(size.values()) / 1e9:.2f} GB", "",
         "## 확장자별", "| ext | count | GB |", "|---|---|---|"]
    L += [f"| {e} | {c} | {size[e] / 1e9:.3f} |" for e, c in count.most_common()]

    L += ["", f"## 폴더 트리 (깊이 {a.tree_depth}, 폴더당 파일 5개까지)", "```"]
    for d in sorted([a.root, *[p for p in a.root.rglob("*") if p.is_dir()]]):
        depth = len(d.relative_to(a.root).parts)
        if depth > a.tree_depth:
            continue
        kids = sorted(p.name for p in d.iterdir() if p.is_file())
        L.append("  " * depth + f"{d.name}/  ({len(kids)} files)")
        L += ["  " * (depth + 1) + k for k in kids[:5]]
        if len(kids) > 5:
            L.append("  " * (depth + 1) + "...")
    L.append("```")

    vids = sorted(p for p in files if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})[: a.max_videos]
    if vids:
        from ism.io.video import probe  # noqa: PLC0415
        L += ["", "## 영상 메타데이터 샘플", "| file | WxH | fps | frames | sec | fourcc |", "|---|---|---|---|---|---|"]
        for v in vids:
            try:
                i = probe(v)
                L.append(f"| {v.relative_to(a.root)} | {i.width}x{i.height} | {i.fps:.2f} | {i.frame_count} | {i.duration_s:.1f} | {i.fourcc} |")
            except Exception as e:  # noqa: BLE001
                L.append(f"| {v.relative_to(a.root)} | 오류: {e} | | | | |")

    h5s = sorted(p for p in files if p.suffix.lower() in {".h5", ".hdf5"})[: a.max_h5]
    for h in h5s:
        L += ["", f"## HDF5: {h.relative_to(a.root)}", "```"]
        try:
            L += h5_tree(h)
        except Exception as e:  # noqa: BLE001
            L.append(f"오류: {e}")
        L.append("```")

    text = "\n".join(L)
    print(text)
    out = ROOT / "outputs/logs" / f"inspect_{a.root.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
