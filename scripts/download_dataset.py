"""데이터셋 다운로드 — 기본은 dry-run(목록·용량만 확인), --execute 를 줘야 실제로 받는다.

URL 목록은 직접 만든 텍스트 파일(한 줄에 URL 하나, # 주석 가능)로 준다.
서버 구조와 이용약관(readme.txt)을 확인한 뒤에만 목록을 작성할 것. 이 스크립트는 서버를 크롤링하지 않는다.

    python scripts/download_dataset.py configs/urls_air125_sample.txt --dest E:/Datasets/AIR125
    python scripts/download_dataset.py configs/urls_air125_sample.txt --dest E:/Datasets/AIR125 --execute

- 이미 같은 크기로 받은 파일은 건너뜀, 중단된 파일은 이어받기(서버가 Range 지원 시)
- 남은 디스크 공간 < 필요 용량 + 여유 5GB 이면 중단
- 받은 내역은 <dest>/manifest.csv 에 (url, path, bytes, sha256) 기록
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

CHUNK = 1 << 20


def head_size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:  # noqa: BLE001
        return None


def local_path(url: str, dest: Path, base: str | None) -> Path:
    path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
    if base and path.startswith(base):
        rel = path[len(base):].lstrip("/")
    else:
        rel = Path(path).name
    return dest / rel


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def download(url: str, out: Path, total: int | None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        mode = "ab" if have and r.status == 206 else "wb"
        done = have if mode == "ab" else 0
        with part.open(mode) as f:
            while chunk := r.read(CHUNK):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    part.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url_list", type=Path)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--base-path", default=None, help="URL 경로 중 이 접두사 뒤를 로컬 하위폴더로 유지")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--margin-gb", type=float, default=5.0)
    a = ap.parse_args()

    urls = [ln.strip() for ln in a.url_list.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
    plan, need = [], 0
    for u in urls:
        out = local_path(u, a.dest, a.base_path)
        size = head_size(u)
        skip = out.exists() and size is not None and out.stat().st_size == size
        plan.append((u, out, size, skip))
        if not skip and size:
            need += size
        print(f"{'SKIP' if skip else 'GET '} {size / 1e6 if size else float('nan'):9.1f} MB  {out}")

    unknown = sum(1 for *_, s, k in plan if s is None and not k)
    print(f"\n받을 용량: {need / 1e9:.2f} GB (크기 미상 {unknown}개)")
    probe_dir = a.dest if a.dest.exists() else Path(a.dest.anchor or ".")
    free = shutil.disk_usage(probe_dir).free
    print(f"대상 드라이브 여유: {free / 1e9:.1f} GB")
    if need + a.margin_gb * 1e9 > free:
        sys.exit("공간 부족 → 중단")
    if not a.execute:
        print("\n[dry-run] 실제로 받으려면 --execute")
        return

    manifest = a.dest / "manifest.csv"
    a.dest.mkdir(parents=True, exist_ok=True)
    new = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as mf:
        w = csv.writer(mf)
        if new:
            w.writerow(["url", "path", "bytes", "sha256"])
        for u, out, size, skip in plan:
            if skip:
                continue
            print(f"GET {u}")
            try:
                download(u, out, size)
                w.writerow([u, str(out), out.stat().st_size, sha256(out)])
                mf.flush()
            except Exception as e:  # noqa: BLE001
                print(f"  실패: {e}")


if __name__ == "__main__":
    main()
