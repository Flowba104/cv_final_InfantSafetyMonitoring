"""개발 환경 점검 (읽기 전용). 아무것도 설치하거나 바꾸지 않는다.

    python scripts/check_environment.py            # 화면 출력
    python scripts/check_environment.py --save     # outputs/logs/environment.md 로도 저장
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PACKAGES = ["numpy", "scipy", "cv2", "matplotlib", "pandas", "h5py", "yaml", "tqdm", "pytest",
            "torch", "ultralytics"]
CACHE_VARS = ["PIP_CACHE_DIR", "TORCH_HOME", "HF_HOME", "YOLO_CONFIG_DIR", "MPLCONFIGDIR"]


def run(cmd: list[str]) -> str:
    if not shutil.which(cmd[0]):
        return "(없음)"
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (r.stdout or r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"(실행 실패: {e})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    L: list[str] = ["# Environment check", ""]

    L += ["## System", f"- OS: {platform.platform()}", f"- Python: {sys.version.split()[0]} ({sys.executable})",
          f"- venv 활성: {sys.prefix != sys.base_prefix}", f"- 작업 디렉터리: {Path.cwd()}", ""]

    L += ["## Packages"]
    for name in PACKAGES:
        try:
            m = importlib.import_module(name)
            L.append(f"- {name}: {getattr(m, '__version__', 'ok')}")
        except Exception:  # noqa: BLE001
            L.append(f"- {name}: (미설치)")
    L.append("")

    L += ["## GPU / CUDA"]
    smi = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    L.append(f"- nvidia-smi: {smi}")
    head = run(["nvidia-smi"]).splitlines()
    cuda_line = next((ln for ln in head if "CUDA Version" in ln), "")
    if cuda_line:
        L.append(f"- 드라이버가 지원하는 최대 CUDA: {cuda_line.split('CUDA Version:')[-1].strip(' |')}")
    try:
        import torch  # noqa: PLC0415
        L.append(f"- torch.cuda.is_available(): {torch.cuda.is_available()} (torch CUDA {torch.version.cuda})")
    except Exception:  # noqa: BLE001
        L.append("- torch: 미설치 (Phase 3~4에서 GPU 확인 후 설치)")
    L.append("")

    L += ["## Tools", f"- git: {run(['git', '--version'])}", f"- ffmpeg: {run(['ffmpeg', '-version']).splitlines()[0] if shutil.which('ffmpeg') else '(없음)'}", ""]

    L += ["## Disk"]
    drives = ["C:\\", "D:\\", "E:\\"] if os.name == "nt" else ["/"]
    for d in drives:
        if Path(d).exists():
            u = shutil.disk_usage(d)
            L.append(f"- {d} free {u.free / 1e9:.1f} GB / total {u.total / 1e9:.1f} GB")
    L.append("")

    L += ["## Cache env vars (C드라이브 캐시 방지용)"]
    for v in CACHE_VARS:
        L.append(f"- {v} = {os.environ.get(v, '(미설정 → 기본값은 보통 C드라이브)')}")
    L.append("")

    L += ["## Config paths"]
    try:
        from ism.config import load_config  # noqa: PLC0415
        cfg = load_config()
        for k, v in (cfg.get("paths") or {}).items():
            L.append(f"- {k}: {v} {'✓' if v and Path(v).exists() else '✗ (없음)'}")
        if not (ROOT / "configs/local.yaml").exists():
            L.append("- configs/local.yaml 없음 → local.example.yaml 복사해서 경로 수정")
    except Exception as e:  # noqa: BLE001
        L.append(f"- 설정 로드 실패: {e}")

    text = "\n".join(L)
    print(text)
    if args.save:
        out = ROOT / "outputs/logs/environment.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
