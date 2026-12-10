"""설정 로드: configs/default.yaml 위에 configs/local.yaml(개인 경로, git 제외)을 덮어쓴다."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(local: str | Path | None = None) -> dict:
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8")) or {}
    local_path = Path(local) if local else ROOT / "configs/local.yaml"
    if local_path.exists():
        cfg = _merge(cfg, yaml.safe_load(local_path.read_text(encoding="utf-8")) or {})
    return cfg
