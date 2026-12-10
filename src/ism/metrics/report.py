"""실험 결과 저장: outputs/metrics/<exp_id>.json 하나 + outputs/metrics/summary.csv 한 줄 누적."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if np.isnan(f) or np.isinf(f) else f
    if isinstance(v, np.integer):
        return int(v)
    return v


def save_metrics(exp_id: str, metrics: dict, params: dict | None = None,
                 out_dir: str | Path = "outputs/metrics") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"exp_id": exp_id, "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
              "params": _clean(params or {}), "metrics": _clean(metrics)}
    path = out_dir / f"{exp_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    scalars = {k: v for k, v in record["metrics"].items() if isinstance(v, (int, float)) or v is None}
    row = {"exp_id": exp_id, "timestamp": record["timestamp"], **scalars}
    csv_path = out_dir / "summary.csv"
    fields = list(row)
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            old = list(csv.DictReader(f))
        fields = list(dict.fromkeys([*(old[0].keys() if old else []), *fields]))
    else:
        old = []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in [*old, row]:
            w.writerow(r)
    return path
