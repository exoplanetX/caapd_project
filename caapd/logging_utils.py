from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, List


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)



def append_csv(path: str, row: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path))
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)



def write_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    if is_dataclass(obj):
        payload = asdict(obj)
    else:
        payload = obj
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)



def summarize_duals(duals: Dict[Any, float]) -> Dict[str, float]:
    vals = list(duals.values())
    if not vals:
        return {"dual_max": 0.0, "dual_mean": 0.0, "dual_nnz": 0}
    return {
        "dual_max": max(vals),
        "dual_mean": sum(vals) / len(vals),
        "dual_nnz": sum(1 for x in vals if abs(x) > 1e-9),
    }
