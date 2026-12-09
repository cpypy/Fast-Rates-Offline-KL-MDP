"""Small deterministic I/O and analysis helpers for experiment scripts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def canonical_json(value: object) -> str:
    """Canonical JSON encoding used by the frozen experiment protocol."""

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def stable_id(prefix: str, value: object, length: int = 20) -> str:
    digest = hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()
    return f"{prefix}_{digest[:length]}"


def stable_seed(master_seed: int, value: object) -> int:
    """Match the stable seed construction used for Experiments 1--3."""

    payload = {"master_seed": int(master_seed), "value": value}
    digest = hashlib.sha256(canonical_json(payload).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def stable_payload_seed(master_seed: int, payload: object) -> int:
    """Match the independently frozen Experiment 4 seed construction."""

    value = {"master_seed": int(master_seed), "payload": payload}
    digest = hashlib.sha256(canonical_json(value).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def persistence_steps(
    horizon: int,
    beta: float,
    *,
    anchor_horizon: int = 32,
    anchor_steps: int = 4,
) -> int:
    """Rounded block length used in Experiment 3."""

    raw = anchor_steps * (horizon / anchor_horizon) ** beta
    return max(1, min(horizon - 1, math.floor(raw + 0.5)))


def log_slope(x: Iterable[float], y: Iterable[float]) -> float:
    """Least-squares slope of log(y) on log(x)."""

    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    if np.any(x_array <= 0.0) or np.any(y_array <= 0.0):
        raise ValueError("log-slope inputs must be positive")
    return float(np.polyfit(np.log(x_array), np.log(y_array), 1)[0])


def origin_calibration(x: Iterable[float], y: Iterable[float]) -> dict[str, float]:
    """Through-origin slope, squared correlation, and median ratio."""

    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    slope = float((x_array @ y_array) / (x_array @ x_array))
    r2 = float(np.corrcoef(x_array, y_array)[0, 1] ** 2)
    return {
        "slope": slope,
        "r2": r2,
        "median_ratio": float(np.median(y_array / x_array)),
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write homogeneous dictionaries as a portable CSV file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("cannot write an empty table")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    """Write indented JSON while accepting NumPy scalar values."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_plain(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
