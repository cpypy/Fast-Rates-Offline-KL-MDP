"""Recompute headline statistics from the bundled frozen formal CSV files."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from kl_mdp.utils import log_slope, origin_calibration, sha256_file, write_json


EXPECTED_HASHES = {
    "experiment_1_2": "2afc14be8497bd0bd285a7bb644dfcf13d945bb2e710bf40e7012360d8e0b27a",
    "experiment_3": "2258b776dd564b28c0b92cdfb123ffff648fe517c5a2f98d51ae1f221cdfaef8",
    "experiment_4": "8cb23558ebb9d60b91ff5cbd67e3e12755b86b4d5a0c182e179584b1670cb026",
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify(results_root: Path) -> dict[str, Any]:
    combined_path = results_root / "four_experiments" / "formal_v4_raw.csv"
    exp3_path = results_root / "persistence_experiment" / "formal_raw.csv"
    exp4_path = results_root / "locality_v21_formal" / "exp4_v21_raw.csv"
    for path in (combined_path, exp3_path, exp4_path):
        if not path.exists():
            raise FileNotFoundError(f"missing frozen result: {path}")
    hashes = {
        "experiment_1_2": sha256_file(combined_path),
        "experiment_3": sha256_file(exp3_path),
        "experiment_4": sha256_file(exp4_path),
    }
    if hashes != EXPECTED_HASHES:
        raise AssertionError(f"frozen result hash mismatch: {hashes}")

    combined = _read(combined_path)
    exp1 = [row for row in combined if row["experiment"] == "experiment_1"]
    exp2 = [row for row in combined if row["experiment"] == "experiment_2"]
    if len(exp1) != 2100 or len(exp2) != 800:
        raise AssertionError("unexpected Experiment 1/2 row count")

    exp1_cells: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in exp1:
        exp1_cells[(row["setting"], int(row["q"]))].append(float(row["loss"]))
    settings = sorted({row["setting"] for row in exp1})
    tail_slopes: dict[str, float] = {}
    for setting in settings:
        low = float(np.mean(exp1_cells[(setting, 320)]))
        high = float(np.mean(exp1_cells[(setting, 640)]))
        tail_slopes[setting] = float(np.log(high / low) / np.log(2.0))
    if not (-1.004 <= min(tail_slopes.values()) <= -1.003) or not (-1.001 <= max(tail_slopes.values()) <= -0.999):
        raise AssertionError("reported Experiment 1 slope range changed")

    exp2_cells: dict[tuple[int, int], list[float]] = defaultdict(list)
    gamma: dict[int, float] = {}
    n_by_q: dict[int, int] = {}
    for row in exp2:
        environment = int(row["environment_seed"])
        q = int(row["q"])
        exp2_cells[(environment, q)].append(float(row["loss"]))
        gamma[environment] = float(row["gamma"])
        n_by_q[q] = int(row["n"])
    environments = sorted(gamma)
    q = 320
    calibration = origin_calibration(
        [gamma[environment] / 2.0 for environment in environments],
        [n_by_q[q] * np.mean(exp2_cells[(environment, q)]) / 0.5 for environment in environments],
    )
    if not np.isclose(calibration["slope"], 1.0042227890, atol=5e-10):
        raise AssertionError("reported Experiment 2 slope changed")
    if calibration["r2"] < 0.9994:
        raise AssertionError("reported Experiment 2 Corr(x,y)^2 changed")

    exp3 = _read(exp3_path)
    if len(exp3) != 1400:
        raise AssertionError("unexpected Experiment 3 row count")
    loss_cells: dict[tuple[float, int], list[float]] = defaultdict(list)
    gamma_cells: dict[tuple[float, int], list[float]] = defaultdict(list)
    ratio_cells: dict[tuple[float, int], list[float]] = defaultdict(list)
    for row in exp3:
        key = (float(row["beta"]), int(row["horizon"]))
        loss_cells[key].append(float(row["loss"]))
        gamma_cells[key].append(float(row["gamma"]))
        ratio_cells[key].append(float(row["scaled_ratio"]))
    horizons = sorted({key[1] for key in loss_cells})
    beta_slopes: dict[str, dict[str, float]] = {}
    for beta in sorted({key[0] for key in loss_cells}):
        loss_slope = log_slope(horizons, [np.mean(loss_cells[(beta, h)]) for h in horizons])
        gamma_slope = log_slope(horizons, [np.mean(gamma_cells[(beta, h)]) for h in horizons])
        beta_slopes[str(beta)] = {"loss": loss_slope, "gamma": gamma_slope}
        if abs(loss_slope - gamma_slope) > 0.004:
            raise AssertionError("Experiment 3 loss and Gamma slopes disagree")
    cell_ratios = [float(np.mean(values)) for values in ratio_cells.values()]
    if min(cell_ratios) < 0.999 or max(cell_ratios) > 1.016:
        raise AssertionError("Experiment 3 normalized ratio changed")

    exp4 = _read(exp4_path)
    if len(exp4) != 330:
        raise AssertionError("unexpected Experiment 4 row count")
    groups: dict[tuple[int, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in exp4:
        groups[(int(row["environment_seed"]), int(row["replicate"]), int(row["q"]))].append(row)
    selected_eta: dict[int, list[float]] = defaultdict(list)
    oracle_eta: dict[int, list[float]] = defaultdict(list)
    for (_, _, q_value), group in groups.items():
        passing = [row for row in group if row["loc_pass"] == "True"]
        oracle_passing = [row for row in group if row["oracle_loc_pass"] == "True"]
        selected_eta[q_value].append(max(float(row["eta"]) for row in passing))
        oracle_eta[q_value].append(max(float(row["eta"]) for row in oracle_passing))
    q_values = sorted(selected_eta)
    selected_medians = [float(np.median(selected_eta[q_value])) for q_value in q_values]
    oracle_medians = [float(np.median(oracle_eta[q_value])) for q_value in q_values]
    if selected_medians != [0.001, 0.001, 0.001, 0.003, 0.003]:
        raise AssertionError("reported Experiment 4 selected eta changed")
    if oracle_medians != [0.03, 0.03, 0.1, 0.1, 0.1]:
        raise AssertionError("reported Experiment 4 oracle eta changed")
    audit_fields = ("q_interval_contains", "loc_dominates")
    audited = [row for row in exp4 if row["confidence_event"] == "True"]
    if len(audited) != 330:
        raise AssertionError("not every formal Experiment 4 row passed the confidence event")
    if any(row["all_rows_observed"] != "True" for row in exp4):
        raise AssertionError("a formal Experiment 4 dataset has an unobserved row")
    if any(row[field] != "True" for row in audited for field in audit_fields):
        raise AssertionError("a formal certificate audit failed")

    return {
        "status": "passed",
        "hashes": hashes,
        "experiment_1_tail_slope_range": [min(tail_slopes.values()), max(tail_slopes.values())],
        "experiment_2_q320_calibration": calibration,
        "experiment_3_slopes": beta_slopes,
        "experiment_3_normalized_ratio_range": [min(cell_ratios), max(cell_ratios)],
        "experiment_4_selected_eta_medians": selected_medians,
        "experiment_4_oracle_eta_medians": oracle_medians,
        "experiment_4_audited_rows": len(audited),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).with_name("frozen_results")
    parser.add_argument("--results-root", type=Path, default=default_root)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = verify(args.results_root)
    if args.output:
        write_json(args.output, summary)
    print("Frozen formal results passed all headline checks.")
    print(summary)


if __name__ == "__main__":
    main()
