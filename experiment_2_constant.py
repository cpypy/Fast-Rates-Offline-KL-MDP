"""Experiment 2: calibrate loss against the exact Gamma leading constant.

For every MDP, the x-coordinate is Gamma/2 and the y-coordinate is
``n * mean(loss) / eta``.  The theorem predicts a unit through-origin slope.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from kl_mdp.core import compute_oracle_stats, evaluate_empirical_model, sample_empirical_model
from kl_mdp.environments import make_sparse_base, materialize_sparse_mdp
from kl_mdp.utils import origin_calibration, stable_id, stable_seed, write_json, write_rows


MASTER_SEED = 2026071603
ETA = 0.5


def _design(mode: str) -> tuple[int, int, int, int, list[int], list[float], list[int], int]:
    if mode == "formal":
        seeds = list(range(812001, 812041))
        scales = [scale for scale in (0.05, 0.15, 0.30, 0.45) for _ in range(10)]
        return 32, 100, 10, 5, seeds, scales, [40, 80, 160, 320], 5
    seeds = list(range(812001, 812009))
    scales = [scale for scale in (0.05, 0.15, 0.30, 0.45) for _ in range(2)]
    return 12, 30, 5, 3, seeds, scales, [160], 2


def _task(
    environment_index: int,
    environment_seed: int,
    reward_scale: float,
    replicate: int,
    q: int,
    horizon: int,
    n_states: int,
    n_actions: int,
    degree: int,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "experiment": "experiment_2",
        "setting": "gamma_calibration",
        "environment_index": environment_index,
        "environment_seed": environment_seed,
        "replicate": replicate,
        "q": q,
        "n": q * n_states * n_actions,
        "horizon": horizon,
        "base_horizon": horizon,
        "n_states": n_states,
        "n_actions": n_actions,
        "degree": degree,
        "alpha": 0.0,
        "reward_scale": reward_scale,
        "eta": ETA,
    }
    task["task_id"] = stable_id("task", task)
    return task


def run_experiment(mode: str = "smoke", *, check: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    horizon, n_states, n_actions, degree, seeds, scales, q_values, replicates = _design(mode)
    rows: list[dict[str, Any]] = []
    gamma_by_environment: dict[int, float] = {}
    for environment_index, (environment_seed, reward_scale) in enumerate(zip(seeds, scales)):
        base = make_sparse_base(
            seed=environment_seed,
            horizon=horizon,
            n_states=n_states,
            n_actions=n_actions,
            degree=degree,
            reward_scale=reward_scale,
        )
        mdp = materialize_sparse_mdp(base, horizon=horizon, eta=ETA)
        oracle = compute_oracle_stats(mdp)
        gamma_by_environment[environment_seed] = oracle.gamma
        for q in q_values:
            for replicate in range(replicates):
                task = _task(
                    environment_index,
                    environment_seed,
                    reward_scale,
                    replicate,
                    q,
                    horizon,
                    n_states,
                    n_actions,
                    degree,
                )
                seed = stable_seed(MASTER_SEED, task)
                empirical = sample_empirical_model(
                    mdp, task["n"], np.random.default_rng(seed)
                )
                metrics = evaluate_empirical_model(mdp, empirical, oracle, n=task["n"])
                rows.append(
                    {
                        "environment_seed": environment_seed,
                        "reward_scale": reward_scale,
                        "replicate": replicate,
                        "q": q,
                        "n": task["n"],
                        "data_seed": seed,
                        "loss": metrics["loss"],
                        "gamma": oracle.gamma,
                        "scaled_ratio": metrics["scaled_ratio"],
                    }
                )

    losses: dict[tuple[int, int], list[float]] = defaultdict(list)
    n_by_q: dict[int, int] = {}
    for row in rows:
        key = (int(row["environment_seed"]), int(row["q"]))
        losses[key].append(float(row["loss"]))
        n_by_q[int(row["q"])] = int(row["n"])
    calibration: dict[str, Any] = {}
    for q in q_values:
        x = [gamma_by_environment[seed] / 2.0 for seed in seeds]
        y = [n_by_q[q] * float(np.mean(losses[(seed, q)])) / ETA for seed in seeds]
        calibration[str(q)] = origin_calibration(x, y)
    summary: dict[str, Any] = {
        "experiment": 2,
        "mode": mode,
        "row_count": len(rows),
        "claim": "n E[loss]/eta is Gamma/2 to first order",
        "calibration_by_q": calibration,
    }
    if check:
        result = calibration[str(max(q_values))]
        tolerance = (0.97, 1.04, 0.99) if mode == "formal" else (0.85, 1.15, 0.90)
        if not tolerance[0] <= result["slope"] <= tolerance[1]:
            raise AssertionError("Gamma calibration slope is not near one")
        if not tolerance[0] <= result["median_ratio"] <= tolerance[1]:
            raise AssertionError("median Gamma ratio is not near one")
        if result["r2"] < tolerance[2]:
            raise AssertionError("Gamma does not explain enough cross-MDP variation")
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name("outputs") / f"experiment_2_{args.mode}"
    rows, summary = run_experiment(args.mode, check=not args.no_check)
    write_rows(output / "raw.csv", rows)
    write_json(output / "summary.json", summary)
    result = summary["calibration_by_q"][str(max(int(q) for q in summary["calibration_by_q"]))]
    print(
        "Experiment 2 passed: "
        f"slope={result['slope']:.4f}, Corr(x,y)^2={result['r2']:.4f}"
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
