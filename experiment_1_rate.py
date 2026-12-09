"""Experiment 1: verify the inverse-sample-size policy-loss rate.

Run ``python experiment_1_rate.py --mode smoke`` for the quick check used by
the submission package, or ``--mode formal`` for the paper-scale design.
Each environment is held fixed across q; only the offline data are resampled.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from kl_mdp.core import (
    compute_oracle_stats,
    evaluate_empirical_model,
    sample_empirical_model,
)
from kl_mdp.environments import make_sparse_base, materialize_sparse_mdp
from kl_mdp.utils import log_slope, stable_id, stable_seed, write_json, write_rows


MASTER_SEED = 2026071603
ETA = 0.5
FORMAL_Q = [20, 40, 80, 160, 320, 640]
FORMAL_SETTINGS = [
    ("Base", 32, 100, 10, 5),
    ("H64", 64, 100, 10, 5),
    ("H128", 128, 100, 10, 5),
    ("S50", 32, 50, 10, 5),
    ("S200", 32, 200, 10, 5),
    ("A5", 32, 100, 5, 5),
    ("A20", 32, 100, 20, 5),
]


def _design(mode: str) -> tuple[list[tuple[str, int, int, int, int]], list[int], list[int], int]:
    if mode == "formal":
        return FORMAL_SETTINGS, FORMAL_Q, list(range(811001, 811011)), 5
    # This takes only a few seconds but retains four geometrically spaced q's.
    return [("Smoke", 12, 30, 5, 3)], [40, 80, 160, 320], [811001, 811002, 811003], 2


def _task(
    setting: str,
    environment_index: int,
    environment_seed: int,
    replicate: int,
    q: int,
    horizon: int,
    n_states: int,
    n_actions: int,
    degree: int,
) -> dict[str, Any]:
    """Build the exact seed payload used by the frozen formal protocol."""

    task: dict[str, Any] = {
        "experiment": "experiment_1",
        "setting": setting,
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
        "reward_scale": 0.15,
        "eta": ETA,
    }
    task["task_id"] = stable_id("task", task)
    return task


def run_experiment(mode: str = "smoke", *, check: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings, q_values, environment_seeds, replicates = _design(mode)
    rows: list[dict[str, Any]] = []
    for setting, horizon, n_states, n_actions, degree in settings:
        for environment_index, environment_seed in enumerate(environment_seeds):
            base = make_sparse_base(
                seed=environment_seed,
                horizon=horizon,
                n_states=n_states,
                n_actions=n_actions,
                degree=degree,
            )
            mdp = materialize_sparse_mdp(base, horizon=horizon, eta=ETA)
            # Gamma is a true-MDP diagnostic; the learner below never sees it.
            oracle = compute_oracle_stats(mdp)
            for q in q_values:
                for replicate in range(replicates):
                    task = _task(
                        setting,
                        environment_index,
                        environment_seed,
                        replicate,
                        q,
                        horizon,
                        n_states,
                        n_actions,
                        degree,
                    )
                    seed = stable_seed(MASTER_SEED, task)
                    empirical = sample_empirical_model(
                        mdp,
                        task["n"],
                        np.random.default_rng(seed),
                    )
                    metrics = evaluate_empirical_model(
                        mdp, empirical, oracle, n=task["n"]
                    )
                    rows.append(
                        {
                            "setting": setting,
                            "environment_seed": environment_seed,
                            "replicate": replicate,
                            "q": q,
                            "n": task["n"],
                            "data_seed": seed,
                            "loss": metrics["loss"],
                            "gamma": oracle.gamma,
                            "scaled_ratio": metrics["scaled_ratio"],
                            "all_rows_observed": metrics["all_rows_observed"],
                        }
                    )

    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["setting"]), int(row["q"]))].append(float(row["loss"]))
    summaries: dict[str, Any] = {}
    for setting, *_ in settings:
        means = [float(np.mean(grouped[(setting, q)])) for q in q_values]
        adjacent = [
            float(np.log(means[index + 1] / means[index]) / np.log(q_values[index + 1] / q_values[index]))
            for index in range(len(q_values) - 1)
        ]
        summaries[setting] = {
            "q": q_values,
            "mean_loss": means,
            "global_log_slope": log_slope(q_values, means),
            "adjacent_log_slopes": adjacent,
            "tail_log_slope": adjacent[-1],
        }

    summary: dict[str, Any] = {
        "experiment": 1,
        "mode": mode,
        "row_count": len(rows),
        "claim": "policy loss scales as 1/n",
        "settings": summaries,
    }
    if check:
        for result in summaries.values():
            if not all(left > right for left, right in zip(result["mean_loss"], result["mean_loss"][1:])):
                raise AssertionError("mean loss is not decreasing with q")
            slope = result["tail_log_slope"] if mode == "formal" else result["global_log_slope"]
            lower, upper = (-1.06, -0.94) if mode == "formal" else (-1.15, -0.85)
            if not lower <= slope <= upper:
                raise AssertionError(f"observed log slope {slope:.4f} is not near -1")
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name("outputs") / f"experiment_1_{args.mode}"
    rows, summary = run_experiment(args.mode, check=not args.no_check)
    write_rows(output / "raw.csv", rows)
    write_json(output / "summary.json", summary)
    print(f"Experiment 1 passed: slope={next(iter(summary['settings'].values()))['global_log_slope']:.4f}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
