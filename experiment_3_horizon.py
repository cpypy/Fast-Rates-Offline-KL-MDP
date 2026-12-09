"""Experiment 3: controlled horizon dependence from linear to quadratic.

The same random stream is paired across horizons for each (beta, replicate).
The finite-grid guide is ``sum(block_length**2)``; rounding and the truncated
last block mean its fitted slope need not equal exactly ``1 + beta``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from kl_mdp.core import compute_oracle_stats, evaluate_empirical_model, sample_empirical_model
from kl_mdp.environments import make_block_persistence_mdp
from kl_mdp.utils import log_slope, persistence_steps, stable_id, stable_seed, write_json, write_rows


MASTER_SEED = 2026071702
ENVIRONMENT_SEED = 813001
ETA = 0.01
ANCHOR_HORIZON = 32
ANCHOR_STEPS = 4
DECISION_SIGNAL = 0.15


def _design(mode: str) -> tuple[int, int, list[int], list[float], int, int]:
    if mode == "formal":
        return 100, 10, [32, 48, 64, 96, 128, 192, 256], [0.0, 0.25, 0.5, 0.75, 1.0], 160, 40
    return 20, 4, [32, 64, 128], [0.0, 1.0], 40, 4


def _task(
    *, beta: float, horizon: int, replicate: int, q: int, n_states: int, n_actions: int
) -> dict[str, Any]:
    steps = persistence_steps(
        horizon, beta, anchor_horizon=ANCHOR_HORIZON, anchor_steps=ANCHOR_STEPS
    )
    task: dict[str, Any] = {
        "experiment": "experiment_3",
        "setting": f"beta_{beta:g}",
        "environment_index": 0,
        "environment_seed": ENVIRONMENT_SEED,
        "replicate": replicate,
        "q": q,
        "n": q * n_states * n_actions,
        "horizon": horizon,
        "base_horizon": 256 if horizon <= 256 else horizon,
        "n_states": n_states,
        "n_actions": n_actions,
        "degree": 2,
        "alpha": 0.0,
        "reward_scale": 0.0,
        "eta": ETA,
        "family": "block_persistence",
        "beta": beta,
        "persistence_steps": steps,
        "anchor_horizon": ANCHOR_HORIZON,
        "anchor_steps": ANCHOR_STEPS,
        "decision_signal": DECISION_SIGNAL,
    }
    task["task_id"] = stable_id("task", task)
    return task


def _paired_data_seed(task: dict[str, Any]) -> int:
    """Exclude H and block length so each replicate is paired over H."""

    fields = (
        "experiment",
        "environment_seed",
        "environment_index",
        "replicate",
        "q",
        "n_states",
        "n_actions",
        "degree",
        "alpha",
        "reward_scale",
        "beta",
        "anchor_horizon",
        "anchor_steps",
        "decision_signal",
        "family",
    )
    return stable_seed(MASTER_SEED, {field: task[field] for field in fields})


def _block_energy(horizon: int, hold_length: int) -> int:
    """Finite-grid proxy: squared actual hold lengths, including truncation."""

    total = 0
    start = 0
    while start < horizon:
        actual = min(hold_length, horizon - start - 1)
        total += actual * actual
        start += actual + 1
    return total


def run_experiment(mode: str = "smoke", *, check: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n_states, n_actions, horizons, betas, q, replicates = _design(mode)
    rows: list[dict[str, Any]] = []
    for beta in betas:
        for horizon in horizons:
            steps = persistence_steps(
                horizon, beta, anchor_horizon=ANCHOR_HORIZON, anchor_steps=ANCHOR_STEPS
            )
            mdp = make_block_persistence_mdp(
                seed=ENVIRONMENT_SEED,
                horizon=horizon,
                n_states=n_states,
                n_actions=n_actions,
                eta=ETA,
                persistence_steps=steps,
                decision_signal=DECISION_SIGNAL,
            )
            oracle = compute_oracle_stats(mdp)
            for replicate in range(replicates):
                task = _task(
                    beta=beta,
                    horizon=horizon,
                    replicate=replicate,
                    q=q,
                    n_states=n_states,
                    n_actions=n_actions,
                )
                seed = _paired_data_seed(task)
                empirical = sample_empirical_model(
                    mdp, task["n"], np.random.default_rng(seed)
                )
                metrics = evaluate_empirical_model(mdp, empirical, oracle, n=task["n"])
                rows.append(
                    {
                        "beta": beta,
                        "horizon": horizon,
                        "persistence_steps": steps,
                        "block_energy": _block_energy(horizon, steps),
                        "replicate": replicate,
                        "data_seed": seed,
                        "n": task["n"],
                        "loss": metrics["loss"],
                        "gamma": oracle.gamma,
                        "normalized_ratio": metrics["scaled_ratio"],
                        "true_locality": metrics["true_locality"],
                        "all_rows_observed": metrics["all_rows_observed"],
                    }
                )

    loss_cells: dict[tuple[float, int], list[float]] = defaultdict(list)
    ratio_cells: dict[tuple[float, int], list[float]] = defaultdict(list)
    gamma_cells: dict[tuple[float, int], list[float]] = defaultdict(list)
    energy: dict[tuple[float, int], float] = {}
    for row in rows:
        key = (float(row["beta"]), int(row["horizon"]))
        loss_cells[key].append(float(row["loss"]))
        ratio_cells[key].append(float(row["normalized_ratio"]))
        gamma_cells[key].append(float(row["gamma"]))
        energy[key] = float(row["block_energy"])
    beta_summaries: dict[str, Any] = {}
    for beta in betas:
        mean_loss = [float(np.mean(loss_cells[(beta, horizon)])) for horizon in horizons]
        mean_gamma = [float(np.mean(gamma_cells[(beta, horizon)])) for horizon in horizons]
        mean_ratio = [float(np.mean(ratio_cells[(beta, horizon)])) for horizon in horizons]
        proxy = [energy[(beta, horizon)] for horizon in horizons]
        beta_summaries[str(beta)] = {
            "horizon": horizons,
            "mean_loss": mean_loss,
            "gamma": mean_gamma,
            "mean_normalized_ratio": mean_ratio,
            "loss_slope": log_slope(horizons, mean_loss),
            "gamma_slope": log_slope(horizons, mean_gamma),
            "finite_grid_proxy_slope": log_slope(horizons, proxy),
            "asymptotic_guide": 1.0 + beta,
        }
    summary: dict[str, Any] = {
        "experiment": 3,
        "mode": mode,
        "row_count": len(rows),
        "unique_data_seeds": len({int(row["data_seed"]) for row in rows}),
        "claim": "horizon dependence ranges from near linear to near quadratic and follows Gamma",
        "by_beta": beta_summaries,
    }
    if check:
        if not all(bool(row["all_rows_observed"]) for row in rows):
            raise AssertionError("some behavior rows were not observed")
        if max(float(row["true_locality"]) for row in rows) > 1.0:
            raise AssertionError("local-regime audit failed")
        for result in beta_summaries.values():
            if abs(result["gamma_slope"] - result["finite_grid_proxy_slope"]) > 0.05:
                raise AssertionError("Gamma does not follow the block-energy proxy")
            if abs(result["loss_slope"] - result["gamma_slope"]) > 0.15:
                raise AssertionError("loss and Gamma horizon slopes disagree")
            if not all(0.75 <= ratio <= 1.25 for ratio in result["mean_normalized_ratio"]):
                raise AssertionError("normalized exact-rate ratio is not near one")
        first = beta_summaries[str(min(betas))]["loss_slope"]
        last = beta_summaries[str(max(betas))]["loss_slope"]
        if not 0.8 <= first <= 1.3 or not 1.7 <= last <= 2.4 or last - first < 0.6:
            raise AssertionError("linear-to-quadratic horizon transition was not observed")
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name("outputs") / f"experiment_3_{args.mode}"
    rows, summary = run_experiment(args.mode, check=not args.no_check)
    write_rows(output / "raw.csv", rows)
    write_json(output / "summary.json", summary)
    slopes = [result["loss_slope"] for result in summary["by_beta"].values()]
    print(f"Experiment 3 passed: loss slopes {min(slopes):.3f} to {max(slopes):.3f}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
