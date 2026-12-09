"""Additional Experiment (Section 5.3 & Appendix E.6): Nonuniform behavior policies.

Tests the 1/n rate and exact Gamma/2 leading constant under distribution mismatch
where the behavior policy selects an action maximizing the true soft Q-value Q*
with probability p in {0.01, 0.10, 0.80} and remaining actions uniformly.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from kl_mdp.core import (
    SparseMDP,
    compute_oracle_stats,
    evaluate_empirical_model,
    sample_empirical_model,
    soft_dp,
)
from kl_mdp.environments import make_sparse_base, materialize_sparse_mdp
from kl_mdp.utils import log_slope, origin_calibration, stable_id, stable_seed, write_json, write_rows


MASTER_SEED = 2026071603
ETA = 0.5
P_VALUES = (0.01, 0.10, 0.80)


def with_top_q_behavior(mdp: SparseMDP, p_best: float) -> SparseMDP:
    """Return a copy of ``mdp`` whose behavior policy puts mass ``p_best`` on argmax_a Q*(s,a)."""
    if not 0.0 < p_best < 1.0:
        raise ValueError("p_best must lie in (0, 1)")
    q_star, _, _ = soft_dp(mdp)
    n_actions = mdp.n_actions
    rem = (1.0 - p_best) / (n_actions - 1)
    behavior = np.full_like(mdp.behavior, rem)
    best_actions = np.argmax(q_star, axis=2)
    h_idx = np.arange(mdp.horizon)[:, None]
    s_idx = np.arange(mdp.n_states)[None, :]
    behavior[h_idx, s_idx, best_actions] = p_best
    return replace(mdp, behavior=behavior, name=f"{mdp.name}_p{p_best:g}")


def run_experiment(mode: str = "smoke", *, check: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if mode == "formal":
        horizon, n_states, n_actions, degree = 32, 100, 10, 5
        rate_seeds = list(range(811001, 811011))
        rate_qs = [40, 80, 160, 320, 640]
        cal_seeds = list(range(812001, 812041))
        cal_scales = [s for s in (0.05, 0.15, 0.30, 0.45) for _ in range(10)]
        cal_qs = [40, 80, 160, 320]
        replicates = 5
    else:
        horizon, n_states, n_actions, degree = 10, 24, 5, 3
        rate_seeds = [811001, 811002]
        rate_qs = [80, 160, 320]
        cal_seeds = list(range(812001, 812009))
        cal_scales = [s for s in (0.05, 0.15, 0.30, 0.45) for _ in range(2)]
        cal_qs = [320]
        replicates = 2

    rows: list[dict[str, Any]] = []
    rate_summary: dict[str, Any] = {}
    cal_summary: dict[str, Any] = {}

    for p_best in P_VALUES:
        # Part A: Rate slopes
        grouped_loss: dict[int, list[float]] = defaultdict(list)
        for env_idx, env_seed in enumerate(rate_seeds):
            base = make_sparse_base(
                seed=env_seed, horizon=horizon, n_states=n_states, n_actions=n_actions, degree=degree
            )
            mdp = with_top_q_behavior(materialize_sparse_mdp(base, horizon=horizon, eta=ETA), p_best)
            oracle = compute_oracle_stats(mdp)
            for q in rate_qs:
                n = q * n_states * n_actions
                for rep in range(replicates):
                    payload = {
                        "experiment": "experiment_5_rate",
                        "p_best": p_best,
                        "env_idx": env_idx,
                        "env_seed": env_seed,
                        "rep": rep,
                        "q": q,
                        "n": n,
                    }
                    payload["task_id"] = stable_id("task", payload)
                    dseed = stable_seed(MASTER_SEED, payload)
                    emp = sample_empirical_model(mdp, n, np.random.default_rng(dseed))
                    metrics = evaluate_empirical_model(mdp, emp, oracle, n=n)
                    grouped_loss[q].append(float(metrics["loss"]))
                    rows.append(
                        {
                            "part": "rate",
                            "p_best": p_best,
                            "environment_seed": env_seed,
                            "reward_scale": 0.15,
                            "replicate": rep,
                            "q": q,
                            "n": n,
                            "loss": metrics["loss"],
                            "gamma": oracle.gamma,
                            "scaled_ratio": metrics["scaled_ratio"],
                        }
                    )
        means = [float(np.mean(grouped_loss[q])) for q in rate_qs]
        adj = [
            float(np.log(means[i + 1] / means[i]) / np.log(rate_qs[i + 1] / rate_qs[i]))
            for i in range(len(rate_qs) - 1)
        ]
        rate_summary[f"{p_best:.2f}"] = {
            "q": rate_qs,
            "mean_loss": means,
            "global_log_slope": log_slope(rate_qs, means),
            "tail_log_slope": adj[-1],
        }

        # Part B: Constant calibration across MDPs
        cal_losses: dict[tuple[int, int], list[float]] = defaultdict(list)
        gamma_map: dict[int, float] = {}
        for env_idx, (env_seed, r_scale) in enumerate(zip(cal_seeds, cal_scales)):
            base = make_sparse_base(
                seed=env_seed,
                horizon=horizon,
                n_states=n_states,
                n_actions=n_actions,
                degree=degree,
                reward_scale=r_scale,
            )
            mdp = with_top_q_behavior(materialize_sparse_mdp(base, horizon=horizon, eta=ETA), p_best)
            oracle = compute_oracle_stats(mdp)
            gamma_map[env_seed] = oracle.gamma
            for q in cal_qs:
                n = q * n_states * n_actions
                for rep in range(replicates):
                    payload = {
                        "experiment": "experiment_5_cal",
                        "p_best": p_best,
                        "env_idx": env_idx,
                        "env_seed": env_seed,
                        "reward_scale": r_scale,
                        "rep": rep,
                        "q": q,
                        "n": n,
                    }
                    payload["task_id"] = stable_id("task", payload)
                    dseed = stable_seed(MASTER_SEED, payload)
                    emp = sample_empirical_model(mdp, n, np.random.default_rng(dseed))
                    metrics = evaluate_empirical_model(mdp, emp, oracle, n=n)
                    cal_losses[(env_seed, q)].append(float(metrics["loss"]))
                    rows.append(
                        {
                            "part": "calibration",
                            "p_best": p_best,
                            "environment_seed": env_seed,
                            "reward_scale": r_scale,
                            "replicate": rep,
                            "q": q,
                            "n": n,
                            "loss": metrics["loss"],
                            "gamma": oracle.gamma,
                            "scaled_ratio": metrics["scaled_ratio"],
                        }
                    )
        cal_by_q: dict[str, Any] = {}
        for q in cal_qs:
            n = q * n_states * n_actions
            xs = [gamma_map[s] / 2.0 for s in cal_seeds]
            ys = [n * float(np.mean(cal_losses[(s, q)])) / ETA for s in cal_seeds]
            cal_by_q[str(q)] = origin_calibration(xs, ys)
        cal_summary[f"{p_best:.2f}"] = cal_by_q

    summary: dict[str, Any] = {
        "experiment": 5,
        "mode": mode,
        "p_values": list(P_VALUES),
        "rate_by_p": rate_summary,
        "calibration_by_p": cal_summary,
    }
    if check:
        for p_key, r_info in rate_summary.items():
            slp = r_info["tail_log_slope"] if mode == "formal" else r_info["global_log_slope"]
            bounds = (-1.08, -0.92) if mode == "formal" else (-1.30, -0.75)
            if not bounds[0] <= slp <= bounds[1]:
                raise AssertionError(f"p={p_key}: rate slope {slp:.4f} outside {bounds}")
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name("outputs") / f"experiment_5_{args.mode}"
    rows, summary = run_experiment(args.mode, check=not args.no_check)
    write_rows(output / "raw.csv", rows)
    write_json(output / "summary.json", summary)
    print("Experiment 5 (nonuniform behavior policy) passed.")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
