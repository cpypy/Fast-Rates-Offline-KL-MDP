"""Experiment 4: data-based action-centered locality certificates.

For each offline dataset we construct one reward/transition confidence set.
The same set is reused for every eta in the fixed grid, but the Bellman
intervals and locality bound are recomputed separately for each eta.
The selected value is the largest eta whose ACI locality bound is at most one.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from kl_mdp.certificate import (
    confidence_event_holds,
    oracle_diagnostics,
    robust_interval_certificate,
    sample_tabular_empirical_model,
)
from kl_mdp.core import compute_oracle_stats
from kl_mdp.environments import make_sparse_base, materialize_sparse_mdp
from kl_mdp.utils import stable_payload_seed, write_json, write_rows


MASTER_SEED = 2026071705
DELTA_CONFIDENCE = 0.05
LOCALITY_THRESHOLD = 1.0
ETA_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def _design(mode: str) -> tuple[int, int, int, int, list[int], int, list[int]]:
    if mode == "formal":
        return 32, 100, 10, 5, [814101, 814102, 814103], 2, [20, 40, 80, 160, 320]
    return 8, 10, 4, 3, [814101], 2, [40, 80]


def _select(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(int(row["environment_seed"]), int(row["replicate"]), int(row["q"]))].append(row)
    selected: list[dict[str, Any]] = []
    for key, group in groups.items():
        ordered = sorted(group, key=lambda item: float(item["eta"]))
        data_passing = [row for row in ordered if bool(row["locality_pass"])]
        oracle_passing = [row for row in ordered if bool(row["oracle_locality_pass"])]
        if not data_passing or not oracle_passing:
            raise AssertionError(f"eta grid has no passing point for dataset {key}")
        data_row = data_passing[-1]
        oracle_row = oracle_passing[-1]
        selected.append(
            {
                "environment_seed": key[0],
                "replicate": key[1],
                "q": key[2],
                "selected_eta": float(data_row["eta"]),
                "oracle_eta": float(oracle_row["eta"]),
                "locality_bound": float(data_row["locality_bound"]),
                "true_locality": float(data_row["true_locality"]),
            }
        )
    return selected


def run_experiment(mode: str = "smoke", *, check: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    horizon, n_states, n_actions, degree, environment_seeds, replicates, q_values = _design(mode)
    rows: list[dict[str, Any]] = []
    for environment_seed in environment_seeds:
        base = make_sparse_base(
            seed=environment_seed,
            horizon=horizon,
            n_states=n_states,
            n_actions=n_actions,
            degree=degree,
        )
        for replicate in range(replicates):
            for q in q_values:
                payload = {
                    "setting": "Base",
                    "environment_seed": environment_seed,
                    "replicate": replicate,
                    "q": q,
                }
                data_seed = stable_payload_seed(MASTER_SEED, payload)
                n = q * n_states * n_actions
                sampling_mdp = materialize_sparse_mdp(
                    base, horizon=horizon, eta=ETA_GRID[0]
                )
                # This empirical object is deliberately sampled once and then
                # reused across the full eta grid.
                empirical = sample_tabular_empirical_model(
                    sampling_mdp, n, np.random.default_rng(data_seed)
                )
                first_reward_radii: np.ndarray | None = None
                first_transition_radii: np.ndarray | None = None
                dataset_confidence_events: list[bool] = []
                for eta in ETA_GRID:
                    mdp = materialize_sparse_mdp(base, horizon=horizon, eta=eta)
                    certificate = robust_interval_certificate(
                        reference=mdp.reference,
                        eta=eta,
                        empirical=empirical,
                        delta_confidence=DELTA_CONFIDENCE,
                    )
                    # Radii depend on counts and delta, not eta.  This audit
                    # catches accidental per-eta resampling or confidence code.
                    if first_reward_radii is None:
                        first_reward_radii = certificate.reward_radii.copy()
                        first_transition_radii = certificate.transition_radii.copy()
                    elif not (
                        np.array_equal(first_reward_radii, certificate.reward_radii)
                        and np.array_equal(first_transition_radii, certificate.transition_radii)
                    ):
                        raise AssertionError("row confidence radii changed with eta")
                    oracle = compute_oracle_stats(mdp, include_gamma=False)
                    diagnostics = oracle_diagnostics(mdp, certificate, oracle)
                    confidence_event = confidence_event_holds(mdp, empirical, certificate)
                    dataset_confidence_events.append(confidence_event)
                    rows.append(
                        {
                            "environment_seed": environment_seed,
                            "replicate": replicate,
                            "q": q,
                            "n": n,
                            "data_seed": data_seed,
                            "eta": eta,
                            "delta_confidence": DELTA_CONFIDENCE,
                            "min_count": certificate.min_count,
                            "all_rows_observed": certificate.all_rows_observed,
                            "confidence_event": confidence_event,
                            "reward_radius_max": certificate.reward_radius_max,
                            "transition_radius_max": certificate.transition_radius_max,
                            "locality_bound": certificate.locality,
                            "true_locality": diagnostics["true_locality"],
                            "locality_pass": certificate.locality <= LOCALITY_THRESHOLD,
                            "oracle_locality_pass": diagnostics["true_locality"] <= LOCALITY_THRESHOLD,
                            "q_interval_contains": diagnostics["interval_contains_q"],
                            "locality_dominates": diagnostics["locality_dominates"],
                        }
                    )
                if len(set(dataset_confidence_events)) != 1:
                    raise AssertionError("the row confidence event changed with eta")

    selected = _select(rows)
    q_summary: dict[str, Any] = {}
    for q in q_values:
        group = [row for row in selected if int(row["q"]) == q]
        q_summary[str(q)] = {
            "datasets": len(group),
            "median_selected_eta": float(np.median([row["selected_eta"] for row in group])),
            "median_oracle_eta": float(np.median([row["oracle_eta"] for row in group])),
            "median_locality_bound": float(np.median([row["locality_bound"] for row in group])),
            "median_true_locality": float(np.median([row["true_locality"] for row in group])),
        }
    audited = [row for row in rows if bool(row["confidence_event"])]
    audit_fields = (
        "q_interval_contains",
        "locality_dominates",
    )
    failures = {
        field: sum(not bool(row[field]) for row in audited) for field in audit_fields
    }
    summary: dict[str, Any] = {
        "experiment": 4,
        "mode": mode,
        "raw_rows": len(rows),
        "datasets": len(selected),
        "confidence_event_rows": len(audited),
        "all_rows_observed": all(bool(row["all_rows_observed"]) for row in rows),
        "audit_failures_on_confidence_event": failures,
        "claim": "the ACI locality bound holds on the row confidence event; choose the largest passing eta",
        "by_q": q_summary,
    }
    if check:
        if not summary["all_rows_observed"]:
            raise AssertionError("some state-action row was unobserved")
        if any(failures.values()):
            raise AssertionError(f"certificate audit failed: {failures}")
        if not audited:
            raise AssertionError("no smoke dataset realized the row confidence event")
        if any(row["selected_eta"] > row["oracle_eta"] + 1e-15 for row in selected):
            raise AssertionError("data-selected eta exceeded the oracle-local eta")
        for item in selected:
            group = [
                row
                for row in rows
                if int(row["environment_seed"]) == int(item["environment_seed"])
                and int(row["replicate"]) == int(item["replicate"])
                and int(row["q"]) == int(item["q"])
            ]
            expected = max(float(row["eta"]) for row in group if bool(row["locality_pass"]))
            if float(item["selected_eta"]) != expected:
                raise AssertionError("selection is not the largest passing eta")
        if mode == "formal":
            reported = [0.001, 0.001, 0.001, 0.003, 0.003]
            observed = [q_summary[str(q)]["median_selected_eta"] for q in q_values]
            if not np.allclose(observed, reported, rtol=0.0, atol=1e-15):
                raise AssertionError("formal selected-eta medians differ from the paper")
    return rows, selected, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name("outputs") / f"experiment_4_{args.mode}"
    rows, selected, summary = run_experiment(args.mode, check=not args.no_check)
    write_rows(output / "raw.csv", rows)
    write_rows(output / "selected.csv", selected)
    write_json(output / "summary.json", summary)
    print(f"Experiment 4 passed: {summary['datasets']} datasets, {sum(summary['audit_failures_on_confidence_event'].values())} audit failures")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
