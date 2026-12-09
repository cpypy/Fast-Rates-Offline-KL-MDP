"""Run deterministic low-cost checks for all four paper experiments."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

import experiment_1_rate
import experiment_2_constant
import experiment_3_horizon
import experiment_4_locality
from kl_mdp.certificate import l1_extreme_expectation, robust_interval_certificate
from kl_mdp.core import sample_empirical_model
from kl_mdp.environments import make_sparse_base, materialize_sparse_mdp
from kl_mdp.utils import write_json, write_rows


def _unit_checks() -> None:
    """Catch RNG drift, an incorrect L1 extremum, or oracle leakage."""

    base = make_sparse_base(
        seed=1234, horizon=4, n_states=6, n_actions=3, degree=2
    )
    mdp = materialize_sparse_mdp(base, horizon=4, eta=0.5)
    first = sample_empirical_model(mdp, 500, np.random.default_rng(99))
    second = sample_empirical_model(mdp, 500, np.random.default_rng(99))
    if not (
        np.array_equal(first.counts, second.counts)
        and np.array_equal(first.rewards, second.rewards)
        and np.array_equal(first.branch_probabilities, second.branch_probabilities)
    ):
        raise AssertionError("offline sampler is not deterministic under a fixed seed")

    probability = np.array([0.5, 0.5])
    values = np.array([0.0, 1.0])
    maximum = l1_extreme_expectation(probability, values, 0.4, maximize=True)
    minimum = l1_extreme_expectation(probability, values, 0.4, maximize=False)
    if not np.isclose(maximum, 0.7) or not np.isclose(minimum, 0.3):
        raise AssertionError("simplex-L1 extremum failed its hand calculation")

    parameters = set(inspect.signature(robust_interval_certificate).parameters)
    forbidden = {"mdp", "oracle", "q_star", "true_transitions", "occupancy"}
    if parameters & forbidden:
        raise AssertionError("certificate interface exposes a true-MDP input")


def main() -> None:
    _unit_checks()
    root = Path(__file__).with_name("smoke_results")

    rows_1, summary_1 = experiment_1_rate.run_experiment("smoke")
    write_rows(root / "experiment_1" / "raw.csv", rows_1)
    write_json(root / "experiment_1" / "summary.json", summary_1)

    rows_2, summary_2 = experiment_2_constant.run_experiment("smoke")
    write_rows(root / "experiment_2" / "raw.csv", rows_2)
    write_json(root / "experiment_2" / "summary.json", summary_2)

    rows_3, summary_3 = experiment_3_horizon.run_experiment("smoke")
    write_rows(root / "experiment_3" / "raw.csv", rows_3)
    write_json(root / "experiment_3" / "summary.json", summary_3)

    rows_4, selected_4, summary_4 = experiment_4_locality.run_experiment("smoke")
    write_rows(root / "experiment_4" / "raw.csv", rows_4)
    write_rows(root / "experiment_4" / "selected.csv", selected_4)
    write_json(root / "experiment_4" / "summary.json", summary_4)

    consolidated = {
        "status": "passed",
        "unit_checks": "passed",
        "experiment_1_global_slope": summary_1["settings"]["Smoke"]["global_log_slope"],
        "experiment_2_calibration": summary_2["calibration_by_q"]["160"],
        "experiment_3_loss_slopes": {
            beta: result["loss_slope"] for beta, result in summary_3["by_beta"].items()
        },
        "experiment_4_datasets": summary_4["datasets"],
        "experiment_4_confidence_event_rows": summary_4["confidence_event_rows"],
        "experiment_4_audit_failures": summary_4["audit_failures_on_confidence_event"],
    }
    write_json(root / "all_smoke_summary.json", consolidated)
    print("All smoke checks passed.")
    print(f"Experiment 1 log-slope: {consolidated['experiment_1_global_slope']:.4f}")
    print(
        "Experiment 2 calibration: "
        f"slope={consolidated['experiment_2_calibration']['slope']:.4f}, "
        "Corr(x,y)^2="
        f"{consolidated['experiment_2_calibration']['r2']:.4f}"
    )
    print(
        "Experiment 3 loss slopes: "
        + ", ".join(
            f"beta={beta}: {slope:.3f}"
            for beta, slope in consolidated["experiment_3_loss_slopes"].items()
        )
    )
    print(
        "Experiment 4 audit failures: "
        f"{sum(consolidated['experiment_4_audit_failures'].values())}"
    )
    print(f"Wrote {root}")


if __name__ == "__main__":
    main()
