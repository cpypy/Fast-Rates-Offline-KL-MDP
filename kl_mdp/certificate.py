"""Final action-centered interval (ACI) certificate from Section 4.3.

The public certificate interface accepts only learner-visible quantities:
empirical reward/transition rows, row counts, the reference policy, the
regularization parameter ``eta``, and a confidence level.  It implements
the reward radius ``sqrt(ell_r/(2N))`` and transition L1 radius
``sqrt(2 ell_p/N)``, followed by the lower/upper soft Bellman recursion.

True MDP quantities are isolated in the functions whose names contain
``oracle`` or ``confidence_event``.  Those functions are used only to audit
the theorem in synthetic experiments and never to build a certificate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import (
    OracleStats,
    SparseMDP,
    compute_oracle_stats,
)


Array = np.ndarray


@dataclass(frozen=True)
class TabularEmpiricalModel:
    """Learner-visible empirical rewards and next-state frequencies."""

    rewards: Array
    transitions: Array
    counts: Array


@dataclass(frozen=True)
class IntervalCertificate:
    """Outputs of the action-centered interval certificate."""

    locality: float
    all_rows_observed: bool
    certified_state_mask: Array
    min_count: int
    confidence_log: float
    reward_confidence_log: float
    transition_confidence_log: float
    reward_radius_max: float
    transition_radius_max: float
    q_hat: Array
    v_hat: Array
    pi_hat: Array
    q_lower: Array
    q_upper: Array
    v_lower: Array
    v_upper: Array
    reward_radii: Array
    transition_radii: Array
    action_error_span_widths: Array
    layer_span_maxima: Array


def _sample_categorical_rows(
    rng: np.random.Generator, probabilities: Array
) -> Array:
    cumulative = np.cumsum(probabilities, axis=1)
    draws = rng.random(probabilities.shape[0])
    return np.sum(draws[:, None] > cumulative, axis=1).astype(
        np.int64
    )


def sample_tabular_empirical_model(
    mdp: SparseMDP,
    n: int,
    rng: np.random.Generator,
    *,
    batch_size: int = 50_000,
) -> TabularEmpiricalModel:
    """Sample trajectories and retain only learner-visible tabular counts.

    The returned transition array is indexed by actual next-state labels.  It
    contains no structural successor list from the simulator.
    """

    if n <= 0:
        raise ValueError("n must be positive")
    counts = np.zeros_like(mdp.rewards, dtype=np.int64)
    reward_sums = np.zeros_like(mdp.rewards, dtype=float)
    next_counts = np.zeros(
        (
            mdp.horizon,
            mdp.n_states,
            mdp.n_actions,
            mdp.n_states,
        ),
        dtype=np.int64,
    )
    remaining = int(n)
    while remaining > 0:
        batch = min(remaining, batch_size)
        if np.allclose(mdp.initial, 1.0 / mdp.n_states):
            states = rng.integers(mdp.n_states, size=batch)
        else:
            initial_rows = np.repeat(
                mdp.initial[None, :], batch, axis=0
            )
            states = _sample_categorical_rows(rng, initial_rows)
        for h in range(mdp.horizon):
            action_probabilities = mdp.behavior[h, states]
            if np.allclose(
                mdp.behavior[h], 1.0 / mdp.n_actions
            ):
                actions = rng.integers(mdp.n_actions, size=batch)
            else:
                actions = _sample_categorical_rows(
                    rng, action_probabilities
                )
            rows = states * mdp.n_actions + actions
            rewards = (
                rng.random(batch) < mdp.rewards[h, states, actions]
            )
            selected_probabilities = mdp.probabilities[
                h, states, actions
            ]
            branches = _sample_categorical_rows(
                rng, selected_probabilities
            )
            next_states = mdp.successors[
                h, states, actions, branches
            ]
            counts[h] += np.bincount(
                rows,
                minlength=mdp.n_states * mdp.n_actions,
            ).reshape(mdp.n_states, mdp.n_actions)
            reward_sums[h] += np.bincount(
                rows,
                weights=rewards,
                minlength=mdp.n_states * mdp.n_actions,
            ).reshape(mdp.n_states, mdp.n_actions)
            encoded = rows * mdp.n_states + next_states
            next_counts[h] += np.bincount(
                encoded,
                minlength=(
                    mdp.n_states
                    * mdp.n_actions
                    * mdp.n_states
                ),
            ).reshape(
                mdp.n_states, mdp.n_actions, mdp.n_states
            )
            states = next_states
        remaining -= batch

    rewards_hat = np.zeros_like(mdp.rewards, dtype=float)
    transitions_hat = np.zeros_like(next_counts, dtype=float)
    observed = counts > 0
    rewards_hat[observed] = reward_sums[observed] / counts[observed]
    transitions_hat[observed] = (
        next_counts[observed] / counts[observed][:, None]
    )
    return TabularEmpiricalModel(
        rewards=rewards_hat,
        transitions=transitions_hat,
        counts=counts,
    )


def _validate_empirical_shapes(
    reference: Array, empirical: TabularEmpiricalModel
) -> tuple[int, int, int]:
    rewards = np.asarray(empirical.rewards, dtype=float)
    counts = np.asarray(empirical.counts)
    transitions = np.asarray(empirical.transitions, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if rewards.ndim != 3:
        raise ValueError("empirical rewards must have shape (H,S,A)")
    horizon, n_states, n_actions = rewards.shape
    if counts.shape != rewards.shape:
        raise ValueError("counts must match empirical rewards")
    if transitions.shape != (
        horizon,
        n_states,
        n_actions,
        n_states,
    ):
        raise ValueError("transitions must have shape (H,S,A,S)")
    if reference.shape != rewards.shape:
        raise ValueError("reference must have shape (H,S,A)")
    if np.any(counts < 0):
        raise ValueError("counts must be nonnegative")
    if np.any((rewards < 0.0) | (rewards > 1.0)):
        raise ValueError("empirical rewards must lie in [0,1]")
    if np.any(transitions < -1e-14):
        raise ValueError("empirical transitions must be nonnegative")
    if np.any(reference < 0.0) or not np.allclose(
        reference.sum(axis=2), 1.0, atol=2e-12
    ):
        raise ValueError("reference policy rows must be probability vectors")
    observed = counts > 0
    if np.any(observed) and not np.allclose(
        transitions[observed].sum(axis=1), 1.0, atol=2e-12
    ):
        raise ValueError("observed transition rows must sum to one")
    return horizon, n_states, n_actions


def _soft_value_and_policy(
    q_values: Array, reference: Array, eta: float
) -> tuple[Array, Array]:
    supported = reference > 0.0
    maximum = np.where(supported, q_values, -np.inf).max(
        axis=1, keepdims=True
    )
    weights = reference * np.exp(eta * (q_values - maximum))
    normalizer = weights.sum(axis=1, keepdims=True)
    policy = weights / normalizer
    value = maximum[:, 0] + np.log(normalizer[:, 0]) / eta
    return value, policy


def empirical_soft_dp_tabular(
    reference: Array,
    eta: float,
    empirical: TabularEmpiricalModel,
) -> tuple[Array, Array, Array]:
    """Soft dynamic programming using only the tabular empirical model."""

    horizon, n_states, _ = _validate_empirical_shapes(
        reference, empirical
    )
    if eta <= 0.0:
        raise ValueError("eta must be positive")
    values = np.zeros((horizon + 1, n_states), dtype=float)
    q_values = np.zeros_like(empirical.rewards, dtype=float)
    policies = np.zeros_like(empirical.rewards, dtype=float)
    observed = empirical.counts > 0
    uniform = np.full(n_states, 1.0 / n_states)
    for h in range(horizon - 1, -1, -1):
        probabilities = np.where(
            observed[h, :, :, None],
            empirical.transitions[h],
            uniform[None, None, :],
        )
        q_values[h] = empirical.rewards[h] + np.einsum(
            "sak,k->sa", probabilities, values[h + 1]
        )
        values[h], policies[h] = _soft_value_and_policy(
            q_values[h], reference[h], eta
        )
    return q_values, values, policies


def l1_extreme_expectation(
    probability: Array,
    values: Array,
    radius: float,
    *,
    maximize: bool,
) -> float:
    """Exact linear extremum over a simplex--L1-ball intersection.

    It greedily transports at most ``radius / 2`` probability mass from low
    values to high values.  Minimization is maximization of the negated value.
    """

    probability = np.asarray(probability, dtype=float)
    values = np.asarray(values, dtype=float)
    if probability.ndim != 1 or values.shape != probability.shape:
        raise ValueError("probability and values must be equal-length vectors")
    if np.any(probability < -1e-14) or not np.isclose(
        probability.sum(), 1.0, atol=2e-12
    ):
        raise ValueError("probability must lie in the simplex")
    if radius < 0.0:
        raise ValueError("radius must be nonnegative")
    signed_values = values if maximize else -values
    order_low = np.argsort(signed_values, kind="stable")
    order_high = order_low[::-1]
    candidate = probability.copy()
    budget = min(float(radius), 2.0) / 2.0
    low_pointer = 0
    high_pointer = 0
    tolerance = 8.0 * np.finfo(float).eps
    while budget > tolerance:
        while (
            low_pointer < len(order_low)
            and candidate[order_low[low_pointer]] <= tolerance
        ):
            low_pointer += 1
        while (
            high_pointer < len(order_high)
            and candidate[order_high[high_pointer]] >= 1.0 - tolerance
        ):
            high_pointer += 1
        if (
            low_pointer >= len(order_low)
            or high_pointer >= len(order_high)
        ):
            break
        donor = int(order_low[low_pointer])
        receiver = int(order_high[high_pointer])
        if signed_values[receiver] <= signed_values[donor]:
            break
        moved = min(
            budget,
            candidate[donor],
            1.0 - candidate[receiver],
        )
        if moved <= tolerance:
            break
        candidate[donor] -= moved
        candidate[receiver] += moved
        budget -= moved
    return float(candidate @ values)


def robust_interval_certificate(
    *,
    reference: Array,
    eta: float,
    empirical: TabularEmpiricalModel,
    delta_confidence: float = 0.05,
) -> IntervalCertificate:
    """Construct the Section 4.3 action-centered locality certificate.

    No true reward, true transition, occupancy, optimal policy, or oracle value
    is accepted by this interface.
    """

    horizon, n_states, n_actions = _validate_empirical_shapes(
        reference, empirical
    )
    if eta <= 0.0:
        raise ValueError("eta must be positive")
    if not 0.0 < delta_confidence < 1.0:
        raise ValueError("delta_confidence must lie in (0,1)")
    q_hat, v_hat, pi_hat = empirical_soft_dp_tabular(
        reference, eta, empirical
    )
    # These are exactly the simultaneous rowwise logarithmic factors stated
    # in the appendix: one Hoeffding radius and one multinomial L1 radius.
    reward_confidence_log = float(
        np.log(
            4.0
            * horizon
            * n_states
            * n_actions
            / delta_confidence
        )
    )
    transition_confidence_log = float(
        n_states * np.log(2.0) + reward_confidence_log
    )
    confidence_log = transition_confidence_log
    supported = reference > 0.0
    observed = empirical.counts > 0
    certified_state_mask = np.all(observed | ~supported, axis=2)
    all_rows_observed = bool(np.all(observed | ~supported))
    min_count = int(empirical.counts[supported].min())

    counts = empirical.counts.astype(float)
    reward_radii = np.zeros_like(empirical.rewards, dtype=float)
    transition_radii = np.zeros_like(empirical.rewards, dtype=float)
    observed_supported = observed & supported
    reward_radii[observed_supported] = np.minimum(
        1.0,
        np.sqrt(
            reward_confidence_log
            / (2.0 * counts[observed_supported])
        ),
    )
    transition_radii[observed_supported] = np.minimum(
        2.0,
        np.sqrt(
            2.0
            * transition_confidence_log
            / counts[observed_supported]
        ),
    )
    reward_radii[supported & ~observed] = 1.0
    transition_radii[supported & ~observed] = 2.0
    reward_lower = np.maximum(
        0.0, empirical.rewards - reward_radii
    )
    reward_upper = np.minimum(
        1.0, empirical.rewards + reward_radii
    )
    q_lower = np.zeros_like(empirical.rewards, dtype=float)
    q_upper = np.zeros_like(empirical.rewards, dtype=float)
    v_lower = np.zeros((horizon + 1, n_states), dtype=float)
    v_upper = np.zeros((horizon + 1, n_states), dtype=float)
    uniform = np.full(n_states, 1.0 / n_states)
    transition_centers = np.where(
        observed[:, :, :, None],
        empirical.transitions,
        uniform[None, None, None, :],
    )
    for h in range(horizon - 1, -1, -1):
        for state in range(n_states):
            if not certified_state_mask[h, state]:
                q_upper[h, state, supported[h, state]] = horizon - h
                v_upper[h, state] = horizon - h
                continue
            for action in np.flatnonzero(supported[h, state]):
                probability = transition_centers[h, state, action]
                radius = transition_radii[h, state, action]
                q_lower[h, state, action] = (
                    reward_lower[h, state, action]
                    + l1_extreme_expectation(
                        probability,
                        v_lower[h + 1],
                        radius,
                        maximize=False,
                    )
                )
                q_upper[h, state, action] = (
                    reward_upper[h, state, action]
                    + l1_extreme_expectation(
                        probability,
                        v_upper[h + 1],
                        radius,
                        maximize=True,
                    )
                )
            lower_value, _ = _soft_value_and_policy(
                q_lower[h, state : state + 1],
                reference[h, state : state + 1],
                eta,
            )
            upper_value, _ = _soft_value_and_policy(
                q_upper[h, state : state + 1],
                reference[h, state : state + 1],
                eta,
            )
            v_lower[h, state] = lower_value[0]
            v_upper[h, state] = upper_value[0]

    error_lower = q_hat - q_upper
    error_upper = q_hat - q_lower
    widths = (
        np.where(supported, error_upper, -np.inf).max(axis=2)
        - np.where(supported, error_lower, np.inf).min(axis=2)
    )
    maxima = np.array(
        [
            widths[h, certified_state_mask[h]].max()
            if np.any(certified_state_mask[h])
            else np.inf
            for h in range(horizon)
        ],
        dtype=float,
    )
    locality = float(eta * maxima.sum())
    return IntervalCertificate(
        locality=locality,
        all_rows_observed=all_rows_observed,
        certified_state_mask=certified_state_mask,
        min_count=min_count,
        confidence_log=confidence_log,
        reward_confidence_log=reward_confidence_log,
        transition_confidence_log=transition_confidence_log,
        reward_radius_max=float(reward_radii[supported].max()),
        transition_radius_max=float(transition_radii[supported].max()),
        q_hat=q_hat,
        v_hat=v_hat,
        pi_hat=pi_hat,
        q_lower=q_lower,
        q_upper=q_upper,
        v_lower=v_lower,
        v_upper=v_upper,
        reward_radii=reward_radii,
        transition_radii=transition_radii,
        action_error_span_widths=widths,
        layer_span_maxima=maxima,
    )


def dense_true_transitions(mdp: SparseMDP) -> Array:
    """Materialize the simulator transition kernel for oracle-only audits."""

    dense = np.zeros(
        (
            mdp.horizon,
            mdp.n_states,
            mdp.n_actions,
            mdp.n_states,
        ),
        dtype=float,
    )
    for branch in range(mdp.branches):
        indices = mdp.successors[:, :, :, branch]
        np.put_along_axis(
            dense,
            indices[:, :, :, None],
            np.take_along_axis(
                dense, indices[:, :, :, None], axis=3
            )
            + mdp.probabilities[:, :, :, branch, None],
            axis=3,
        )
    return dense


def confidence_event_holds(
    mdp: SparseMDP,
    empirical: TabularEmpiricalModel,
    certificate: IntervalCertificate,
    *,
    tolerance: float = 2e-12,
) -> bool:
    """Oracle-only check of the row confidence event used by the proof."""

    reward_error = np.abs(empirical.rewards - mdp.rewards)
    transition_error = np.abs(
        empirical.transitions - dense_true_transitions(mdp)
    ).sum(axis=3)
    checked = (empirical.counts > 0) & (mdp.reference > 0.0)
    return bool(
        np.all(
            reward_error[checked]
            <= certificate.reward_radii[checked] + tolerance
        )
        and np.all(
            transition_error[checked]
            <= certificate.transition_radii[checked] + tolerance
        )
    )


def oracle_diagnostics(
    mdp: SparseMDP,
    certificate: IntervalCertificate,
    oracle: OracleStats | None = None,
) -> dict[str, float | bool]:
    """Oracle locality quantities; never used to build a certificate."""

    if oracle is None:
        oracle = compute_oracle_stats(mdp, include_gamma=False)
    error = certificate.q_hat - oracle.q_star
    true_locality = 0.0
    for h in range(mdp.horizon):
        reachable = oracle.state_occupancy_star[h] > 1e-14
        spans = error[h].max(axis=1) - error[h].min(axis=1)
        true_locality += mdp.eta * float(spans[reachable].max())
    interval_contains_q = bool(
        np.all(oracle.q_star >= certificate.q_lower - 2e-10)
        and np.all(oracle.q_star <= certificate.q_upper + 2e-10)
    )
    return {
        "true_locality": true_locality,
        "interval_contains_q": interval_contains_q,
        "locality_dominates": bool(
            true_locality <= certificate.locality + 2e-10
        ),
    }
