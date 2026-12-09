"""Numerical core shared by Experiments 1--3.

The learner samples trajectories, forms a plug-in reward/transition model,
and solves the KL-regularized Bellman recursion.  Functions containing the
word ``oracle`` use the true synthetic MDP only to evaluate the theoretical
constant and are never inputs to the learning algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class SparseMDP:
    rewards: Array
    successors: Array
    probabilities: Array
    initial: Array
    reference: Array
    behavior: Array
    eta: float
    name: str
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        rewards = np.asarray(self.rewards, dtype=float)
        successors = np.asarray(self.successors)
        probabilities = np.asarray(self.probabilities, dtype=float)
        initial = np.asarray(self.initial, dtype=float)
        reference = np.asarray(self.reference, dtype=float)
        behavior = np.asarray(self.behavior, dtype=float)
        if rewards.ndim != 3:
            raise ValueError("rewards must have shape (H,S,A)")
        horizon, n_states, n_actions = rewards.shape
        if successors.ndim != 4 or successors.shape[:3] != rewards.shape:
            raise ValueError("successors must have shape (H,S,A,D)")
        if probabilities.shape != successors.shape:
            raise ValueError("probabilities must match successors")
        if initial.shape != (n_states,):
            raise ValueError("invalid initial distribution")
        if reference.shape != rewards.shape or behavior.shape != rewards.shape:
            raise ValueError("policies must have shape (H,S,A)")
        if np.any((rewards < 0.0) | (rewards > 1.0)):
            raise ValueError("reward means must lie in [0,1]")
        if np.any((successors < 0) | (successors >= n_states)):
            raise ValueError("successor index is out of range")
        if np.any(probabilities < 0.0):
            raise ValueError("transition probabilities must be nonnegative")
        if not np.allclose(
            probabilities.sum(axis=3), 1.0, atol=2e-12
        ):
            raise ValueError("transition rows must sum to one")
        if np.any(reference <= 0.0) or np.any(behavior <= 0.0):
            raise ValueError("reference and behavior policies need full support")
        if not np.allclose(reference.sum(axis=2), 1.0, atol=2e-12):
            raise ValueError("reference policy rows must sum to one")
        if not np.allclose(behavior.sum(axis=2), 1.0, atol=2e-12):
            raise ValueError("behavior policy rows must sum to one")
        if np.any(initial < 0.0) or not np.isclose(initial.sum(), 1.0):
            raise ValueError("initial must be a probability distribution")
        if self.eta <= 0.0:
            raise ValueError("eta must be positive")

    @property
    def horizon(self) -> int:
        return int(self.rewards.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.rewards.shape[1])

    @property
    def n_actions(self) -> int:
        return int(self.rewards.shape[2])

    @property
    def branches(self) -> int:
        return int(self.successors.shape[3])

    def with_eta(self, eta: float) -> "SparseMDP":
        return replace(self, eta=float(eta))


@dataclass(frozen=True)
class EmpiricalModel:
    rewards: Array
    branch_probabilities: Array
    counts: Array


@dataclass(frozen=True)
class OracleStats:
    q_star: Array
    v_star: Array
    pi_star: Array
    state_occupancy_star: Array
    state_occupancy_behavior: Array
    row_occupancy_behavior: Array
    sigma2: Array
    gamma: float
    gamma_mdp: float
    kappa_vis: float
    c_row: float


def sparse_expectation(
    successors: Array, probabilities: Array, values: Array
) -> Array:
    return np.sum(probabilities * values[successors], axis=-1)


def soft_dp(mdp: SparseMDP) -> tuple[Array, Array, Array]:
    """Solve the exact KL-regularized Bellman equations in the true MDP."""
    values = np.zeros((mdp.horizon + 1, mdp.n_states), dtype=float)
    q_values = np.zeros_like(mdp.rewards, dtype=float)
    policies = np.zeros_like(mdp.rewards, dtype=float)
    for h in range(mdp.horizon - 1, -1, -1):
        continuation = sparse_expectation(
            mdp.successors[h], mdp.probabilities[h], values[h + 1]
        )
        q_values[h] = mdp.rewards[h] + continuation
        logits = mdp.eta * q_values[h]
        maximum = logits.max(axis=1, keepdims=True)
        weights = mdp.reference[h] * np.exp(logits - maximum)
        normalizer = weights.sum(axis=1, keepdims=True)
        policies[h] = weights / normalizer
        values[h] = (
            maximum[:, 0] + np.log(normalizer[:, 0])
        ) / mdp.eta
    return q_values, values, policies


def empirical_soft_dp(
    mdp: SparseMDP, empirical: EmpiricalModel
) -> tuple[Array, Array, Array]:
    """Solve the same Bellman equations in the empirical plug-in model."""
    values = np.zeros((mdp.horizon + 1, mdp.n_states), dtype=float)
    q_values = np.zeros_like(mdp.rewards, dtype=float)
    policies = np.zeros_like(mdp.rewards, dtype=float)
    observed = empirical.counts > 0
    for h in range(mdp.horizon - 1, -1, -1):
        continuation = sparse_expectation(
            mdp.successors[h],
            empirical.branch_probabilities[h],
            values[h + 1],
        )
        continuation = np.where(
            observed[h], continuation, values[h + 1].mean()
        )
        q_values[h] = empirical.rewards[h] + continuation
        logits = mdp.eta * q_values[h]
        maximum = logits.max(axis=1, keepdims=True)
        weights = mdp.reference[h] * np.exp(logits - maximum)
        normalizer = weights.sum(axis=1, keepdims=True)
        policies[h] = weights / normalizer
        values[h] = (
            maximum[:, 0] + np.log(normalizer[:, 0])
        ) / mdp.eta
    return q_values, values, policies


def state_occupancy(mdp: SparseMDP, policy: Array) -> Array:
    """Return state occupancies under a policy and the true transitions."""
    occupancy = np.zeros((mdp.horizon, mdp.n_states), dtype=float)
    occupancy[0] = mdp.initial
    for h in range(mdp.horizon - 1):
        mass = (
            occupancy[h, :, None, None]
            * policy[h, :, :, None]
            * mdp.probabilities[h]
        )
        occupancy[h + 1] = np.bincount(
            mdp.successors[h].reshape(-1),
            weights=mass.reshape(-1),
            minlength=mdp.n_states,
        )
    return occupancy


def policy_value(
    mdp: SparseMDP, policy: Array
) -> tuple[float, Array]:
    """Evaluate the KL-regularized value of a fixed policy."""
    values = np.zeros((mdp.horizon + 1, mdp.n_states), dtype=float)
    for h in range(mdp.horizon - 1, -1, -1):
        continuation = sparse_expectation(
            mdp.successors[h],
            mdp.probabilities[h],
            values[h + 1],
        )
        log_ratio = np.log(policy[h]) - np.log(mdp.reference[h])
        values[h] = np.sum(
            policy[h]
            * (mdp.rewards[h] + continuation - log_ratio / mdp.eta),
            axis=1,
        )
    return float(mdp.initial @ values[0]), values


def _categorical_kl(probability: Array, reference: Array) -> Array:
    relative = (probability - reference) / reference
    small = np.abs(relative) < 1e-4
    generator = np.empty_like(relative)
    u = relative[small]
    generator[small] = u**2 * (
        0.5
        + u
        * (
            -1.0 / 6.0
            + u
            * (
                1.0 / 12.0
                + u
                * (
                    -1.0 / 20.0
                    + u
                    * (
                        1.0 / 30.0
                        + u * (-1.0 / 42.0 + u / 56.0)
                    )
                )
            )
        )
    )
    u = relative[~small]
    generator[~small] = (1.0 + u) * np.log1p(u) - u
    return np.sum(reference * generator, axis=-1)


def _dense_policy_transition(
    successors: Array, probabilities: Array, policy: Array, n_states: int
) -> Array:
    n_actions = policy.shape[1]
    dense = np.zeros((n_states, n_states), dtype=float)
    rows = np.repeat(np.arange(n_states), n_actions)
    for branch in range(successors.shape[2]):
        np.add.at(
            dense,
            (rows, successors[:, :, branch].reshape(-1)),
            (policy * probabilities[:, :, branch]).reshape(-1),
        )
    return dense


def _row_quadratic(
    covariance: Array, successors: Array, probabilities: Array
) -> Array:
    result = np.zeros(successors.shape[:2], dtype=float)
    for left in range(successors.shape[2]):
        left_prob = probabilities[:, :, left]
        left_state = successors[:, :, left]
        for right in range(successors.shape[2]):
            result += (
                left_prob
                * probabilities[:, :, right]
                * covariance[
                    left_state, successors[:, :, right]
                ]
            )
    return result


def _gamma_from_variances(
    mdp: SparseMDP,
    pi_star: Array,
    state_occupancy_star: Array,
    variances: Array,
) -> float:
    covariance = np.zeros(
        (mdp.n_states, mdp.n_states), dtype=float
    )
    total = 0.0
    for h in range(mdp.horizon - 1, -1, -1):
        row_quadratic = _row_quadratic(
            covariance, mdp.successors[h], mdp.probabilities[h]
        )
        policy_transition = _dense_policy_transition(
            mdp.successors[h],
            mdp.probabilities[h],
            pi_star[h],
            mdp.n_states,
        )
        propagated = policy_transition @ covariance
        mean_quadratic = np.einsum(
            "ij,ij->i", propagated, policy_transition
        )
        first = np.sum(
            pi_star[h] * (variances[h] + row_quadratic), axis=1
        )
        noise_mean = np.sum(
            pi_star[h] ** 2 * variances[h], axis=1
        )
        total += float(
            state_occupancy_star[h]
            @ (first - noise_mean - mean_quadratic)
        )
        covariance = (
            np.diag(noise_mean)
            + propagated @ policy_transition.T
        )
        covariance = 0.5 * (covariance + covariance.T)
    return max(0.0, total)


def compute_oracle_stats(
    mdp: SparseMDP, *, include_gamma: bool = True
) -> OracleStats:
    """Compute true-policy diagnostics, including the exact Gamma constant."""
    q_star, v_star, pi_star = soft_dp(mdp)
    nu_star = state_occupancy(mdp, pi_star)
    nu_behavior = state_occupancy(mdp, mdp.behavior)
    mu = nu_behavior[:, :, None] * mdp.behavior
    if np.any(mu <= 0.0):
        raise ValueError("behavior coverage fails")
    c_row = float(np.max(1.0 / mu))
    sigma2 = np.zeros_like(mdp.rewards, dtype=float)
    gamma = np.nan
    gamma_mdp = np.nan
    kappa_vis = np.nan
    if include_gamma:
        for h in range(mdp.horizon):
            next_values = v_star[h + 1]
            first = sparse_expectation(
                mdp.successors[h], mdp.probabilities[h], next_values
            )
            second = sparse_expectation(
                mdp.successors[h],
                mdp.probabilities[h],
                next_values**2,
            )
            transition_variance = np.maximum(
                0.0, second - first**2
            )
            reward_variance = (
                mdp.rewards[h] * (1.0 - mdp.rewards[h])
            )
            sigma2[h] = transition_variance + reward_variance
        gamma = _gamma_from_variances(
            mdp, pi_star, nu_star, sigma2 / mu
        )
        gamma_mdp = _gamma_from_variances(
            mdp, pi_star, nu_star, sigma2
        )
        kappa_vis = gamma_mdp / mdp.horizon
        if gamma_mdp > mdp.horizon**2 + 2e-7:
            raise AssertionError(
                "Gamma_MDP exceeds the proved H^2 envelope"
            )
        if gamma > c_row * gamma_mdp + 2e-7:
            raise AssertionError("Gamma exceeds the coverage envelope")
    return OracleStats(
        q_star=q_star,
        v_star=v_star,
        pi_star=pi_star,
        state_occupancy_star=nu_star,
        state_occupancy_behavior=nu_behavior,
        row_occupancy_behavior=mu,
        sigma2=sigma2,
        gamma=gamma,
        gamma_mdp=gamma_mdp,
        kappa_vis=kappa_vis,
        c_row=c_row,
    )


def _sample_rows(
    rng: np.random.Generator, probabilities: Array
) -> Array:
    cumulative = np.cumsum(probabilities, axis=1)
    draws = rng.random(probabilities.shape[0])
    return np.sum(draws[:, None] > cumulative, axis=1).astype(
        np.int64
    )


def sample_empirical_model(
    mdp: SparseMDP,
    n: int,
    rng: np.random.Generator,
    *,
    batch_size: int = 50_000,
) -> EmpiricalModel:
    """Sample ``n`` offline trajectories and estimate every observed row."""
    if n <= 0:
        raise ValueError("n must be positive")
    counts = np.zeros_like(mdp.rewards, dtype=np.int64)
    reward_sums = np.zeros_like(mdp.rewards, dtype=float)
    branch_counts = np.zeros_like(mdp.probabilities, dtype=np.int64)
    remaining = int(n)
    while remaining > 0:
        batch = min(remaining, batch_size)
        if np.allclose(mdp.initial, 1.0 / mdp.n_states):
            states = rng.integers(mdp.n_states, size=batch)
        else:
            states = _sample_rows(
                rng,
                np.repeat(mdp.initial[None, :], batch, axis=0),
            )
        for h in range(mdp.horizon):
            action_probabilities = mdp.behavior[h, states]
            if np.allclose(
                mdp.behavior[h], 1.0 / mdp.n_actions
            ):
                actions = rng.integers(mdp.n_actions, size=batch)
            else:
                actions = _sample_rows(rng, action_probabilities)
            rows = states * mdp.n_actions + actions
            rewards = (
                rng.random(batch) < mdp.rewards[h, states, actions]
            )
            selected_probabilities = mdp.probabilities[
                h, states, actions
            ]
            branches = _sample_rows(rng, selected_probabilities)
            counts[h] += np.bincount(
                rows,
                minlength=mdp.n_states * mdp.n_actions,
            ).reshape(mdp.n_states, mdp.n_actions)
            reward_sums[h] += np.bincount(
                rows,
                weights=rewards,
                minlength=mdp.n_states * mdp.n_actions,
            ).reshape(mdp.n_states, mdp.n_actions)
            branch_counts[h] += np.bincount(
                rows * mdp.branches + branches,
                minlength=(
                    mdp.n_states
                    * mdp.n_actions
                    * mdp.branches
                ),
            ).reshape(
                mdp.n_states, mdp.n_actions, mdp.branches
            )
            states = mdp.successors[h, states, actions, branches]
        remaining -= batch
    rewards_hat = np.zeros_like(mdp.rewards, dtype=float)
    branch_probabilities = np.zeros_like(
        mdp.probabilities, dtype=float
    )
    observed = counts > 0
    rewards_hat[observed] = reward_sums[observed] / counts[observed]
    branch_probabilities[observed] = (
        branch_counts[observed] / counts[observed][:, None]
    )
    return EmpiricalModel(
        rewards=rewards_hat,
        branch_probabilities=branch_probabilities,
        counts=counts,
    )


def evaluate_empirical_model(
    mdp: SparseMDP,
    empirical: EmpiricalModel,
    oracle: OracleStats | None = None,
    *,
    n: int | None = None,
) -> dict[str, float | int | bool]:
    """Evaluate loss and theory diagnostics; oracle values are audit-only."""
    if oracle is None:
        oracle = compute_oracle_stats(mdp)
    q_hat, _, pi_hat = empirical_soft_dp(mdp, empirical)
    learned_value, _ = policy_value(mdp, pi_hat)
    optimal_value, _ = policy_value(mdp, oracle.pi_star)
    value_loss = max(0.0, optimal_value - learned_value)
    d_hat = state_occupancy(mdp, pi_hat)
    kl_loss = 0.0
    for h in range(mdp.horizon):
        state_kl = _categorical_kl(
            pi_hat[h], oracle.pi_star[h]
        )
        kl_loss += float(d_hat[h] @ state_kl) / mdp.eta
    value_identity_checked = mdp.eta >= 1e-5
    if value_identity_checked and not np.isclose(
        value_loss, kl_loss, rtol=3e-8, atol=3e-10
    ):
        raise AssertionError("regularized performance identity failed")
    error = q_hat - oracle.q_star
    centered_q_error = 0.0
    true_locality = 0.0
    for h in range(mdp.horizon):
        action_mean = np.sum(
            oracle.pi_star[h] * error[h], axis=1
        )
        action_variance = np.sum(
            oracle.pi_star[h]
            * (error[h] - action_mean[:, None]) ** 2,
            axis=1,
        )
        centered_q_error += float(
            oracle.state_occupancy_star[h] @ action_variance
        )
        reachable = oracle.state_occupancy_star[h] > 1e-14
        spans = error[h].max(axis=1) - error[h].min(axis=1)
        true_locality += mdp.eta * float(
            np.max(spans[reachable])
        )
    all_rows_observed = bool(np.all(empirical.counts > 0))
    scaled_ratio = np.nan
    if n is not None and np.isfinite(oracle.gamma) and oracle.gamma > 1e-18:
        scaled_ratio = (
            2.0 * n
            * kl_loss
            / (mdp.eta * oracle.gamma)
        )
    return {
        "loss": max(0.0, kl_loss),
        "value_loss": value_loss,
        "value_identity_checked": value_identity_checked,
        "optimal_value": optimal_value,
        "learned_value": learned_value,
        "centered_q_error_sq": centered_q_error,
        "true_locality": true_locality,
        "all_rows_observed": all_rows_observed,
        "min_count": int(empirical.counts.min()),
        "scaled_ratio": float(scaled_ratio),
    }
