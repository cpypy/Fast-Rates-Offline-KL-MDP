"""Synthetic MDPs used by the four experiments.

``make_sparse_base`` and ``materialize_sparse_mdp`` implement the random
sparse family used in Experiments 1, 2, and 4.  Experiment 3 uses
``make_block_persistence_mdp`` so that the length of a persistent block can
be controlled directly.  No pilot or superseded environment is included in
the submission package.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import SparseMDP


Array = np.ndarray


@dataclass(frozen=True)
class SparseBase:
    rewards: Array
    base_successors: Array
    base_weights: Array
    initial: Array
    reference: Array
    behavior: Array
    seed: int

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
    def degree(self) -> int:
        return int(self.base_successors.shape[3])


def make_sparse_base(
    *,
    seed: int,
    horizon: int,
    n_states: int,
    n_actions: int,
    degree: int,
    reward_scale: float = 0.15,
) -> SparseBase:
    """Draw one random sparse environment shared across sample sizes."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if n_states < 2:
        raise ValueError("n_states must be at least two")
    if n_actions < 2:
        raise ValueError("n_actions must be at least two")
    if not 1 <= degree < n_states:
        raise ValueError("degree must lie in [1,n_states)")
    rng = np.random.default_rng(seed)
    rewards = np.empty(
        (horizon, n_states, n_actions), dtype=float
    )
    for h in range(horizon):
        noise = rng.standard_normal((n_states, n_actions))
        noise -= noise.mean()
        noise /= max(noise.std(), 1e-12)
        rewards[h] = np.clip(
            0.5 + reward_scale * noise, 0.1, 0.9
        )

    successors = np.empty(
        (horizon, n_states, n_actions, degree),
        dtype=np.int32,
    )
    weights = np.empty(
        (horizon, n_actions, degree), dtype=float
    )
    state_index = np.arange(n_states)
    for h in range(horizon):
        for action in range(n_actions):
            ordering = rng.permutation(n_states)
            inverse = np.empty(n_states, dtype=np.int32)
            inverse[ordering] = state_index
            offsets = rng.choice(
                np.arange(1, n_states), size=degree, replace=False
            )
            positions = (
                inverse[:, None] + offsets[None, :]
            ) % n_states
            successors[h, :, action] = ordering[positions]
            weights[h, action] = rng.dirichlet(
                np.full(degree, 1.5)
            )

    uniform_states = np.full(n_states, 1.0 / n_states)
    uniform_actions = np.full(
        (horizon, n_states, n_actions), 1.0 / n_actions
    )
    return SparseBase(
        rewards=rewards,
        base_successors=successors,
        base_weights=weights,
        initial=uniform_states,
        reference=uniform_actions,
        behavior=uniform_actions.copy(),
        seed=int(seed),
    )


def materialize_sparse_mdp(
    base: SparseBase,
    *,
    horizon: int,
    eta: float,
    alpha: float = 0.0,
    name: str | None = None,
) -> SparseMDP:
    """Turn a random base into the finite-horizon MDP used by the learner."""
    if not 1 <= horizon <= base.horizon:
        raise ValueError("invalid truncated horizon")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0,1)")
    n_states = base.n_states
    n_actions = base.n_actions
    degree = base.degree
    successors = np.empty(
        (horizon, n_states, n_actions, degree + 1),
        dtype=np.int32,
    )
    probabilities = np.empty_like(successors, dtype=float)
    successors[:, :, :, 0] = np.arange(n_states)[
        None, :, None
    ]
    probabilities[:, :, :, 0] = alpha
    successors[:, :, :, 1:] = base.base_successors[:horizon]
    probabilities[:, :, :, 1:] = (
        (1.0 - alpha)
        * base.base_weights[:horizon, None, :, :]
    )
    label = name or (
        f"sparse_seed{base.seed}_H{horizon}_"
        f"S{n_states}_A{n_actions}_d{degree}_a{alpha:g}"
    )
    return SparseMDP(
        rewards=base.rewards[:horizon].copy(),
        successors=successors,
        probabilities=probabilities,
        initial=base.initial.copy(),
        reference=base.reference[:horizon].copy(),
        behavior=base.behavior[:horizon].copy(),
        eta=float(eta),
        name=label,
        metadata={
            "family": "random_sparse",
            "environment_seed": base.seed,
            "degree": degree,
            "alpha": float(alpha),
        },
    )


def _balanced_targets(
    rng: np.random.Generator,
    targets: Array,
    n_sources: int,
    branches: int,
) -> Array:
    slots = n_sources * branches
    if slots % len(targets) != 0:
        raise ValueError("target set does not divide transition slots")
    values = np.tile(targets, slots // len(targets))
    rng.shuffle(values)
    return values.reshape(n_sources, branches)


def make_block_persistence_mdp(
    *,
    seed: int,
    horizon: int,
    n_states: int,
    n_actions: int,
    eta: float,
    persistence_steps: int,
    decision_signal: float = 0.15,
    name: str | None = None,
) -> SparseMDP:
    """Build the branch-hold-reset MDP used only in Experiment 3.

    A decision layer sends probability mass to a high- or low-reward block.
    The block is then held for ``persistence_steps`` layers before a reset.
    Varying that length produces the horizon scalings tested in the paper.
    """
    if horizon < 2:
        raise ValueError("horizon must be at least two")
    if n_states < 4 or n_states % 2 != 0:
        raise ValueError("n_states must be even and at least four")
    if n_actions < 2:
        raise ValueError("n_actions must be at least two")
    if not 1 <= persistence_steps < horizon:
        raise ValueError("persistence_steps must lie in [1,H)")
    if not 0.0 < decision_signal < 0.5:
        raise ValueError("decision_signal must lie in (0,1/2)")

    rng = np.random.default_rng(seed)
    half = n_states // 2
    low_states = np.arange(half, dtype=np.int32)
    high_states = np.arange(half, n_states, dtype=np.int32)
    all_states = np.arange(n_states, dtype=np.int32)
    branches = 2

    rewards = np.zeros(
        (horizon, n_states, n_actions), dtype=float
    )
    successors = np.zeros(
        (horizon, n_states, n_actions, branches), dtype=np.int32
    )
    probabilities = np.zeros_like(successors, dtype=float)
    decision_layers: list[int] = []
    reset_layers: list[int] = []

    start = 0
    while start < horizon:
        decision_layers.append(start)
        scores = np.linspace(-1.0, 1.0, n_actions)
        scores = scores[rng.permutation(n_actions)]
        for action, score in enumerate(scores):
            high_map = _balanced_targets(
                rng, high_states, n_states, 1
            )[:, 0]
            low_map = _balanced_targets(
                rng, low_states, n_states, 1
            )[:, 0]
            successors[start, :, action, 0] = high_map
            successors[start, :, action, 1] = low_map
            high_probability = 0.5 + decision_signal * score
            probabilities[start, :, action, 0] = high_probability
            probabilities[start, :, action, 1] = 1.0 - high_probability

        holds = min(persistence_steps, horizon - start - 1)
        next_start = start + holds + 1
        for offset in range(1, holds + 1):
            layer = start + offset
            rewards[layer, high_states, :] = 1.0
            is_reset = offset == holds and next_start < horizon
            if is_reset:
                reset_layers.append(layer)
                low_reset = _balanced_targets(
                    rng, all_states, half, branches
                )
                high_reset = _balanced_targets(
                    rng, all_states, half, branches
                )
                reset_map = np.vstack([low_reset, high_reset])
                successors[layer] = reset_map[:, None, :]
                probabilities[layer, :, :, :] = 0.5
            else:
                low_map = rng.permutation(low_states)
                high_map = rng.permutation(high_states)
                hold_map = np.concatenate([low_map, high_map])
                successors[layer, :, :, 0] = hold_map[:, None]
                successors[layer, :, :, 1] = hold_map[:, None]
                probabilities[layer, :, :, 0] = 1.0
        start = next_start

    uniform_states = np.full(n_states, 1.0 / n_states)
    uniform_actions = np.full(
        (horizon, n_states, n_actions), 1.0 / n_actions
    )
    label = name or (
        f"block_persistence_seed{seed}_H{horizon}_"
        f"S{n_states}_A{n_actions}_m{persistence_steps}"
    )
    return SparseMDP(
        rewards=rewards,
        successors=successors,
        probabilities=probabilities,
        initial=uniform_states,
        reference=uniform_actions,
        behavior=uniform_actions.copy(),
        eta=float(eta),
        name=label,
        metadata={
            "family": "block_persistence",
            "environment_seed": int(seed),
            "persistence_steps": int(persistence_steps),
            "decision_signal": float(decision_signal),
            "decision_layers": tuple(decision_layers),
            "reset_layers": tuple(reset_layers),
        },
    )


def dense_arrays(mdp: SparseMDP) -> tuple[Array, Array]:
    transitions = np.zeros(
        (
            mdp.horizon,
            mdp.n_states,
            mdp.n_actions,
            mdp.n_states,
        ),
        dtype=float,
    )
    for branch in range(mdp.branches):
        rows_h = np.arange(mdp.horizon)[:, None, None]
        rows_s = np.arange(mdp.n_states)[None, :, None]
        rows_a = np.arange(mdp.n_actions)[None, None, :]
        np.add.at(
            transitions,
            (
                rows_h,
                rows_s,
                rows_a,
                mdp.successors[:, :, :, branch],
            ),
            mdp.probabilities[:, :, :, branch],
        )
    return mdp.rewards.copy(), transitions

