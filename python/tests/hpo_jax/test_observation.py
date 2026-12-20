from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import block_diag

from dfs_cnot.hpo_jax import N_PAIRS
from dfs_cnot.hpo_jax.action import ApplyGate, Gate
from dfs_cnot.hpo_jax.observation import flatten, observation_len, sector_blocks
from dfs_cnot.hpo_jax.operation import Coupling
from dfs_cnot.hpo_jax.reward import Target
from dfs_cnot.hpo_jax.state import LogicalQubit, State
from dfs_cnot.hpo_jax.transition import step

PULSES = [(0, 0.31), (2, -0.47), (4, 0.83), (1, 0.12), (3, -0.66), (0, 0.58)]


def circuit(pulses) -> State:
    state = State.initial((LogicalQubit(Coupling.S23, 1, -1), LogicalQubit(Coupling.S12, 1, -1)), 22)
    for pair, p in pulses:
        state = step(state, ApplyGate(Gate.new(pair, p)), Target.identity()).next
    return state


def test_identity_blocks():
    state = circuit([])
    for b in sector_blocks(state):
        assert np.abs(b - np.eye(len(b))).max() < 1e-12
    assert flatten(state).shape == (observation_len(22),) == (504,)


def test_blocks_unitary():
    for b in sector_blocks(circuit(PULSES)):
        assert np.abs(b.conj().T @ b - np.eye(len(b))).max() < 1e-12
        assert np.abs(b - np.eye(len(b))).max() > 1e-3


def test_flatten_tail():
    flat = np.asarray(flatten(circuit([(2, 0.5), (0, -0.25)])))
    tail = flat[-(N_PAIRS + (N_PAIRS + 1) * 22) :]
    mask, slots = tail[:N_PAIRS], tail[N_PAIRS:]
    np.testing.assert_array_equal(mask, [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(slots[:12], [0, 0, 1, 0, 0, 0.5, 1, 0, 0, 0, 0, -0.25])
    assert (slots[12:] == 0).all()


def test_blocks_rebuild_unitary():
    state = circuit(PULSES)
    b0, b1, b2, b3 = (np.asarray(b) for b in sector_blocks(state))
    v = state.basis()
    rebuilt = v @ block_diag(b0, np.kron(b1, np.eye(3)), np.kron(b2, np.eye(5)), b3) @ v.conj().T
    assert np.abs(rebuilt - state.unitary).max() < 1e-12


def test_flatten_grad_and_vmap():
    pairs = [pair for pair, _ in PULSES]
    powers = jnp.array([p for _, p in PULSES])

    def observe(powers):
        return flatten(circuit(zip(pairs, powers)))

    batch = jnp.stack([powers, 0.5 * powers, -powers])
    batched = jax.jit(jax.vmap(observe))(batch)
    assert np.abs(batched - jnp.stack([observe(p) for p in batch])).max() < 1e-12

    weights = np.random.default_rng(0).normal(size=observation_len(22))
    score = jax.jit(lambda powers: observe(powers) @ weights)
    slopes, h = jax.grad(score)(powers), 1e-6
    for k in range(len(PULSES)):
        up, down = score(powers.at[k].add(h)), score(powers.at[k].add(-h))
        assert abs(float(slopes[k]) - float(up - down) / (2 * h)) < 1e-6
