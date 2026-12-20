from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dfs_cnot.hpo_jax.action import ApplyGate, Gate
from dfs_cnot.hpo_jax.fw_target import fong_wandzura, fw_cnot_gates
from dfs_cnot.hpo_jax.operation import Coupling
from dfs_cnot.hpo_jax.reward import Target
from dfs_cnot.hpo_jax.state import LogicalQubit, State
from dfs_cnot.hpo_jax.transition import step


def initial(max_pulses: int = 22) -> State:
    return State.initial(
        (LogicalQubit(Coupling.S23, 1, 1), LogicalQubit(Coupling.S12, 1, -1)), max_pulses
    )


def test_apply_gate_order():
    g1, g2 = Gate.new(0, 0.3), Gate.new(1, -0.7)
    s1 = step(initial(), ApplyGate(g1), Target.identity())
    s2 = step(s1.next, ApplyGate(g2), Target.identity())
    assert not s1.done and not s2.done
    assert int(s2.next.n_pulses) == 2
    np.testing.assert_array_equal(s2.next.pairs, [0, 1] + [-1] * 20)
    np.testing.assert_array_equal(s2.next.powers, [float(g1.p), float(g2.p)] + [0.0] * 20)
    expected = g2.unitary() @ g1.unitary()
    wrong = g1.unitary() @ g2.unitary()
    assert np.abs(s2.next.unitary - expected).max() < 1e-12
    assert np.abs(expected - wrong).max() > 1e-3


def test_last_pulse_reward():
    state = initial(max_pulses=4)
    steps = []
    for pair, p in [(1, 0.5), (3, 0.7), (1, -0.5), (3, -0.7)]:
        steps.append(step(state, ApplyGate(Gate.new(pair, p)), Target.identity()))
        state = steps[-1].next
    assert [bool(t.done) for t in steps] == [False, False, False, True]
    assert [float(t.reward) for t in steps[:3]] == [0.0, 0.0, 0.0]
    assert abs(float(steps[3].reward) - 1.0) < 1e-12


def test_pulse_after_last():
    last = step(initial(max_pulses=1), ApplyGate(Gate.new(0, 0.5)), Target.identity())
    with pytest.raises(ValueError, match="already has its"):
        step(last.next, ApplyGate(Gate.new(1, 0.5)), Target.identity())


def test_repeat_pair():
    first = step(initial(), ApplyGate(Gate.new(2, 0.5)), Target.identity())
    with pytest.raises(ValueError, match="repeats the previous pulse"):
        step(first.next, ApplyGate(Gate.new(2, -0.3)), Target.identity())


def test_mask_last_pair():
    first = step(initial(), ApplyGate(Gate.new(2, 0.5)), Target.identity())
    np.testing.assert_array_equal(initial().allowed_pairs(), [True] * 5)
    np.testing.assert_array_equal(first.next.allowed_pairs(), [True, True, False, True, True])


def test_pair_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        step(initial(), ApplyGate(Gate.new(5, 0.5)), Target.identity())


def test_reward_gradient():
    gates = fw_cnot_gates()
    pairs = jnp.stack([g.pair for g in gates])
    powers = jnp.stack([g.p for g in gates]) + 0.1 * np.random.default_rng(0).normal(size=22)
    target = fong_wandzura()

    @jax.jit
    def episode_reward(powers):
        state, total = initial(), 0.0
        for k in range(22):
            t = step(state, ApplyGate(Gate.new(pairs[k], powers[k])), target)
            state, total = t.next, total + t.reward
        return total

    k, h = 5, 1e-6
    slope = float(jax.grad(episode_reward)(powers)[k])
    up, down = episode_reward(powers.at[k].add(h)), episode_reward(powers.at[k].add(-h))
    assert abs(slope) > 1e-3
    assert abs(slope - float(up - down) / (2 * h)) < 1e-7
