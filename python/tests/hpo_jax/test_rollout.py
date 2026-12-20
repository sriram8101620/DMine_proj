from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from dfs_cnot.hpo_jax import N_PAIRS
from dfs_cnot.hpo_jax.action import ApplyGate, Gate
from dfs_cnot.hpo_jax.env import EnvConfig, reset
from dfs_cnot.hpo_jax.model import ActorCritic
from dfs_cnot.hpo_jax.observation import flatten, observation_len
from dfs_cnot.hpo_jax.rollout import act, act_greedy, greedy_episode, rollout
from dfs_cnot.hpo_jax.transition import step

CONFIG = EnvConfig.fong_wandzura()


def model() -> ActorCritic:
    return ActorCritic.new(jax.random.key(0), observation_len(CONFIG.max_pulses), hidden=32)


def only_pair(k: int) -> jax.Array:
    return jnp.arange(N_PAIRS) == k


def test_act_respects_mask():
    obs, keys = flatten(reset(CONFIG)), jax.random.split(jax.random.key(0), 200)
    s = jax.vmap(lambda key: act(model(), obs, only_pair(2), key))(keys)
    assert (s.pair == 2).all()
    assert np.abs(s.log_prob).max() < 1e-6
    assert jnp.isfinite(s.power).all() and jnp.isfinite(s.value).all()


def test_rollout_records():
    n = 8
    keys = jax.random.split(jax.random.key(1), n)
    r = jax.jit(jax.vmap(rollout, in_axes=(None, None, 0)))(model(), CONFIG, keys)
    assert r.obs.shape == (n, 22, observation_len(22))
    assert r.masks.shape == (n, 22, N_PAIRS)
    for x in (r.pairs, r.powers, r.log_probs, r.values, r.rewards):
        assert x.shape == (n, 22)
    assert np.take_along_axis(np.asarray(r.masks), np.asarray(r.pairs)[..., None], axis=-1).all()
    assert r.masks[:, 0].all()
    np.testing.assert_array_equal(~r.masks[:, 1:], jax.nn.one_hot(r.pairs[:, :-1], N_PAIRS, dtype=bool))
    assert (r.rewards[:, :-1] == 0).all()
    assert ((r.rewards[:, -1] >= 0) & (r.rewards[:, -1] <= 1)).all()
    assert (r.log_probs <= 0).all() and jnp.isfinite(r.values).all()
    assert (r.final.n_pulses == 22).all()
    np.testing.assert_array_equal(r.final.pairs, r.pairs)
    np.testing.assert_array_equal(r.final.powers, r.powers)
    assert len(np.unique(r.pairs, axis=0)) == n


def test_greedy_respects_mask():
    pair, power = act_greedy(model(), flatten(reset(CONFIG)), only_pair(3))
    assert int(pair) == 3
    assert jnp.isfinite(power)


def test_greedy_episode_deterministic():
    first, second = greedy_episode(model(), CONFIG), greedy_episode(model(), CONFIG)
    assert bool(first.done) and int(first.next.n_pulses) == 22
    assert (first.next.pairs[1:] != first.next.pairs[:-1]).all()
    assert 0.0 <= float(first.reward) <= 1.0
    jax.tree_util.tree_map(np.testing.assert_array_equal, first, second)


def test_replay_fidelity():
    r = rollout(model(), CONFIG, jax.random.key(2))
    state = reset(CONFIG)
    for pair, p in zip(r.pairs, r.powers):
        t = step(state, ApplyGate(Gate.new(pair, p)), CONFIG.target)
        state = t.next
    assert bool(t.done)
    assert abs(float(t.reward) - float(r.rewards[-1])) < 1e-12


def test_fidelity_gradient():
    m, key = model(), jax.random.key(3)

    @jax.jit
    def play(continuous):
        r = rollout(dataclasses.replace(m, continuous=continuous), CONFIG, key)
        return r.rewards[-1], r.pairs

    leaves, tree = jax.tree_util.tree_flatten(m.continuous)
    rng = np.random.default_rng(0)
    d = tree.unflatten([jnp.asarray(rng.normal(size=x.shape)) for x in leaves])
    grads, pairs = jax.grad(play, has_aux=True)(m.continuous)
    slope = sum(float((g * x).sum()) for g, x in zip(*map(jax.tree_util.tree_leaves, (grads, d))))

    h = 1e-6
    shifted = [jax.tree_util.tree_map(lambda w, x: w + s * h * x, m.continuous, d) for s in (1, -1)]
    (up, up_pairs), (down, down_pairs) = map(play, shifted)
    np.testing.assert_array_equal(up_pairs, pairs)
    np.testing.assert_array_equal(down_pairs, pairs)
    assert abs(slope) > 1e-3
    assert abs(slope - float(up - down) / (2 * h)) < 1e-6 * max(1.0, abs(slope))
