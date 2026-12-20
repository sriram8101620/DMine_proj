from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dfs_cnot.hpo_jax.env import EnvConfig
from dfs_cnot.hpo_jax.gae import compute_gae
from dfs_cnot.hpo_jax.loss import Batch, HpoConfig, evaluate, first_loss, ppo_loss
from dfs_cnot.hpo_jax.model import ActorCritic
from dfs_cnot.hpo_jax.observation import observation_len
from dfs_cnot.hpo_jax.rollout import rollout
from dfs_cnot.hpo_jax.update import TrainState, descend, update

SHORT = dataclasses.replace(EnvConfig.fong_wandzura(), max_pulses=3)


def model() -> ActorCritic:
    return ActorCritic.new(jax.random.key(0), observation_len(SHORT.max_pulses), hidden=16)


def dot(a, b) -> float:
    return sum(float((x * y).sum()) for x, y in zip(*map(jax.tree_util.tree_leaves, (a, b))))


def test_gae():
    rewards, values = jnp.array([0.0, 0.0, 1.0]), jnp.array([0.5, 0.4, 0.6])
    advantages, returns = compute_gae(rewards, values, gamma=0.9, lam=0.5)
    np.testing.assert_allclose(advantages, [0.004, 0.32, 0.4], atol=1e-12)
    np.testing.assert_allclose(returns, [0.504, 0.72, 1.0], atol=1e-12)


def test_continuous_gradient():
    m = model()
    w1, w2, w3 = m.discrete.weights
    m = dataclasses.replace(m, discrete=dataclasses.replace(m.discrete, weights=(w1, w2, 100.0 * w3)))
    play = jax.jit(jax.vmap(lambda c, k: rollout(dataclasses.replace(m, continuous=c), SHORT, k), (None, 0)))

    keys = jax.random.split(jax.random.key(1), 4000)
    sequences, first = np.unique(play(m.continuous, keys).pairs, axis=0, return_index=True)
    keys = keys[first]
    probs = jnp.exp(play(m.continuous, keys).log_probs.sum(axis=1))
    assert len(sequences) == 80 and abs(float(probs.sum()) - 1.0) < 1e-12

    def expected_fidelity(continuous) -> float:
        r = play(continuous, keys)
        np.testing.assert_array_equal(r.pairs, sequences)
        return float(jnp.exp(r.log_probs.sum(axis=1)) @ r.rewards[:, -1])

    rng, h = np.random.default_rng(0), 1e-5
    d = jax.tree_util.tree_map(lambda x: jnp.asarray(rng.normal(size=x.shape)), m.continuous)
    up, down = (jax.tree_util.tree_map(lambda w, x: w + s * x, m.continuous, d) for s in (h, -h))
    true_slope = (expected_fidelity(up) - expected_fidelity(down)) / (2 * h)

    def averaged_slope(cross_term: bool) -> float:
        cfg = HpoConfig(
            gae_lambda=1.0,
            pathwise_coeff=1.0,
            reward_scaling_pathwise=False,
            reward_scaling=False,
            normalize_advantages=False,
            cross_term=cross_term,
        )
        grad = jax.grad(first_loss, has_aux=True)
        grads = jax.jit(jax.vmap(lambda k: grad(m, SHORT, cfg, 0.0, k[None])[0].continuous))(keys)
        return -SHORT.max_pulses * dot(jax.tree_util.tree_map(lambda g: jnp.tensordot(probs, g, axes=1), grads), d)

    assert abs(averaged_slope(True) - true_slope) < 1e-6
    assert abs(averaged_slope(False) - true_slope) > 1e-3


def test_ppo_step():
    m, cfg = model(), HpoConfig()
    r = jax.vmap(rollout, in_axes=(None, None, 0))(m, SHORT, jax.random.split(jax.random.key(2), 64))
    batch = Batch.new(r, cfg)
    batch = dataclasses.replace(batch, advantages=jnp.where(batch.pairs == 2, 1.0, -1.0))
    grads, _ = jax.grad(ppo_loss, has_aux=True)(m, batch, cfg, 0.0)
    stepped = descend(TrainState.new(m, cfg), grads, ("discrete",), cfg).model
    gain = evaluate(stepped, batch)[0] - batch.old_log_probs
    assert gain[batch.advantages > 0].mean() > 0 > gain[batch.advantages < 0].mean()


@pytest.mark.parametrize("target_kl, n_epochs", [(0.0, 1.25), (float("inf"), 5.0)])
def test_kl_stop(target_kl, n_epochs):
    cfg = HpoConfig(n_circuits=8, target_kl=target_kl)
    _, _, stats = update(TrainState.new(model(), cfg), SHORT, cfg, 0.5, jax.random.key(3))
    assert float(stats.n_epochs) == n_epochs
    assert float(stats.approx_kl) > 0.0


def test_update_changes_all_networks():
    cfg = HpoConfig(n_circuits=8)
    before = TrainState.new(model(), cfg)
    after, played, stats = update(before, SHORT, cfg, 0.5, jax.random.key(4))
    assert played.rewards.shape == (8, 3)
    for name in ("discrete", "continuous", "value"):
        old, new = (jax.tree_util.tree_leaves(getattr(t.model, name)) for t in (before, after))
        assert all(jnp.isfinite(x).all() and (x != y).any() for x, y in zip(new, old)), name
    assert all(jnp.isfinite(x) for x in jax.tree_util.tree_leaves(stats))
