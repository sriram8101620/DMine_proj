from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dfs_cnot.hpo_jax import N_PAIRS
from dfs_cnot.hpo_jax.env import EnvConfig, reset
from dfs_cnot.hpo_jax.model import ActorCritic
from dfs_cnot.hpo_jax.observation import flatten, observation_len

OBS_LEN = observation_len(22)


def model() -> ActorCritic:
    return ActorCritic.new(jax.random.key(0), OBS_LEN, hidden=64)


def test_shapes():
    obs = jax.random.normal(jax.random.key(1), (8, OBS_LEN))
    pairs = jnp.arange(8) % N_PAIRS
    m = model()
    assert jax.vmap(m.pair_logits)(obs).shape == (8, N_PAIRS)
    assert jax.vmap(m.power)(obs, pairs).shape == (8,)
    assert jax.vmap(m.state_value)(obs).shape == (8,)


def test_gradients():
    obs = jax.random.normal(jax.random.key(1), (OBS_LEN,))

    def loss(m: ActorCritic) -> jax.Array:
        return m.pair_logits(obs).sum() + m.power(obs, 2) + m.state_value(obs)

    grads = jax.grad(loss)(model())
    for name in ("discrete", "continuous", "value"):
        for g in jax.tree_util.tree_leaves(getattr(grads, name)):
            assert jnp.isfinite(g).all() and (g != 0).any(), name


def test_power_depends_on_pair():
    obs = flatten(reset(EnvConfig.fong_wandzura()))
    powers = np.asarray(jax.vmap(model().power, in_axes=(None, 0))(obs, jnp.arange(N_PAIRS)))
    assert np.diff(np.sort(powers)).min() > 1e-6
