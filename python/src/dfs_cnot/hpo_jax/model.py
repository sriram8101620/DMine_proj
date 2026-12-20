from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
from jax.nn.initializers import orthogonal

from . import N_PAIRS

HIDDEN = 512


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Mlp:
    weights: tuple[jax.Array, ...]
    biases: tuple[jax.Array, ...]

    @classmethod
    def new(
        cls, key: jax.Array, n_in: int, n_out: int, out_scale: float, hidden: int, out_bias: float = 0.0
    ) -> Mlp:
        sizes = [(n_in, hidden), (hidden, hidden), (hidden, n_out)]
        scales = (math.sqrt(2.0), math.sqrt(2.0), out_scale)
        return cls(
            weights=tuple(
                orthogonal(scale)(k, size, jnp.float64)
                for k, size, scale in zip(jax.random.split(key, 3), sizes, scales)
            ),
            biases=tuple(
                jnp.full(n, bias, dtype=jnp.float64) for (_, n), bias in zip(sizes, (0.0, 0.0, out_bias))
            ),
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        (w1, w2, w3), (b1, b2, b3) = self.weights, self.biases
        x = jnp.tanh(x @ w1 + b1)
        x = jnp.tanh(x @ w2 + b2)
        return x @ w3 + b3


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ActorCritic:
    discrete: Mlp
    continuous: Mlp
    value: Mlp

    @classmethod
    def new(cls, key: jax.Array, obs_len: int, hidden: int = HIDDEN) -> ActorCritic:
        k_discrete, k_continuous, k_value = jax.random.split(key, 3)
        return cls(
            discrete=Mlp.new(k_discrete, obs_len, N_PAIRS, 0.01, hidden),
            continuous=Mlp.new(k_continuous, obs_len + N_PAIRS, 1, 0.01, hidden, out_bias=0.5),
            value=Mlp.new(k_value, obs_len, 1, 1.0, hidden),
        )

    def pair_logits(self, obs: jax.Array) -> jax.Array:
        return self.discrete(obs)

    def power(self, obs: jax.Array, pair: jax.Array) -> jax.Array:
        one_hot = jax.nn.one_hot(pair, N_PAIRS, dtype=jnp.float64)
        return self.continuous(jnp.concatenate([obs, one_hot]))[0]

    def state_value(self, obs: jax.Array) -> jax.Array:
        return self.value(obs)[0]
