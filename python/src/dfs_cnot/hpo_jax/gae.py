from __future__ import annotations

import jax
import jax.numpy as jnp


def compute_gae(
    rewards: jax.Array, values: jax.Array, gamma: float, lam: float
) -> tuple[jax.Array, jax.Array]:
    next_values = jnp.append(values[1:], 0.0)
    deltas = rewards + gamma * next_values - values

    def backward(advantage, delta):
        advantage = delta + gamma * lam * advantage
        return advantage, advantage

    _, advantages = jax.lax.scan(backward, jnp.zeros((), dtype=values.dtype), deltas, reverse=True)
    return advantages, advantages + values
