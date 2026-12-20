from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from .state import State


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Target:
    logical: jax.Array

    @classmethod
    def new(cls, logical) -> Target:
        logical = jnp.asarray(logical, dtype=jnp.complex128)
        if logical.shape != (4, 4):
            raise ValueError(f"logical target must be 4x4, got {logical.shape[0]}x{logical.shape[1]}")
        return cls(logical=logical)

    @classmethod
    def identity(cls) -> Target:
        return cls.new(jnp.eye(4))


def cnot() -> jax.Array:
    def swapped(k: int) -> int:
        return k ^ 1 if k >= 2 else k

    return jnp.array(
        [[1.0 if r == swapped(c) else 0.0 for c in range(4)] for r in range(4)], dtype=jnp.complex128
    )


CODE_COLUMNS = (0, 1, 2, 3, 7, 10, 13, 16)


def fidelity(state: State, target: Target) -> jax.Array:
    w = state.basis()[:, list(CODE_COLUMNS)]
    blocks = w.conj().T @ state.unitary @ w
    l = target.logical

    def overlap(o: int) -> jax.Array:
        return jnp.sum(l.conj() * blocks[o : o + 4, o : o + 4])

    return (jnp.abs(overlap(0)) + jnp.abs(overlap(4))) / 8.0
