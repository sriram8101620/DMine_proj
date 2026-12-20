from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from . import N_PAIRS, N_QUBITS
from .operation import embed_two_qubit_unitary, heisenberg_exchange, is_concrete


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Gate:
    pair: jax.Array
    p: jax.Array

    @classmethod
    def new(cls, pair, p) -> Gate:
        if is_concrete(pair) and not np.all((np.asarray(pair) >= 0) & (np.asarray(pair) < N_PAIRS)):
            raise ValueError(f"pair {pair} out of range for {N_QUBITS} qubits")
        if is_concrete(p) and not np.all(np.isfinite(np.asarray(p))):
            raise ValueError(f"power must be finite, got {p}")
        return cls(pair=jnp.asarray(pair, dtype=jnp.int32), p=wrap_power(jnp.asarray(p, dtype=jnp.float64)))

    def qubits(self) -> tuple[jax.Array, jax.Array]:
        return self.pair, self.pair + 1

    def unitary(self) -> jax.Array:
        i, j = self.qubits()
        return embed_two_qubit_unitary(heisenberg_exchange(), self.p, i, j, N_QUBITS)


def wrap_power(p: jax.Array) -> jax.Array:
    w = p - 2.0 * jnp.round(p / 2.0)
    return jnp.where(w <= -1.0, w + 2.0, w)


class Action:
    pass


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ApplyGate(Action):
    gate: Gate
