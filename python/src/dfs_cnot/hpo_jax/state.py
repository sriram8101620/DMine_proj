from __future__ import annotations

import dataclasses
from collections.abc import Iterable

import jax
import jax.numpy as jnp
import numpy as np

from . import DIM, N_PAIRS
from .operation import Coupling, angular_momentum_basis


@dataclasses.dataclass(frozen=True)
class LogicalQubit:
    coupling: Coupling
    s_tot: int
    s_z: int

    def __post_init__(self) -> None:
        if self.s_tot not in (1, 3):
            raise ValueError(f"twice S_tot of a 3-qubit block must be 1 or 3, got {self.s_tot}")
        if abs(self.s_z) > self.s_tot or self.s_z % 2 == 0:
            raise ValueError(
                f"twice S_z must be odd with |S_z| <= S_tot, got {self.s_z} for S_tot {self.s_tot}"
            )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class State:
    logical_qubits: tuple[LogicalQubit, LogicalQubit] = dataclasses.field(metadata=dict(static=True))
    unitary: jax.Array
    pairs: jax.Array
    powers: jax.Array
    n_pulses: jax.Array

    @classmethod
    def initial(cls, logical_qubits: Iterable[LogicalQubit], max_pulses: int) -> State:
        if max_pulses <= 0:
            raise ValueError("an episode needs at least one pulse")
        return cls(
            logical_qubits=tuple(logical_qubits),
            unitary=jnp.eye(DIM, dtype=jnp.complex128),
            pairs=jnp.full(max_pulses, -1, dtype=jnp.int32),
            powers=jnp.zeros(max_pulses, dtype=jnp.float64),
            n_pulses=jnp.int32(0),
        )

    @property
    def max_pulses(self) -> int:
        return self.pairs.shape[-1]

    def basis(self) -> np.ndarray:
        return angular_momentum_basis(q.coupling for q in self.logical_qubits)

    def allowed_pairs(self) -> jax.Array:
        last = jnp.where(self.n_pulses > 0, self.pairs[self.n_pulses - 1], -1)
        return jnp.arange(N_PAIRS) != last
