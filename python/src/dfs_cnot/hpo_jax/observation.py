from __future__ import annotations

import jax
import jax.numpy as jnp

from . import N_PAIRS
from .state import State

BLOCK_COLUMNS = (
    (0, 1, 2, 3, 4),
    (7, 10, 13, 16, 19, 22, 25, 28, 31),
    (36, 41, 46, 51, 56),
    (57, 58, 59, 60, 61, 62, 63),
)


def observation_len(max_pulses: int) -> int:
    return 2 * sum(len(c) ** 2 for c in BLOCK_COLUMNS) + 2 * 3 + 1 + N_PAIRS + (N_PAIRS + 1) * max_pulses


def sector_blocks(state: State) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    v = state.basis()
    ws = [v[:, list(columns)] for columns in BLOCK_COLUMNS]
    return tuple(w.conj().T @ state.unitary @ w for w in ws)


def flatten(state: State) -> jax.Array:
    blocks = [jnp.stack([b.real, b.imag], axis=-1).ravel() for b in sector_blocks(state)]
    labels = [x for q in state.logical_qubits for x in (q.s_tot / 2, q.s_z / 2, q.coupling.value)]
    one_hot = jax.nn.one_hot(state.pairs, N_PAIRS, dtype=jnp.float64)
    slots = jnp.concatenate([one_hot, state.powers[:, None]], axis=1)
    return jnp.concatenate(
        [
            *blocks,
            jnp.array(labels, dtype=jnp.float64),
            (state.n_pulses / state.max_pulses)[None],
            state.allowed_pairs().astype(jnp.float64),
            slots.ravel(),
        ]
    )
