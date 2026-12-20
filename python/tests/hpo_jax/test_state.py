from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dfs_cnot.hpo_jax import DIM, N_PAIRS
from dfs_cnot.hpo_jax.operation import Coupling
from dfs_cnot.hpo_jax.state import LogicalQubit, State

FW_QUBITS = (LogicalQubit(Coupling.S23, 1, -1), LogicalQubit(Coupling.S12, 1, -1))


def initial() -> State:
    return State.initial(FW_QUBITS, 22)


def test_initial_state():
    s = initial()
    assert s.unitary.dtype == jnp.complex128
    np.testing.assert_array_equal(s.unitary, np.eye(DIM))
    assert int(s.n_pulses) == 0
    assert s.max_pulses == 22
    np.testing.assert_array_equal(s.pairs, np.full(22, -1))
    np.testing.assert_array_equal(s.powers, np.zeros(22))


def test_initial_mask():
    np.testing.assert_array_equal(initial().allowed_pairs(), np.ones(N_PAIRS, dtype=bool))


@pytest.mark.parametrize("s_tot, s_z", [(2, 1), (5, 1), (1, 0), (1, 3), (3, -5)])
def test_invalid_spins(s_tot, s_z):
    with pytest.raises(ValueError):
        LogicalQubit(Coupling.S12, s_tot, s_z)


def test_jit_vmap():
    s = initial()
    out = jax.jit(lambda x: x)(s)
    assert out.logical_qubits == s.logical_qubits
    np.testing.assert_array_equal(out.unitary, s.unitary)

    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x, x, x]), s)
    masks = jax.vmap(State.allowed_pairs)(batch)
    assert masks.shape == (3, N_PAIRS)
    assert bool(masks.all())
