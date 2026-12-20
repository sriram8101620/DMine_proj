from __future__ import annotations

import numpy as np
import pytest

from dfs_cnot.hpo_jax import N_QUBITS
from dfs_cnot.hpo_jax.action import Gate
from dfs_cnot.hpo_jax.operation import embed_two_qubit_unitary, heisenberg_exchange


def test_wrap_power_range():
    assert float(Gate.new(0, 0.3).p) == 0.3
    assert float(Gate.new(0, 1.5).p) == -0.5
    assert float(Gate.new(0, -1.0).p) == 1.0
    for p in [-7.3, -3.0, 2.0, 4.9, 1e6]:
        w = float(Gate.new(0, p).p)
        assert -1.0 < w <= 1.0, f"{p} wrapped to {w}"


def test_power_plus_two_phase():
    h = heisenberg_exchange()
    u = np.asarray(embed_two_qubit_unitary(h, 0.37, 1, 2, N_QUBITS))
    shifted = np.asarray(embed_two_qubit_unitary(h, 2.37, 1, 2, N_QUBITS))
    assert np.abs(shifted + 1j * u).max() < 1e-12


def test_nan_power():
    with pytest.raises(ValueError, match="finite"):
        Gate.new(0, float("nan"))
