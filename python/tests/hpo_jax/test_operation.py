from __future__ import annotations

import jax
import numpy as np

from dfs_cnot.hpo_jax import operation
from dfs_cnot.hpo_jax.operation import Coupling, angular_momentum_basis


def test_basis_inside_jit():
    couplings = (Coupling.S23, Coupling.S12)
    expected = angular_momentum_basis(couplings)
    operation._cached_basis.cache_clear()
    built = jax.jit(lambda x: x * angular_momentum_basis(couplings))(1.0)
    np.testing.assert_array_equal(built, expected)
