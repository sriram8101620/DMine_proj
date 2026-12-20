from __future__ import annotations

from dfs_cnot.hpo_jax.action import ApplyGate
from dfs_cnot.hpo_jax.fw_target import fong_wandzura, fw_cnot_gates
from dfs_cnot.hpo_jax.operation import Coupling
from dfs_cnot.hpo_jax.reward import Target, cnot, fidelity
from dfs_cnot.hpo_jax.state import LogicalQubit, State
from dfs_cnot.hpo_jax.transition import step


def initial() -> State:
    return State.initial((LogicalQubit(Coupling.S23, 1, 1), LogicalQubit(Coupling.S12, 1, -1)), 22)


def test_fw_fidelity_one():
    state = initial()
    for gate in fw_cnot_gates():
        state = step(state, ApplyGate(gate), Target.identity()).next
    assert abs(float(fidelity(state, fong_wandzura())) - 1.0) < 1e-12


def test_identity_fidelity_half():
    assert abs(float(fidelity(initial(), Target.new(cnot()))) - 0.5) < 1e-12
