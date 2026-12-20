from __future__ import annotations

from dfs_cnot.hpo_jax.action import ApplyGate
from dfs_cnot.hpo_jax.env import EnvConfig, reset
from dfs_cnot.hpo_jax.fw_target import fw_cnot_gates
from dfs_cnot.hpo_jax.transition import step


def test_fw_episode():
    config = EnvConfig.fong_wandzura()
    state, steps = reset(config), []
    for gate in fw_cnot_gates():
        steps.append(step(state, ApplyGate(gate), config.target))
        state = steps[-1].next
    assert [bool(t.done) for t in steps] == [False] * 21 + [True]
    assert [float(t.reward) for t in steps[:-1]] == [0.0] * 21
    assert abs(float(steps[-1].reward) - 1.0) < 1e-12
