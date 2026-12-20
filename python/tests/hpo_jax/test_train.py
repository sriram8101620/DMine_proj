from __future__ import annotations

import re

from dfs_cnot.hpo_jax.action import ApplyGate, Gate
from dfs_cnot.hpo_jax.env import EnvConfig, reset
from dfs_cnot.hpo_jax.loss import HpoConfig
from dfs_cnot.hpo_jax.train import TrainConfig, train
from dfs_cnot.hpo_jax.transition import step


def test_short_run(tmp_path):
    cfg = TrainConfig(hpo=HpoConfig(n_circuits=8), updates=2, hidden=32, eval_every=1)
    run_dir = train(cfg, runs=tmp_path)
    assert TrainConfig.load(run_dir / "config.json") == cfg
    assert [f.stat().st_size > 0 for f in run_dir.glob("events.out.tfevents.*")] == [True]

    header, _, *rows = (run_dir / "best_circuit.csv").read_text().splitlines()
    saved = float(re.match(r"# fidelity (\S+),", header).group(1))
    env = EnvConfig.fong_wandzura()
    state = reset(env)
    for row in rows:
        _, pair, p = row.split(",")
        t = step(state, ApplyGate(Gate.new(int(pair), float(p))), env.target)
        state = t.next
    assert bool(t.done)
    assert abs(float(t.reward) - saved) < 1e-12
