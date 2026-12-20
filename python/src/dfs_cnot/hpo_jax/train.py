from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import jax
import numpy as np
from tensorboardX import SummaryWriter

from .env import EnvConfig
from .loss import HpoConfig
from .model import HIDDEN, ActorCritic
from .observation import observation_len
from .rollout import greedy_episode
from .update import TrainState, update

RUNS = Path("outputs/hpo_jax")


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    hpo: HpoConfig = HpoConfig()
    updates: int = 500
    hidden: int = HIDDEN
    entropy_coeff: float = 0.5
    eval_every: int = 10
    seed: int = 0

    @classmethod
    def load(cls, path: Path) -> TrainConfig:
        fields = json.loads(path.read_text())
        return cls(**{**fields, "hpo": HpoConfig(**fields.get("hpo", {}))})

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")


@dataclasses.dataclass(frozen=True)
class Episode:
    pairs: np.ndarray
    powers: np.ndarray
    fidelity: float


def train(cfg: TrainConfig, runs: Path = RUNS) -> Path:
    if cfg.updates <= 0 or cfg.eval_every <= 0:
        raise ValueError("updates and eval_every must be positive")
    run_dir = new_run_dir(runs, cfg.seed)
    cfg.save(run_dir / "config.json")
    print(f"run: {run_dir} on {jax.devices()[0].device_kind}", flush=True)

    env = EnvConfig.fong_wandzura()
    k_model, k_updates = jax.random.split(jax.random.key(cfg.seed))
    state = TrainState.new(ActorCritic.new(k_model, observation_len(env.max_pulses), cfg.hidden), cfg.hpo)
    greedy_play = jax.jit(greedy_episode)
    board = SummaryWriter(str(run_dir))
    pulses_per_update = cfg.hpo.n_circuits * env.max_pulses
    best: Episode | None = None
    start = time.perf_counter()

    for i in range(1, cfg.updates + 1):
        pulses = i * pulses_per_update

        clock = time.perf_counter()
        entropy_coeff = cfg.entropy_coeff * (1.0 - (i - 1) / max(cfg.updates - 1, 1))
        state, played, stats = jax.block_until_ready(
            update(state, env, cfg.hpo, entropy_coeff, jax.random.fold_in(k_updates, i))
        )
        update_secs = time.perf_counter() - clock

        greedy = None
        if i % cfg.eval_every == 0 or i == cfg.updates:
            last = greedy_play(state.model, env)
            greedy = Episode(np.asarray(last.next.pairs), np.asarray(last.next.powers), float(last.reward))

        fidelities = np.asarray(played.rewards[:, -1])
        top = int(fidelities.argmax())
        top_played = Episode(np.asarray(played.pairs[top]), np.asarray(played.powers[top]), float(fidelities[top]))
        for ep in (top_played, greedy):
            if ep is not None and (best is None or ep.fidelity > best.fidelity):
                save_circuit(run_dir / "best_circuit.csv", ep, pulses)
                best = ep

        scalars = {
            "fidelity/mean": fidelities.mean(),
            "fidelity/max": fidelities.max(),
            "fidelity/best": best.fidelity,
            "fidelity/best_nines": nines(best.fidelity),
            "loss/policy": stats.policy_loss,
            "loss/value": stats.value_loss,
            "loss/entropy_pair": stats.entropy,
            "ppo/approx_kl_pair": stats.approx_kl,
            "ppo/clip_frac_pair": stats.clip_frac,
            "ppo/epochs": stats.n_epochs,
            "speed/env_steps_per_sec": pulses_per_update / update_secs,
            "speed/update_secs": update_secs,
        }
        if greedy is not None:
            scalars["eval/greedy_fidelity"] = greedy.fidelity
        for tag, value in scalars.items():
            board.add_scalar(tag, float(value), pulses)
        board.flush()

        print(
            f"update {i:>5} | {pulses:>9} pulses | F mean {fidelities.mean():.4f} best {best.fidelity:.6f}"
            + (f" greedy {greedy.fidelity:.4f}" if greedy is not None else "")
            + f" | kl {float(stats.approx_kl):.4f} epochs {float(stats.n_epochs):.2f} entropy {float(stats.entropy):.3f}"
            + f" | {pulses_per_update / update_secs:.0f} pulses/s | {time.perf_counter() - start:.0f} s",
            flush=True,
        )

    board.close()
    print(f"best fidelity {best.fidelity} ({nines(best.fidelity):.2f} nines), saved in {run_dir / 'best_circuit.csv'}")
    return run_dir


def nines(fidelity: float) -> float:
    return -math.log10(max(1.0 - fidelity, 1e-15))


def new_run_dir(runs: Path, seed: int) -> Path:
    run_dir = runs / f"{int(time.time())}_hpo_seed{seed}"
    runs.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    return run_dir


def save_circuit(path: Path, ep: Episode, pulses: int) -> None:
    rows = [f"{k},{int(pair)},{float(p)!r}\n" for k, (pair, p) in enumerate(zip(ep.pairs, ep.powers))]
    tmp = path.with_suffix(".csv.tmp")
    tmp.write_text(f"# fidelity {ep.fidelity!r}, found after {pulses} env steps\npulse,pair,power\n" + "".join(rows))
    tmp.replace(path)


if __name__ == "__main__":
    train(TrainConfig.load(Path(sys.argv[1])) if len(sys.argv) > 1 else TrainConfig())
