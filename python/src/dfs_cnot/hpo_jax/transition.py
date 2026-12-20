from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from .action import Action, ApplyGate, Gate
from .operation import is_concrete
from .reward import Target, fidelity
from .state import State


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Transition:
    next: State
    reward: jax.Array
    done: jax.Array


def step(state: State, action: Action, target: Target) -> Transition:
    match action:
        case ApplyGate(gate):
            if is_concrete(state.n_pulses) and state.n_pulses >= state.max_pulses:
                raise ValueError(f"episode already has its {state.max_pulses} pulses")
            if is_concrete(state.n_pulses, state.pairs, gate.pair) and not state.allowed_pairs()[gate.pair]:
                raise ValueError(f"pair {gate.pair} repeats the previous pulse")
            next = apply_gate(state, gate)
            done = next.n_pulses == next.max_pulses
            reward = jnp.where(done, fidelity(next, target), 0.0)
            return Transition(next=next, reward=reward, done=done)
        case _:
            raise TypeError(f"unknown action {type(action).__name__}")


def apply_gate(state: State, gate: Gate) -> State:
    return dataclasses.replace(
        state,
        unitary=gate.unitary() @ state.unitary,
        pairs=state.pairs.at[state.n_pulses].set(gate.pair),
        powers=state.powers.at[state.n_pulses].set(gate.p),
        n_pulses=state.n_pulses + 1,
    )
