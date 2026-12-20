from __future__ import annotations

import dataclasses

import jax

from .fw_target import fong_wandzura
from .operation import Coupling
from .reward import Target
from .state import LogicalQubit, State


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class EnvConfig:
    logical_qubits: tuple[LogicalQubit, LogicalQubit] = dataclasses.field(metadata=dict(static=True))
    max_pulses: int = dataclasses.field(metadata=dict(static=True))
    target: Target

    @classmethod
    def fong_wandzura(cls) -> EnvConfig:
        return cls(
            logical_qubits=(LogicalQubit(Coupling.S23, 1, -1), LogicalQubit(Coupling.S12, 1, -1)),
            max_pulses=22,
            target=fong_wandzura(),
        )


def reset(config: EnvConfig) -> State:
    return State.initial(config.logical_qubits, config.max_pulses)
