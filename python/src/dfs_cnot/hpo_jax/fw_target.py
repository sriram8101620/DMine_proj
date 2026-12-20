from __future__ import annotations

import math

from .action import Gate
from .reward import Target, cnot


def fw_cnot_gates() -> list[Gate]:
    p1 = math.acos(-1.0 / math.sqrt(3.0)) / math.pi
    p2 = math.asin(1.0 / 3.0) / math.pi
    return [
        Gate.new(pair, p)
        for pair, p in [
            (3, 1.0 + p1), (4, p2), (2, 0.5), (3, 1.0), (2, -0.5), (4, -0.5), (1, 1.0), (3, -0.5),
            (2, -0.5), (4, 1.0), (1, -0.5), (3, 0.5), (2, -0.5), (4, 1.0), (1, 1.0), (3, -0.5),
            (2, -0.5), (4, -0.5), (3, 1.0), (2, 0.5), (4, 1.0 - p2), (3, 1.0 - p1),
        ]
    ]


def fong_wandzura() -> Target:
    return Target.new(cnot())
