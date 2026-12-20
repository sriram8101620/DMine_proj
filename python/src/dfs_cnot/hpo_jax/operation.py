from __future__ import annotations

import enum
import functools
from collections.abc import Iterable, Sequence

import jax
import jax.numpy as jnp
import numpy as np


class Pauli(enum.Enum):
    I = 0
    X = 1
    Y = 2
    Z = 3

    def matrix(self) -> np.ndarray:
        return {
            Pauli.I: np.array([[1, 0], [0, 1]], dtype=complex),
            Pauli.X: np.array([[0, 1], [1, 0]], dtype=complex),
            Pauli.Y: np.array([[0, -1j], [1j, 0]], dtype=complex),
            Pauli.Z: np.array([[1, 0], [0, -1]], dtype=complex),
        }[self]


def is_concrete(*xs) -> bool:
    return not any(isinstance(x, jax.core.Tracer) for x in xs)


def embed_two_qubit_unitary(h, p, i, j, n: int) -> jax.Array:
    h = np.asarray(h)
    if h.shape != (4, 4):
        raise ValueError(f"h must be 4x4 got {h.shape[0]}x{h.shape[1]}")
    if is_concrete(i, j) and not (0 <= int(i) < n and 0 <= int(j) < n and int(i) != int(j)):
        raise ValueError(f"indices must be distinct and within {n}, got {i}, {j}")

    d, v = np.linalg.eigh(h)
    v_phased = v * jnp.exp(-1j * jnp.pi * p * d)
    u4 = v_phased @ v.conj().T
    return embed_two_qubit_operator(u4, i, j, n)


def embed_two_qubit_operator(op, i, j, n: int) -> jax.Array:
    if op.shape != (4, 4):
        raise ValueError(f"op must be 4x4 got {op.shape[0]}x{op.shape[1]}")
    if is_concrete(i, j) and not (0 <= int(i) < n and 0 <= int(j) < n and int(i) != int(j)):
        raise ValueError(f"indices must be distinct and within {n}, got {i}, {j}")

    bi = n - 1 - jnp.asarray(i)
    bj = n - 1 - jnp.asarray(j)
    spectators = ~((1 << bi) | (1 << bj))
    k = jnp.arange(1 << n)
    pair_index = (((k >> bi) & 1) << 1) | ((k >> bj) & 1)

    same_spectators = (k[:, None] & spectators) == (k[None, :] & spectators)
    return jnp.where(same_spectators, jnp.asarray(op)[pair_index[:, None], pair_index[None, :]], 0)


def heisenberg_exchange() -> np.ndarray:
    xx = np.kron(Pauli.X.matrix(), Pauli.X.matrix())
    yy = np.kron(Pauli.Y.matrix(), Pauli.Y.matrix())
    zz = np.kron(Pauli.Z.matrix(), Pauli.Z.matrix())
    return 0.25 * (xx + yy + zz)


def spin_squared(qubits: Sequence[int], n: int) -> np.ndarray:
    dim = 1 << n
    exchange = heisenberg_exchange()
    s2 = 0.75 * len(qubits) * np.eye(dim, dtype=complex)
    with jax.ensure_compile_time_eval():
        for a, i in enumerate(qubits):
            for j in qubits[a + 1 :]:
                s2 = s2 + 2.0 * np.asarray(embed_two_qubit_operator(exchange, i, j, n))
    return s2


class Coupling(enum.Enum):
    S12 = 0
    S23 = 1

    def order(self) -> tuple[int, int, int]:
        return (0, 1, 2) if self is Coupling.S12 else (2, 1, 0)


def angular_momentum_basis(couplings: Iterable[Coupling]) -> np.ndarray:
    couplings = tuple(couplings)
    if len(couplings) not in (1, 2):
        raise ValueError(f"expected 1 or 2 couplings (8x8 or 64x64), got {len(couplings)}")
    return _cached_basis(couplings)


@functools.cache
def _cached_basis(couplings: tuple[Coupling, ...]) -> np.ndarray:
    v = _one_block_basis(*couplings) if len(couplings) == 1 else _two_block_basis(*couplings)
    v.flags.writeable = False
    return v


_BLOCK_LABELS = ((0, 1), (2, 1), (2, 3))


def _one_block_basis(c: Coupling) -> np.ndarray:
    order = c.order()
    ops = [
        (spin_squared(order[:2], 3), (0, 2)),
        (spin_squared(order, 3), (1, 3)),
    ]
    labels = [[pair, block] for pair, block in _BLOCK_LABELS]
    return _basis_from_labels(3, order, ops, labels)


def _two_block_basis(ca: Coupling, cb: Coupling) -> np.ndarray:
    a = ca.order()
    b = tuple(q + 3 for q in cb.order())
    order = a + b
    ops = [
        (spin_squared(a[:2], 6), (0, 2)),
        (spin_squared(b[:2], 6), (0, 2)),
        (spin_squared(a, 6), (1, 3)),
        (spin_squared(b, 6), (1, 3)),
        (spin_squared(order, 6), (0, 2, 4, 6)),
    ]

    labels = []
    for s in (0, 2, 4, 6):
        level = [
            (la, lb)
            for la in _BLOCK_LABELS
            for lb in _BLOCK_LABELS
            if abs(la[1] - lb[1]) <= s <= la[1] + lb[1]
        ]
        level.sort(key=lambda l: (l[0][1] != 1 or l[1][1] != 1, l[0][0], l[1][0], l[0][1], l[1][1]))
        labels.extend([pa, pb, sa, sb, s] for (pa, sa), (pb, sb) in level)
    return _basis_from_labels(6, order, ops, labels)


def _basis_from_labels(n: int, order: Sequence[int], ops, labels) -> np.ndarray:
    dim = 1 << n
    v = np.zeros((dim, dim), dtype=complex)
    col = 0
    for spins in labels:
        s_tot = spins[-1]
        for n_down in range((n - s_tot) // 2, (n + s_tot) // 2 + 1):
            v[:, col] = _basis_vector(n, order, ops, spins, n_down)
            col += 1
    if col != dim:
        raise RuntimeError(f"labels give {col} basis vectors, expected {dim}")
    return v


def _basis_vector(n: int, order: Sequence[int], ops, spins, n_down: int) -> np.ndarray:
    dim = 1 << n
    for t in range(dim):
        r = 0
        for k, q in enumerate(order):
            r |= ((t >> (n - 1 - k)) & 1) << (n - 1 - q)
        if bin(r).count("1") != n_down:
            continue
        v = np.zeros(dim, dtype=complex)
        v[r] = 1.0
        for (op, spectrum), s in zip(ops, spins):
            v = _project(op, s, spectrum, v)
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            return v / norm
    raise RuntimeError(f"no state with spins {spins} and {n_down} spins down")


def _project(op: np.ndarray, s: int, spectrum: Sequence[int], v: np.ndarray) -> np.ndarray:
    def s2(t: int) -> float:
        return t * (t + 2) / 4.0

    for t in spectrum:
        if t != s:
            v = (op @ v - s2(t) * v) / (s2(s) - s2(t))
    return v
