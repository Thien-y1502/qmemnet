"""Algorithmic quantum subroutines: QFT, InverseQFT, QAOA, Trotterization, and Autoencoders."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..measurements import Hamiltonian, PauliWord
from ..ops import (
    CNOT,
    CPhase,
    GlobalPhase,
    Hadamard,
    IsingXX,
    IsingYY,
    IsingZZ,
    MemoryReset,
    Operation,
    RX,
    RY,
    RZ,
    S,
    SWAP,
    Sdg,
    _normalize_wires,
)
from .layers import HardwareEfficientAnsatz, StronglyEntanglingLayers


def QFT(wires: int | Sequence[int]) -> list[Operation]:
    """Exact Quantum Fourier Transform ``|x> -> (1/sqrt(2^n)) sum_y exp(2*pi*i*x*y/2^n) |y>``."""
    w = _normalize_wires(wires)
    n = len(w)
    ops: list[Operation] = []
    for j in range(n):
        ops.append(Hadamard(w[j]))
        for k in range(j + 1, n):
            angle = math.pi / float(1 << (k - j))
            ops.append(CPhase(angle, [w[k], w[j]]))
    for i in range(n // 2):
        ops.append(SWAP([w[i], w[n - 1 - i]]))
    return ops


def InverseQFT(wires: int | Sequence[int]) -> list[Operation]:
    """Exact inverse Quantum Fourier Transform (exact adjoint of ``QFT(wires)``)."""
    w = _normalize_wires(wires)
    n = len(w)
    ops: list[Operation] = []
    for i in range(n // 2 - 1, -1, -1):
        ops.append(SWAP([w[i], w[n - 1 - i]]))
    for j in range(n - 1, -1, -1):
        for k in range(n - 1, j, -1):
            angle = -math.pi / float(1 << (k - j))
            ops.append(CPhase(angle, [w[k], w[j]]))
        ops.append(Hadamard(w[j]))
    return ops


def _apply_pauli_exp(
    pauli_word: PauliWord,
    angle: Any,
    *,
    default_wire: int = 0,
) -> list[Operation]:
    """Emit exact gate sequence for ``exp(-i * angle * P)`` using Planck 2 fused ZZ/XX/YY primitives."""
    items = list(pauli_word.paulis.items())
    if not items:
        return [GlobalPhase(angle, default_wire)]
    if len(items) == 1:
        w0, sym = items[0]
        if sym == "X":
            return [RX(2.0 * angle, w0)]
        if sym == "Y":
            return [RY(2.0 * angle, w0)]
        return [RZ(2.0 * angle, w0)]
    if len(items) == 2:
        (u, su), (v, sv) = items
        if su == "Z" and sv == "Z":
            return [IsingZZ(2.0 * angle, [u, v])]
        if su == "X" and sv == "X":
            return [IsingXX(2.0 * angle, [u, v])]
        if su == "Y" and sv == "Y":
            return [IsingYY(2.0 * angle, [u, v])]

    ops: list[Operation] = []
    # Rotate each wire into Z basis
    for w, sym in items:
        if sym == "X":
            ops.append(Hadamard(w))
        elif sym == "Y":
            ops.append(Sdg(w))
            ops.append(Hadamard(w))
    # CNOT parity ladder
    ws = [w for w, _ in items]
    for i in range(len(ws) - 1):
        ops.append(CNOT([ws[i], ws[i + 1]]))
    ops.append(RZ(2.0 * angle, ws[-1]))
    for i in range(len(ws) - 2, -1, -1):
        ops.append(CNOT([ws[i], ws[i + 1]]))
    # Uncompute basis rotation
    for w, sym in items:
        if sym == "X":
            ops.append(Hadamard(w))
        elif sym == "Y":
            ops.append(Hadamard(w))
            ops.append(S(w))
    return ops


def _coerce_hamiltonian(ham: Hamiltonian | PauliWord | Operation) -> Hamiltonian:
    if isinstance(ham, Hamiltonian):
        return ham
    if isinstance(ham, PauliWord):
        return Hamiltonian([ham.coeff], [PauliWord(ham.paulis, 1.0)])
    if isinstance(ham, Operation):
        pw = ham._as_pauli_word()
        return Hamiltonian([pw.coeff], [PauliWord(pw.paulis, 1.0)])
    raise TypeError(f"Expected Hamiltonian or PauliWord, got {type(ham).__name__}")


def QAOALayer(
    gamma: Any,
    beta: Any,
    cost_hamiltonian: Hamiltonian | PauliWord | Operation,
    *,
    mixer_hamiltonian: Hamiltonian | PauliWord | Operation | None = None,
    wires: int | Sequence[int] | None = None,
) -> list[Operation]:
    """Single QAOA layer ``exp(-i * beta * H_M) exp(-i * gamma * H_C)``."""
    h_c = _coerce_hamiltonian(cost_hamiltonian)
    if wires is None:
        w = h_c.wires if h_c.wires else (0,)
    else:
        w = _normalize_wires(wires)

    ops: list[Operation] = []
    # Cost unitary exp(-i * gamma * H_C)
    for coeff, pw in zip(h_c.coeffs, h_c.ops):
        ops.extend(_apply_pauli_exp(pw, gamma * coeff, default_wire=w[0]))

    # Mixer unitary exp(-i * beta * H_M)
    if mixer_hamiltonian is None:
        for wire in w:
            ops.append(RX(2.0 * beta, wire))
    else:
        h_m = _coerce_hamiltonian(mixer_hamiltonian)
        for coeff, pw in zip(h_m.coeffs, h_m.ops):
            ops.extend(_apply_pauli_exp(pw, beta * coeff, default_wire=w[0]))
    return ops


def TrotterizedEvolution(
    hamiltonian: Hamiltonian | PauliWord | Operation,
    time: Any,
    *,
    n_steps: int = 1,
    order: int = 1,
    wires: int | Sequence[int] | None = None,
) -> list[Operation]:
    """First-order Lie-Trotter or second-order Suzuki-Trotter approximation of ``exp(-i * time * H)``."""
    h = _coerce_hamiltonian(hamiltonian)
    steps = int(n_steps)
    ord_val = int(order)
    if steps < 1:
        raise ValueError("n_steps must be >= 1")
    if ord_val not in (1, 2):
        raise ValueError("order must be 1 (Lie-Trotter) or 2 (Suzuki-Trotter)")
    default_wire = _normalize_wires(wires)[0] if wires is not None else (h.wires[0] if h.wires else 0)

    dt = time / float(steps)
    terms = list(zip(h.coeffs, h.ops))
    ops: list[Operation] = []

    if ord_val == 1:
        for _ in range(steps):
            for coeff, pw in terms:
                ops.extend(_apply_pauli_exp(pw, dt * coeff, default_wire=default_wire))
    else:
        half_dt = 0.5 * dt
        for _ in range(steps):
            for coeff, pw in terms:
                ops.extend(_apply_pauli_exp(pw, half_dt * coeff, default_wire=default_wire))
            for coeff, pw in reversed(terms):
                ops.extend(_apply_pauli_exp(pw, half_dt * coeff, default_wire=default_wire))
    return ops


def QuantumAutoencoderBlock(
    weights: Any,
    wires: int | Sequence[int],
    latent_wires: int | Sequence[int],
    *,
    trash_wires: int | Sequence[int] | None = None,
    reset_trash: bool = False,
    entangler: str = "cz",
) -> list[Operation]:
    """Romero et al. quantum autoencoder compression block separating latent and trash registers."""
    all_w = _normalize_wires(wires)
    lat_w = _normalize_wires(latent_wires)
    if not set(lat_w).issubset(set(all_w)):
        raise ValueError(f"latent_wires {lat_w} must be a subset of wires {all_w}")
    if trash_wires is None:
        tr_w = tuple(w for w in all_w if w not in lat_w)
    else:
        tr_w = _normalize_wires(trash_wires)
        if set(tr_w) & set(lat_w) or not set(tr_w).issubset(set(all_w)):
            raise ValueError(f"trash_wires {tr_w} must be disjoint from latent_wires and subset of wires")

    w_shape = tuple(weights.shape) if hasattr(weights, "shape") else np.asarray(weights).shape
    if len(w_shape) == 3 and w_shape[2] == 3:
        ops = StronglyEntanglingLayers(weights, all_w)
    else:
        ops = HardwareEfficientAnsatz(weights, all_w, entangler=entangler, topology="ring")

    if reset_trash and tr_w:
        ops.append(MemoryReset(tr_w))
    return ops


__all__ = [
    "InverseQFT",
    "QAOALayer",
    "QFT",
    "QuantumAutoencoderBlock",
    "TrotterizedEvolution",
]
