"""Circuit simplification transforms: inverse cancellation, rotation merging, and Pauli grouping."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..core.observables import group_qwc_pauli_terms
from ..measurements import Hamiltonian, PauliWord
from ..ops import (
    AdjointOperation,
    CPhase,
    CRX,
    CRY,
    CRZ,
    GlobalPhase,
    IsingXX,
    IsingYY,
    IsingZZ,
    Operation,
    PhaseShift,
    RX,
    RY,
    RZ,
    _param_to_float,
    pause_recording,
)
from ..qnode import CircuitTape, QNode


_SELF_INVERSE_NAMES = frozenset(
    {
        "Identity",
        "PauliX",
        "PauliY",
        "PauliZ",
        "Hadamard",
        "CNOT",
        "CY",
        "CZ",
        "SWAP",
        "ECR",
        "CSWAP",
        "Toffoli",
    }
)
_SYMMETRIC_2Q_NAMES = frozenset({"CZ", "SWAP", "ISWAP", "IsingXX", "IsingYY", "IsingZZ", "CPhase"})
_INVERSE_PAIRS = frozenset(
    {
        ("S", "Sdg"),
        ("Sdg", "S"),
        ("T", "Tdg"),
        ("Tdg", "T"),
        ("SX", "SXdg"),
        ("SXdg", "SX"),
    }
)
_MERGEABLE_ROT_CLASSES: dict[str, tuple[type[Operation], float]] = {
    "RX": (RX, 4.0 * math.pi),
    "RY": (RY, 4.0 * math.pi),
    "RZ": (RZ, 4.0 * math.pi),
    "PhaseShift": (PhaseShift, 2.0 * math.pi),
    "GlobalPhase": (GlobalPhase, 2.0 * math.pi),
    "IsingXX": (IsingXX, 4.0 * math.pi),
    "IsingYY": (IsingYY, 4.0 * math.pi),
    "IsingZZ": (IsingZZ, 4.0 * math.pi),
    "CRX": (CRX, 4.0 * math.pi),
    "CRY": (CRY, 4.0 * math.pi),
    "CRZ": (CRZ, 4.0 * math.pi),
    "CPhase": (CPhase, 2.0 * math.pi),
}


def _same_wires(op1: Operation, op2: Operation) -> bool:
    if op1.wires == op2.wires:
        return True
    if op1.name == op2.name and op1.name in _SYMMETRIC_2Q_NAMES and set(op1.wires) == set(op2.wires):
        return True
    return False


def _is_zero_angle_mod(theta: float, period: float, atol: float) -> bool:
    rem = theta % period
    return rem <= atol or (period - rem) <= atol


def _are_exact_inverses(op1: Operation, op2: Operation, atol: float = 1e-12) -> bool:
    if op1.is_channel or op2.is_channel:
        return False
    if not _same_wires(op1, op2):
        return False
    if op1.name == op2.name and op1.name in _SELF_INVERSE_NAMES:
        return True
    if (op1.name, op2.name) in _INVERSE_PAIRS:
        return True
    if isinstance(op1, AdjointOperation) and op1.base.name == op2.name and op1.wires == op2.wires:
        if op1.num_params == op2.num_params and all(
            abs(_param_to_float(a) - _param_to_float(b)) <= atol for a, b in zip(op1.params, op2.params)
        ):
            return True
    if isinstance(op2, AdjointOperation) and op2.base.name == op1.name and op1.wires == op2.wires:
        if op1.num_params == op2.num_params and all(
            abs(_param_to_float(a) - _param_to_float(b)) <= atol for a, b in zip(op1.params, op2.params)
        ):
            return True
    if op1.name == op2.name and op1.name in _MERGEABLE_ROT_CLASSES:
        _, period = _MERGEABLE_ROT_CLASSES[op1.name]
        a1 = _param_to_float(op1.params[0])
        a2 = _param_to_float(op2.params[0])
        return _is_zero_angle_mod(a1 + a2, period, atol)
    return False


def cancel_inverses(tape_or_qnode: CircuitTape | QNode, *, atol: float = 1e-12) -> CircuitTape | QNode:
    """Cancel adjacent inverse gate pairs on identical wires (commuting cleanly across disjoint wires)."""
    if isinstance(tape_or_qnode, QNode):
        return tape_or_qnode.with_transform(lambda t: cancel_inverses(t, atol=atol))

    ops = list(tape_or_qnode.operations)
    changed = True
    while changed:
        changed = False
        active: list[Operation | None] = list(ops)
        last_on_wire: dict[int, int] = {}
        for idx, op in enumerate(active):
            assert op is not None
            if op.name == "Identity":
                active[idx] = None
                changed = True
                continue
            prev_indices = {last_on_wire.get(w) for w in op.wires}
            if len(prev_indices) == 1:
                p_idx = next(iter(prev_indices))
                if p_idx is not None and active[p_idx] is not None and _are_exact_inverses(active[p_idx], op, atol):
                    active[p_idx] = None
                    active[idx] = None
                    for w in op.wires:
                        last_on_wire.pop(w, None)
                    changed = True
                    continue
            for w in op.wires:
                last_on_wire[w] = idx
        ops = [o for o in active if o is not None]

    return CircuitTape(
        ops=ops,
        measurements=list(tape_or_qnode.measurements),
        num_wires=tape_or_qnode.num_wires,
        name=tape_or_qnode.name,
    )


def merge_rotations(tape_or_qnode: CircuitTape | QNode, *, atol: float = 1e-12) -> CircuitTape | QNode:
    """Merge adjacent same-axis rotations on identical wires and prune zero-angle rotations."""
    if isinstance(tape_or_qnode, QNode):
        return tape_or_qnode.with_transform(lambda t: merge_rotations(t, atol=atol))

    ops = list(tape_or_qnode.operations)
    changed = True
    with pause_recording():
        while changed:
            changed = False
            active: list[Operation | None] = list(ops)
            last_on_wire: dict[int, int] = {}
            for idx, op in enumerate(active):
                assert op is not None
                if op.name in _MERGEABLE_ROT_CLASSES:
                    _, period = _MERGEABLE_ROT_CLASSES[op.name]
                    angle = _param_to_float(op.params[0])
                    if _is_zero_angle_mod(angle, period, atol):
                        active[idx] = None
                        changed = True
                        continue
                    prev_indices = {last_on_wire.get(w) for w in op.wires}
                    if len(prev_indices) == 1:
                        p_idx = next(iter(prev_indices))
                        if p_idx is not None:
                            prev = active[p_idx]
                            if prev is not None and prev.name == op.name and _same_wires(prev, op):
                                merged_angle = _param_to_float(prev.params[0]) + angle
                                if _is_zero_angle_mod(merged_angle, period, atol):
                                    active[p_idx] = None
                                    active[idx] = None
                                    for w in op.wires:
                                        last_on_wire.pop(w, None)
                                else:
                                    cls, _ = _MERGEABLE_ROT_CLASSES[op.name]
                                    active[p_idx] = cls(merged_angle, prev.wires, record=False)  # type: ignore[call-arg]
                                    active[idx] = None
                                changed = True
                                continue
                for w in op.wires:
                    last_on_wire[w] = idx
            ops = [o for o in active if o is not None]

    return CircuitTape(
        ops=ops,
        measurements=list(tape_or_qnode.measurements),
        num_wires=tape_or_qnode.num_wires,
        name=tape_or_qnode.name,
    )


def _paulis_commute_general(p1: str, p2: str) -> bool:
    anticomm = 0
    for c1, c2 in zip(p1, p2):
        if c1 != "I" and c2 != "I" and c1 != c2:
            anticomm += 1
    return (anticomm % 2) == 0


def commuting_pauli_group(
    hamiltonian_or_labels: Hamiltonian | PauliWord | Sequence[str],
    *,
    num_qubits: int | None = None,
    general: bool = False,
) -> list[tuple[str, list[str]]] | list[list[str]]:
    """Group Pauli terms into Qubit-Wise Commuting (QWC) or General Commuting (GC) partitions."""
    if isinstance(hamiltonian_or_labels, Hamiltonian):
        pdict = hamiltonian_or_labels.pauli_dict(num_qubits)
        n = len(next(iter(pdict))) if pdict else (num_qubits or 1)
        id_lbl = "I" * n
        labels = [lbl for lbl in pdict if lbl != id_lbl]
    elif isinstance(hamiltonian_or_labels, PauliWord):
        labels = [hamiltonian_or_labels.to_label(num_qubits)]
    else:
        labels = [str(lbl).strip().upper() for lbl in hamiltonian_or_labels if str(lbl).strip()]

    if not labels:
        return []
    if not general:
        return group_qwc_pauli_terms(labels)

    # General commutation greedy grouping
    groups: list[list[str]] = []
    for lbl in labels:
        placed = False
        for grp in groups:
            if all(_paulis_commute_general(lbl, m) for m in grp):
                grp.append(lbl)
                placed = True
                break
        if not placed:
            groups.append([lbl])
    return groups


__all__ = [
    "cancel_inverses",
    "commuting_pauli_group",
    "merge_rotations",
]
