"""Zero-magic-overhead Bell-frame measurement diagonalization transform (Delta k_cut = 0)."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from ..core.observables import Observable
from ..measurements import BellFrameGroup, Hamiltonian, PauliWord, expval
from ..ops import DestructiveBellMap, Hadamard, Operation, Sdg, pause_recording
from ..qnode import CircuitTape, QNode


def _obs_to_hamiltonian(obs: Any, num_wires: int) -> Hamiltonian | None:
    if isinstance(obs, Hamiltonian):
        return obs
    if isinstance(obs, PauliWord):
        return Hamiltonian([obs.coeff], [PauliWord(obs.paulis, 1.0)])
    if isinstance(obs, Operation):
        try:
            pw = obs._as_pauli_word()
            return Hamiltonian([pw.coeff], [PauliWord(pw.paulis, 1.0)])
        except TypeError:
            return None
    if isinstance(obs, Observable):
        return Hamiltonian.from_pauli_dict(obs.decompose_pauli())
    if isinstance(obs, str):
        return Hamiltonian.from_pauli_dict({obs.strip().upper(): 1.0})
    return None


def _diagonal_pauli_for_group(
    group: BellFrameGroup,
    pauli_label: str,
    coeff: float,
) -> PauliWord:
    """Transform a Pauli term in ``group`` into its exact Z-basis diagonal operator."""
    z_map: dict[int, str] = {}
    sign = 1.0
    if group.kind == "bell":
        paired = set()
        for a, b in group.pair_wires:
            paired.add(a)
            paired.add(b)
            ca, cb = pauli_label[a], pauli_label[b]
            if ca == "I" and cb == "I":
                continue
            if ca == "X" and cb == "X":
                z_map[a] = "Z"
            elif ca == "Z" and cb == "Z":
                z_map[b] = "Z"
            elif ca == "Y" and cb == "Y":
                sign = -sign
                z_map[a] = "Z"
                z_map[b] = "Z"
            else:
                raise ValueError(f"Non-Bell-diagonal pair {(ca, cb)} on wires {(a, b)}")
        for w, ch in enumerate(pauli_label):
            if w not in paired and ch != "I":
                z_map[w] = "Z"
    else:
        for w, ch in enumerate(pauli_label):
            if ch != "I":
                z_map[w] = "Z"
    return PauliWord(z_map, coeff=sign * coeff)


def _basis_rotation_ops_for_group(group: BellFrameGroup) -> list[Operation]:
    """Emit pure-Clifford (Delta k_cut = 0) basis-diagonalizing gates for ``group``."""
    ops: list[Operation] = []
    with pause_recording():
        if group.kind == "bell":
            wires_a = [a for a, _ in group.pair_wires]
            wires_b = [b for _, b in group.pair_wires]
            if wires_a:
                ops.append(DestructiveBellMap(wires_a, wires_b, record=False))
            paired = set(wires_a) | set(wires_b)
            for w, ax in enumerate(group.basis):
                if w not in paired:
                    if ax == "X":
                        ops.append(Hadamard(w, record=False))
                    elif ax == "Y":
                        ops.append(Sdg(w, record=False))
                        ops.append(Hadamard(w, record=False))
        else:
            for w, ax in enumerate(group.basis):
                if ax == "X":
                    ops.append(Hadamard(w, record=False))
                elif ax == "Y":
                    ops.append(Sdg(w, record=False))
                    ops.append(Hadamard(w, record=False))
    return ops


def count_bell_frame_groups(
    hamiltonian: Hamiltonian,
    *,
    pair_wires: Sequence[tuple[int, int]] | None = None,
    num_qubits: int | None = None,
) -> dict[str, int]:
    """Compare QWC measurement group count against Bell-frame group count for ``hamiltonian``."""
    qwc = hamiltonian.qwc_groups(num_qubits=num_qubits)
    bf = hamiltonian.bell_frame_groups(pair_wires=pair_wires, num_qubits=num_qubits)
    n_bell = sum(1 for g in bf if g.kind == "bell")
    n_qwc_rem = sum(1 for g in bf if g.kind == "qwc")
    return {
        "qwc_groups": len(qwc),
        "bell_frame_groups": len(bf),
        "bell_circuits": n_bell,
        "qwc_fallback_circuits": n_qwc_rem,
    }


def bell_frame_diagonalize(
    tape_or_qnode: CircuitTape | QNode | None = None,
    *,
    pair_wires: Sequence[tuple[int, int]] | None = None,
) -> Any:
    """Transform expval Hamiltonian tape(s) into minimal Bell-frame + QWC Z-basis measurement tapes.

    Appends pure-Clifford ``DestructiveBellMap`` rotations (``Delta k_cut = 0``), collapsing
    paired ``{XX, YY, ZZ}`` observables into 1 single measurement circuit (up to 3x fewer circuits).

    Can be used directly as ``tapes, postproc = bell_frame_diagonalize(tape)`` or as a
    decorator ``@bell_frame_diagonalize`` / ``@bell_frame_diagonalize(pair_wires=[(0, 1)])``.
    """
    if tape_or_qnode is None:
        return lambda obj: bell_frame_diagonalize(obj, pair_wires=pair_wires)

    if isinstance(tape_or_qnode, QNode):
        return tape_or_qnode.with_transform(lambda t: bell_frame_diagonalize(t, pair_wires=pair_wires))

    tape = tape_or_qnode
    n = tape.num_wires
    id_lbl = "I" * n
    single_ret = bool(getattr(tape, "_single_return", len(tape.measurements) == 1))

    # Only transform tapes consisting solely of Pauli/Hamiltonian expval measurements
    if not tape.measurements or any(m.return_type != "expval" for m in tape.measurements):
        return [tape], (lambda results: results[0])

    hams: list[Hamiltonian] = []
    for m in tape.measurements:
        h = _obs_to_hamiltonian(m.obs, n)
        if h is None:
            return [tape], (lambda results: results[0])
        hams.append(h)

    # Combine all unique non-identity Pauli labels across all measurements to share measurement circuits!
    pdicts = [h.pauli_dict(n) for h in hams]
    const_offsets = [float(pd.get(id_lbl, 0.0)) for pd in pdicts]
    union_terms: dict[str, float] = {}
    for pd in pdicts:
        for lbl, c in pd.items():
            if lbl != id_lbl:
                union_terms[lbl] = union_terms.get(lbl, 0.0) + abs(c)

    if not union_terms:
        # Pure identity observables
        def _const_post(_results: list[Any]) -> Any:
            return const_offsets[0] if single_ret else list(const_offsets)

        return [CircuitTape(ops=list(tape.operations), measurements=[expval(PauliWord({}, 1.0))], num_wires=n, name=tape.name)], _const_post

    union_ham = Hamiltonian.from_pauli_dict(union_terms)
    groups = union_ham.bell_frame_groups(pair_wires=pair_wires, num_qubits=n)

    sub_tapes: list[CircuitTape] = []
    # Map (obs_idx) -> list of (tape_idx, meas_idx_in_tape)
    obs_group_slots: list[list[tuple[int, int]]] = [[] for _ in hams]

    for g_idx, grp in enumerate(groups):
        rot_ops = _basis_rotation_ops_for_group(grp)
        meas_list = []
        for obs_idx, pd in enumerate(pdicts):
            diag_coeffs: list[float] = []
            diag_ops: list[PauliWord] = []
            for lbl in grp.terms:
                if lbl in pd:
                    pw = _diagonal_pauli_for_group(grp, lbl, pd[lbl])
                    diag_coeffs.append(pw.coeff)
                    diag_ops.append(PauliWord(pw.paulis, 1.0))
            if diag_ops:
                obs_group_slots[obs_idx].append((len(sub_tapes), len(meas_list)))
                meas_list.append(expval(Hamiltonian(diag_coeffs, diag_ops)))
        if meas_list:
            sub = CircuitTape(
                ops=list(tape.operations) + rot_ops,
                measurements=meas_list,
                num_wires=n,
                name=f"{tape.name}_{grp.kind}{g_idx}",
            )
            sub._single_return = len(meas_list) == 1  # type: ignore[attr-defined]
            sub_tapes.append(sub)

    def _postprocess(results: list[Any]) -> Any:
        out_vals: list[float] = []
        for obs_idx in range(len(hams)):
            acc = const_offsets[obs_idx]
            for t_idx, m_idx in obs_group_slots[obs_idx]:
                r = results[t_idx]
                val = float(r[m_idx]) if isinstance(r, (list, tuple)) else float(r)
                acc += val
            out_vals.append(acc)
        return out_vals[0] if single_ret else out_vals

    return sub_tapes, _postprocess


__all__ = [
    "bell_frame_diagonalize",
    "count_bell_frame_groups",
]
