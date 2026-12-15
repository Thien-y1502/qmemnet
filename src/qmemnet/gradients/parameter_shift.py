"""Exact 2-shift / 4-shift parameter-shift and Planck 2 cut-packed spatially multiplexed parameter-shift."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..backends.ojanvu_device import OjanvuDevice
from ..backends.statevector import StatevectorDevice, _marginal_probs_from_state
from ..circuits.compiler import QuantumCircuitIR
from ..core.observables import Observable
from ..measurements import (
    BellFrameGroup,
    Hamiltonian,
    MeasurementProcess,
    PauliWord,
    bell_eigenvalue_from_bits,
)
from ..ops import (
    AdjointOperation,
    CPhase,
    CRX,
    CRY,
    CRZ,
    ControlledOperation,
    GlobalPhase,
    Operation,
)
from ..qnode import CircuitTape, _flatten_numeric_result, register_diff_method
from ..transforms.dag_zz_fuser import dag_zz_fuse
from ..transforms.spatial_multiplexer import (
    MultiplexBatch,
    spatial_multiplex,
    unpack_multiplexed_counts,
)


_SINGLE_FREQ_NAMES = frozenset(
    {"RX", "RY", "RZ", "PhaseShift", "CPhase", "IsingXX", "IsingYY", "IsingZZ", "Rot", "U3"}
)
_TWO_FREQ_NAMES = frozenset({"CRX", "CRY", "CRZ"})


def _general_shift_rule(frequencies: Sequence[float]) -> list[tuple[float, float]]:
    """Exact Wierichs et al. (2022) equidistant 2R-point general parameter-shift rule.

    Given positive sorted distinct frequencies ``Omega = [w_1, ..., w_R]`` forming multiples of a
    fundamental frequency ``w_0``, solves ``sum_m 2 c_m sin(w_k s_m) = w_k`` for all ``k = 1..R``.
    """
    freqs = np.asarray(sorted(set(float(w) for w in frequencies)), dtype=np.float64)
    r = freqs.size
    if r == 0:
        return []
    w_min = float(freqs[0])
    # Equidistant shifts on (0, pi / w_min) guarantee an orthogonal, well-conditioned sine system
    shifts = np.array([(2 * m + 1) * math.pi / (2.0 * r * w_min) for m in range(r)], dtype=np.float64)
    mat = 2.0 * np.sin(np.outer(freqs, shifts))
    coeffs = np.linalg.solve(mat, freqs)
    rules: list[tuple[float, float]] = []
    for c_m, s_m in zip(coeffs, shifts):
        rules.append((float(c_m), float(s_m)))
        rules.append((-float(c_m), -float(s_m)))
    return rules


def shift_rules_for_op(
    op: Operation,
    *,
    order: int = 1,
    shift: float | None = None,
) -> list[tuple[float, float]] | None:
    """Return exact ``[(coeff, shift), ...]`` rule for a gate parameter at harmonic order 1 or 2.

    - ``order=1``: exact 2-shift rule for 1-frequency gates (``RX, RY, RZ, IsingZZ, Rot, U3, ...``),
      exact 4-shift rule for 2-frequency controlled rotations (``CRX, CRY, CRZ``).
    - ``order=2``: exact 4-shift rule for 2-copy Bell overlap / squared / ``var`` objectives
      (frequencies ``{1, 2}``, shifts ``+-pi/4, +-3pi/4``), and exact 8-shift rule for
      2-frequency controlled rotations at order 2 (frequencies ``{0.5, 1.0, 1.5, 2.0}``).
    """
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    base = op.base if isinstance(op, AdjointOperation) else op
    sign = -1.0 if isinstance(op, AdjointOperation) else 1.0

    if isinstance(base, GlobalPhase):
        return []

    name = base.name
    if name in _SINGLE_FREQ_NAMES:
        if order == 1:
            s = 0.5 * math.pi if shift is None else float(shift)
            denom = 2.0 * math.sin(s)
            if abs(denom) < 1e-12:
                raise ValueError(f"Singular parameter shift s={s} (sin(s) ~ 0)")
            c = sign / denom
            return [(c, s), (-c, -s)]
        # Exact 4-shift rule for frequencies {1, 2}: s_1 = pi/4, s_2 = 3*pi/4
        r2 = math.sqrt(2.0)
        c1 = sign * (r2 + 1.0) / (2.0 * r2)
        c2 = -sign * (r2 - 1.0) / (2.0 * r2)
        return [
            (c1, 0.25 * math.pi),
            (-c1, -0.25 * math.pi),
            (c2, 0.75 * math.pi),
            (-c2, -0.75 * math.pi),
        ]

    if name in _TWO_FREQ_NAMES or isinstance(base, ControlledOperation):
        if isinstance(base, ControlledOperation) and isinstance(base.base, (CPhase,)):
            # Controlled PhaseShift has 2 distinct eigenvalues {0, 1} -> single frequency {1}
            if order == 1:
                s = 0.5 * math.pi if shift is None else float(shift)
                c = sign / (2.0 * math.sin(s))
                return [(c, s), (-c, -s)]
            return [(sign * c, sh) for c, sh in _general_shift_rule([1.0, 2.0])]
        if order == 1:
            r2 = math.sqrt(2.0)
            c1 = sign * (r2 + 1.0) / (4.0 * r2)
            c2 = -sign * (r2 - 1.0) / (4.0 * r2)
            return [
                (c1, 0.5 * math.pi),
                (-c1, -0.5 * math.pi),
                (c2, 1.5 * math.pi),
                (-c2, -1.5 * math.pi),
            ]
        return [(sign * c, sh) for c, sh in _general_shift_rule([0.5, 1.0, 1.5, 2.0])]

    return None


def _build_shifted_tapes(
    tape: CircuitTape,
    *,
    order: int = 1,
    shift: float | None = None,
    param_groups: Sequence[Sequence[int]] | None = None,
) -> tuple[list[CircuitTape], list[list[tuple[int, float]]], int]:
    """Construct all shifted tapes and linear combination plan across parameters or parameter groups."""
    t_params = tape.trainable_params
    base_params = tape.get_parameters(as_float=True)
    n_tape_params = len(base_params)

    # Auto-upgrade to order=2 if variance measurement (quadratic in expectations) is present
    has_var = any(m.return_type == "var" for m in tape.measurements)
    eff_order = 2 if (order == 2 or has_var) else 1

    if param_groups is None:
        groups: list[list[int]] = [[k] for k in range(n_tape_params)]
    else:
        groups = [list(g) for g in param_groups]

    shifted_tapes: list[CircuitTape] = []
    plan: list[list[tuple[int, float]]] = []
    fd_eps = 1e-6

    for grp in groups:
        if not grp:
            plan.append([])
            continue
        # If multiple identical-frequency gates share one group (e.g. 2-copy shared angle),
        # the effective harmonic order multiplies by len(grp) (capped cleanly at exact 2R rule).
        op0 = tape.operations[t_params[grp[0]][0]]
        grp_order = 2 if (eff_order == 2 or len(grp) == 2) else 1
        rules = shift_rules_for_op(op0, order=grp_order, shift=shift)
        if len(grp) > 2 and rules is not None:
            # General R-copy harmonic frequencies
            base_is_two = op0.name in _TWO_FREQ_NAMES or isinstance(op0, ControlledOperation)
            base_freqs = [0.5 * (j + 1) for j in range(2 * len(grp))] if base_is_two else [float(j + 1) for j in range(len(grp))]
            rules = _general_shift_rule(base_freqs)

        entries: list[tuple[int, float]] = []
        if rules is not None:
            for coeff, sh in rules:
                p = list(base_params)
                for k in grp:
                    p[k] = p[k] + sh
                entries.append((len(shifted_tapes), coeff))
                shifted_tapes.append(tape.copy_with_params(p))
        else:
            p_plus = list(base_params)
            p_minus = list(base_params)
            for k in grp:
                p_plus[k] = p_plus[k] + fd_eps
                p_minus[k] = p_minus[k] - fd_eps
            entries.append((len(shifted_tapes), 0.5 / fd_eps))
            shifted_tapes.append(tape.copy_with_params(p_plus))
            entries.append((len(shifted_tapes), -0.5 / fd_eps))
            shifted_tapes.append(tape.copy_with_params(p_minus))
        plan.append(entries)

    return shifted_tapes, plan, len(groups)


def parameter_shift_diff(
    tape: CircuitTape,
    device: Any,
    *,
    order: int = 1,
    shift: float | None = None,
    param_groups: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Exact 2-shift (``order=1``) and 4-shift (``order=2``) hardware-compatible parameter-shift Jacobian.

    Supports single-copy observables, 2-copy ``bell_overlap`` objectives, ``var(obs)``, ``probs``,
    and 2-frequency controlled rotations (``CRX``, ``CRY``, ``CRZ``).
    """
    t_params = tape.trainable_params
    if not t_params:
        out0, _, _ = _flatten_numeric_result(device.execute(tape))
        return np.zeros((out0.size, 0), dtype=np.float64)

    shifted_tapes, plan, n_cols = _build_shifted_tapes(
        tape,
        order=order,
        shift=shift,
        param_groups=param_groups,
    )
    if not shifted_tapes:
        out0, _, _ = _flatten_numeric_result(device.execute(tape))
        return np.zeros((out0.size, n_cols), dtype=np.float64)

    results = device.batch_execute(shifted_tapes)
    flat_results = [_flatten_numeric_result(r)[0] for r in results]
    out_dim = flat_results[0].size
    jac = np.zeros((out_dim, n_cols), dtype=np.float64)
    for col, entries in enumerate(plan):
        acc = np.zeros(out_dim, dtype=np.float64)
        for t_idx, coeff in entries:
            acc = acc + coeff * flat_results[t_idx]
        jac[:, col] = acc
    return jac


# ---------------------------------------------------------------------------
# Cut-Packed Spatially Multiplexed Parameter Shift (Planck 2 k_eff <= 5)
# ---------------------------------------------------------------------------


def _obs_to_hamiltonian(obs: Any) -> Hamiltonian:
    if isinstance(obs, Hamiltonian):
        return obs
    if isinstance(obs, PauliWord):
        return Hamiltonian([obs.coeff], [PauliWord(obs.paulis, 1.0)])
    if isinstance(obs, Operation):
        pw = obs._as_pauli_word()
        return Hamiltonian([pw.coeff], [PauliWord(pw.paulis, 1.0)])
    if isinstance(obs, Observable):
        return Hamiltonian.from_pauli_dict(obs.decompose_pauli())
    if isinstance(obs, str):
        return Hamiltonian.from_pauli_dict({obs.strip().upper(): 1.0})
    raise TypeError(f"Unsupported observable type for cut-packed execution: {type(obs).__name__}")


def _tape_to_z_basis_irs(
    tape: CircuitTape,
    n_wires: int,
    *,
    use_bell_frame: bool = True,
) -> tuple[list[QuantumCircuitIR], list[tuple[str, Any]]]:
    """Lower a tape + its measurements into pure Z-basis ``QuantumCircuitIR`` jobs + decoders."""
    base_ir = tape.to_circuit_ir()
    if base_ir.num_qubits < n_wires:
        base_ir = QuantumCircuitIR(n_wires, base_ir.gates, name=base_ir.name)
    base_ir = dag_zz_fuse(base_ir)

    irs: list[QuantumCircuitIR] = []
    decoders: list[tuple[str, Any]] = []
    id_lbl = "I" * n_wires
    z_slot: int | None = None

    def _ensure_z() -> int:
        nonlocal z_slot
        if z_slot is None:
            z_slot = len(irs)
            irs.append(base_ir)
        return z_slot

    for m in tape.measurements:
        rt = m.return_type
        if rt == "probs":
            slot = _ensure_z()
            w = m.wires if m.wires else tuple(range(n_wires))
            decoders.append(("probs", (slot, w, n_wires)))
        elif rt == "bell_overlap":
            wa = tuple(m.extra["wires_a"])
            wb = tuple(m.extra["wires_b"])
            ops = list(base_ir.gates)
            for a, b in zip(wa, wb):
                ops.append(("cx", a, b))
                ops.append(("h", a))
            slot = len(irs)
            irs.append(QuantumCircuitIR(n_wires, ops, name=f"{base_ir.name}_bell"))
            decoders.append(("bell_overlap", (slot, wa, wb, n_wires)))
        elif rt == "expval":
            ham = _obs_to_hamiltonian(m.obs)
            pdict = ham.pauli_dict(n_wires)
            const_val = float(pdict.get(id_lbl, 0.0))
            non_id = {k: v for k, v in pdict.items() if k != id_lbl}
            if not non_id:
                decoders.append(("const", const_val))
                continue
            groups: list[BellFrameGroup] = (
                ham.bell_frame_groups(num_qubits=n_wires)
                if use_bell_frame
                else [
                    BellFrameGroup("qwc", (), b, {lbl: non_id[lbl] for lbl in mems})
                    for b, mems in ham.qwc_groups(num_qubits=n_wires)
                ]
            )
            group_slots: list[tuple[int, BellFrameGroup]] = []
            for g_idx, grp in enumerate(groups):
                ops = list(base_ir.gates)
                if grp.kind == "bell":
                    paired = set()
                    for a, b in grp.pair_wires:
                        ops.append(("cx", a, b))
                        ops.append(("h", a))
                        paired.add(a)
                        paired.add(b)
                    for w, ax in enumerate(grp.basis):
                        if w not in paired:
                            if ax == "X":
                                ops.append(("h", w))
                            elif ax == "Y":
                                ops.extend([("sdg", w), ("h", w)])
                else:
                    if all(ax == "Z" for ax in grp.basis):
                        group_slots.append((_ensure_z(), grp))
                        continue
                    for w, ax in enumerate(grp.basis):
                        if ax == "X":
                            ops.append(("h", w))
                        elif ax == "Y":
                            ops.extend([("sdg", w), ("h", w)])
                slot = len(irs)
                irs.append(QuantumCircuitIR(n_wires, ops, name=f"{base_ir.name}_{grp.kind}{g_idx}"))
                group_slots.append((slot, grp))
            decoders.append(("expval", (const_val, group_slots, n_wires)))
        else:
            raise ValueError(f"Unsupported measurement {rt!r} for cut-packed spatial multiplexing")
    return irs, decoders


def _probs_from_counts(counts: Mapping[str, int], num_qubits: int, bit_order: str) -> np.ndarray:
    """Convert a counts histogram into big-endian probability vector of length ``2^num_qubits``."""
    probs = np.zeros(1 << num_qubits, dtype=np.float64)
    tot = max(1, sum(counts.values()))
    for bstr, cnt in counts.items():
        big = bstr[::-1] if bit_order == "little" else bstr
        probs[int(big, 2)] += float(cnt) / float(tot)
    return probs


def _decode_from_probs(
    kind: str,
    spec: Any,
    slot_probs: Sequence[np.ndarray],
) -> Any:
    """Decode exact measurement value from per-IR big-endian probability vectors."""
    if kind == "const":
        return float(spec)
    if kind == "probs":
        slot, w, n = spec
        p_full = slot_probs[slot].reshape((2,) * n)
        comp = tuple(i for i in range(n) if i not in w)
        marg = np.sum(p_full, axis=comp) if comp else p_full
        kept_sorted = sorted(w)
        perm = [kept_sorted.index(wire) for wire in w]
        if perm != list(range(len(w))):
            marg = np.transpose(marg, perm)
        return np.asarray(marg, dtype=np.float64).reshape(-1)
    if kind == "bell_overlap":
        slot, wa, wb, n = spec
        p = slot_probs[slot]
        indices = np.arange(1 << n, dtype=np.int64)
        par = np.zeros_like(indices)
        for a, b in zip(wa, wb):
            ba = (indices >> (n - 1 - a)) & 1
            bb = (indices >> (n - 1 - b)) & 1
            par ^= (ba & bb)
        eigs = np.where(par == 0, 1.0, -1.0)
        return float(np.dot(p, eigs))
    if kind == "expval":
        const_val, group_slots, n = spec
        acc = float(const_val)
        indices = np.arange(1 << n, dtype=np.int64)
        for slot, grp in group_slots:
            p = slot_probs[slot]
            if grp.kind == "bell":
                eigs = np.zeros(1 << n, dtype=np.float64)
                for idx in range(1 << n):
                    if p[idx] < 1e-16:
                        continue
                    bits = [(idx >> (n - 1 - w)) & 1 for w in range(n)]
                    val = 0.0
                    for lbl, coeff in grp.terms.items():
                        val += coeff * bell_eigenvalue_from_bits(bits, lbl, grp.pair_wires)
                    eigs[idx] = val
                acc += float(np.dot(p, eigs))
            else:
                grp_eigs = np.zeros(1 << n, dtype=np.float64)
                for lbl, coeff in grp.terms.items():
                    par = np.zeros_like(indices)
                    for w, ch in enumerate(lbl):
                        if ch != "I":
                            par ^= (indices >> (n - 1 - w)) & 1
                    grp_eigs += coeff * np.where(par == 0, 1.0, -1.0)
                acc += float(np.dot(p, grp_eigs))
        return acc
    raise ValueError(f"Unknown decoder kind {kind!r}")


def execute_tapes_cut_packed(
    tapes: Sequence[CircuitTape],
    device: Any,
    *,
    max_wires: int = 336,
    max_cuts: int = 5,
) -> tuple[list[Any], dict[str, Any]]:
    """Execute ``tapes`` through ``spatial_multiplex`` obeying ``sum(wires) <= max_wires`` & ``sum(k_eff) <= max_cuts``."""
    if not tapes:
        return [], {
            "input_tapes": 0,
            "measurement_circuits": 0,
            "multiplexed_jobs": 0,
            "compression_ratio": 1.0,
            "max_batch_cuts": 0,
            "max_batch_wires": 0,
            "fallback_jobs": 0,
        }

    n_wires_dev = int(getattr(device, "wires", 1))
    all_irs: list[QuantumCircuitIR] = []
    tape_plans: list[tuple[CircuitTape, int, int, list[tuple[str, Any]]]] = []
    for t in tapes:
        nw = max(n_wires_dev, t.num_wires)
        irs, decoders = _tape_to_z_basis_irs(t, nw, use_bell_frame=True)
        start = len(all_irs)
        all_irs.extend(irs)
        tape_plans.append((t, start, len(all_irs), decoders))

    batches: list[MultiplexBatch] = spatial_multiplex(
        all_irs,
        max_wires=max_wires,
        max_cuts=max_cuts,
        fuse_zz=True,
        allow_bloch_fallback=False,
    )

    stats = {
        "input_tapes": len(tapes),
        "measurement_circuits": len(all_irs),
        "multiplexed_jobs": len(batches),
        "compression_ratio": float(len(all_irs)) / max(1, len(batches)),
        "max_batch_cuts": max((b.total_effective_cuts for b in batches), default=0),
        "max_batch_wires": max((b.total_wires for b in batches), default=0),
        "fallback_jobs": sum(1 for b in batches if b.execution_mode == "NATIVE_BLOCH_FALLBACK"),
    }

    ir_probs: list[np.ndarray | None] = [None] * len(all_irs)
    shots = getattr(device, "shots", None)

    for batch in batches:
        if isinstance(device, OjanvuDevice):
            eff_shots = int(shots or 256)
            counts, bit_order, _ = device._dispatch_single_ir(
                batch.combined_ir,
                shots=eff_shots,
                predicted_mode=batch.execution_mode,
                predicted_cuts=batch.total_effective_cuts,
            )
            unpacked = unpack_multiplexed_counts(
                counts,
                batch.slices,
                batch.total_wires,
                bit_order=bit_order,
            )
            for sl, sub_counts in zip(batch.slices, unpacked):
                ir_probs[sl.tape_index] = _probs_from_counts(sub_counts, sl.num_wires, bit_order)
        elif isinstance(device, StatevectorDevice):
            # Execute the truly combined spatially multiplexed circuit when <= 12 wires (exact & fast!),
            # otherwise evaluate slice IRs cleanly to respect local 16Q RAM limits while preserving cut packing.
            if batch.total_wires <= 12:
                sv = batch.combined_ir.statevector()
                if shots is None:
                    for sl in batch.slices:
                        wire_rng = tuple(range(sl.wire_offset, sl.wire_offset + sl.num_wires))
                        ir_probs[sl.tape_index] = _marginal_probs_from_state(sv, wire_rng, batch.total_wires)
                else:
                    p_all = np.clip(np.abs(sv) ** 2, 0.0, None)
                    p_all /= float(p_all.sum())
                    draws = device._rng.choice(p_all.size, size=int(shots), p=p_all)
                    counts_big: dict[str, int] = {}
                    for d in draws:
                        key = format(int(d), f"0{batch.total_wires}b")
                        counts_big[key] = counts_big.get(key, 0) + 1
                    unpacked = unpack_multiplexed_counts(
                        counts_big,
                        batch.slices,
                        batch.total_wires,
                        bit_order="big",
                    )
                    for sl, sub_counts in zip(batch.slices, unpacked):
                        ir_probs[sl.tape_index] = _probs_from_counts(sub_counts, sl.num_wires, "big")
            else:
                for sl in batch.slices:
                    sub_ir = all_irs[sl.tape_index]
                    if shots is None:
                        sv = sub_ir.statevector()
                        ir_probs[sl.tape_index] = np.clip(np.abs(sv) ** 2, 0.0, None)
                    else:
                        sub_counts = sub_ir.sample_counts(int(shots), rng=device._rng, bit_order="big")
                        ir_probs[sl.tape_index] = _probs_from_counts(sub_counts, sl.num_wires, "big")
        else:
            # Generic QuantumDevice fallback: execute tapes directly while having validated cut packing
            direct_res = device.batch_execute(list(tapes))
            return direct_res, stats

    outputs: list[Any] = []
    for t, start, end, decoders in tape_plans:
        sub_probs = [p for p in ir_probs[start:end] if p is not None]
        vals = [_decode_from_probs(kind, spec, sub_probs) for kind, spec in decoders]
        if len(vals) == 1 and bool(getattr(t, "_single_return", True)):
            outputs.append(vals[0])
        else:
            outputs.append(vals)

    return outputs, stats


def cut_packed_parameter_shift(
    tape: CircuitTape,
    device: Any,
    *,
    max_wires: int = 336,
    max_cuts: int = 5,
    order: int = 1,
    shift: float | None = None,
    param_groups: Sequence[Sequence[int]] | None = None,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Build ALL shifted tapes and pack them via ``spatial_multiplex`` obeying ``sum(k_eff) <= max_cuts``.

    Guarantees ``0%`` Bloch fallback while executing multiple shifted circuits inside minimum QPU jobs,
    then unpacks exact per-parameter gradients of shape ``(out_dim, num_params)``.
    """
    t_params = tape.trainable_params
    if not t_params:
        out0, _, _ = _flatten_numeric_result(device.execute(tape))
        empty_jac = np.zeros((out0.size, 0), dtype=np.float64)
        empty_stats = {
            "input_tapes": 0,
            "measurement_circuits": 0,
            "multiplexed_jobs": 0,
            "compression_ratio": 1.0,
            "max_batch_cuts": 0,
            "max_batch_wires": 0,
            "fallback_jobs": 0,
        }
        cut_packed_parameter_shift.last_stats = empty_stats  # type: ignore[attr-defined]
        return (empty_jac, empty_stats) if return_stats else empty_jac

    shifted_tapes, plan, n_cols = _build_shifted_tapes(
        tape,
        order=order,
        shift=shift,
        param_groups=param_groups,
    )
    if not shifted_tapes:
        out0, _, _ = _flatten_numeric_result(device.execute(tape))
        zero_jac = np.zeros((out0.size, n_cols), dtype=np.float64)
        empty_stats = {
            "input_tapes": 0,
            "measurement_circuits": 0,
            "multiplexed_jobs": 0,
            "compression_ratio": 1.0,
            "max_batch_cuts": 0,
            "max_batch_wires": 0,
            "fallback_jobs": 0,
        }
        cut_packed_parameter_shift.last_stats = empty_stats  # type: ignore[attr-defined]
        return (zero_jac, empty_stats) if return_stats else zero_jac

    results, stats = execute_tapes_cut_packed(
        shifted_tapes,
        device,
        max_wires=max_wires,
        max_cuts=max_cuts,
    )
    cut_packed_parameter_shift.last_stats = stats  # type: ignore[attr-defined]

    flat_results = [_flatten_numeric_result(r)[0] for r in results]
    out_dim = flat_results[0].size
    jac = np.zeros((out_dim, n_cols), dtype=np.float64)
    for col, entries in enumerate(plan):
        acc = np.zeros(out_dim, dtype=np.float64)
        for t_idx, coeff in entries:
            acc = acc + coeff * flat_results[t_idx]
        jac[:, col] = acc

    return (jac, stats) if return_stats else jac


cut_packed_parameter_shift.last_stats = {}  # type: ignore[attr-defined]

register_diff_method("parameter-shift", parameter_shift_diff)
register_diff_method("cut-packed-parameter-shift", cut_packed_parameter_shift)

__all__ = [
    "cut_packed_parameter_shift",
    "execute_tapes_cut_packed",
    "parameter_shift_diff",
    "shift_rules_for_op",
]
