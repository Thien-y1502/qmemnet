"""Exact Fubini-Study Quantum Fisher Information / Metric Tensor for Quantum Natural Gradient."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..backends.statevector import StatevectorDevice, apply_matrix_to_state, apply_op_to_state
from ..measurements import PauliWord, expval
from ..ops import Operation
from ..qnode import CircuitTape
from .adjoint import op_param_derivative_matrices


def _partition_commuting_layer_blocks(tape: CircuitTape) -> list[list[int]]:
    """Group parameter column indices into commuting layer blocks for block-diagonal QNG."""
    t_params = tape.trainable_params
    op_to_cols: dict[int, list[int]] = {}
    for col, (op_idx, _p_idx) in enumerate(t_params):
        op_to_cols.setdefault(op_idx, []).append(col)

    blocks: list[list[int]] = []
    cur_block: list[int] = []
    cur_wires: set[int] = set()

    for op_idx, op in enumerate(tape.operations):
        wires = set(op.wires)
        if op_idx not in op_to_cols:
            # Non-parameterized gate touching any active layer wire closes the current commuting block
            if cur_block and (wires & cur_wires or op.num_wires >= 2):
                blocks.append(cur_block)
                cur_block = []
                cur_wires = set()
            continue

        # Parameterized op touching an already-occupied wire starts a new layer block
        if cur_block and (wires & cur_wires):
            blocks.append(cur_block)
            cur_block = []
            cur_wires = set()

        cur_block.extend(op_to_cols[op_idx])
        cur_wires.update(wires)

    if cur_block:
        blocks.append(cur_block)
    return blocks


def _exact_statevector_metric_tensor(
    tape: CircuitTape,
    device: Any,
    approx: str,
) -> np.ndarray:
    """Compute exact Fubini-Study metric tensor via statevector tangent vectors ``|d_i psi>``."""
    t_params = tape.trainable_params
    n_params = len(t_params)
    if n_params == 0:
        return np.zeros((0, 0), dtype=np.float64)

    n_wires = max(int(getattr(device, "wires", 1)), tape.num_wires)
    apply_op_fn = getattr(device, "apply_op_to_state", StatevectorDevice.apply_op_to_state)
    apply_mat_fn = getattr(device, "apply_matrix_to_state", StatevectorDevice.apply_matrix_to_state)

    op_to_cols: dict[int, list[tuple[int, int]]] = {}
    for col, (op_idx, p_idx) in enumerate(t_params):
        op_to_cols.setdefault(op_idx, []).append((p_idx, col))

    # Forward pass recording intermediate states before each operation
    states_before: list[np.ndarray] = []
    psi = np.zeros(1 << n_wires, dtype=np.complex128)
    psi[0] = 1.0 + 0.0j
    for op in tape.operations:
        if op.is_channel:
            raise ValueError(
                f"qng_metric_tensor cannot run on statevector with non-unitary channel {op.name!r}"
            )
        states_before.append(psi)
        psi = apply_op_fn(psi, op, n_wires)

    # Build final statevector |psi> and each tangent vector |d_i psi>
    # Propagate tangent vectors forward through remaining gates
    tangents: list[np.ndarray] = [np.zeros_like(psi) for _ in range(n_params)]
    for op_idx, cols_for_op in op_to_cols.items():
        op = tape.operations[op_idx]
        deriv_mats = op_param_derivative_matrices(op)
        if deriv_mats is None:
            raise ValueError(f"qng_metric_tensor has no analytic derivative for operation {op.name!r}")
        pre_state = states_before[op_idx]
        for p_idx, col in cols_for_op:
            vec = apply_mat_fn(pre_state, deriv_mats[p_idx], op.wires, n_wires)
            for tail_op in tape.operations[op_idx + 1 :]:
                vec = apply_op_fn(vec, tail_op, n_wires)
            tangents[col] = vec

    # Project tangent vectors orthogonal to |psi>: |v_i> = |d_i psi> - <psi | d_i psi> |psi>
    # Then g_{ij} = Re(<v_i | v_j>) = Re(<d_i psi | d_j psi> - <d_i psi | psi><psi | d_j psi>)
    # Constructing Gram matrix V^dag V guarantees exact symmetry and PSD up to floating-point eps!
    proj_vecs = np.zeros((n_params, psi.size), dtype=np.complex128)
    for col in range(n_params):
        dpsi = tangents[col]
        overlap = np.vdot(psi, dpsi)
        proj_vecs[col] = dpsi - overlap * psi

    if approx == "diag":
        diag_vals = np.real(np.sum(proj_vecs.conj() * proj_vecs, axis=1))
        diag_vals = np.clip(diag_vals, 0.0, None)
        return np.diag(diag_vals.astype(np.float64))

    g_full = np.real(proj_vecs @ proj_vecs.conj().T).astype(np.float64)
    g_full = 0.5 * (g_full + g_full.T)

    if approx == "full":
        return g_full

    # Block-diagonal projection over commuting circuit layers (principal submatrices of PSD g_full are PSD!)
    blocks = _partition_commuting_layer_blocks(tape)
    g_block = np.zeros((n_params, n_params), dtype=np.float64)
    for blk in blocks:
        idx = np.asarray(blk, dtype=np.int64)
        g_block[np.ix_(idx, idx)] = g_full[np.ix_(idx, idx)]
    return 0.5 * (g_block + g_block.T)


def _op_generator_pauli(op: Operation) -> tuple[PauliWord, float] | None:
    """Map single-parameter Pauli-generated gate to ``(PauliWord, scale)`` for hardware QNG."""
    name = op.name
    if name == "RX":
        return PauliWord({op.wires[0]: "X"}, 1.0), 0.5
    if name == "RY":
        return PauliWord({op.wires[0]: "Y"}, 1.0), 0.5
    if name == "RZ":
        return PauliWord({op.wires[0]: "Z"}, 1.0), 0.5
    if name == "PhaseShift":
        return PauliWord({op.wires[0]: "Z"}, 1.0), 0.5
    if name == "IsingXX":
        return PauliWord({op.wires[0]: "X", op.wires[1]: "X"}, 1.0), 0.5
    if name == "IsingYY":
        return PauliWord({op.wires[0]: "Y", op.wires[1]: "Y"}, 1.0), 0.5
    if name == "IsingZZ":
        return PauliWord({op.wires[0]: "Z", op.wires[1]: "Z"}, 1.0), 0.5
    return None


def _hardware_block_metric_tensor(
    tape: CircuitTape,
    device: Any,
    approx: str,
) -> np.ndarray:
    """Stokes et al. hardware-executable block-diagonal / diagonal metric tensor via Pauli covariances."""
    exp_tape = tape.expand()
    t_params = exp_tape.trainable_params
    n_params = len(t_params)
    if n_params == 0:
        return np.zeros((0, 0), dtype=np.float64)

    n_wires = max(int(getattr(device, "wires", 1)), exp_tape.num_wires)
    blocks = _partition_commuting_layer_blocks(exp_tape)
    g = np.zeros((n_params, n_params), dtype=np.float64)

    for blk in blocks:
        first_op_idx = min(t_params[col][0] for col in blk)
        prefix_ops = list(exp_tape.operations[:first_op_idx])

        gens: list[tuple[int, PauliWord, float]] = []
        for col in blk:
            op = exp_tape.operations[t_params[col][0]]
            gp = _op_generator_pauli(op)
            if gp is not None:
                gens.append((col, gp[0], gp[1]))

        if not gens:
            continue

        # Diagonal variances: for Pauli G (G^2 = I), Cov(s G, s G) = s^2 (1 - <G>^2)
        exp_single: dict[int, float] = {}
        eval_tapes: list[CircuitTape] = []
        single_cols: list[int] = []
        for col, pw, _s in gens:
            t_sub = CircuitTape(ops=prefix_ops, measurements=[expval(pw)], num_wires=n_wires)
            t_sub._single_return = True  # type: ignore[attr-defined]
            eval_tapes.append(t_sub)
            single_cols.append(col)

        pair_meta: list[tuple[int, int, float, float]] = []
        if approx != "diag":
            for i in range(len(gens)):
                col_i, pw_i, s_i = gens[i]
                for j in range(i + 1, len(gens)):
                    col_j, pw_j, s_j = gens[j]
                    if set(pw_i.wires) & set(pw_j.wires):
                        continue
                    pw_ij = pw_i @ pw_j
                    t_sub = CircuitTape(ops=prefix_ops, measurements=[expval(pw_ij)], num_wires=n_wires)
                    t_sub._single_return = True  # type: ignore[attr-defined]
                    eval_tapes.append(t_sub)
                    pair_meta.append((col_i, col_j, s_i, s_j))

        raw_vals = [float(v) for v in device.batch_execute(eval_tapes)]
        for idx, col in enumerate(single_cols):
            exp_single[col] = raw_vals[idx]

        for col, _pw, s in gens:
            val = float(s * s) * max(0.0, 1.0 - exp_single[col] ** 2)
            g[col, col] = val

        offset = len(single_cols)
        for p_idx, (col_i, col_j, s_i, s_j) in enumerate(pair_meta):
            ev_ij = raw_vals[offset + p_idx]
            cov = float(s_i * s_j) * (ev_ij - exp_single[col_i] * exp_single[col_j])
            g[col_i, col_j] = cov
            g[col_j, col_i] = cov

    # Ensure PSD projection under finite-shot sampling noise
    g = 0.5 * (g + g.T)
    eigvals, eigvecs = np.linalg.eigh(g)
    eigvals = np.clip(eigvals, 0.0, None)
    return (eigvecs * eigvals) @ eigvecs.T


def qng_metric_tensor(
    tape: CircuitTape,
    device: Any,
    *,
    approx: str = "block-diag",
    reg: float = 1e-4,
) -> np.ndarray:
    """Compute the Fubini-Study Quantum Fisher Information / Metric Tensor ``g_{ij}(theta)``.

    ``g_{ij} = Re[<d_i psi | d_j psi> - <d_i psi | psi><psi | d_j psi>]``

    Args:
        tape: Recorded ``CircuitTape`` whose trainable parameters define coordinates ``theta``.
        device: ``StatevectorDevice`` (exact analytic) or hardware/replay ``QuantumDevice``.
        approx: ``"block-diag"`` (commuting layer blocks), ``"diag"``, or ``"full"``.
        reg: Non-negative Tikhonov diagonal regularization added as ``+ reg * I``.

    Returns:
        Real symmetric positive semi-definite ``(P, P)`` NumPy array (strictly PD when ``reg > 0``).
    """
    mode = str(approx).strip().lower()
    if mode not in ("block-diag", "diag", "full"):
        raise ValueError(f"approx must be 'block-diag', 'diag', or 'full', got {approx!r}")
    reg_val = float(reg)
    if reg_val < 0.0:
        raise ValueError(f"Regularization reg must be >= 0, got {reg}")

    if isinstance(device, StatevectorDevice) and getattr(device, "shots", None) is None:
        g = _exact_statevector_metric_tensor(tape, device, mode)
    elif mode == "full":
        # Full off-block Fubini-Study requires statevector simulation
        sim = StatevectorDevice(wires=max(int(getattr(device, "wires", 1)), tape.num_wires), shots=None)
        g = _exact_statevector_metric_tensor(tape, sim, "full")
    else:
        g = _hardware_block_metric_tensor(tape, device, mode)

    if reg_val > 0.0 and g.shape[0] > 0:
        g = g + reg_val * np.eye(g.shape[0], dtype=np.float64)
    return 0.5 * (g + g.T)


__all__ = [
    "qng_metric_tensor",
]
