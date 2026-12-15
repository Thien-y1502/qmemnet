"""Error mitigation & circuit cutting: ZNE unitary folding, SPAM readout mitigation, and cut overhead analysis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..circuits.compiler import QuantumCircuitIR, count_effective_zz_cuts
from ..ops import Operation, pause_recording
from ..qnode import CircuitTape, QNode


# ---------------------------------------------------------------------------
# Zero-Noise Extrapolation (ZNE) via Unitary Folding
# ---------------------------------------------------------------------------


def fold_global(tape: CircuitTape, scale_factor: float) -> CircuitTape:
    """Globally fold a tape's unitary operations ``U -> U (U^dagger U)^k`` (exact noiseless identity)."""
    sf = float(scale_factor)
    if not math.isfinite(sf) or sf < 1.0 - 1e-12:
        raise ValueError(f"scale_factor must be >= 1.0, got {scale_factor!r}")
    if abs(sf - 1.0) <= 1e-12:
        return CircuitTape(
            ops=list(tape.operations),
            measurements=list(tape.measurements),
            num_wires=tape.num_wires,
            name=f"{tape.name}_fold1",
        )

    unitary_ops = [op for op in tape.operations if not op.is_channel]
    n_u = len(unitary_ops)
    if n_u == 0:
        return CircuitTape(
            ops=list(tape.operations),
            measurements=list(tape.measurements),
            num_wires=tape.num_wires,
            name=f"{tape.name}_fold{sf:g}",
        )

    full_folds = int(math.floor((sf - 1.0) / 2.0 + 1e-12))
    rem = max(0.0, (sf - 1.0) / 2.0 - full_folds)
    tail_len = int(round(rem * n_u))

    folded: list[Operation] = list(tape.operations)
    with pause_recording():
        inv_full = [op.adjoint() for op in reversed(unitary_ops)]
        for _ in range(full_folds):
            folded.extend(inv_full)
            folded.extend(unitary_ops)
        if tail_len > 0:
            tail = unitary_ops[-tail_len:]
            inv_tail = [op.adjoint() for op in reversed(tail)]
            folded.extend(inv_tail)
            folded.extend(tail)

    return CircuitTape(
        ops=folded,
        measurements=list(tape.measurements),
        num_wires=tape.num_wires,
        name=f"{tape.name}_fold{sf:g}",
    )


def _extrapolate_to_zero(
    scale_factors: np.ndarray,
    values: np.ndarray,
    extrapolator: str,
    poly_order: int = 2,
) -> np.ndarray:
    """Extrapolate array ``values`` of shape ``(K, ...)`` measured at ``scale_factors`` back to ``0.0``."""
    x = np.asarray(scale_factors, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    k = x.size
    if k == 1:
        return y[0]
    mode = str(extrapolator).strip().lower()

    if mode == "richardson":
        # Exact Lagrange interpolation weights evaluated at x = 0
        weights = np.ones(k, dtype=np.float64)
        for i in range(k):
            for j in range(k):
                if i != j:
                    weights[i] *= (0.0 - x[j]) / (x[i] - x[j])
        return np.tensordot(weights, y, axes=([0], [0]))

    if mode == "linear":
        deg = 1
    elif mode == "poly":
        deg = min(int(poly_order), k - 1)
    else:
        raise ValueError(f"Unsupported extrapolator {extrapolator!r}; expected 'richardson', 'linear', or 'poly'")

    # Vandermonde least-squares fit y(s) = sum_{d=0}^deg c_d s^d -> return c_0
    vander = np.vander(x, N=deg + 1, increasing=True)  # shape (K, deg+1)
    orig_shape = y.shape[1:]
    y_2d = y.reshape(k, -1)
    coeffs, _, _, _ = np.linalg.lstsq(vander, y_2d, rcond=None)
    return coeffs[0].reshape(orig_shape)


def zero_noise_extrapolation(
    tape_or_qnode: CircuitTape | QNode | None = None,
    *,
    scale_factors: Sequence[float] = (1.0, 3.0, 5.0),
    extrapolator: str = "richardson",
    poly_order: int = 2,
) -> Any:
    """Zero-Noise Extrapolation (ZNE) via global unitary folding and Richardson/linear extrapolation.

    Can be applied directly to a ``CircuitTape`` (returning ``(folded_tapes, postproc_fn)``) or used
    as a decorator ``@zne(scale_factors=(1, 3, 5))`` over any ``@qnode``.
    """
    sf_arr = np.asarray([float(s) for s in scale_factors], dtype=np.float64)
    if sf_arr.size < 2:
        raise ValueError("zero_noise_extrapolation requires at least 2 distinct scale_factors")
    if len(set(np.round(sf_arr, 10).tolist())) != sf_arr.size:
        raise ValueError(f"scale_factors must be distinct, got {scale_factors}")
    if np.any(sf_arr < 1.0 - 1e-12):
        raise ValueError(f"All scale_factors must be >= 1.0, got {scale_factors}")

    if tape_or_qnode is None:
        return lambda obj: zero_noise_extrapolation(
            obj,
            scale_factors=scale_factors,
            extrapolator=extrapolator,
            poly_order=poly_order,
        )

    if isinstance(tape_or_qnode, QNode):
        return tape_or_qnode.with_transform(
            lambda t: zero_noise_extrapolation(
                t,
                scale_factors=scale_factors,
                extrapolator=extrapolator,
                poly_order=poly_order,
            )
        )

    folded_tapes = [fold_global(tape_or_qnode, float(s)) for s in sf_arr]

    def _postprocess(results: list[Any]) -> Any:
        first = results[0]
        if isinstance(first, (int, float, np.floating, np.integer)):
            vals = np.asarray([float(r) for r in results], dtype=np.float64)
            return float(_extrapolate_to_zero(sf_arr, vals, extrapolator, poly_order))
        arr = np.asarray(results, dtype=np.float64)
        out = _extrapolate_to_zero(sf_arr, arr, extrapolator, poly_order)
        if isinstance(first, list):
            return out.tolist()
        if isinstance(first, tuple):
            return tuple(out.tolist())
        return out

    return folded_tapes, _postprocess


zne = zero_noise_extrapolation


# ---------------------------------------------------------------------------
# Readout / SPAM Confusion-Matrix Mitigation + Simplex Projection
# ---------------------------------------------------------------------------


def project_probability_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex ``{p >= 0 : sum(p) = 1}`` (Duchi et al. 2008)."""
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = x.size
    if n == 0:
        return x.copy()
    u = np.sort(x)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.full(n, 1.0 / n, dtype=np.float64)
    rho = int(np.nonzero(cond)[0][-1])
    theta = float(cssv[rho] / (rho + 1.0))
    return np.maximum(x - theta, 0.0)


def _assemble_confusion_matrix(confusion_matrix: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    if isinstance(confusion_matrix, np.ndarray) and confusion_matrix.ndim == 2:
        m = np.asarray(confusion_matrix, dtype=np.float64)
    elif isinstance(confusion_matrix, Sequence) and len(confusion_matrix) > 0:
        first = np.asarray(confusion_matrix[0], dtype=np.float64)
        if first.ndim == 2:
            m = first
            for nxt in confusion_matrix[1:]:
                m = np.kron(m, np.asarray(nxt, dtype=np.float64))
        else:
            m = np.asarray(confusion_matrix, dtype=np.float64)
    else:
        m = np.asarray(confusion_matrix, dtype=np.float64)

    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D, got shape {m.shape}")
    return m


def _invert_spam_probs(
    m_mat: np.ndarray,
    p_noisy: np.ndarray,
    *,
    project_simplex: bool = True,
    reg: float = 0.0,
) -> np.ndarray:
    p = np.asarray(p_noisy, dtype=np.float64).reshape(-1)
    if p.size != m_mat.shape[0]:
        raise ValueError(f"Probability vector length {p.size} != confusion matrix dimension {m_mat.shape[0]}")
    if reg > 0.0:
        a = m_mat.T @ m_mat + float(reg) * np.eye(m_mat.shape[0], dtype=np.float64)
        p_hat = np.linalg.solve(a, m_mat.T @ p)
    else:
        try:
            p_hat = np.linalg.solve(m_mat, p)
        except np.linalg.LinAlgError:
            p_hat, _, _, _ = np.linalg.lstsq(m_mat, p, rcond=None)
    if project_simplex:
        p_hat = project_probability_simplex(p_hat)
    return p_hat


def readout_mitigation(
    confusion_matrix: np.ndarray | Sequence[np.ndarray],
    probs_or_counts: np.ndarray | Mapping[str, int | float] | CircuitTape | QNode | None = None,
    *,
    project_simplex: bool = True,
    reg: float = 0.0,
) -> Any:
    """Invert SPAM readout confusion matrix ``M`` (``p_noisy = M @ p_true``) with exact simplex projection.

    Supports:
    - Direct NumPy probability vector: ``readout_mitigation(M, p_noisy) -> np.ndarray``
    - Direct bitstring counts dict: ``readout_mitigation(M, counts) -> dict[str, float]``
    - ``@qnode`` transform / decorator: ``@readout_mitigation(M)`` or ``qnode(..., transforms=[readout_mitigation(M)])``.
    """
    m_mat = _assemble_confusion_matrix(confusion_matrix)
    dim = m_mat.shape[0]
    n_bits = int(round(math.log2(dim)))

    def _mitigate_value(val: Any) -> Any:
        if isinstance(val, Mapping):
            tot = float(sum(val.values()))
            if tot <= 0.0:
                return dict(val)
            p_vec = np.zeros(dim, dtype=np.float64)
            for k, v in val.items():
                idx = int(str(k).strip(), 2)
                p_vec[idx] += float(v) / tot
            p_clean = _invert_spam_probs(m_mat, p_vec, project_simplex=project_simplex, reg=reg)
            return {format(i, f"0{n_bits}b"): float(p_clean[i]) for i in range(dim) if p_clean[i] > 1e-12}
        arr = np.asarray(val, dtype=np.float64)
        return _invert_spam_probs(m_mat, arr, project_simplex=project_simplex, reg=reg)

    def _transform(obj: CircuitTape | QNode) -> Any:
        if isinstance(obj, QNode):
            return obj.with_transform(_transform)
        if isinstance(obj, CircuitTape):
            return [obj], (lambda results: _mitigate_value(results[0]))
        return _mitigate_value(obj)

    if probs_or_counts is None:
        return _transform
    if isinstance(probs_or_counts, (CircuitTape, QNode)):
        return _transform(probs_or_counts)
    return _mitigate_value(probs_or_counts)


# ---------------------------------------------------------------------------
# Analytical Wire-Cut & Gate-Cut Quasiprobability Overhead Estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CircuitCuttingReport:
    """Analytical circuit-cutting quasiprobability sampling overhead report."""

    num_qubits: int
    wire_cuts: int
    effective_gate_cuts: int
    fused_zz_blocks: int
    two_qubit_gates: int
    wire_cut_sampling_overhead: float
    wire_cut_locc_overhead: float
    gate_cut_sampling_overhead: float
    subcircuit_wire_counts: tuple[int, ...]
    planck2_feasible: bool
    predicted_execution_mode: str


def cut_circuit_decompose(
    tape_or_ir: CircuitTape | QuantumCircuitIR,
    *,
    cut_wires: Sequence[int] | None = None,
    max_subcircuit_wires: int | None = None,
) -> CircuitCuttingReport:
    """Compute exact analytical wire-cut (``9^{k_wire}``) and Planck 2 gate-cut sampling overhead."""
    ir = tape_or_ir if isinstance(tape_or_ir, QuantumCircuitIR) else tape_or_ir.to_circuit_ir()
    analysis = count_effective_zz_cuts(ir)
    n = ir.num_qubits

    if cut_wires is not None:
        k_wire = len(list(cut_wires))
        if max_subcircuit_wires is not None and max_subcircuit_wires > 0:
            n_parts = max(1, int(math.ceil(n / float(max_subcircuit_wires))))
            base_sz, rem = divmod(n, n_parts)
            sub_sizes = tuple(base_sz + (1 if i < rem else 0) for i in range(n_parts))
        else:
            half = n // 2
            sub_sizes = (half, n - half) if (k_wire > 0 and n >= 2) else (n,)
    else:
        # Estimate crossing 2Q interactions across a balanced bipartition [0..mid-1] | [mid..n-1]
        if n <= 1:
            k_wire = 0
            sub_sizes = (n,)
        else:
            mid = max_subcircuit_wires if (max_subcircuit_wires is not None and 0 < max_subcircuit_wires < n) else (n // 2)
            crossing_gates = 0
            for op in ir.lower_to_planck2_basis().gates:
                g = str(op[0])
                if g in ("cx", "cz", "cy", "swap"):
                    u, v = int(op[1]), int(op[2])  # type: ignore[arg-type]
                    if (u < mid) != (v < mid):
                        crossing_gates += 1
            k_wire = crossing_gates
            sub_sizes = (mid, n - mid)

    wire_overhead = float(9.0**k_wire) if k_wire < 150 else float("inf")
    wire_locc = float(4.0**k_wire) if k_wire < 250 else float("inf")
    gate_overhead = float(9.0**analysis.effective_cuts) if analysis.effective_cuts < 150 else float("inf")

    return CircuitCuttingReport(
        num_qubits=n,
        wire_cuts=k_wire,
        effective_gate_cuts=analysis.effective_cuts,
        fused_zz_blocks=analysis.fused_zz_blocks,
        two_qubit_gates=analysis.two_qubit_gates,
        wire_cut_sampling_overhead=wire_overhead,
        wire_cut_locc_overhead=wire_locc,
        gate_cut_sampling_overhead=gate_overhead,
        subcircuit_wire_counts=sub_sizes,
        planck2_feasible=(analysis.effective_cuts <= 5),
        predicted_execution_mode=analysis.predicted_execution_mode,
    )


__all__ = [
    "CircuitCuttingReport",
    "cut_circuit_decompose",
    "fold_global",
    "project_probability_simplex",
    "readout_mitigation",
    "zero_noise_extrapolation",
    "zne",
]
