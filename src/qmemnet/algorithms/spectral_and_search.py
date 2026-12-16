"""Spectral, signal-processing, phase/amplitude estimation, search, and quantum walk algorithms."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares, minimize
from scipy.stats import beta as beta_dist

from ..backends.statevector import (
    StatevectorDevice,
    apply_matrix_to_state,
    apply_op_to_state,
)
from ..gradients.adjoint import op_param_derivative_matrices
from ..measurements import Hamiltonian, PauliWord, probs
from ..ops import (
    Hadamard,
    MultiControlledX,
    Operation,
    PauliX,
    PauliZ,
    PhaseShift,
    QubitUnitary,
    Rot,
    RY,
    ctrl,
    pause_recording,
)
from ..qnode import CircuitTape, qnode
from ..templates.layers import StronglyEntanglingLayers
from ..templates.subroutines import InverseQFT, TrotterizedEvolution


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _householder_state_prep_unitary(target_state: np.ndarray) -> np.ndarray:
    """Build an exact ``d x d`` unitary ``U`` with first column ``U |0> == target_state``."""
    v = np.asarray(target_state, dtype=np.complex128).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm < 1e-15:
        raise ValueError("Eigenstate vector must have non-zero norm")
    v = v / norm
    d = v.size
    e0 = np.zeros(d, dtype=np.complex128)
    e0[0] = 1.0 + 0.0j
    # Match global phase of v[0] so reflection vector w = v - exp(i phi) e0 is well-conditioned
    if abs(v[0]) > 1e-14:
        phase = v[0] / abs(v[0])
    else:
        phase = 1.0 + 0.0j
    w = v - phase * e0
    w_norm_sq = float(np.real(np.vdot(w, w)))
    if w_norm_sq < 1e-24:
        u = np.eye(d, dtype=np.complex128)
        u[0, 0] = phase
        return u
    # Householder H = I - 2 w w^H / ||w||^2 maps (phase * e0) -> v
    h_mat = np.eye(d, dtype=np.complex128) - (2.0 / w_norm_sq) * np.outer(w, w.conj())
    # Multiply column 0 (or whole matrix) by phase so H_scaled @ e0 = v
    return h_mat * phase


def _build_universal_unitary_tape(
    params: np.ndarray,
    n_qubits: int,
    n_layers: int,
) -> CircuitTape:
    """Construct a full ``U(2^n)`` parameterized tape (StronglyEntanglingLayers + final Rot + PhaseShift)."""
    p = np.asarray(params, dtype=np.float64).reshape(-1)
    body_size = n_layers * n_qubits * 3
    tail_size = n_qubits * 3
    expected = body_size + tail_size + 1
    if p.size != expected:
        raise ValueError(f"Expected {expected} unitary parameters, got {p.size}")

    tape = CircuitTape(num_wires=n_qubits)
    with tape:
        StronglyEntanglingLayers(p[:body_size].reshape(n_layers, n_qubits, 3), range(n_qubits))
        tail = p[body_size : body_size + tail_size].reshape(n_qubits, 3)
        for i in range(n_qubits):
            Rot(tail[i, 0], tail[i, 1], tail[i, 2], i)
        # Global determinant phase coverage via PhaseShift on wire 0
        PhaseShift(p[-1], 0)
    return tape


def _apply_tape_to_columns(tape: CircuitTape, cols: np.ndarray, n_qubits: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Apply ``tape`` simultaneously to ``r`` state columns ``cols`` of shape ``(2^n, r)``."""
    r = cols.shape[1]
    cur = cols.astype(np.complex128).copy()
    before: list[np.ndarray] = []
    for op in tape.operations:
        before.append(cur)
        mat = op.matrix()
        nxt = np.empty_like(cur)
        for j in range(r):
            nxt[:, j] = apply_matrix_to_state(cur[:, j], mat, op.wires, n_qubits)
        cur = nxt
    return cur, before


def _adjoint_grad_on_columns(
    tape: CircuitTape,
    cols_before: Sequence[np.ndarray],
    cotangent_cols: np.ndarray,
    n_qubits: int,
) -> np.ndarray:
    """Exact O(P) reverse-mode adjoint gradient of ``sum_k Re(<cotangent[:, k] | U(theta) | e_k>)``."""
    t_params = tape.trainable_params
    n_params = len(t_params)
    op_to_cols: dict[int, list[tuple[int, int]]] = {}
    for col_idx, (op_idx, p_idx) in enumerate(t_params):
        op_to_cols.setdefault(op_idx, []).append((p_idx, col_idx))

    r = cotangent_cols.shape[1]
    lam = cotangent_cols.astype(np.complex128).copy()
    grad = np.zeros(n_params, dtype=np.float64)

    for op_idx in range(len(tape.operations) - 1, -1, -1):
        op = tape.operations[op_idx]
        if op_idx in op_to_cols:
            deriv_mats = op_param_derivative_matrices(op)
            if deriv_mats is None:
                raise ValueError(f"No analytic derivative for operation {op.name!r}")
            pre = cols_before[op_idx]
            for p_idx, col_idx in op_to_cols[op_idx]:
                dmat = deriv_mats[p_idx]
                acc = 0.0
                for j in range(r):
                    d_ket = apply_matrix_to_state(pre[:, j], dmat, op.wires, n_qubits)
                    acc += float(np.real(np.vdot(lam[:, j], d_ket)))
                grad[col_idx] = acc
        inv_mat = op.matrix().conj().T
        nxt_lam = np.empty_like(lam)
        for j in range(r):
            nxt_lam[:, j] = apply_matrix_to_state(lam[:, j], inv_mat, op.wires, n_qubits)
        lam = nxt_lam

    return grad


# ---------------------------------------------------------------------------
# 1. Variational Quantum Singular Value Decomposition (VQSVD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQSVDResult:
    """Result container for :class:`VariationalQuantumSVD` (Wang et al. *QST* 2021)."""

    singular_values: np.ndarray
    exact_singular_values: np.ndarray
    singular_value_error: float
    left_vectors: np.ndarray
    right_vectors: np.ndarray
    reconstructed_matrix: np.ndarray
    reconstruction_error: float
    exact_reconstruction_error: float
    alpha_params: np.ndarray
    beta_params: np.ndarray
    history: list[float]


class VariationalQuantumSVD:
    """Variational Quantum Singular Value Decomposition (Wang et al. *QST* 2021).

    Maximizes the weighted overlap ``sum_{k=0}^{r-1} q_k Re <k| U(alpha)^dag M V(beta) |k>``
    with strictly decreasing weights ``q_0 > q_1 > ... > q_{r-1} > 0`` to extract the top-``r``
    singular values and left/right singular vectors of any ``2^n x 2^n`` matrix ``M``.
    """

    def __init__(
        self,
        matrix: np.ndarray | Sequence[Sequence[complex]],
        rank: int | None = None,
        n_layers: int = 3,
        weights: Sequence[float] | None = None,
        device: Any = None,
        *,
        max_iter: int = 350,
        n_restarts: int = 2,
        seed: int = 2026,
    ) -> None:
        m = np.asarray(matrix, dtype=np.complex128)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError(f"VQSVD requires a square 2D matrix, got shape {m.shape}")
        dim = m.shape[0]
        if dim < 2 or (dim & (dim - 1)) != 0:
            raise ValueError(f"VQSVD matrix dimension must be a power of 2 (>= 2), got {dim}")

        self.matrix = m.copy()
        self.dim = dim
        self.n_qubits = int(round(math.log2(dim)))
        self.rank = dim if rank is None else int(rank)
        if not (1 <= self.rank <= dim):
            raise ValueError(f"rank must lie in [1, {dim}], got {rank}")
        self.n_layers = max(1, int(n_layers))
        self.max_iter = max(1, int(max_iter))
        self.n_restarts = max(1, int(n_restarts))
        self.seed = int(seed)
        self.device = device

        if weights is None:
            raw_w = np.arange(self.rank, 0, -1, dtype=np.float64)
            self.weights = raw_w / float(np.sum(raw_w))
        else:
            w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
            if w_arr.size != self.rank:
                raise ValueError(f"weights length {w_arr.size} != rank {self.rank}")
            if np.any(w_arr <= 0.0) or any(w_arr[i] <= w_arr[i + 1] for i in range(self.rank - 1)):
                raise ValueError("VQSVD weights must be strictly positive and strictly decreasing (q_0 > q_1 > ... > 0)")
            self.weights = w_arr.copy()

        self.params_per_unitary = (self.n_layers + 1) * self.n_qubits * 3 + 1

    def _loss_and_grad(self, params: np.ndarray) -> tuple[float, np.ndarray]:
        n_u = self.params_per_unitary
        alpha = params[:n_u]
        beta = params[n_u:]
        e_r = np.eye(self.dim, self.rank, dtype=np.complex128)

        tape_u = _build_universal_unitary_tape(alpha, self.n_qubits, self.n_layers)
        tape_v = _build_universal_unitary_tape(beta, self.n_qubits, self.n_layers)

        u_cols, u_before = _apply_tape_to_columns(tape_u, e_r, self.n_qubits)
        v_cols, v_before = _apply_tape_to_columns(tape_v, e_r, self.n_qubits)

        mv_cols = self.matrix @ v_cols
        overlaps = np.real(np.sum(u_cols.conj() * mv_cols, axis=0))
        loss = -float(np.dot(self.weights, overlaps))

        # Exact adjoint gradients:
        # d(-sum_k q_k Re(<u_k | M v_k>))/dalpha = -sum_k Re(<q_k M v_k | d u_k>)
        # d(-sum_k q_k Re(<u_k | M v_k>))/dbeta  = -sum_k Re(<q_k M^dag u_k | d v_k>)
        cot_u = -(mv_cols * self.weights[None, :])
        cot_v = -((self.matrix.conj().T @ u_cols) * self.weights[None, :])
        grad_alpha = _adjoint_grad_on_columns(tape_u, u_before, cot_u, self.n_qubits)
        grad_beta = _adjoint_grad_on_columns(tape_v, v_before, cot_v, self.n_qubits)
        return loss, np.concatenate([grad_alpha, grad_beta])

    def run(self) -> VQSVDResult:
        """Optimize ``U(alpha)`` and ``V(beta)`` and compare against exact ``np.linalg.svd``."""
        rng = np.random.default_rng(self.seed)
        total_p = 2 * self.params_per_unitary

        best_loss = float("inf")
        best_params = np.zeros(total_p, dtype=np.float64)
        best_hist: list[float] = []

        for _ in range(self.n_restarts):
            p0 = rng.uniform(-math.pi, math.pi, size=total_p).astype(np.float64)
            hist_r: list[float] = []

            def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
                val, g = self._loss_and_grad(x)
                hist_r.append(val)
                return val, g

            res = minimize(
                _obj,
                p0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.max_iter, "ftol": 1e-13, "gtol": 1e-9},
            )
            if float(res.fun) < best_loss:
                best_loss = float(res.fun)
                best_params = np.asarray(res.x, dtype=np.float64).copy()
                best_hist = hist_r

        n_u = self.params_per_unitary
        alpha_opt = best_params[:n_u]
        beta_opt = best_params[n_u:]
        e_r = np.eye(self.dim, self.rank, dtype=np.complex128)
        u_cols, _ = _apply_tape_to_columns(
            _build_universal_unitary_tape(alpha_opt, self.n_qubits, self.n_layers), e_r, self.n_qubits
        )
        v_cols, _ = _apply_tape_to_columns(
            _build_universal_unitary_tape(beta_opt, self.n_qubits, self.n_layers), e_r, self.n_qubits
        )

        # Diagonal projections Re <u_k | M | v_k>
        raw_sigmas = np.real(np.sum(u_cols.conj() * (self.matrix @ v_cols), axis=0))
        order = np.argsort(-raw_sigmas)
        sigmas_hat = raw_sigmas[order]
        u_opt = u_cols[:, order]
        v_opt = v_cols[:, order]

        m_recon = (u_opt * sigmas_hat[None, :]) @ v_opt.conj().T
        frob_m = max(float(np.linalg.norm(self.matrix, "fro")), 1e-15)
        recon_err = float(np.linalg.norm(self.matrix - m_recon, "fro") / frob_m)

        u_ex, s_ex, vh_ex = np.linalg.svd(self.matrix, full_matrices=True)
        exact_top = s_ex[: self.rank]
        m_exact_r = (u_ex[:, : self.rank] * exact_top[None, :]) @ vh_ex[: self.rank, :]
        exact_recon_err = float(np.linalg.norm(self.matrix - m_exact_r, "fro") / frob_m)
        sv_err = float(np.max(np.abs(sigmas_hat - exact_top)))

        return VQSVDResult(
            singular_values=sigmas_hat,
            exact_singular_values=exact_top,
            singular_value_error=sv_err,
            left_vectors=u_opt,
            right_vectors=v_opt,
            reconstructed_matrix=m_recon,
            reconstruction_error=recon_err,
            exact_reconstruction_error=exact_recon_err,
            alpha_params=alpha_opt,
            beta_params=beta_opt,
            history=best_hist,
        )

    solve = run


VQSVD = VariationalQuantumSVD


# ---------------------------------------------------------------------------
# 2. Quantum Signal Processing (QSP) & Quantum Singular Value Transformation (QSVT)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QSPResult:
    """Result container for :meth:`QuantumSignalProcessing.fit_polynomial`."""

    phases: np.ndarray
    degree: int
    parity: str
    max_error: float
    rms_error: float
    eval_points: np.ndarray
    target_values: np.ndarray
    qsp_values: np.ndarray


class QuantumSignalProcessing:
    """Exact single-qubit Quantum Signal Processing (Gilyén et al. 2019; Dong et al. 2021).

    Implements ``U_Phi(x) = exp(i * phi_0 * Z) * prod_{k=1}^d [W(x) * exp(i * phi_k * Z)]``
    with signal operator ``W(x) = [[x, i*sqrt(1-x^2)], [i*sqrt(1-x^2), x]]``.
    """

    def __init__(self, phases: Sequence[float] | np.ndarray | None = None) -> None:
        self.phases: np.ndarray | None = (
            None if phases is None else np.asarray(phases, dtype=np.float64).reshape(-1).copy()
        )

    @staticmethod
    def signal_operator(x: float) -> np.ndarray:
        """Exact ``2 x 2`` QSP signal unitary ``W(x)`` for ``x in [-1, 1]``."""
        xv = float(x)
        if abs(xv) > 1.0 + 1e-12:
            raise ValueError(f"QSP signal x must lie in [-1, 1], got {xv}")
        xv = float(np.clip(xv, -1.0, 1.0))
        s = math.sqrt(max(0.0, 1.0 - xv * xv))
        return np.array([[xv, 1.0j * s], [1.0j * s, xv]], dtype=np.complex128)

    @staticmethod
    def _phase_op(phi: float) -> np.ndarray:
        return np.array(
            [[np.exp(1.0j * phi), 0.0], [0.0, np.exp(-1.0j * phi)]],
            dtype=np.complex128,
        )

    def unitary(
        self,
        x: float,
        phases: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute exact ``2 x 2`` QSP unitary ``U_Phi(x)``."""
        ph = self.phases if phases is None else np.asarray(phases, dtype=np.float64).reshape(-1)
        if ph is None or ph.size == 0:
            raise ValueError("No QSP phase angles provided; pass phases=... or run fit_polynomial() first")
        w = self.signal_operator(x)
        u = self._phase_op(float(ph[0]))
        for k in range(1, ph.size):
            u = u @ w @ self._phase_op(float(ph[k]))
        return u

    def evaluate(
        self,
        x: float | np.ndarray | Sequence[float],
        phases: Sequence[float] | np.ndarray | None = None,
        *,
        real_part: bool = True,
    ) -> float | np.ndarray:
        """Evaluate polynomial ``Re <0| U_Phi(x) |0>`` (or complex ``<0| U_Phi(x) |0>``)."""
        ph = self.phases if phases is None else np.asarray(phases, dtype=np.float64).reshape(-1)
        if ph is None or ph.size == 0:
            raise ValueError("No QSP phase angles provided")
        is_scalar = np.ndim(x) == 0
        xs = np.atleast_1d(np.asarray(x, dtype=np.float64))
        vals = np.empty(xs.size, dtype=np.complex128)
        for i, xv in enumerate(xs):
            vals[i] = self.unitary(float(xv), ph)[0, 0]
        out = np.real(vals) if real_part else vals
        return float(out[0]) if (is_scalar and real_part) else (complex(out[0]) if is_scalar else out)

    @staticmethod
    def _expand_symmetric_phases(reduced: np.ndarray, degree: int) -> np.ndarray:
        """Expand ``floor(d/2) + 1`` reduced phases into symmetric ``Phi`` with ``phi_k == phi_{d-k}``."""
        full = np.empty(degree + 1, dtype=np.float64)
        m = reduced.size
        for k in range(m):
            full[k] = reduced[k]
            full[degree - k] = reduced[k]
        return full

    @classmethod
    def _eval_and_jac_batch(
        cls,
        reduced: np.ndarray,
        xs: np.ndarray,
        degree: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized exact value ``Re P_Phi(x)`` and Jacobian ``d(Re P_Phi)/d(reduced)``."""
        ph = cls._expand_symmetric_phases(reduced, degree)
        n_pts = xs.size
        n_red = reduced.size
        d = degree

        # Build phase matrices Z_k = diag(e^{i phi_k}, e^{-i phi_k}) and signal matrices W(x)
        w_mats = np.empty((n_pts, 2, 2), dtype=np.complex128)
        xc = np.clip(xs, -1.0, 1.0)
        sc = np.sqrt(np.maximum(0.0, 1.0 - xc * xc))
        w_mats[:, 0, 0] = xc
        w_mats[:, 0, 1] = 1.0j * sc
        w_mats[:, 1, 0] = 1.0j * sc
        w_mats[:, 1, 1] = xc

        z_ops = [cls._phase_op(float(ph[k])) for k in range(d + 1)]
        z_derivs = [
            np.array([[1.0j * np.exp(1.0j * ph[k]), 0.0], [0.0, -1.0j * np.exp(-1.0j * ph[k])]], dtype=np.complex128)
            for k in range(d + 1)
        ]

        # Prefix products L[k] = product up to just BEFORE Z_k (shape (n_pts, 2, 2))
        # U(x) = Z_0 W Z_1 W ... W Z_d
        left = [np.empty((n_pts, 2, 2), dtype=np.complex128) for _ in range(d + 1)]
        eye_b = np.broadcast_to(np.eye(2, dtype=np.complex128), (n_pts, 2, 2)).copy()
        left[0] = eye_b
        for k in range(1, d + 1):
            left[k] = (left[k - 1] @ z_ops[k - 1]) @ w_mats

        # Suffix products R[k] = product strictly AFTER Z_k
        right = [np.empty((n_pts, 2, 2), dtype=np.complex128) for _ in range(d + 1)]
        right[d] = eye_b
        for k in range(d - 1, -1, -1):
            right[k] = w_mats @ (z_ops[k + 1] @ right[k + 1])

        u_all = left[d] @ z_ops[d]
        vals = np.real(u_all[:, 0, 0])

        jac = np.zeros((n_pts, n_red), dtype=np.float64)
        for k in range(d + 1):
            r_idx = min(k, d - k)
            d_u = (left[k] @ z_derivs[k]) @ right[k]
            jac[:, r_idx] += np.real(d_u[:, 0, 0])

        return vals, jac

    def fit_polynomial(
        self,
        target_fn: Callable[[np.ndarray], np.ndarray] | Callable[[float], float],
        degree: int,
        parity: str = "even",
        *,
        domain: tuple[float, float] | None = None,
        n_grid: int | None = None,
        max_iter: int = 400,
    ) -> QSPResult:
        """Find symmetric QSP phase angles ``Phi`` approximating ``target_fn`` on ``[-1, 1]`` or ``domain``.

        Uses Dong et al. (*PRA* 2021) symmetric QSP initialization ``(pi/4, 0, ..., 0, pi/4)``
        and exact analytic-Jacobian Levenberg-Marquardt / Trust-Region nonlinear least squares.
        """
        d = int(degree)
        par = str(parity).strip().lower()
        if par not in ("even", "odd"):
            raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}")
        if d < 0:
            raise ValueError(f"degree must be >= 0, got {degree}")
        if (par == "even" and d % 2 != 0) or (par == "odd" and d % 2 != 1):
            raise ValueError(f"degree={d} is incompatible with parity={par!r}")

        if domain is None:
            a, b = 0.0, 1.0
        else:
            a, b = float(domain[0]), float(domain[1])
            if a < -1.0 - 1e-12 or b > 1.0 + 1e-12 or a >= b:
                raise ValueError(f"domain must satisfy -1 <= a < b <= 1, got {(a, b)}")

        m_grid = max(4 * max(1, d) + 12, 32) if n_grid is None else int(n_grid)
        # Chebyshev nodes mapped onto [a, b] minimize Runge phenomenon near endpoints
        j = np.arange(m_grid, dtype=np.float64)
        cheb = np.cos((2.0 * j + 1.0) * math.pi / (2.0 * m_grid))
        xs = 0.5 * (b - a) * cheb + 0.5 * (a + b)
        xs = np.sort(np.clip(xs, -1.0, 1.0))

        try:
            y_target = np.asarray(target_fn(xs), dtype=np.float64).reshape(-1)
            if y_target.size != xs.size:
                raise ValueError
        except Exception:
            y_target = np.array([float(target_fn(float(xv))) for xv in xs], dtype=np.float64)

        if d == 0:
            c_val = float(np.clip(np.mean(y_target), -1.0, 1.0))
            full_phases = np.array([math.acos(c_val)], dtype=np.float64)
        else:
            n_red = d // 2 + 1
            # Dong et al. (2021) globally convergent symmetric initialization
            init_starts = [np.zeros(n_red, dtype=np.float64)]
            init_starts[0][0] = 0.25 * math.pi
            rng = np.random.default_rng(2026 + d)
            init_starts.append(rng.uniform(-0.5, 0.5, size=n_red))
            init_starts[1][0] = 0.25 * math.pi

            best_cost = float("inf")
            best_red = init_starts[0].copy()

            def _res_fn(red: np.ndarray) -> np.ndarray:
                vals, _ = self._eval_and_jac_batch(red, xs, d)
                return vals - y_target

            def _jac_fn(red: np.ndarray) -> np.ndarray:
                _, jac = self._eval_and_jac_batch(red, xs, d)
                return jac

            for start in init_starts:
                lsq = least_squares(
                    _res_fn,
                    start,
                    jac=_jac_fn,
                    method="lm",
                    max_nfev=max_iter * max(2, n_red),
                    ftol=1e-13,
                    xtol=1e-13,
                    gtol=1e-13,
                )
                if float(lsq.cost) < best_cost:
                    best_cost = float(lsq.cost)
                    best_red = np.asarray(lsq.x, dtype=np.float64).copy()
                if best_cost < 1e-10:
                    break

            full_phases = self._expand_symmetric_phases(best_red, d)

        self.phases = full_phases.copy()

        # Evaluate fit quality on dense grid over domain (and full [-1, 1] when domain is default)
        if domain is None:
            eval_x = np.linspace(-1.0, 1.0, 101)
        else:
            eval_x = np.linspace(a, b, 101)
        try:
            eval_target = np.asarray(target_fn(eval_x), dtype=np.float64).reshape(-1)
            if eval_target.size != eval_x.size:
                raise ValueError
        except Exception:
            eval_target = np.array([float(target_fn(float(xv))) for xv in eval_x], dtype=np.float64)
        eval_qsp = np.asarray(self.evaluate(eval_x, full_phases, real_part=True), dtype=np.float64)
        diffs = eval_qsp - eval_target
        max_err = float(np.max(np.abs(diffs)))
        rms_err = float(np.sqrt(np.mean(diffs * diffs)))

        return QSPResult(
            phases=full_phases,
            degree=d,
            parity=par,
            max_error=max_err,
            rms_error=rms_err,
            eval_points=eval_x,
            target_values=eval_target,
            qsp_values=eval_qsp,
        )


QSP = QuantumSignalProcessing


@dataclass(frozen=True)
class QSVTResult:
    """Result container for :class:`QSVT` block-encoded singular-value matrix transformation."""

    transformed_matrix: np.ndarray
    exact_target_matrix: np.ndarray
    matrix_error: float
    singular_values_in: np.ndarray
    singular_values_out: np.ndarray
    phases: np.ndarray
    scale_factor: float
    block_encoding_unitary: np.ndarray
    qsp_result: QSPResult


class QSVT:
    """Quantum Singular Value Transformation (Gilyén et al. *STOC* 2019).

    Constructs an exact unitary block-encoding ``U_A`` of any normalized matrix ``A`` (``||A||_2 <= 1``)
    and applies a QSP polynomial ``P`` directly to its singular values via alternating projector-controlled
    phase rotations ``exp(i * phi_k * Z_anc) (x) I``.
    """

    def __init__(self, qsp: QuantumSignalProcessing | None = None) -> None:
        self.qsp = QuantumSignalProcessing() if qsp is None else qsp

    @staticmethod
    def block_encode(
        A: np.ndarray | Sequence[Sequence[complex]],
        *,
        scale: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Build exact ``(2m) x (2m)`` unitary block-encoding ``U_A`` of ``A / alpha``.

        ``U_A = [[A_n, i*sqrt(I - A_n A_n^dag)], [i*sqrt(I - A_n^dag A_n), A_n^dag]]``
        satisfies ``U_A^dag U_A == I`` identically and maps each singular subspace ``(|w_j>, |v_j>)``
        exactly onto the QSP signal operator ``W(sigma_j)``.
        """
        a_mat = np.asarray(A, dtype=np.complex128)
        if a_mat.ndim != 2 or a_mat.shape[0] != a_mat.shape[1]:
            raise ValueError(f"QSVT requires a square 2D matrix A, got shape {a_mat.shape}")
        m = a_mat.shape[0]
        w_svd, s_vals, vh_svd = np.linalg.svd(a_mat, full_matrices=True)
        op_norm = float(s_vals[0]) if s_vals.size > 0 else 0.0

        if scale is None:
            alpha = max(1.0, op_norm)
        else:
            alpha = float(scale)
            if alpha <= 0.0 or op_norm > alpha + 1e-9:
                raise ValueError(f"scale={alpha} must be >= ||A||_2 = {op_norm:.6g}")

        s_norm = np.clip(s_vals / alpha, 0.0, 1.0)
        c_norm = np.sqrt(np.maximum(0.0, 1.0 - s_norm * s_norm))

        v_svd = vh_svd.conj().T
        top_left = (w_svd * s_norm[None, :]) @ vh_svd
        top_right = 1.0j * ((w_svd * c_norm[None, :]) @ w_svd.conj().T)
        bot_left = 1.0j * ((v_svd * c_norm[None, :]) @ vh_svd)
        bot_right = (v_svd * s_norm[None, :]) @ w_svd.conj().T

        u_a = np.block([[top_left, top_right], [bot_left, bot_right]])
        return u_a, alpha

    @classmethod
    def _qsvt_unitary_single(
        cls,
        u_a: np.ndarray,
        phases: np.ndarray,
        m: int,
    ) -> np.ndarray:
        """Evaluate alternating QSVT unitary sequence ``U_QSVT(Phi, A)`` of dimension ``(2m) x (2m)``."""
        d = phases.size - 1
        z_anc = np.diag(np.concatenate([np.ones(m), -np.ones(m)])).astype(np.complex128)
        u_tilde = z_anc @ u_a.conj().T @ z_anc

        def _proj_phase(phi: float) -> np.ndarray:
            ep = np.exp(1.0j * phi)
            em = np.exp(-1.0j * phi)
            return np.diag(np.concatenate([np.full(m, ep), np.full(m, em)])).astype(np.complex128)

        # Build right-to-left so rightmost block is always U_A (mapping V -> W)
        # Step k from d down to 1: odd count from right -> U_A, even count from right -> U_tilde
        cur = _proj_phase(float(phases[d]))
        for step_from_right, k in enumerate(range(d - 1, -1, -1), start=1):
            blk = u_a if (step_from_right % 2 == 1) else u_tilde
            cur = _proj_phase(float(phases[k])) @ blk @ cur
        return cur

    def apply(
        self,
        A: np.ndarray | Sequence[Sequence[complex]],
        phases: Sequence[float] | np.ndarray,
        *,
        scale: float | None = None,
        real_part: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply QSP phase sequence ``phases`` to block-encoded matrix ``A``."""
        a_mat = np.asarray(A, dtype=np.complex128)
        m = a_mat.shape[0]
        ph = np.asarray(phases, dtype=np.float64).reshape(-1)
        if ph.size == 0:
            raise ValueError("phases must be non-empty")

        u_a, _ = self.block_encode(a_mat, scale=scale)
        u_pos = self._qsvt_unitary_single(u_a, ph, m)
        if real_part:
            u_neg = self._qsvt_unitary_single(u_a, -ph, m)
            p_mat = 0.5 * (u_pos[:m, :m] + u_neg[:m, :m])
        else:
            p_mat = u_pos[:m, :m].copy()
        return p_mat, u_pos

    def transform(
        self,
        A: np.ndarray | Sequence[Sequence[complex]],
        target_fn: Callable[[np.ndarray], np.ndarray] | Callable[[float], float],
        degree: int,
        parity: str = "even",
        *,
        scale: float | None = None,
        domain: tuple[float, float] | None = None,
    ) -> QSVTResult:
        """Fit QSP polynomial to ``target_fn`` and apply QSVT block-encoding to matrix ``A``."""
        a_mat = np.asarray(A, dtype=np.complex128)
        u_a, alpha = self.block_encode(a_mat, scale=scale)
        w_svd, s_vals, vh_svd = np.linalg.svd(a_mat, full_matrices=True)
        s_norm = np.clip(s_vals / alpha, 0.0, 1.0)

        qsp_res = self.qsp.fit_polynomial(target_fn, degree=degree, parity=parity, domain=domain)
        p_mat, _ = self.apply(a_mat, qsp_res.phases, scale=alpha, real_part=True)

        # Exact target singular-value transformation
        try:
            f_sigma = np.asarray(target_fn(s_norm), dtype=np.float64).reshape(-1)
            if f_sigma.size != s_norm.size:
                raise ValueError
        except Exception:
            f_sigma = np.array([float(target_fn(float(sv))) for sv in s_norm], dtype=np.float64)

        v_svd = vh_svd.conj().T
        if parity.strip().lower() == "odd":
            exact_mat = (w_svd * f_sigma[None, :]) @ vh_svd
        else:
            exact_mat = (v_svd * f_sigma[None, :]) @ vh_svd

        err = float(np.linalg.norm(p_mat - exact_mat, ord=2))
        s_out = np.linalg.svd(p_mat, compute_uv=False)

        return QSVTResult(
            transformed_matrix=p_mat,
            exact_target_matrix=exact_mat,
            matrix_error=err,
            singular_values_in=s_norm,
            singular_values_out=s_out,
            phases=qsp_res.phases,
            scale_factor=alpha,
            block_encoding_unitary=u_a,
            qsp_result=qsp_res,
        )


# ---------------------------------------------------------------------------
# 3. Quantum Phase Estimation (QPE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QPEResult:
    """Result container for :class:`QuantumPhaseEstimation`."""

    estimated_phase: float
    peak_index: int
    peak_bitstring: str
    peak_probability: float
    probabilities: np.ndarray
    true_phase: float | None
    phase_error: float | None
    eigenstate_residual: float | None
    n_ancillas: int


class QuantumPhaseEstimation:
    """Exact gate-level Quantum Phase Estimation (H -> controlled-U^{2^k} -> InverseQFT)."""

    def __init__(
        self,
        unitary: np.ndarray | Operation,
        eigenstate: np.ndarray | Sequence[complex] | str | int,
        n_ancillas: int = 5,
        device: Any = None,
    ) -> None:
        if isinstance(unitary, Operation):
            u_mat = unitary.matrix()
        else:
            u_mat = np.asarray(unitary, dtype=np.complex128)
        if u_mat.ndim != 2 or u_mat.shape[0] != u_mat.shape[1]:
            raise ValueError(f"QPE unitary must be square 2D, got shape {u_mat.shape}")
        dim = u_mat.shape[0]
        if dim < 2 or (dim & (dim - 1)) != 0:
            raise ValueError(f"QPE unitary dimension must be a power of 2, got {dim}")
        if not np.allclose(u_mat.conj().T @ u_mat, np.eye(dim), atol=1e-8):
            raise ValueError("QPE matrix must be unitary (U^dag U == I)")

        self.unitary = u_mat.copy()
        self.dim = dim
        self.n_sys = int(round(math.log2(dim)))
        self.n_ancillas = int(n_ancillas)
        if self.n_ancillas < 1:
            raise ValueError(f"n_ancillas must be >= 1, got {n_ancillas}")
        self.total_wires = self.n_ancillas + self.n_sys

        # Parse eigenstate specification
        self._prep_bits: list[int] | None = None
        if isinstance(eigenstate, (int, np.integer)) and not isinstance(eigenstate, bool):
            idx = int(eigenstate)
            if not (0 <= idx < dim):
                raise ValueError(f"eigenstate basis index {idx} out of range [0, {dim - 1}]")
            self._prep_bits = [(idx >> (self.n_sys - 1 - j)) & 1 for j in range(self.n_sys)]
            sv = np.zeros(dim, dtype=np.complex128)
            sv[idx] = 1.0 + 0.0j
            self.eigenstate = sv
        elif isinstance(eigenstate, str):
            b = eigenstate.strip()
            if len(b) != self.n_sys or any(ch not in "01" for ch in b):
                raise ValueError(f"eigenstate bitstring must have length {self.n_sys} over '0'/'1', got {eigenstate!r}")
            self._prep_bits = [1 if ch == "1" else 0 for ch in b]
            sv = np.zeros(dim, dtype=np.complex128)
            sv[int(b, 2)] = 1.0 + 0.0j
            self.eigenstate = sv
        else:
            sv = np.asarray(eigenstate, dtype=np.complex128).reshape(-1)
            if sv.size != dim:
                raise ValueError(f"eigenstate length {sv.size} != unitary dim {dim}")
            nrm = float(np.linalg.norm(sv))
            if nrm < 1e-15:
                raise ValueError("eigenstate must have non-zero norm")
            self.eigenstate = sv / nrm

        self.device: Any = (
            StatevectorDevice(wires=self.total_wires, shots=None)
            if device is None
            else device
        )

    @classmethod
    def from_hamiltonian(
        cls,
        hamiltonian: Hamiltonian | PauliWord,
        eigenstate: np.ndarray | Sequence[complex] | str | int,
        *,
        time: float = 1.0,
        n_ancillas: int = 5,
        n_trotter_steps: int = 4,
        order: int = 2,
        n_qubits: int | None = None,
        device: Any = None,
    ) -> QuantumPhaseEstimation:
        """Build QPE for ``U = exp(-i * H * time)`` synthesized via :func:`TrotterizedEvolution`."""
        ham = hamiltonian if isinstance(hamiltonian, Hamiltonian) else Hamiltonian([hamiltonian.coeff], [PauliWord(hamiltonian.paulis, 1.0)])
        min_n = (max(ham.wires) + 1) if ham.wires else 1
        nq = min_n if n_qubits is None else int(n_qubits)
        dim = 1 << nq
        with pause_recording():
            ops = TrotterizedEvolution(ham, time, n_steps=n_trotter_steps, order=order, wires=range(nq))
        # Synthesize exact unitary matrix of the Trotterized circuit on nq wires
        u_trot = np.eye(dim, dtype=np.complex128)
        for col in range(dim):
            vec = u_trot[:, col].copy()
            for op in ops:
                vec = apply_op_to_state(vec, op, nq)
            u_trot[:, col] = vec
        return cls(unitary=u_trot, eigenstate=eigenstate, n_ancillas=n_ancillas, device=device)

    def run(self) -> QPEResult:
        """Execute QPE circuit and return estimated eigenphase and probability distribution."""
        t = self.n_ancillas
        anc_wires = list(range(t))
        sys_wires = list(range(t, t + self.n_sys))

        # Precompute U^{2^j} for j = 0 .. t-1 via repeated squaring
        u_powers: list[np.ndarray] = [self.unitary]
        for _ in range(1, t):
            u_powers.append(u_powers[-1] @ u_powers[-1])

        prep_unitary = None if self._prep_bits is not None else _householder_state_prep_unitary(self.eigenstate)

        @qnode(self.device, cache=False)
        def _qpe_circuit() -> Any:
            # 1. Prepare eigenstate on system register
            if self._prep_bits is not None:
                for w, bit in zip(sys_wires, self._prep_bits):
                    if bit == 1:
                        PauliX(w)
            else:
                assert prep_unitary is not None
                QubitUnitary(prep_unitary, sys_wires)

            # 2. Uniform superposition on ancilla phase register
            for a_w in anc_wires:
                Hadamard(a_w)

            # 3. Controlled-U^{2^{t-1-k}} matching InverseQFT MSB-first wire convention
            for k in range(t):
                power_idx = t - 1 - k
                ctrl(QubitUnitary(u_powers[power_idx], sys_wires), control_wire=anc_wires[k])

            # 4. Inverse QFT on ancilla register
            InverseQFT(anc_wires)
            return probs(anc_wires)

        p_vec = np.asarray(_qpe_circuit(), dtype=np.float64).reshape(-1)
        p_sum = float(np.sum(p_vec))
        if p_sum > 0.0:
            p_vec = p_vec / p_sum

        peak_idx = int(np.argmax(p_vec))
        peak_prob = float(p_vec[peak_idx])
        est_phase = float(peak_idx) / float(1 << t)
        peak_bstr = format(peak_idx, f"0{t}b")

        # True eigenphase check when input is an eigenstate of U
        u_psi = self.unitary @ self.eigenstate
        ev = complex(np.vdot(self.eigenstate, u_psi))
        residual = float(np.linalg.norm(u_psi - ev * self.eigenstate))
        if residual < 1e-6 and abs(ev) > 1e-12:
            raw_angle = math.atan2(float(np.imag(ev)), float(np.real(ev)))
            true_phase: float | None = float((raw_angle / (2.0 * math.pi)) % 1.0)
            diff = abs(est_phase - true_phase)
            phase_err: float | None = float(min(diff, 1.0 - diff))
        else:
            true_phase = None
            phase_err = None

        return QPEResult(
            estimated_phase=est_phase,
            peak_index=peak_idx,
            peak_bitstring=peak_bstr,
            peak_probability=peak_prob,
            probabilities=p_vec,
            true_phase=true_phase,
            phase_error=phase_err,
            eigenstate_residual=residual,
            n_ancillas=t,
        )

    solve = run


QPE = QuantumPhaseEstimation


# ---------------------------------------------------------------------------
# 4. Iterative Quantum Amplitude Estimation (IQAE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IQAEResult:
    """Result container for :class:`IterativeQAE` (Grinko et al. *npj Quantum Information* 2021)."""

    estimate: float
    confidence_interval: tuple[float, float]
    epsilon_achieved: float
    true_amplitude: float
    in_confidence_interval: bool
    num_oracle_queries: int
    classical_mc_queries_equivalent: int
    rounds: list[dict[str, Any]]


class IterativeQAE:
    """Ancilla-free, QFT-free Iterative Quantum Amplitude Estimation (Grinko et al. *npj QI* 2021).

    Uses Grover powers ``Q^k A |0>`` with Chernoff-Hoeffding (or Clopper-Pearson) confidence
    intervals achieving ``O(1/epsilon)`` quadratic query scaling vs classical ``O(1/epsilon^2)`` MC.
    """

    def __init__(
        self,
        target_or_unitary: float | np.ndarray | None = None,
        *,
        n_qubits: int | None = None,
        marked_states: Sequence[int | str] | None = None,
        epsilon: float = 0.01,
        alpha: float = 0.05,
        confint_method: str = "chernoff",
        shots_per_round: int = 100,
        min_ratio: float = 2.0,
        seed: int = 2026,
    ) -> None:
        if float(epsilon) <= 0.0 or float(epsilon) >= 0.5:
            raise ValueError(f"epsilon must lie in (0, 0.5), got {epsilon}")
        if float(alpha) <= 0.0 or float(alpha) >= 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        cm = str(confint_method).strip().lower()
        if cm not in ("chernoff", "beta"):
            raise ValueError(f"confint_method must be 'chernoff' or 'beta', got {confint_method!r}")

        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.confint_method = cm
        self.shots_per_round = max(10, int(shots_per_round))
        self.min_ratio = max(1.1, float(min_ratio))
        self.seed = int(seed)

        # Build exact state-preparation unitary A and marked basis indices
        if isinstance(target_or_unitary, (int, float, np.floating, np.integer)):
            a_prob = float(target_or_unitary)
            if not (0.0 <= a_prob <= 1.0):
                raise ValueError(f"Target amplitude probability must lie in [0, 1], got {a_prob}")
            self.n_qubits = 1
            self.dim = 2
            angle = 2.0 * math.asin(math.sqrt(a_prob))
            self.a_unitary = RY(angle, 0, record=False).matrix()
            self.marked_indices = (1,)
        elif isinstance(target_or_unitary, np.ndarray):
            arr = np.asarray(target_or_unitary, dtype=np.complex128)
            if arr.ndim == 1:
                self.dim = arr.size
                if self.dim < 2 or (self.dim & (self.dim - 1)) != 0:
                    raise ValueError(f"Statevector length must be a power of 2, got {self.dim}")
                self.n_qubits = int(round(math.log2(self.dim)))
                self.a_unitary = _householder_state_prep_unitary(arr)
            elif arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                self.dim = arr.shape[0]
                if self.dim < 2 or (self.dim & (self.dim - 1)) != 0:
                    raise ValueError(f"Unitary dimension must be a power of 2, got {self.dim}")
                self.n_qubits = int(round(math.log2(self.dim)))
                self.a_unitary = arr.copy()
            else:
                raise ValueError(f"Unsupported array shape {arr.shape}")
            self.marked_indices = self._parse_marked(marked_states, self.n_qubits)
        else:
            if n_qubits is None or marked_states is None:
                raise ValueError("Provide target probability, state_prep unitary/vector, or (n_qubits, marked_states)")
            self.n_qubits = int(n_qubits)
            self.dim = 1 << self.n_qubits
            # Uniform superposition A = H^{x n}
            h1 = Hadamard(0, record=False).matrix()
            u = h1
            for _ in range(1, self.n_qubits):
                u = np.kron(u, h1)
            self.a_unitary = u
            self.marked_indices = self._parse_marked(marked_states, self.n_qubits)

        # Build exact Grover operator Q = A (2|0><0| - I) A^dag S_chi
        s_chi = np.ones(self.dim, dtype=np.complex128)
        for m_idx in self.marked_indices:
            s_chi[m_idx] = -1.0
        s0 = -np.eye(self.dim, dtype=np.complex128)
        s0[0, 0] = 1.0 + 0.0j
        self.grover_op = (self.a_unitary @ s0 @ self.a_unitary.conj().T) * s_chi[None, :]
        self.init_state = self.a_unitary[:, 0].copy()
        self.true_amplitude = float(sum(abs(self.init_state[m]) ** 2 for m in self.marked_indices))

    @staticmethod
    def _parse_marked(marked_states: Sequence[int | str] | None, n_qubits: int) -> tuple[int, ...]:
        dim = 1 << n_qubits
        if marked_states is None:
            return (dim - 1,)
        out: list[int] = []
        for s in marked_states:
            idx = int(s, 2) if isinstance(s, str) else int(s)
            if not (0 <= idx < dim):
                raise ValueError(f"Marked state {s!r} out of range [0, {dim - 1}]")
            out.append(idx)
        return tuple(sorted(set(out)))

    def _probability_at_power(self, k: int) -> float:
        """Exact marked probability of ``Q^k A |0>`` evaluated via operator power on statevector."""
        # Fast binary exponentiation of Q^k applied to A|0>
        psi = self.init_state.copy()
        if k > 0:
            q_pow = self.grover_op
            rem = int(k)
            while rem > 0:
                if rem & 1:
                    psi = q_pow @ psi
                rem >>= 1
                if rem > 0:
                    q_pow = q_pow @ q_pow
        return float(np.clip(sum(abs(psi[m]) ** 2 for m in self.marked_indices), 0.0, 1.0))

    @staticmethod
    def _confint(hits: int, total: int, alpha_r: float, method: str) -> tuple[float, float]:
        p_hat = float(hits) / float(total)
        if method == "chernoff":
            eps = math.sqrt(math.log(2.0 / max(alpha_r, 1e-15)) / (2.0 * float(total)))
            return max(0.0, p_hat - eps), min(1.0, p_hat + eps)
        # Clopper-Pearson exact Beta interval
        lo = 0.0 if hits == 0 else float(beta_dist.ppf(0.5 * alpha_r, hits, total - hits + 1))
        hi = 1.0 if hits == total else float(beta_dist.ppf(1.0 - 0.5 * alpha_r, hits + 1, total - hits))
        return max(0.0, lo), min(1.0, hi)

    @staticmethod
    def _find_next_k(
        k_curr: int,
        theta_l: float,
        theta_u: float,
        up_curr: bool,
        min_ratio: float,
    ) -> tuple[int, bool]:
        """Grinko et al. Algorithm 2 (FindNextK) selecting largest safe Grover power ``k_{i+1}``."""
        width = max(theta_u - theta_l, 1e-15)
        K_curr = 4 * k_curr + 2
        K_max = int(math.floor(math.pi / width))
        # Candidate K = 4*k + 2 must satisfy K_next >= min_ratio * K_curr
        K_min = int(math.ceil(min_ratio * K_curr))
        # Largest K = 4*k + 2 <= K_max
        k_hi = (K_max - 2) // 4
        k_lo = max(k_curr + 1, (K_min - 2 + 3) // 4)

        for k_cand in range(min(k_hi, k_curr * 16 + 64), k_lo - 1, -1):
            K = 4 * k_cand + 2
            # Scale interval to [K * theta_l, K * theta_u] and check if strictly inside one half-period [q*pi, (q+1)*pi]
            lo_scaled = K * theta_l
            hi_scaled = K * theta_u
            # Small margin prevents floating-point straddling at multiples of pi
            q_lo = int(math.floor((lo_scaled + 1e-12) / math.pi))
            q_hi = int(math.floor((hi_scaled - 1e-12) / math.pi))
            if q_lo == q_hi:
                up_next = (q_lo % 2) == 0
                return k_cand, up_next

        return k_curr, up_curr

    def run(self) -> IQAEResult:
        """Run Iterative QAE until confidence interval half-width ``<= epsilon``."""
        rng = np.random.default_rng(self.seed)
        theta_l = 0.0
        theta_u = 0.5 * math.pi
        k_i = 0
        up_i = True

        # Union-bound per-round error budget T = ceil(log2(pi / (8 * epsilon))) + 2
        t_max = max(2, int(math.ceil(math.log2(max(2.0, math.pi / (8.0 * self.epsilon))))) + 2)
        alpha_round = self.alpha / float(2 * t_max)

        total_queries = 0
        rounds_log: list[dict[str, Any]] = []

        # Accumulate shots when k_i does not advance (Grinko et al. Algorithm 1)
        acc_hits = 0
        acc_shots = 0
        max_rounds = 200

        for _ in range(max_rounds):
            p_true_k = self._probability_at_power(k_i)
            hits_new = int(rng.binomial(self.shots_per_round, p_true_k))
            acc_hits += hits_new
            acc_shots += self.shots_per_round
            total_queries += self.shots_per_round * (2 * k_i + 1)

            p_min, p_max = self._confint(acc_hits, acc_shots, alpha_round, self.confint_method)
            K = 4 * k_i + 2

            # Map [p_min, p_max] back to gamma = K * theta in the known monotonic half-period
            gamma_lo_base = math.acos(float(np.clip(1.0 - 2.0 * p_min, -1.0, 1.0)))  # in [0, pi]
            gamma_hi_base = math.acos(float(np.clip(1.0 - 2.0 * p_max, -1.0, 1.0)))  # in [0, pi]

            mid_gamma = 0.5 * K * (theta_l + theta_u)
            period_idx = int(math.floor(mid_gamma / (2.0 * math.pi)))
            if up_i:
                g_lo = 2.0 * math.pi * period_idx + gamma_lo_base
                g_hi = 2.0 * math.pi * period_idx + gamma_hi_base
            else:
                g_lo = 2.0 * math.pi * (period_idx + 1) - gamma_hi_base
                g_hi = 2.0 * math.pi * (period_idx + 1) - gamma_lo_base

            new_l = max(theta_l, g_lo / float(K))
            new_u = min(theta_u, g_hi / float(K))
            if new_l <= new_u:
                theta_l, theta_u = new_l, new_u

            a_low = math.sin(theta_l) ** 2
            a_high = math.sin(theta_u) ** 2
            half_width = 0.5 * (a_high - a_low)

            rounds_log.append(
                {
                    "k": k_i,
                    "shots_total_at_k": acc_shots,
                    "p_hat": acc_hits / float(acc_shots),
                    "a_low": a_low,
                    "a_high": a_high,
                    "half_width": half_width,
                }
            )

            if half_width <= self.epsilon:
                break

            k_next, up_next = self._find_next_k(k_i, theta_l, theta_u, up_i, self.min_ratio)
            if k_next != k_i:
                k_i = k_next
                up_i = up_next
                acc_hits = 0
                acc_shots = 0

        a_low = math.sin(theta_l) ** 2
        a_high = math.sin(theta_u) ** 2
        est = 0.5 * (a_low + a_high)
        mc_equiv = int(math.ceil(math.log(2.0 / self.alpha) / (2.0 * self.epsilon * self.epsilon)))

        return IQAEResult(
            estimate=est,
            confidence_interval=(a_low, a_high),
            epsilon_achieved=0.5 * (a_high - a_low),
            true_amplitude=self.true_amplitude,
            in_confidence_interval=(a_low - 1e-12 <= self.true_amplitude <= a_high + 1e-12),
            num_oracle_queries=int(total_queries),
            classical_mc_queries_equivalent=mc_equiv,
            rounds=rounds_log,
        )

    solve = run


IQAE = IterativeQAE
QuantumAmplitudeEstimation = IterativeQAE


# ---------------------------------------------------------------------------
# 5. Grover's Unstructured Search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroverResult:
    """Result container for :class:`GroverSearch`."""

    marked_states: tuple[int, ...]
    marked_bitstrings: tuple[str, ...]
    iterations: int
    success_probability: float
    probabilities: np.ndarray
    counts: dict[str, int]
    most_frequent_bitstring: str
    most_frequent_state: int
    circuit_depth: int


class GroverSearch:
    """Exact gate-level Grover unstructured search with optimal ``floor(pi/4 * sqrt(2^n / M))`` iterations."""

    def __init__(
        self,
        n_qubits: int,
        marked_states: Sequence[int | str],
        iterations: int | None = None,
        device: Any = None,
        *,
        shots: int = 1024,
        seed: int = 2026,
    ) -> None:
        self.n_qubits = int(n_qubits)
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        self.dim = 1 << self.n_qubits
        if not marked_states:
            raise ValueError("marked_states must be non-empty")

        parsed: list[int] = []
        for s in marked_states:
            idx = int(s, 2) if isinstance(s, str) else int(s)
            if not (0 <= idx < self.dim):
                raise ValueError(f"Marked state {s!r} out of range [0, {self.dim - 1}]")
            parsed.append(idx)
        self.marked_states = tuple(sorted(set(parsed)))
        self.marked_bitstrings = tuple(format(m, f"0{self.n_qubits}b") for m in self.marked_states)

        m_cnt = len(self.marked_states)
        if iterations is None:
            if m_cnt >= self.dim:
                self.iterations = 0
            else:
                self.iterations = int(math.floor(0.25 * math.pi * math.sqrt(float(self.dim) / float(m_cnt))))
        else:
            if int(iterations) < 0:
                raise ValueError(f"iterations must be >= 0, got {iterations}")
            self.iterations = int(iterations)

        self.shots = max(1, int(shots))
        self.seed = int(seed)
        self.device: Any = (
            StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
            if device is None
            else device
        )

    @staticmethod
    def _apply_multi_cz(wires: Sequence[int]) -> None:
        n = len(wires)
        if n == 1:
            PauliZ(wires[0])
        else:
            Hadamard(wires[-1])
            MultiControlledX(wires[:-1], wires[-1])
            Hadamard(wires[-1])

    def _apply_oracle(self, wires: Sequence[int]) -> None:
        n = len(wires)
        for m in self.marked_states:
            zero_wires = [wires[i] for i in range(n) if ((m >> (n - 1 - i)) & 1) == 0]
            for w in zero_wires:
                PauliX(w)
            self._apply_multi_cz(wires)
            for w in zero_wires:
                PauliX(w)

    def _apply_diffusion(self, wires: Sequence[int]) -> None:
        for w in wires:
            Hadamard(w)
        for w in wires:
            PauliX(w)
        self._apply_multi_cz(wires)
        for w in wires:
            PauliX(w)
        for w in wires:
            Hadamard(w)

    def run(self) -> GroverResult:
        """Execute Grover's circuit and return exact/estimated success probability and sampled counts."""
        wires = tuple(range(self.n_qubits))

        @qnode(self.device, cache=False)
        def _grover_probs() -> Any:
            for w in wires:
                Hadamard(w)
            for _ in range(self.iterations):
                self._apply_oracle(wires)
                self._apply_diffusion(wires)
            return probs(wires)

        p_vec = np.asarray(_grover_probs(), dtype=np.float64).reshape(-1)
        p_sum = float(np.sum(p_vec))
        if p_sum > 0.0:
            p_vec = p_vec / p_sum

        specs = _grover_probs.specs()
        depth = int(specs["depth"])

        success_prob = float(sum(p_vec[m] for m in self.marked_states))
        rng = np.random.default_rng(self.seed)
        draws = rng.choice(self.dim, size=self.shots, p=p_vec)
        counts: dict[str, int] = {}
        for d_idx in draws:
            key = format(int(d_idx), f"0{self.n_qubits}b")
            counts[key] = counts.get(key, 0) + 1
        counts = dict(sorted(counts.items()))

        top_bstr = max(counts.items(), key=lambda kv: kv[1])[0]
        top_idx = int(top_bstr, 2)

        return GroverResult(
            marked_states=self.marked_states,
            marked_bitstrings=self.marked_bitstrings,
            iterations=self.iterations,
            success_probability=success_prob,
            probabilities=p_vec,
            counts=counts,
            most_frequent_bitstring=top_bstr,
            most_frequent_state=top_idx,
            circuit_depth=depth,
        )

    solve = run


# ---------------------------------------------------------------------------
# 6. Continuous-Time & Discrete-Time Coined Quantum Walk
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantumWalkResult:
    """Result container for :class:`QuantumWalk`."""

    mode: str
    node_probabilities: np.ndarray
    final_state: np.ndarray
    total_probability: float
    shannon_entropy: float
    tv_distance_uniform: float
    return_probability: float
    inverse_participation_ratio: float
    most_probable_node: int
    evolution_unitary: np.ndarray | None
    steps_or_time: float


class QuantumWalk:
    """Continuous-time (``exp(-i * gamma * A * t)``) and discrete-time coined quantum walk on any graph."""

    def __init__(
        self,
        adjacency_matrix: np.ndarray | Sequence[Sequence[float]],
        mode: str = "continuous",
        time: float = 1.0,
        gamma: float = 1.0,
        *,
        steps: int | None = None,
        coin: str = "grover",
        initial_node: int = 0,
        initial_state: np.ndarray | Sequence[complex] | None = None,
    ) -> None:
        adj = np.asarray(adjacency_matrix, dtype=np.float64)
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] < 1:
            raise ValueError(f"adjacency_matrix must be non-empty square 2D, got shape {adj.shape}")
        if not np.allclose(adj, adj.T, atol=1e-10):
            raise ValueError("adjacency_matrix must be symmetric for unitary quantum walk evolution")

        m_str = str(mode).strip().lower()
        if m_str not in ("continuous", "discrete"):
            raise ValueError(f"mode must be 'continuous' or 'discrete', got {mode!r}")
        c_str = str(coin).strip().lower()
        if c_str not in ("grover", "hadamard", "dft"):
            raise ValueError(f"coin must be 'grover', 'hadamard', or 'dft', got {coin!r}")

        self.adjacency = adj.copy()
        self.n_nodes = adj.shape[0]
        self.mode = m_str
        self.time = float(time)
        self.gamma = float(gamma)
        self.steps = int(steps) if steps is not None else max(1, int(round(abs(self.time))))
        self.coin = c_str
        self.initial_node = int(initial_node)
        if not (0 <= self.initial_node < self.n_nodes):
            raise ValueError(f"initial_node {initial_node} out of range [0, {self.n_nodes - 1}]")
        self.initial_state = None if initial_state is None else np.asarray(initial_state, dtype=np.complex128).reshape(-1).copy()

    @staticmethod
    def _coin_matrix(degree: int, coin: str) -> np.ndarray:
        d = int(degree)
        if d <= 1:
            return np.ones((1, 1), dtype=np.complex128)
        if coin == "grover":
            return (2.0 / float(d)) * np.ones((d, d), dtype=np.complex128) - np.eye(d, dtype=np.complex128)
        if coin == "hadamard" and (d & (d - 1)) == 0:
            h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
            mat = h1
            k = int(round(math.log2(d)))
            for _ in range(1, k):
                mat = np.kron(mat, h1)
            return mat
        # Exact unitary DFT coin for arbitrary degree d
        idx = np.arange(d, dtype=np.float64)
        return np.exp((2.0j * math.pi / float(d)) * np.outer(idx, idx)) / math.sqrt(float(d))

    @staticmethod
    def _summary_stats(
        node_probs: np.ndarray,
        initial_node: int,
    ) -> tuple[float, float, float, float, float, int]:
        tot = float(np.sum(node_probs))
        pos = node_probs[node_probs > 1e-15]
        ent = float(-np.sum(pos * np.log(pos))) if pos.size else 0.0
        n = node_probs.size
        tv = float(0.5 * np.sum(np.abs(node_probs - 1.0 / float(n))))
        ret_p = float(node_probs[initial_node])
        ipr = float(np.sum(node_probs * node_probs))
        top_node = int(np.argmax(node_probs))
        return tot, ent, tv, ret_p, ipr, top_node

    def run(self) -> QuantumWalkResult:
        """Evolve the quantum walk and return node probability distribution and mixing statistics."""
        n = self.n_nodes
        if self.mode == "continuous":
            if self.initial_state is not None:
                psi0 = self.initial_state.copy()
                if psi0.size != n:
                    raise ValueError(f"initial_state length {psi0.size} != n_nodes {n}")
                psi0 /= float(np.linalg.norm(psi0))
            else:
                psi0 = np.zeros(n, dtype=np.complex128)
                psi0[self.initial_node] = 1.0 + 0.0j

            u_t = expm((-1.0j * self.gamma * self.time) * self.adjacency)
            psi_t = u_t @ psi0
            node_probs = np.real(np.abs(psi_t) ** 2).astype(np.float64)
            tot, ent, tv, ret_p, ipr, top_node = self._summary_stats(node_probs, self.initial_node)
            return QuantumWalkResult(
                mode="continuous",
                node_probabilities=node_probs,
                final_state=psi_t,
                total_probability=tot,
                shannon_entropy=ent,
                tv_distance_uniform=tv,
                return_probability=ret_p,
                inverse_participation_ratio=ipr,
                most_probable_node=top_node,
                evolution_unitary=u_t if n <= 128 else None,
                steps_or_time=self.time,
            )

        # Discrete-time coined quantum walk in directed arc space |u -> v> with flip-flop shift S|u->v> = |v->u>
        arcs: list[tuple[int, int]] = []
        node_arc_indices: list[list[int]] = [[] for _ in range(n)]
        for u in range(n):
            nbrs = [v for v in range(n) if abs(self.adjacency[u, v]) > 1e-12]
            if not nbrs:
                # Isolated vertex self-loop keeps shift strictly unitary
                nbrs = [u]
            for v in nbrs:
                node_arc_indices[u].append(len(arcs))
                arcs.append((u, v))

        arc_to_idx = {arc: i for i, arc in enumerate(arcs)}
        m_arcs = len(arcs)

        # Coin operator C = direct_sum_u C_{deg(u)}
        c_mat = np.zeros((m_arcs, m_arcs), dtype=np.complex128)
        for u in range(n):
            idxs = node_arc_indices[u]
            cu = self._coin_matrix(len(idxs), self.coin)
            c_mat[np.ix_(idxs, idxs)] = cu

        # Flip-flop shift operator S|u->v> = |v->u>
        s_mat = np.zeros((m_arcs, m_arcs), dtype=np.complex128)
        for i, (u, v) in enumerate(arcs):
            j = arc_to_idx[(v, u)]
            s_mat[j, i] = 1.0 + 0.0j

        step_op = s_mat @ c_mat

        # Build initial arc state
        psi0 = np.zeros(m_arcs, dtype=np.complex128)
        if self.initial_state is not None:
            if self.initial_state.size == m_arcs:
                psi0 = self.initial_state.copy()
                psi0 /= float(np.linalg.norm(psi0))
            elif self.initial_state.size == n:
                amp = self.initial_state / float(np.linalg.norm(self.initial_state))
                for u in range(n):
                    idxs = node_arc_indices[u]
                    psi0[idxs] = amp[u] / math.sqrt(float(len(idxs)))
            else:
                raise ValueError(f"initial_state length {self.initial_state.size} must equal n_nodes={n} or n_arcs={m_arcs}")
        else:
            idxs = node_arc_indices[self.initial_node]
            psi0[idxs] = 1.0 / math.sqrt(float(len(idxs)))

        psi_t = psi0.copy()
        for _ in range(self.steps):
            psi_t = step_op @ psi_t

        node_probs = np.zeros(n, dtype=np.float64)
        for u in range(n):
            idxs = node_arc_indices[u]
            node_probs[u] = float(np.sum(np.abs(psi_t[idxs]) ** 2))

        tot, ent, tv, ret_p, ipr, top_node = self._summary_stats(node_probs, self.initial_node)
        return QuantumWalkResult(
            mode="discrete",
            node_probabilities=node_probs,
            final_state=psi_t,
            total_probability=tot,
            shannon_entropy=ent,
            tv_distance_uniform=tv,
            return_probability=ret_p,
            inverse_participation_ratio=ipr,
            most_probable_node=top_node,
            evolution_unitary=step_op if m_arcs <= 256 else None,
            steps_or_time=float(self.steps),
        )

    solve = run


__all__ = [
    "GroverResult",
    "GroverSearch",
    "IQAE",
    "IQAEResult",
    "IterativeQAE",
    "QPE",
    "QPEResult",
    "QSP",
    "QSPResult",
    "QSVT",
    "QSVTResult",
    "QuantumAmplitudeEstimation",
    "QuantumPhaseEstimation",
    "QuantumSignalProcessing",
    "QuantumWalk",
    "QuantumWalkResult",
    "VQSVD",
    "VQSVDResult",
    "VariationalQuantumSVD",
]
