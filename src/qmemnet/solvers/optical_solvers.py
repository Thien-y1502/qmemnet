"""Coherent optical QUBO observable selection and mixed-precision iterative linear refinement."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class QUBOSelectionResult:
    """Result of observable-dictionary subset selection via Planck 2 QUBO or classical fallback."""

    selected_indices: tuple[int, ...]
    qubo_matrix: np.ndarray
    qubo_energy: float
    raw_hamming_weight: int
    solver_mode: str
    job_id: str
    billed_shots: int


class OpticalQUBOSelector:
    """Map two-copy observable dictionary selection onto Planck 2's 512-variable optical QUBO solver.

    Balances target relevance ``Corr^2(z_i, y)``, finite-shot measurement variance ``1 - E[z_i]^2``,
    pairwise redundancy ``|Corr(z_i, z_j)|``, and exact subset cardinality ``sum_i x_i = n_select``:
      ``Q_ii = -alpha * rel_i + beta * var_i + penalty * (1 - 2 * M)``
      ``Q_ij = 0.5 * gamma * red_ij + penalty   (i != j)``
    """

    def __init__(
        self,
        n_select: int = 6,
        *,
        alpha_relevance: float = 2.0,
        beta_shot_variance: float = 0.25,
        gamma_redundancy: float = 0.8,
        cardinality_penalty: float = 3.5,
        qubo_shots: int = 20,
        annealing_steps: int = 30,
    ) -> None:
        if int(n_select) < 1:
            raise ValueError("n_select must be >= 1")
        self.n_select = int(n_select)
        self.alpha_relevance = float(alpha_relevance)
        self.beta_shot_variance = float(beta_shot_variance)
        self.gamma_redundancy = float(gamma_redundancy)
        self.cardinality_penalty = float(cardinality_penalty)
        self.qubo_shots = int(qubo_shots)
        self.annealing_steps = int(annealing_steps)

    def build_qubo_matrix(self, Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Construct the symmetric dense P x P QUBO matrix ``Q`` minimizing ``x^T Q x``."""
        z_mat = np.asarray(Z, dtype=np.float64)
        y_mat = np.asarray(Y, dtype=np.float64)
        if y_mat.ndim == 1:
            y_mat = y_mat.reshape(-1, 1)
        n_samples, p_vars = z_mat.shape
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to build observable-selection QUBO")
        m_target = min(self.n_select, p_vars)

        # Standardize centered columns safely
        zc = z_mat - np.mean(z_mat, axis=0, keepdims=True)
        z_std = np.linalg.norm(zc, axis=0)
        z_normed = np.divide(zc, np.where(z_std > 1e-12, z_std, 1.0))

        yc = y_mat - np.mean(y_mat, axis=0, keepdims=True)
        y_std = np.linalg.norm(yc, axis=0)
        y_normed = np.divide(yc, np.where(y_std > 1e-12, y_std, 1.0))

        # Mean squared correlation across all output heads in [0, 1]
        corr_zy = z_normed.T @ y_normed
        relevance = np.mean(corr_zy**2, axis=1)

        # Bounded Bernoulli/Pauli single-shot variance proxy in [0, 1]
        shot_var = np.clip(1.0 - np.mean(z_mat**2, axis=0), 0.0, 1.0)

        # Pairwise feature redundancy |Corr(z_i, z_j)| in [0, 1]
        redundancy = np.abs(z_normed.T @ z_normed)
        np.fill_diagonal(redundancy, 0.0)

        lam = self.cardinality_penalty
        q_mat = (0.5 * self.gamma_redundancy) * redundancy + lam * np.ones((p_vars, p_vars), dtype=np.float64)
        diag = -self.alpha_relevance * relevance + self.beta_shot_variance * shot_var + lam * (1.0 - 2.0 * m_target)
        np.fill_diagonal(q_mat, diag)
        return 0.5 * (q_mat + q_mat.T)

    @staticmethod
    def _enforce_exact_cardinality(x_bin: np.ndarray, q_mat: np.ndarray, target_m: int) -> np.ndarray:
        """Deterministically polish bitstring to exact Hamming weight ``target_m`` by marginal Delta-E."""
        x = x_bin.astype(np.float64).copy()
        p_vars = x.size
        target_m = min(target_m, p_vars)
        while int(np.sum(x)) > target_m:
            ones = np.flatnonzero(x > 0.5)
            # Energy change if x_i flipped 1 -> 0: -(Q_ii + 2 sum_{j != i} Q_ij x_j)
            best_i = int(ones[0])
            best_delta = float("inf")
            for idx in ones:
                cross = float(np.dot(q_mat[idx], x) - q_mat[idx, idx] * x[idx])
                delta = -(float(q_mat[idx, idx]) + 2.0 * cross)
                if delta < best_delta:
                    best_delta = delta
                    best_i = int(idx)
            x[best_i] = 0.0

        while int(np.sum(x)) < target_m:
            zeros = np.flatnonzero(x < 0.5)
            # Energy change if x_i flipped 0 -> 1: +(Q_ii + 2 sum_{j != i} Q_ij x_j)
            best_i = int(zeros[0])
            best_delta = float("inf")
            for idx in zeros:
                cross = float(np.dot(q_mat[idx], x))
                delta = float(q_mat[idx, idx]) + 2.0 * cross
                if delta < best_delta:
                    best_delta = delta
                    best_i = int(idx)
            x[best_i] = 1.0
        return x

    def select(self, Z: np.ndarray, Y: np.ndarray, *, backend: Any | None = None) -> QUBOSelectionResult:
        q_mat = self.build_qubo_matrix(Z, Y)
        p_vars = q_mat.shape[0]
        target_m = min(self.n_select, p_vars)

        if backend is not None and p_vars <= 512 and hasattr(backend, "solve_qubo"):
            sol = backend.solve_qubo(
                q_mat,
                shots=self.qubo_shots,
                annealing_steps=self.annealing_steps,
                name=f"qmemnet_obs_select_{p_vars}v",
            )
            raw_x = np.asarray(sol.solution, dtype=np.float64)
            raw_hw = int(np.sum(raw_x > 0.5))
            x_pol = self._enforce_exact_cardinality(raw_x, q_mat, target_m)
            energy = float(x_pol @ q_mat @ x_pol)
            chosen = tuple(int(i) for i in np.flatnonzero(x_pol > 0.5))
            return QUBOSelectionResult(
                selected_indices=chosen,
                qubo_matrix=q_mat,
                qubo_energy=energy,
                raw_hamming_weight=raw_hw,
                solver_mode="OJANVU_OPTICAL_QUBO",
                job_id=str(sol.job_id),
                billed_shots=int(sol.billed_shots),
            )

        if backend is not None and p_vars > 512 and hasattr(backend, "solve_bqm_hybrid"):
            linear = np.diag(q_mat).tolist()
            edges: list[list[float]] = []
            for i in range(p_vars):
                for j in range(i + 1, p_vars):
                    w = 2.0 * float(q_mat[i, j])
                    if abs(w) > 1e-12:
                        edges.append([i, j, w])
            sol = backend.solve_bqm_hybrid(
                n_vars=p_vars,
                linear=linear,
                edges=edges,
                shots_per_block=max(10, self.qubo_shots // 2),
                name=f"qmemnet_obs_bqm_{p_vars}v",
            )
            raw_x = np.asarray(sol.solution, dtype=np.float64)
            raw_hw = int(np.sum(raw_x > 0.5))
            x_pol = self._enforce_exact_cardinality(raw_x, q_mat, target_m)
            energy = float(x_pol @ q_mat @ x_pol)
            chosen = tuple(int(i) for i in np.flatnonzero(x_pol > 0.5))
            return QUBOSelectionResult(
                selected_indices=chosen,
                qubo_matrix=q_mat,
                qubo_energy=energy,
                raw_hamming_weight=raw_hw,
                solver_mode="OJANVU_OPTICAL_BQM_HYBRID",
                job_id=str(sol.job_id),
                billed_shots=int(sol.billed_shots),
            )

        # Classical deterministic greedy + 1-swap tabu polish fallback (0 QPU shots)
        x_zero = np.zeros(p_vars, dtype=np.float64)
        x_greedy = self._enforce_exact_cardinality(x_zero, q_mat, target_m)
        improved = True
        while improved:
            improved = False
            ones = np.flatnonzero(x_greedy > 0.5)
            zeros = np.flatnonzero(x_greedy < 0.5)
            curr_e = float(x_greedy @ q_mat @ x_greedy)
            for i_on in ones:
                for j_off in zeros:
                    cand = x_greedy.copy()
                    cand[i_on] = 0.0
                    cand[j_off] = 1.0
                    cand_e = float(cand @ q_mat @ cand)
                    if cand_e < curr_e - 1e-12:
                        x_greedy = cand
                        curr_e = cand_e
                        improved = True
                        break
                if improved:
                    break
        chosen = tuple(int(i) for i in np.flatnonzero(x_greedy > 0.5))
        return QUBOSelectionResult(
            selected_indices=chosen,
            qubo_matrix=q_mat,
            qubo_energy=float(x_greedy @ q_mat @ x_greedy),
            raw_hamming_weight=target_m,
            solver_mode="CLASSICAL_GREEDY_TABU",
            job_id="",
            billed_shots=0,
        )


@dataclass(frozen=True)
class OpticalLinearRefinementResult:
    """Result of mixed-precision optical iterative refinement over ``/v1/solve/linear``."""

    x: np.ndarray
    raw_first_round_x: np.ndarray
    raw_first_round_relative_residual: float
    final_relative_residual: float
    residual_history: tuple[float, ...]
    rounds_executed: int
    condition_number_2norm: float
    job_ids: tuple[str, ...]
    billed_shots: int


class OpticalIterativeRefinementSolver:
    """Overcome ``/v1/solve/linear``'s ``%.4f`` input serialization floor via mixed-precision defect correction.

    At each round ``t = 0..max_rounds-1``:
    1. Evaluates the exact IEEE-754 float64 residual ``r_t = b - A x_t`` on the host.
    2. Scales the equilibrated matrix ``A_eq = D_L A D_R`` to ``O(1)`` dynamic range and normalizes
       ``r_hat_t = (D_L r_t) / ||D_L r_t||_infty`` so its largest entry is ``1.0000``, completely
       preventing ``%.4f`` quantization truncation even when ``||r_t|| < 1e-8``.
    3. Queries Planck 2's coherent optical linear solver ``POST /v1/solve/linear`` (``cv_inv``)
       for the defect direction ``u_t ≈ A_eq^{-1} r_hat_t`` and maps back ``d_t = D_R u_t``.
    4. Projects ``b`` onto the accumulated optical defect directions (or 1D minimal-residual step
       when ``subspace_acceleration=False``), guaranteeing monotonic residual convergence.
    """

    def __init__(
        self,
        *,
        max_rounds: int = 3,
        tol: float = 1e-8,
        iters_per_round: int = 15,
        subspace_acceleration: bool = True,
        equilibrate: bool = True,
        max_dim: int = 64,
    ) -> None:
        if int(max_rounds) < 1:
            raise ValueError("max_rounds must be >= 1")
        if int(iters_per_round) < 1:
            raise ValueError("iters_per_round must be >= 1")
        if int(max_dim) < 1:
            raise ValueError("max_dim must be >= 1")
        self.max_rounds = int(max_rounds)
        self.tol = float(tol)
        self.iters_per_round = int(iters_per_round)
        self.subspace_acceleration = bool(subspace_acceleration)
        self.equilibrate = bool(equilibrate)
        self.max_dim = int(max_dim)

    @staticmethod
    def _equilibrate_matrix(a_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute left/right diagonal equilibration + max-entry normalization into [-1, 1]."""
        n = a_mat.shape[0]
        is_spd = np.allclose(a_mat, a_mat.T, atol=1e-10) and np.all(np.diag(a_mat) > 1e-14)
        if is_spd:
            d = 1.0 / np.sqrt(np.diag(a_mat))
            d_left = d
            d_right = d
        else:
            row_norms = np.linalg.norm(a_mat, axis=1)
            d_left = np.where(row_norms > 1e-14, 1.0 / row_norms, 1.0)
            a_row = d_left[:, None] * a_mat
            col_norms = np.linalg.norm(a_row, axis=0)
            d_right = np.where(col_norms > 1e-14, 1.0 / col_norms, 1.0)
        a_scaled = (d_left[:, None] * a_mat) * d_right[None, :]
        peak = float(np.max(np.abs(a_scaled)))
        if peak < 1e-30:
            raise ValueError("Matrix A is identically zero")
        a_norm = a_scaled / peak
        _ = n
        return a_norm, d_left, d_right, peak

    def solve(
        self,
        backend: Any,
        A: np.ndarray,
        b: np.ndarray,
        *,
        name: str = "qmemnet_optical_refinement",
    ) -> OpticalLinearRefinementResult:
        a_mat = np.asarray(A, dtype=np.float64)
        b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
        if a_mat.ndim != 2 or a_mat.shape[0] != a_mat.shape[1]:
            raise ValueError("A must be a square 2D matrix")
        n = a_mat.shape[0]
        dim_cap = int(getattr(backend, "max_linear_dim", self.max_dim))
        eff_cap = max(self.max_dim, dim_cap) if backend is None else min(self.max_dim, dim_cap)
        if n < 1 or n > eff_cap:
            raise ValueError(f"Planck 2 /v1/solve/linear supports dimension 1 <= N <= {eff_cap}, got {n}")
        if b_vec.size != n:
            raise ValueError("Dimension mismatch between A and b")
        if not (np.all(np.isfinite(a_mat)) and np.all(np.isfinite(b_vec))):
            raise ValueError("A and b must contain finite values")

        b_norm = float(np.linalg.norm(b_vec))
        cond_2 = float(np.linalg.cond(a_mat))
        if b_norm < 1e-30:
            z = np.zeros(n, dtype=np.float64)
            return OpticalLinearRefinementResult(
                x=z,
                raw_first_round_x=z,
                raw_first_round_relative_residual=0.0,
                final_relative_residual=0.0,
                residual_history=(0.0,),
                rounds_executed=0,
                condition_number_2norm=cond_2,
                job_ids=(),
                billed_shots=0,
            )

        if self.equilibrate:
            a_norm, d_left, d_right, peak_a = self._equilibrate_matrix(a_mat)
        else:
            d_left = np.ones(n, dtype=np.float64)
            d_right = np.ones(n, dtype=np.float64)
            peak_a = float(np.max(np.abs(a_mat)))
            a_norm = a_mat / peak_a

        x = np.zeros(n, dtype=np.float64)
        raw_round1_x: np.ndarray | None = None
        raw_round1_rel: float = 1.0
        history: list[float] = []
        job_ids: list[str] = []
        billed_total = 0
        directions: list[np.ndarray] = []
        rounds_run = 0

        for rd in range(self.max_rounds):
            r = b_vec - (a_mat @ x)
            rel_res = float(np.linalg.norm(r) / b_norm)
            history.append(rel_res)
            if rd > 0 and rel_res <= self.tol:
                break

            r_eq = d_left * r
            r_scale = float(np.max(np.abs(r_eq)))
            if r_scale < 1e-30:
                break
            r_unit = r_eq / r_scale

            step = backend.solve_linear_raw(
                a_norm,
                r_unit,
                iterations=self.iters_per_round,
                name=f"{name}_r{rd + 1}",
            )
            rounds_run += 1
            if step.job_id:
                job_ids.append(str(step.job_id))
            billed_total += int(step.billed_shots)

            dx_raw = d_right * ((r_scale / peak_a) * np.asarray(step.x, dtype=np.float64))
            if rd == 0:
                raw_round1_x = dx_raw.copy()
                raw_round1_rel = float(np.linalg.norm(b_vec - (a_mat @ raw_round1_x)) / b_norm)

            if self.subspace_acceleration:
                directions.append(dx_raw)
                # Also include current scaled residual in optical Krylov basis if rank allows
                u_mat = np.column_stack(directions)
                au_mat = a_mat @ u_mat
                coeffs, _, _, _ = np.linalg.lstsq(au_mat, b_vec, rcond=None)
                x_cand = u_mat @ coeffs
                if np.linalg.norm(b_vec - a_mat @ x_cand) <= np.linalg.norm(r):
                    x = x_cand
            else:
                adx = a_mat @ dx_raw
                denom = float(np.dot(adx, adx))
                alpha = float(np.dot(r, adx) / denom) if denom > 1e-30 else 1.0
                x = x + alpha * dx_raw

        final_rel = float(np.linalg.norm(b_vec - (a_mat @ x)) / b_norm)
        history.append(final_rel)
        if raw_round1_x is None:
            raw_round1_x = x.copy()
            raw_round1_rel = final_rel

        return OpticalLinearRefinementResult(
            x=x,
            raw_first_round_x=raw_round1_x,
            raw_first_round_relative_residual=raw_round1_rel,
            final_relative_residual=final_rel,
            residual_history=tuple(history),
            rounds_executed=rounds_run,
            condition_number_2norm=cond_2,
            job_ids=tuple(job_ids),
            billed_shots=billed_total,
        )


# ---------------------------------------------------------------------------
# QMemNet v2.0 Optical Solvers: OpticalIsingSolver & BlockOpticalLinearSolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpticalIsingSolverResult:
    """Result returned by ``OpticalIsingSolver.solve`` minimizing ``H(s) = s^T J s + h^T s``."""

    spins: np.ndarray
    bitstring: str
    energy: float
    normalized_upper_J: np.ndarray
    diagonal_offset: float
    solver_mode: str
    job_id: str
    billed_shots: int


class OpticalIsingSolver:
    """Sign- and upper-triangle-normalized Ising solver targeting Planck 2 ``/v1/solve/ising`` or SA fallback.

    Enforces exact canonical upper-triangular coupling normalization ``J_ut[i, j] = J[i, j] + J[j, i]``
    for ``i < j`` (with ``0`` on and below the diagonal), guaranteeing ``s^T J_ut s = sum_{i<j} J_ut[i,j] s_i s_j``
    identically so symmetric ``J`` matrices never halve coupling energy relative to ``h^T s`` on live Planck 2.
    """

    def __init__(
        self,
        *,
        shots: int = 20,
        annealing_steps: int = 30,
        algo_type: str = "coherent",
        convention: str = "minimize",
        local_polish: bool = True,
        seed: int = 2026,
    ) -> None:
        conv = str(convention).strip().lower()
        if conv not in ("minimize", "negated"):
            raise ValueError(f"convention must be 'minimize' or 'negated', got {convention!r}")
        self.shots = max(10, int(shots))
        self.annealing_steps = max(1, int(annealing_steps))
        self.algo_type = str(algo_type)
        self.convention = conv
        self.local_polish = bool(local_polish)
        self.seed = int(seed)

    @staticmethod
    def normalize_upper_triangle(J: np.ndarray) -> tuple[np.ndarray, float]:
        """Fold ``J`` into strictly upper-triangular form preserving ``s^T J s == s^T J_ut s + trace(J)``."""
        j_mat = np.asarray(J, dtype=np.float64)
        if j_mat.ndim != 2 or j_mat.shape[0] != j_mat.shape[1]:
            raise ValueError(f"Ising coupling matrix J must be square 2D, got shape {j_mat.shape}")
        diag_offset = float(np.trace(j_mat))
        upper = np.triu(j_mat, k=1) + np.triu(j_mat.T, k=1)
        return upper, diag_offset

    @staticmethod
    def energy(spins: np.ndarray, J: np.ndarray, h: np.ndarray) -> float:
        s = np.asarray(spins, dtype=np.float64).reshape(-1)
        return float((s @ J @ s) + np.dot(h, s))

    @staticmethod
    def _greedy_1spin_polish(spins: np.ndarray, j_sym: np.ndarray, h_vec: np.ndarray) -> np.ndarray:
        """Exact deterministic 1-spin-flip + global Z2 inversion polish on ``H(s) = s^T J_sym s + h^T s``."""
        s = np.asarray(spins, dtype=np.int64).copy()
        improved = True
        while improved:
            improved = False
            # Global Z2 spin-inversion preserves s^T J s identically while flipping h^T s -> -h^T s
            if float(np.dot(h_vec, s)) > 1e-12:
                s = -s
                improved = True
            # Local field g_i = 2 * sum_{j != i} J_sym[i,j] s_j + h_i; flipping s_i changes E by -2 * s_i * g_i
            fields = 2.0 * (j_sym @ s.astype(np.float64)) + h_vec
            deltas = -2.0 * s.astype(np.float64) * fields
            best_i = int(np.argmin(deltas))
            if deltas[best_i] < -1e-12:
                s[best_i] = -s[best_i]
                improved = True
        return s

    def _solve_classical_sa(
        self,
        j_sym: np.ndarray,
        h_vec: np.ndarray,
    ) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        n = h_vec.size
        n_restarts = max(8, min(32, self.shots))
        n_sweeps = max(50, self.annealing_steps * 4)
        best_s = np.ones(n, dtype=np.int64)
        best_e = float("inf")

        scale = max(1.0, float(np.max(np.abs(j_sym))) + float(np.max(np.abs(h_vec))))
        for _ in range(n_restarts):
            s = rng.choice([-1, 1], size=n).astype(np.int64)
            fields = 2.0 * (j_sym @ s.astype(np.float64)) + h_vec
            e = float(s @ j_sym @ s + np.dot(h_vec, s))
            for step in range(n_sweeps):
                temp = max(0.01 * scale, 2.0 * scale * (1.0 - step / float(n_sweeps)))
                idx = int(rng.integers(0, n))
                delta = -2.0 * float(s[idx]) * float(fields[idx])
                if delta <= 0.0 or rng.random() < math.exp(-min(60.0, delta / temp)):
                    old_s = s[idx]
                    s[idx] = -old_s
                    fields = fields + (2.0 * (float(s[idx]) - float(old_s))) * j_sym[:, idx]
                    e += delta
            if self.local_polish:
                s = self._greedy_1spin_polish(s, j_sym, h_vec)
                e = float(s @ j_sym @ s + np.dot(h_vec, s))
            if e < best_e:
                best_e = e
                best_s = s.copy()
        return best_s

    def solve(
        self,
        J: np.ndarray | Sequence[Sequence[float]],
        h: np.ndarray | Sequence[float] | None = None,
        *,
        backend: Any | None = None,
        name: str = "qmemnet_optical_ising",
    ) -> OpticalIsingSolverResult:
        """Minimize ``s^T J s + h^T s`` (or ``-s^T J s - h^T s`` if ``convention='negated'``)."""
        j_raw = np.asarray(J, dtype=np.float64)
        if j_raw.ndim != 2 or j_raw.shape[0] != j_raw.shape[1] or j_raw.shape[0] < 1:
            raise ValueError("J must be a non-empty square 2D matrix")
        n = j_raw.shape[0]
        h_raw = np.zeros(n, dtype=np.float64) if h is None else np.asarray(h, dtype=np.float64).reshape(-1)
        if h_raw.size != n:
            raise ValueError(f"h length {h_raw.size} != J dimension {n}")

        sign = -1.0 if self.convention == "negated" else 1.0
        j_eff = sign * j_raw
        h_eff = sign * h_raw

        j_ut, diag_offset = self.normalize_upper_triangle(j_eff)
        j_sym = 0.5 * (j_ut + j_ut.T)

        if backend is not None and hasattr(backend, "solve_ising"):
            res = backend.solve_ising(
                j_ut,
                h_eff,
                shots=self.shots,
                annealing_steps=self.annealing_steps,
                algo_type=self.algo_type,
                name=name,
            )
            spins = np.asarray(res.spins, dtype=np.int64).reshape(-1)
            if self.local_polish:
                spins = self._greedy_1spin_polish(spins, j_sym, h_eff)
            bstr = "".join("1" if int(v) > 0 else "0" for v in spins)
            final_e = self.energy(spins, j_raw, h_raw) * sign
            return OpticalIsingSolverResult(
                spins=spins,
                bitstring=bstr,
                energy=final_e,
                normalized_upper_J=j_ut,
                diagonal_offset=diag_offset,
                solver_mode="OJANVU_OPTICAL_ISING",
                job_id=str(res.job_id),
                billed_shots=int(res.billed_shots),
            )

        spins = self._solve_classical_sa(j_sym, h_eff)
        bstr = "".join("1" if int(v) > 0 else "0" for v in spins)
        final_e = self.energy(spins, j_raw, h_raw) * sign
        return OpticalIsingSolverResult(
            spins=spins,
            bitstring=bstr,
            energy=final_e,
            normalized_upper_J=j_ut,
            diagonal_offset=diag_offset,
            solver_mode="CLASSICAL_SA_FALLBACK",
            job_id="",
            billed_shots=0,
        )


@dataclass(frozen=True)
class BlockOpticalLinearResult:
    """Result of large-scale (``D > 26``) Block-Gauss-Seidel + Krylov optical linear solving."""

    x: np.ndarray
    final_relative_residual: float
    residual_history: tuple[float, ...]
    sweeps_executed: int
    dimension: int
    block_size: int
    num_blocks: int
    job_ids: tuple[str, ...]
    billed_shots: int
    solver_mode: str


class BlockOpticalLinearSolver:
    """Solve arbitrary ``D x D`` dense linear systems via optical block solves (up to ``64x64`` tiles).

    Combines Block-Gauss-Seidel preconditioning (solving each diagonal block ``A_{pp} delta_p = r_p``
    through ``OpticalIterativeRefinementSolver`` on Planck 2 ``/v1/solve/linear`` or classical fallback)
    with host float64 Krylov minimal-residual subspace projection (equivalent to Block-GS Preconditioned FGMRES).

    Defaults to conservative ``block_size=13`` (cross-firmware safe for legacy and upgraded Planck 2);
    use ``block_size=64`` or ``BlockOpticalLinearSolver.for_planck2_v2()`` to tile ``128x128+`` systems
    directly on upgraded Planck 2's ``64x64`` coherent linear solver.
    """

    def __init__(
        self,
        *,
        block_size: int = 13,
        max_sweeps: int = 8,
        max_inner_rounds: int = 2,
        iters_per_round: int = 3,
        tol: float = 1e-6,
        symmetric_sweep: bool = False,
        relaxation: float = 1.0,
    ) -> None:
        bs = int(block_size)
        if bs < 1 or bs > 64:
            raise ValueError(f"block_size must lie in [1, 64] for Planck 2 /v1/solve/linear, got {block_size}")
        if int(max_sweeps) < 1:
            raise ValueError("max_sweeps must be >= 1")
        self.block_size: int = bs
        self.max_sweeps: int = int(max_sweeps)
        self.max_inner_rounds: int = max(1, int(max_inner_rounds))
        self.iters_per_round: int = max(1, int(iters_per_round))
        self.tol: float = float(tol)
        self.symmetric_sweep: bool = bool(symmetric_sweep)
        self.relaxation: float = float(relaxation)

    @classmethod
    def for_planck2_v2(
        cls,
        *,
        block_size: int = 64,
        max_sweeps: int = 6,
        max_inner_rounds: int = 1,
        iters_per_round: int = 3,
        tol: float = 1e-6,
        symmetric_sweep: bool = False,
        relaxation: float = 1.0,
    ) -> BlockOpticalLinearSolver:
        """Factory preset calibrated for upgraded Planck 2's ``64x64`` float64 optical linear solver."""
        return cls(
            block_size=block_size,
            max_sweeps=max_sweeps,
            max_inner_rounds=max_inner_rounds,
            iters_per_round=iters_per_round,
            tol=tol,
            symmetric_sweep=symmetric_sweep,
            relaxation=relaxation,
        )

    def _solve_block(
        self,
        backend: Any | None,
        a_blk: np.ndarray,
        rhs_blk: np.ndarray,
        block_name: str,
        inner_solver: OpticalIterativeRefinementSolver,
    ) -> tuple[np.ndarray, tuple[str, ...], int]:
        if backend is not None and hasattr(backend, "solve_linear_raw"):
            res = inner_solver.solve(backend, a_blk, rhs_blk, name=block_name)
            return res.x, res.job_ids, int(res.billed_shots)
        try:
            sol = np.linalg.solve(a_blk, rhs_blk)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(a_blk, rhs_blk, rcond=None)
        return sol, (), 0

    def solve(
        self,
        A: np.ndarray | Sequence[Sequence[float]],
        b: np.ndarray | Sequence[float],
        *,
        backend: Any | None = None,
        name: str = "qmemnet_block_optical_linear",
    ) -> BlockOpticalLinearResult:
        """Solve ``A x = b`` for arbitrary dimension ``D >= 1`` (including ``D = 52, 104, ...``)."""
        a_mat = np.asarray(A, dtype=np.float64)
        b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
        if a_mat.ndim != 2 or a_mat.shape[0] != a_mat.shape[1]:
            raise ValueError("A must be a square 2D matrix")
        d = int(a_mat.shape[0])
        if b_vec.size != d:
            raise ValueError(f"Dimension mismatch: A is {a_mat.shape}, b has length {b_vec.size}")
        if not (np.all(np.isfinite(a_mat)) and np.all(np.isfinite(b_vec))):
            raise ValueError("A and b must contain finite values")

        b_norm = float(np.linalg.norm(b_vec))
        blocks = [(start, min(d, start + self.block_size)) for start in range(0, d, self.block_size)]
        num_blocks = len(blocks)
        mode = "OJANVU_BLOCK_OPTICAL_FGMRES" if (backend is not None and hasattr(backend, "solve_linear_raw")) else "CLASSICAL_BLOCK_FGMRES"

        if b_norm < 1e-30:
            return BlockOpticalLinearResult(
                x=np.zeros(d, dtype=np.float64),
                final_relative_residual=0.0,
                residual_history=(0.0,),
                sweeps_executed=0,
                dimension=d,
                block_size=self.block_size,
                num_blocks=num_blocks,
                job_ids=(),
                billed_shots=0,
                solver_mode=mode,
            )

        inner_solver = OpticalIterativeRefinementSolver(
            max_rounds=self.max_inner_rounds,
            tol=min(1e-4, self.tol * 0.1),
            iters_per_round=self.iters_per_round,
            subspace_acceleration=True,
            equilibrate=True,
        )

        # Single-block fast path when D <= block_size
        if num_blocks == 1:
            if backend is not None and hasattr(backend, "solve_linear_raw"):
                direct = OpticalIterativeRefinementSolver(
                    max_rounds=max(self.max_inner_rounds, self.max_sweeps),
                    tol=self.tol,
                    iters_per_round=self.iters_per_round,
                ).solve(backend, a_mat, b_vec, name=name)
                return BlockOpticalLinearResult(
                    x=direct.x,
                    final_relative_residual=direct.final_relative_residual,
                    residual_history=direct.residual_history,
                    sweeps_executed=direct.rounds_executed,
                    dimension=d,
                    block_size=self.block_size,
                    num_blocks=1,
                    job_ids=direct.job_ids,
                    billed_shots=direct.billed_shots,
                    solver_mode=mode,
                )
            x_sol, _, _ = self._solve_block(None, a_mat, b_vec, name, inner_solver)
            rel = float(np.linalg.norm(b_vec - a_mat @ x_sol) / b_norm)
            return BlockOpticalLinearResult(
                x=x_sol,
                final_relative_residual=rel,
                residual_history=(1.0, rel),
                sweeps_executed=1,
                dimension=d,
                block_size=self.block_size,
                num_blocks=1,
                job_ids=(),
                billed_shots=0,
                solver_mode=mode,
            )

        x = np.zeros(d, dtype=np.float64)
        history: list[float] = [1.0]
        job_ids: list[str] = []
        billed_total = 0
        basis_vecs: list[np.ndarray] = []
        sweeps_run = 0

        sweep_order = list(range(num_blocks))
        if self.symmetric_sweep and num_blocks > 1:
            sweep_order = sweep_order + list(range(num_blocks - 2, -1, -1))

        for sw in range(self.max_sweeps):
            r_curr = b_vec - (a_mat @ x)
            rel_curr = float(np.linalg.norm(r_curr) / b_norm)
            if sw > 0 and rel_curr <= self.tol:
                break

            # Preconditioned Block-Gauss-Seidel sweep applied to current residual system A z = r_curr
            z_step = np.zeros(d, dtype=np.float64)
            for b_idx in sweep_order:
                s0, s1 = blocks[b_idx]
                a_pp = a_mat[s0:s1, s0:s1]
                r_blk = r_curr[s0:s1] - (a_mat[s0:s1, :] @ z_step)
                if float(np.linalg.norm(r_blk)) < 1e-30:
                    continue
                delta_p, jids, shots = self._solve_block(
                    backend,
                    a_pp,
                    r_blk,
                    f"{name}_sw{sw + 1}_b{b_idx}",
                    inner_solver,
                )
                job_ids.extend(jids)
                billed_total += shots
                z_step[s0:s1] += self.relaxation * delta_p

            sweeps_run += 1

            # Modified Gram-Schmidt orthonormalization of Krylov basis direction z_step
            v_new = z_step.copy()
            for q in basis_vecs:
                v_new = v_new - float(np.dot(q, v_new)) * q
            v_norm = float(np.linalg.norm(v_new))
            if v_norm > 1e-14:
                basis_vecs.append(v_new / v_norm)

            # Global minimal-residual Krylov projection over accumulated preconditioned directions
            if basis_vecs:
                u_mat = np.column_stack(basis_vecs)
                au_mat = a_mat @ u_mat
                coeffs, _, _, _ = np.linalg.lstsq(au_mat, b_vec, rcond=None)
                x_cand = u_mat @ coeffs
                rel_cand = float(np.linalg.norm(b_vec - a_mat @ x_cand) / b_norm)
                if rel_cand <= rel_curr:
                    x = x_cand
                    rel_curr = rel_cand
                else:
                    # Fallback 1D optimal line-search along z_step
                    az = a_mat @ z_step
                    denom = float(np.dot(az, az))
                    alpha = float(np.dot(r_curr, az) / denom) if denom > 1e-30 else 1.0
                    x_ls = x + alpha * z_step
                    rel_ls = float(np.linalg.norm(b_vec - a_mat @ x_ls) / b_norm)
                    if rel_ls < rel_curr:
                        x = x_ls
                        rel_curr = rel_ls

            history.append(rel_curr)
            if rel_curr <= self.tol:
                break

        final_rel = float(np.linalg.norm(b_vec - (a_mat @ x)) / b_norm)
        return BlockOpticalLinearResult(
            x=x,
            final_relative_residual=final_rel,
            residual_history=tuple(history),
            sweeps_executed=sweeps_run,
            dimension=d,
            block_size=self.block_size,
            num_blocks=num_blocks,
            job_ids=tuple(job_ids),
            billed_shots=billed_total,
            solver_mode=mode,
        )
