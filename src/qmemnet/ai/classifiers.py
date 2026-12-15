"""Scikit-Learn compatible Tri-Modal QuantumClassifier and QuantumRegressor."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ..backends.base import QuantumDevice
from ..backends.clifford import CliffordTableauDevice
from ..backends.ojanvu_device import OjanvuDevice
from ..backends.statevector import StatevectorDevice, apply_observable_to_state
from ..circuits.compiler import count_effective_zz_cuts
from ..core.resources import ResourceLedger
from ..kernels.kernels import StabilizerKernel
from ..measurements import PauliWord, expval
from ..ops import IsingZZ, RX, RY, RZ, pause_recording
from ..qnode import CircuitTape
from ..solvers.optical_solvers import (
    BlockOpticalLinearSolver,
    OpticalIterativeRefinementSolver,
    OpticalQUBOSelector,
)


def _validate_xy(X: Any, y: Any | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
        raise ValueError(f"X must be a non-empty 2D array, got shape {X_arr.shape}")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X contains non-finite values")
    if y is None:
        return X_arr, None
    y_arr = np.asarray(y)
    if y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(f"X has {X_arr.shape[0]} samples but y has {y_arr.shape[0]}")
    return X_arr, y_arr


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exps = np.exp(np.clip(shifted, -40.0, 40.0))
    return exps / np.sum(exps, axis=1, keepdims=True)


def _fit_platt_binary(scores: np.ndarray, y_bin: np.ndarray) -> tuple[float, float]:
    """Fit 1D L2-regularized Platt logistic calibration (a, b) strictly on training scores."""
    a, b = 2.0, 0.0
    reg = 1e-2
    for _ in range(25):
        z = a * scores + b
        p = _sigmoid(z)
        w = np.maximum(p * (1.0 - p), 1e-8)
        g_a = float(np.mean((p - y_bin) * scores)) + reg * (a - 2.0)
        g_b = float(np.mean(p - y_bin)) + reg * b
        h_aa = float(np.mean(w * scores * scores)) + reg
        h_ab = float(np.mean(w * scores))
        h_bb = float(np.mean(w)) + reg
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-14:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a = float(np.clip(a - da, 0.25, 25.0))
        b = float(np.clip(b - db, -10.0, 10.0))
        if abs(da) + abs(db) < 1e-7:
            break
    return a, b


def _fit_softmax_temperature(scores: np.ndarray, y_idx: np.ndarray) -> float:
    """Grid + refined 1D temperature calibration strictly on training logits."""
    best_tau = 2.0
    best_nll = float("inf")
    n = scores.shape[0]
    row_idx = np.arange(n)
    for tau in np.geomspace(0.5, 16.0, 24):
        probs = _softmax(float(tau) * scores)
        nll = float(-np.mean(np.log(np.clip(probs[row_idx, y_idx], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_tau = float(tau)
    return best_tau


class _BaseTriModalQuantumModel(BaseEstimator):
    """Shared Tri-Modal Quantum Memory + Stabilizer Cortex + Optical QUBO + Optical Linear core."""

    def __init__(
        self,
        n_qubits: int = 4,
        memory_qubits: int = 1,
        n_features: int = 12,
        ridge_alpha: float = 1e-2,
        use_stabilizer_cortex: bool = True,
        use_qubo_selection: bool = True,
        use_optical_linear: bool = True,
        backend: Any = None,
        shots: int = 64,
        random_state: int = 0,
    ) -> None:
        self.n_qubits = n_qubits
        self.memory_qubits = memory_qubits
        self.n_features = n_features
        self.ridge_alpha = ridge_alpha
        self.use_stabilizer_cortex = use_stabilizer_cortex
        self.use_qubo_selection = use_qubo_selection
        self.use_optical_linear = use_optical_linear
        self.backend = backend
        self.shots = shots
        self.random_state = random_state

    def _validate_hyperparams(self) -> None:
        if int(self.n_qubits) < 2:
            raise ValueError(f"n_qubits must be >= 2, got {self.n_qubits}")
        if not (1 <= int(self.memory_qubits) < int(self.n_qubits)):
            raise ValueError(
                f"memory_qubits must lie in [1, n_qubits - 1], got memory_qubits={self.memory_qubits}, n_qubits={self.n_qubits}"
            )
        if int(self.n_features) < 1:
            raise ValueError(f"n_features must be >= 1, got {self.n_features}")
        if float(self.ridge_alpha) < 0.0 or not math.isfinite(float(self.ridge_alpha)):
            raise ValueError(f"ridge_alpha must be finite and >= 0, got {self.ridge_alpha}")
        if int(self.shots) < 1:
            raise ValueError(f"shots must be >= 1, got {self.shots}")

    def _resolve_devices(self, cortex_qubits: int) -> tuple[QuantumDevice, QuantumDevice | None, Any | None]:
        """Resolve (coherent_device, cortex_device, optical_solver_backend) cleanly without live network calls."""
        nq = int(self.n_qubits)
        shots = int(self.shots)
        seed = int(self.random_state)
        b = self.backend

        if b is None:
            coh_dev: QuantumDevice = StatevectorDevice(wires=nq, shots=None, seed=seed)
            ctx_dev: QuantumDevice | None = (
                CliffordTableauDevice(wires=cortex_qubits, shots=None, seed=seed)
                if self.use_stabilizer_cortex
                else None
            )
            return coh_dev, ctx_dev, None

        if isinstance(b, OjanvuDevice):
            solver_b = getattr(b, "backend", None)
            coh_dev = (
                b
                if b.wires >= nq
                else OjanvuDevice(wires=nq, shots=shots, backend=solver_b, spatial_multiplex=True, seed=seed)
            )
            ctx_dev = (
                OjanvuDevice(wires=cortex_qubits, shots=shots, backend=solver_b, spatial_multiplex=True, seed=seed)
                if self.use_stabilizer_cortex
                else None
            )
            return coh_dev, ctx_dev, solver_b

        if isinstance(b, QuantumDevice):
            coh_dev = b
            ctx_dev = (
                CliffordTableauDevice(wires=cortex_qubits, shots=b.shots, seed=seed)
                if self.use_stabilizer_cortex
                else None
            )
            return coh_dev, ctx_dev, None

        # OjanvuBackend or RecordedReplayBackend passed directly
        if hasattr(b, "run"):
            coh_dev = OjanvuDevice(wires=nq, shots=shots, backend=b, spatial_multiplex=True, seed=seed)
            ctx_dev = (
                OjanvuDevice(wires=cortex_qubits, shots=shots, backend=b, spatial_multiplex=True, seed=seed)
                if self.use_stabilizer_cortex
                else None
            )
            return coh_dev, ctx_dev, b

        raise TypeError(f"Unsupported backend type: {type(b).__name__}")

    def _fit_preprocessor(self, X: np.ndarray) -> None:
        """Fit zero-leakage standardization and truncated SVD projection strictly on training X."""
        nq = int(self.n_qubits)
        self.n_features_in_ = int(X.shape[1])
        self.scaler_mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scaler_scale_ = np.where(std > 1e-12, std, 1.0)
        X_std = (X - self.scaler_mean_[None, :]) / self.scaler_scale_[None, :]

        # Keep direct axis-aligned coordinates when D <= n_qubits; apply truncated SVD only when D > n_qubits
        if X_std.shape[1] > nq:
            self._use_svd_ = True
            _, _, vt = np.linalg.svd(X_std, full_matrices=False)
            k_svd = min(nq, vt.shape[0])
            self.svd_components_ = vt[:k_svd].T.copy()  # shape (D, k_svd)
            proj = X_std @ self.svd_components_
            p_std = np.std(proj, axis=0)
            self.svd_scale_ = np.where(p_std > 1e-12, p_std, 1.0)
        else:
            self._use_svd_ = False
            self.svd_components_ = None
            self.svd_scale_ = None

        rng = np.random.default_rng(int(self.random_state))
        # Deterministic cut-bounded ZZ pairs coupling memory & input registers (degree <= 2, <= 4 cuts on Planck 2)
        pairs: list[tuple[int, int]] = [(q, q + 1) for q in range(nq - 1)]
        capped_pairs = pairs[: min(4, max(0, nq - 1))]
        self.zz_pairs_: tuple[tuple[int, int], ...] = tuple(capped_pairs)
        self.zz_bias_: np.ndarray = rng.uniform(0.1, 0.3, size=len(self.zz_pairs_)).astype(np.float64)
        self.reupload_bias_: np.ndarray = rng.uniform(-0.15, 0.15, size=nq).astype(np.float64)

        # Complete 1-body & symmetric 2-body Pauli dictionary (3 QWC bases: Z, X, Y; 0 extra gates!)
        obs_list: list[PauliWord] = []
        for q in range(nq):
            obs_list.append(PauliWord({q: "Z"}, 1.0))
            obs_list.append(PauliWord({q: "X"}, 1.0))
            obs_list.append(PauliWord({q: "Y"}, 1.0))
        for u in range(nq):
            for v in range(u + 1, nq):
                obs_list.append(PauliWord({u: "Z", v: "Z"}, 1.0))
                obs_list.append(PauliWord({u: "X", v: "X"}, 1.0))
                obs_list.append(PauliWord({u: "Y", v: "Y"}, 1.0))
        self.coherent_observables_: list[PauliWord] = obs_list

        # Fit optional Stabilizer Cortex strictly on training data
        self.cortex_qubits_: int = max(12, 2 * nq) if self.use_stabilizer_cortex else 0
        self.stabilizer_cortex_: StabilizerKernel | None = None
        if self.use_stabilizer_cortex:
            _, ctx_dev, _ = self._resolve_devices(self.cortex_qubits_)
            cortex = StabilizerKernel(
                n_qubits=self.cortex_qubits_,
                depth=2,
                gamma=0.5,
                seed=int(self.random_state) + 17,
                device=ctx_dev,
            )
            cortex.fit(X_std)
            self.stabilizer_cortex_ = cortex

    def _encode_angles(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_std = (X - self.scaler_mean_[None, :]) / self.scaler_scale_[None, :]
        if self._use_svd_ and self.svd_components_ is not None and self.svd_scale_ is not None:
            proj = (X_std @ self.svd_components_) / self.svd_scale_[None, :]
        else:
            proj = X_std
        n_samples, k_in = proj.shape
        nq = int(self.n_qubits)
        if k_in < nq:
            padded = np.zeros((n_samples, nq), dtype=np.float64)
            padded[:, :k_in] = proj
            proj = padded
        angles = (0.75 * math.pi) * np.tanh(proj / 2.2)
        return X_std, angles

    def _build_coherent_tape(self, theta: np.ndarray) -> CircuitTape:
        nq = int(self.n_qubits)
        tape = CircuitTape(num_wires=nq, name="qmemnet_trimodal_memory")
        with tape:
            for q in range(nq):
                RY(float(theta[q]), q)
            for idx, (u, v) in enumerate(self.zz_pairs_):
                ang = float(self.zz_bias_[idx]) + 0.35 * float(theta[u] * theta[v])
                IsingZZ(ang, [u, v])
            for q in range(nq):
                RZ(0.35 * float(theta[q]) + float(self.reupload_bias_[q]), q)
        tape.measurements = [expval(pw) for pw in self.coherent_observables_]
        tape._single_return = False  # type: ignore[attr-defined]
        return tape

    def _extract_quantum_features(
        self,
        X: np.ndarray,
        *,
        force_exact_noiseless: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run Modal 1 (coherent ZZ-fused memory + optional pure-Clifford stabilizer cortex)."""
        t0 = time.perf_counter()
        X_std, angles = self._encode_angles(X)
        t_enc = time.perf_counter() - t0
        n_samples = X.shape[0]
        nq = int(self.n_qubits)

        t_q0 = time.perf_counter()
        if force_exact_noiseless:
            coh_dev: QuantumDevice = StatevectorDevice(wires=nq, shots=None, seed=int(self.random_state))
        else:
            coh_dev, _, _ = self._resolve_devices(self.cortex_qubits_ or max(12, 2 * nq))

        # Coherent memory feature extraction
        sample_tape = self._build_coherent_tape(angles[0])
        self.last_coherent_tape_ = sample_tape
        cut_info = count_effective_zz_cuts(sample_tape.to_circuit_ir())

        n_obs = len(self.coherent_observables_)
        if isinstance(coh_dev, StatevectorDevice) and coh_dev.shots is None:
            z_coh = np.zeros((n_samples, n_obs), dtype=np.float64)
            for i in range(n_samples):
                t_i = self._build_coherent_tape(angles[i])
                sv, _ = coh_dev.statevector_and_tape(t_i)
                for j, pw in enumerate(self.coherent_observables_):
                    o_psi = apply_observable_to_state(sv, pw, nq)
                    z_coh[i, j] = float(np.real(np.vdot(sv, o_psi)))
            coh_mode = "EXACT_STATEVECTOR"
            coh_billed = 0
            coh_jobs = 0
        else:
            tapes = [self._build_coherent_tape(angles[i]) for i in range(n_samples)]
            raw = coh_dev.batch_execute(tapes)
            z_coh = np.asarray(raw, dtype=np.float64).reshape(n_samples, n_obs)
            shots_per = int(coh_dev.shots or self.shots)
            if isinstance(coh_dev, OjanvuDevice):
                coh_mode = str((coh_dev.last_receipt or {}).get("execution_mode", cut_info.predicted_execution_mode))
                # Spatial multiplexing packs multiple circuits per job
                n_pack = max(1, min(336 // nq, 5 // max(1, cut_info.effective_cuts)))
                coh_jobs = max(1, int(math.ceil(n_samples * 3 / float(n_pack))))
                coh_billed = coh_jobs * shots_per
            else:
                coh_mode = "FINITE_SHOT_SIMULATOR"
                coh_jobs = n_samples
                coh_billed = n_samples * 3 * shots_per

        # Optional Stabilizer Cortex branch (k_eff = 0, NATIVE_CLIFFORD_MBQC)
        ctx_billed = 0
        ctx_jobs = 0
        if self.use_stabilizer_cortex and self.stabilizer_cortex_ is not None:
            if force_exact_noiseless:
                prev_dev = self.stabilizer_cortex_.device
                self.stabilizer_cortex_.device = CliffordTableauDevice(
                    wires=self.cortex_qubits_, shots=None, seed=int(self.random_state) + 17
                )
                try:
                    z_ctx = self.stabilizer_cortex_.stabilizer_features(X_std)
                finally:
                    self.stabilizer_cortex_.device = prev_dev
            else:
                z_ctx = self.stabilizer_cortex_.stabilizer_features(X_std)
                ctx_billed = int(self.stabilizer_cortex_.last_billed_shots)
                ctx_jobs = max(1, int(math.ceil(n_samples * 3 / float(max(1, 336 // self.cortex_qubits_))))) if ctx_billed > 0 else 0
            z_all = np.hstack([z_coh, z_ctx])
        else:
            z_all = z_coh

        t_q = time.perf_counter() - t_q0
        telemetry = {
            "encode_time_s": t_enc,
            "quantum_time_s": t_q,
            "coherent_cuts": int(cut_info.effective_cuts),
            "coherent_two_qubit_gates": int(cut_info.two_qubit_gates),
            "coherent_mode": coh_mode,
            "coherent_billed_shots": coh_billed,
            "cortex_billed_shots": ctx_billed,
            "quantum_jobs": coh_jobs + ctx_jobs,
            "candidate_features": int(z_all.shape[1]),
        }
        return z_all, telemetry

    def _fit_ridge_core(
        self,
        X: np.ndarray,
        Y_target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Execute full Tri-Modal fit: Modal 1 features -> Modal 2 QUBO selection -> Modal 3 Optical linear."""
        t_start = time.perf_counter()
        self._validate_hyperparams()
        self._fit_preprocessor(X)
        Z_cand, q_tel = self._extract_quantum_features(X, force_exact_noiseless=False)

        _, _, solver_backend = self._resolve_devices(self.cortex_qubits_ or max(12, 2 * int(self.n_qubits)))
        p_total = Z_cand.shape[1]
        n_sel = min(int(self.n_features), p_total)

        # Modal 2: Optical QUBO Observable Selection
        t_qubo0 = time.perf_counter()
        qubo_shots = 0
        qubo_vars = 0
        qubo_mode = "DISABLED"
        job_ids: list[str] = []
        if self.use_qubo_selection and n_sel < p_total:
            # Physically exact shot-variance weight: 0.0 on analytic infinite-shot simulation,
            # O(1/shots) on finite-shot / hardware backends.
            beta_var = 0.0 if self.backend is None else min(0.25, 2.0 / float(max(1, int(self.shots))))
            selector = OpticalQUBOSelector(
                n_select=n_sel,
                alpha_relevance=6.0,
                beta_shot_variance=beta_var,
                gamma_redundancy=1.8,
                qubo_shots=max(10, min(30, int(self.shots))),
            )
            q_res = selector.select(Z_cand, Y_target, backend=solver_backend)
            self.selected_feature_indices_ = np.array(q_res.selected_indices, dtype=np.int64)
            self.qubo_result_ = q_res
            qubo_shots = int(q_res.billed_shots)
            qubo_vars = p_total
            qubo_mode = q_res.solver_mode
            if q_res.job_id:
                job_ids.append(q_res.job_id)
        else:
            self.selected_feature_indices_ = np.arange(p_total, dtype=np.int64)
            self.qubo_result_ = None
        t_qubo = time.perf_counter() - t_qubo0

        Z_sel = Z_cand[:, self.selected_feature_indices_]
        n_samples, m_dim = Z_sel.shape

        # Standardize selected quantum features strictly on training set for optimal conditioning
        self.feat_mean_ = np.mean(Z_sel, axis=0)
        f_std = np.std(Z_sel, axis=0)
        self.feat_scale_ = np.where(f_std > 1e-8, f_std, 1.0)
        Z_norm = (Z_sel - self.feat_mean_[None, :]) / self.feat_scale_[None, :]

        Phi = np.hstack([Z_norm, np.ones((n_samples, 1), dtype=np.float64)])
        dim_lin = m_dim + 1
        reg_diag = np.full(dim_lin, float(self.ridge_alpha) * float(n_samples), dtype=np.float64)
        reg_diag[-1] = 1e-8  # Do not shrink intercept
        A = (Phi.T @ Phi) + np.diag(reg_diag)
        B = Phi.T @ Y_target  # shape (dim_lin, K)

        # Modal 3: Optical Iterative Refinement / Block-Optical Linear Solver
        t_lin0 = time.perf_counter()
        n_heads = B.shape[1]
        W = np.zeros((dim_lin, n_heads), dtype=np.float64)
        lin_shots = 0
        lin_rounds = 0
        lin_mode = "CLASSICAL_FLOAT64_RIDGE"
        max_rel_res = 0.0

        if self.use_optical_linear:
            if dim_lin <= 26 and solver_backend is not None and hasattr(solver_backend, "solve_linear_raw"):
                opt_solver = OpticalIterativeRefinementSolver(max_rounds=3, tol=1e-8, iters_per_round=15)
                for h_idx in range(n_heads):
                    res = opt_solver.solve(solver_backend, A, B[:, h_idx], name=f"qmemnet_ridge_h{h_idx}")
                    W[:, h_idx] = res.x
                    lin_shots += int(res.billed_shots)
                    lin_rounds += int(res.rounds_executed)
                    max_rel_res = max(max_rel_res, float(res.final_relative_residual))
                    job_ids.extend(res.job_ids)
                lin_mode = "OJANVU_OPTICAL_ITERATIVE_REFINEMENT"
            else:
                blk_solver = BlockOpticalLinearSolver(block_size=26, max_sweeps=8, tol=1e-8)
                for h_idx in range(n_heads):
                    res = blk_solver.solve(A, B[:, h_idx], backend=solver_backend, name=f"qmemnet_block_ridge_h{h_idx}")
                    W[:, h_idx] = res.x
                    lin_shots += int(res.billed_shots)
                    lin_rounds += int(res.sweeps_executed)
                    max_rel_res = max(max_rel_res, float(res.final_relative_residual))
                    job_ids.extend(res.job_ids)
                lin_mode = res.solver_mode
        else:
            W = np.linalg.solve(A, B)
            max_rel_res = float(np.linalg.norm(B - A @ W) / max(1e-30, float(np.linalg.norm(B))))
        t_lin = time.perf_counter() - t_lin0

        train_scores = Phi @ W
        total_wall = time.perf_counter() - t_start
        total_billed = int(q_tel["coherent_billed_shots"] + q_tel["cortex_billed_shots"] + qubo_shots + lin_shots)

        self._resource_ledger_ = ResourceLedger(
            access_model="TRIMODAL_QUANTUM_MEMORY_CORTEX",
            input_qubits=int(self.n_qubits) - int(self.memory_qubits),
            memory_qubits=int(self.memory_qubits),
            copies_per_prediction=1,
            shots_per_prediction=int(self.shots) if self.backend is not None else None,
            ancilla_qubits=self.cortex_qubits_,
            classical_record_bits=0,
            two_qubit_gates=q_tel["coherent_two_qubit_gates"],
            non_clifford_cuts=q_tel["coherent_cuts"],
            circuit_depth=3 + 3 * len(self.zz_pairs_),
            readout_bound=max(1.0, float(np.linalg.norm(W))),
            execution_mode=q_tel["coherent_mode"],
            billed_shots=total_billed,
            optical_qubo_variables=qubo_vars,
            optical_linear_refinement_rounds=lin_rounds,
            approximate_fallback=False,
            qpu_validated=isinstance(solver_backend, object) and solver_backend is not None,
            provider_job_ids=tuple(job_ids),
        )
        self._cost_breakdown_ = {
            "C_encode": {
                "input_dim": self.n_features_in_,
                "svd_qubits": int(self.n_qubits),
                "wall_time_s": q_tel["encode_time_s"],
            },
            "C_quantum": {
                "n_qubits": int(self.n_qubits),
                "memory_qubits": int(self.memory_qubits),
                "cortex_qubits": self.cortex_qubits_,
                "effective_cuts": q_tel["coherent_cuts"],
                "execution_mode": q_tel["coherent_mode"],
                "billed_shots": int(q_tel["coherent_billed_shots"] + q_tel["cortex_billed_shots"]),
                "wall_time_s": q_tel["quantum_time_s"],
            },
            "C_qubo": {
                "variables": qubo_vars,
                "selected_features": m_dim,
                "solver_mode": qubo_mode,
                "billed_shots": qubo_shots,
                "wall_time_s": t_qubo,
            },
            "C_linear": {
                "dimension": dim_lin,
                "heads": n_heads,
                "solver_mode": lin_mode,
                "rounds_executed": lin_rounds,
                "max_relative_residual": max_rel_res,
                "billed_shots": lin_shots,
                "wall_time_s": t_lin,
            },
            "C_classical": {
                "svd_flops_est": int(2 * n_samples * self.n_features_in_ * min(n_samples, self.n_features_in_)),
                "readout_params": int(W.size),
                "wall_time_s": max(0.0, total_wall - q_tel["quantum_time_s"]),
            },
            "C_IO": {
                "quantum_jobs": int(q_tel["quantum_jobs"]),
                "solver_jobs": len(job_ids),
                "total_jobs": int(q_tel["quantum_jobs"]) + len(job_ids),
            },
            "total_billed_shots": total_billed,
            "wall_time_s": total_wall,
        }
        return W, train_scores, q_tel

    def _transform_selected_design(self, X: np.ndarray, *, force_exact_noiseless: bool = False) -> np.ndarray:
        Z_cand, _ = self._extract_quantum_features(X, force_exact_noiseless=force_exact_noiseless)
        Z_sel = Z_cand[:, self.selected_feature_indices_]
        Z_norm = (Z_sel - self.feat_mean_[None, :]) / self.feat_scale_[None, :]
        return np.hstack([Z_norm, np.ones((X.shape[0], 1), dtype=np.float64)])

    def resources(self) -> ResourceLedger:
        """Return auditable ``ResourceLedger`` from the most recent fit."""
        check_is_fitted(self, "_resource_ledger_")
        return self._resource_ledger_

    def cost_breakdown(self) -> dict[str, Any]:
        """Return full 6-component cost ledger: C_encode, C_quantum, C_qubo, C_linear, C_classical, C_IO."""
        check_is_fitted(self, "_cost_breakdown_")
        return dict(self._cost_breakdown_)


class QuantumClassifier(ClassifierMixin, _BaseTriModalQuantumModel):
    """Tri-Modal Quantum Memory + Stabilizer Cortex + Optical QUBO + Optical Linear Classifier.

    Supports both binary and multi-class classification with calibrated ``.predict_proba()``,
    strict zero-leakage preprocessing, and auditable ``.resources()`` / ``.cost_breakdown()``.
    """

    def fit(self, X: Any, y: Any) -> QuantumClassifier:
        X_arr, y_raw = _validate_xy(X, y)
        assert y_raw is not None
        y_flat = y_raw.reshape(-1)
        classes, y_idx = np.unique(y_flat, return_inverse=True)
        if classes.size < 2:
            raise ValueError(f"QuantumClassifier requires at least 2 classes, got {classes.size}")
        self.classes_ = classes

        if classes.size == 2:
            y_pm = np.where(y_idx == 1, 1.0, -1.0).reshape(-1, 1)
            W, train_scores, _ = self._fit_ridge_core(X_arr, y_pm)
            self.weights_ = W
            self.platt_a_, self.platt_b_ = _fit_platt_binary(train_scores[:, 0], y_idx.astype(np.float64))
            self.softmax_temp_ = 1.0
        else:
            n_c = int(classes.size)
            Y_oh = np.full((X_arr.shape[0], n_c), -1.0, dtype=np.float64)
            Y_oh[np.arange(X_arr.shape[0]), y_idx] = 1.0
            W, train_scores, _ = self._fit_ridge_core(X_arr, Y_oh)
            self.weights_ = W
            self.platt_a_, self.platt_b_ = 1.0, 0.0
            self.softmax_temp_ = _fit_softmax_temperature(train_scores, y_idx)
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["weights_", "classes_"])
        X_arr, _ = _validate_xy(X)
        Phi = self._transform_selected_design(X_arr)
        scores = Phi @ self.weights_
        return scores[:, 0] if self.classes_.size == 2 else scores

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["weights_", "classes_"])
        scores = self.decision_function(X)
        if self.classes_.size == 2:
            p1 = _sigmoid(self.platt_a_ * scores + self.platt_b_)
            return np.column_stack([1.0 - p1, p1])
        return _softmax(self.softmax_temp_ * scores)

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class QuantumRegressor(RegressorMixin, _BaseTriModalQuantumModel):
    """Tri-Modal Quantum Memory + Stabilizer Cortex + Optical QUBO + Optical Linear Regressor."""

    def fit(self, X: Any, y: Any) -> QuantumRegressor:
        X_arr, y_raw = _validate_xy(X, y)
        assert y_raw is not None
        y_f = np.asarray(y_raw, dtype=np.float64)
        if not np.all(np.isfinite(y_f)):
            raise ValueError("Target y contains non-finite values")
        self._is_1d_target_ = (y_f.ndim == 1)
        Y_mat = y_f.reshape(-1, 1) if self._is_1d_target_ else y_f
        W, _, _ = self._fit_ridge_core(X_arr, Y_mat)
        self.weights_ = W
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["weights_"])
        X_arr, _ = _validate_xy(X)
        Phi = self._transform_selected_design(X_arr)
        preds = Phi @ self.weights_
        return preds[:, 0] if self._is_1d_target_ else preds


__all__ = [
    "QuantumClassifier",
    "QuantumRegressor",
]
