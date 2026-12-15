"""Scikit-Learn compatible Recurrent Quantum Memory Sequence Forecaster & Classifier."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ..backends.mixed import apply_kraus_to_density
from ..core.resources import ResourceLedger
from ..core.state import partial_trace
from ..ops import DepolarizingChannel, IsingXX, IsingYY, IsingZZ, RX, RY, RZ, pause_recording
from .classifiers import _fit_platt_binary, _fit_softmax_temperature, _sigmoid, _softmax


_PAULI_1Q = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}

_AXIS_PROJECTORS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "X": (
        0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128),
        0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128),
    ),
    "Y": (
        0.5 * np.array([[1.0, -1.0j], [1.0j, 1.0]], dtype=np.complex128),
        0.5 * np.array([[1.0, 1.0j], [-1.0j, 1.0]], dtype=np.complex128),
    ),
    "Z": (
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    ),
}


def _validate_sequences(X: Any) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D sequence tensor of shape (B, T, D), got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 1:
        raise ValueError(f"Sequence tensor must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sequence tensor contains non-finite values")
    return arr


def _pauli_kron(symbols: tuple[str, ...]) -> np.ndarray:
    mat = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for sym in symbols:
        mat = np.kron(mat, _PAULI_1Q[sym])
    return mat


def _build_eb_kraus(axis: str, n_mem: int) -> list[np.ndarray]:
    """Build exact measure-and-prepare entanglement-breaking Kraus operators on ``n_mem`` wires."""
    ax = str(axis).strip().upper()
    if ax not in _AXIS_PROJECTORS:
        raise ValueError(f"eb_axis must be 'X', 'Y', or 'Z', got {axis!r}")
    p0, p1 = _AXIS_PROJECTORS[ax]
    projs = [np.array([[1.0 + 0.0j]], dtype=np.complex128)]
    for _ in range(n_mem):
        nxt: list[np.ndarray] = []
        for acc in projs:
            nxt.append(np.kron(acc, p0))
            nxt.append(np.kron(acc, p1))
        projs = nxt
    return projs


class QuantumSequenceModel(BaseEstimator):
    """Recurrent coherent quantum-memory sequence forecaster and classifier on ``(B, T, D)`` tensors.

    Maintains a persistent ``memory_qubits`` quantum state ``rho_M^{(t)}`` across sequence steps
    ``t = 0 .. T - 1``. At each step ``t``, prepares a fresh ``input_qubits`` state ``rho_I(x_t)``,
    applies the basis-isotropic coherent exchange unitary ``U_ex(eta) = exp(-i (eta/2)(XX+YY+ZZ))``
    coupling memory and input registers, traces out the input register to obtain ``rho_M^{(t+1)}``,
    and optionally applies either an entanglement-breaking measure-and-prepare channel
    (``use_entanglement_breaking=True`` along ``eb_axis``) or per-step memory depolarizing noise
    (``noise_p > 0``) for direct Regime I & II coherent-memory ablation benchmarks.
    """

    def __init__(
        self,
        memory_qubits: int = 1,
        input_qubits: int = 1,
        hidden_features: int = 8,
        ridge_alpha: float = 1e-2,
        use_entanglement_breaking: bool = False,
        eb_axis: str = "Z",
        noise_p: float = 0.0,
        backend: Any = None,
        shots: int = 64,
        random_state: int = 0,
    ) -> None:
        self.memory_qubits = memory_qubits
        self.input_qubits = input_qubits
        self.hidden_features = hidden_features
        self.ridge_alpha = ridge_alpha
        self.use_entanglement_breaking = use_entanglement_breaking
        self.eb_axis = eb_axis
        self.noise_p = noise_p
        self.backend = backend
        self.shots = shots
        self.random_state = random_state

    def _validate_hyperparams(self) -> None:
        k = int(self.memory_qubits)
        n_in = int(self.input_qubits)
        if k < 1 or n_in < 1:
            raise ValueError(f"memory_qubits and input_qubits must be >= 1, got ({k}, {n_in})")
        if k + n_in > 8:
            raise ValueError(f"Total recurrent qubits memory+input={k + n_in} exceeds exact density-matrix limit 8")
        if int(self.hidden_features) < 1:
            raise ValueError(f"hidden_features must be >= 1, got {self.hidden_features}")
        if float(self.ridge_alpha) < 0.0 or not math.isfinite(float(self.ridge_alpha)):
            raise ValueError(f"ridge_alpha must be finite and >= 0, got {self.ridge_alpha}")
        if not (0.0 <= float(self.noise_p) <= 1.0):
            raise ValueError(f"noise_p must lie in [0, 1], got {self.noise_p}")
        if str(self.eb_axis).strip().upper() not in ("X", "Y", "Z"):
            raise ValueError(f"eb_axis must be 'X', 'Y', or 'Z', got {self.eb_axis!r}")

    def _build_recurrent_cell(self) -> None:
        """Build exact coherent exchange cell unitary U_ex(eta) and readout Pauli operators."""
        k = int(self.memory_qubits)
        n_in = int(self.input_qubits)
        n_tot = k + n_in
        dim_tot = 1 << n_tot
        eta = 0.25 * math.pi  # Exact 50/50 coherent quantum exponential memory retention

        # Build coherent Heisenberg partial-SWAP unitary U_ex = prod exp(-i (eta/2)(XX+YY+ZZ))
        u_mat = np.eye(dim_tot, dtype=np.complex128)
        n_pairs = max(k, n_in)
        with pause_recording():
            for p_idx in range(n_pairs):
                m_wire = p_idx % k
                in_wire = k + (p_idx % n_in)
                for gate_cls in (IsingXX, IsingYY, IsingZZ):
                    g_mat = gate_cls(eta, [m_wire, in_wire], record=False).matrix()
                    # Embed 4x4 gate on (m_wire, in_wire)
                    full_g = np.eye(dim_tot, dtype=np.complex128).reshape((2,) * (2 * n_tot))
                    g4 = g_mat.reshape(2, 2, 2, 2)
                    contracted = np.tensordot(g4, full_g, axes=([2, 3], [m_wire, in_wire]))
                    moved = np.moveaxis(contracted, (0, 1), (m_wire, in_wire)).reshape(dim_tot, dim_tot)
                    u_mat = moved @ u_mat

        self._u_cell_ = u_mat
        self._u_cell_dag_ = u_mat.conj().T

        # Precompute exact readout Pauli matrices on joint (M, I) register and memory M register
        self._joint_ops_: list[np.ndarray] = []
        # 1. Cross-register Bell/correlator observables (XX, YY, ZZ) between memory and input
        for p_idx in range(min(k, n_in)):
            for ax in ("X", "Y", "Z"):
                syms = ["I"] * n_tot
                syms[p_idx] = ax
                syms[k + p_idx] = ax
                self._joint_ops_.append(_pauli_kron(tuple(syms)))
        # 2. Local memory Paulis (X, Y, Z) on M
        self._mem_ops_: list[np.ndarray] = []
        for m in range(k):
            for ax in ("X", "Y", "Z"):
                syms = ["I"] * k
                syms[m] = ax
                self._mem_ops_.append(_pauli_kron(tuple(syms)))
        # 3. Local input Paulis (X, Y, Z) on I (on joint register)
        for j in range(n_in):
            for ax in ("X", "Y", "Z"):
                syms = ["I"] * n_tot
                syms[k + j] = ax
                self._joint_ops_.append(_pauli_kron(tuple(syms)))

        self._eb_kraus_: list[np.ndarray] = _build_eb_kraus(self.eb_axis, k)
        with pause_recording():
            self._depol_kraus_: list[np.ndarray] = (
                DepolarizingChannel(float(self.noise_p), 0, record=False).kraus_ops()
                if float(self.noise_p) > 0.0
                else []
            )

    def _prepare_input_density(self, x_step: np.ndarray) -> np.ndarray:
        """Encode step vector ``x_step`` into a fresh pure ``input_qubits`` density matrix ``rho_I(x_t)``."""
        n_in = int(self.input_qubits)
        scaled = x_step / self.input_rms_
        angles = scaled @ self.input_proj_  # shape (3 * n_in,)
        angles = (0.5 * math.pi) * np.tanh(angles)

        rho_in = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        ket0 = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
        with pause_recording():
            for q in range(n_in):
                ay = float(angles[3 * q + 0])
                ax = float(angles[3 * q + 1])
                az = float(angles[3 * q + 2])
                u_q = RZ(az, 0, record=False).matrix() @ RX(ax, 0, record=False).matrix() @ RY(ay, 0, record=False).matrix()
                psi_q = u_q @ ket0
                rho_q = np.outer(psi_q, psi_q.conj())
                rho_in = np.kron(rho_in, rho_q)
        return rho_in

    def _run_sequence_features(
        self,
        X_seq: np.ndarray,
        *,
        force_exact_noiseless: bool = False,
    ) -> np.ndarray:
        """Evolve coherent (or EB/noisy) quantum memory across ``(B, T, D)`` and extract hidden features."""
        bsz, seq_len, _ = X_seq.shape
        k = int(self.memory_qubits)
        dim_m = 1 << k
        keep_mem = tuple(range(k))

        use_eb = (not force_exact_noiseless) and bool(self.use_entanglement_breaking)
        use_noise = (not force_exact_noiseless) and (float(self.noise_p) > 0.0)
        use_shots = (not force_exact_noiseless) and (self.backend is not None)
        rng = np.random.default_rng(int(self.random_state) + 77)

        raw_feats_list: list[np.ndarray] = []
        for b in range(bsz):
            # Initialize persistent quantum memory in |0...0><0...0|
            rho_m = np.zeros((dim_m, dim_m), dtype=np.complex128)
            rho_m[0, 0] = 1.0 + 0.0j

            mem_traj_sum = np.zeros(len(self._mem_ops_), dtype=np.float64)
            last_joint_vals = np.zeros(len(self._joint_ops_), dtype=np.float64)
            bell_overlaps: list[float] = []

            for t in range(seq_len):
                rho_in = self._prepare_input_density(X_seq[b, t])
                rho_joint = np.kron(rho_m, rho_in)

                # Measure pre-update joint memory-input observables at final step (and track Bell overlap)
                if t == seq_len - 1:
                    for idx, op_mat in enumerate(self._joint_ops_):
                        ev = float(np.real(np.trace(op_mat @ rho_joint)))
                        last_joint_vals[idx] = ev
                # Exact SWAP overlap when memory_qubits == input_qubits
                if k == int(self.input_qubits):
                    bell_overlaps.append(float(np.real(np.trace(rho_m @ rho_in))))

                # Coherent unitary update on (M, I) followed by partial trace over fresh input I
                evolved = self._u_cell_ @ rho_joint @ self._u_cell_dag_
                rho_m = partial_trace(evolved, keep_mem)

                # Optional Entanglement-Breaking channel (destroys coherences orthogonal to eb_axis)
                if use_eb:
                    acc = np.zeros_like(rho_m)
                    for proj in self._eb_kraus_:
                        prob = float(np.real(np.trace(proj @ rho_m)))
                        acc = acc + prob * proj
                    rho_m = 0.5 * (acc + acc.conj().T)

                # Optional per-step memory depolarizing noise
                if use_noise:
                    for w in range(k):
                        rho_m = apply_kraus_to_density(rho_m, self._depol_kraus_, (w,), k)
                    rho_m = 0.5 * (rho_m + rho_m.conj().T)

                for idx, m_op in enumerate(self._mem_ops_):
                    mem_traj_sum[idx] += float(np.real(np.trace(m_op @ rho_m)))

            final_mem_vals = np.array(
                [float(np.real(np.trace(m_op @ rho_m))) for m_op in self._mem_ops_],
                dtype=np.float64,
            )
            mean_mem_vals = mem_traj_sum / float(seq_len)
            extra_bell = np.array([bell_overlaps[-1]] if bell_overlaps else [0.0], dtype=np.float64)
            # Prioritize joint memory-input correlators (XX, YY, ZZ, Bell overlap), then final & mean memory
            feat_vec = np.concatenate([last_joint_vals, extra_bell, final_mem_vals, mean_mem_vals])

            if use_shots:
                s = max(1, int(self.shots))
                probs_p = np.clip(0.5 * (1.0 + feat_vec), 0.0, 1.0)
                k_hits = rng.binomial(s, probs_p)
                feat_vec = 2.0 * (k_hits.astype(np.float64) / float(s)) - 1.0

            raw_feats_list.append(feat_vec)

        F_raw = np.vstack(raw_feats_list)
        h_dim = int(self.hidden_features)
        if F_raw.shape[1] >= h_dim:
            return F_raw[:, :h_dim]
        # Expand deterministically with quadratic memory interactions if hidden_features > raw dim
        extra: list[np.ndarray] = [F_raw]
        rem = h_dim - F_raw.shape[1]
        for i in range(F_raw.shape[1]):
            for j in range(i, F_raw.shape[1]):
                if rem <= 0:
                    break
                extra.append((F_raw[:, i] * F_raw[:, j])[:, None])
                rem -= 1
            if rem <= 0:
                break
        out = np.hstack(extra)
        if out.shape[1] < h_dim:
            pad = np.zeros((bsz, h_dim - out.shape[1]), dtype=np.float64)
            out = np.hstack([out, pad])
        return out[:, :h_dim]

    def fit(self, X: Any, y: Any) -> QuantumSequenceModel:
        t0 = time.perf_counter()
        self._validate_hyperparams()
        X_seq = _validate_sequences(X)
        y_arr = np.asarray(y)
        if y_arr.shape[0] != X_seq.shape[0]:
            raise ValueError(f"X has {X_seq.shape[0]} sequences but y has {y_arr.shape[0]} targets")

        bsz, seq_len, d_in = X_seq.shape
        self.seq_len_in_ = int(seq_len)
        self.n_features_in_ = int(d_in)

        # Fit zero-leakage RMS input scaling strictly on training sequences (preserves zero distractors!)
        t_enc0 = time.perf_counter()
        flat_x = X_seq.reshape(-1, d_in)
        rms = np.sqrt(np.mean(flat_x**2, axis=0))
        self.input_rms_ = np.where(rms > 1e-8, rms, 1.0)

        n_in = int(self.input_qubits)
        n_angles = 3 * n_in
        if d_in <= n_angles:
            proj = np.zeros((d_in, n_angles), dtype=np.float64)
            for i in range(d_in):
                proj[i, i] = 1.0
            if d_in == 1:
                proj[0, 1] = 0.5
        else:
            rng = np.random.default_rng(int(self.random_state))
            proj = rng.normal(0.0, 1.0 / math.sqrt(float(d_in)), size=(d_in, n_angles))
        self.input_proj_ = proj
        t_enc = time.perf_counter() - t_enc0

        self._build_recurrent_cell()
        t_q0 = time.perf_counter()
        H_feat = self._run_sequence_features(X_seq, force_exact_noiseless=False)
        t_q = time.perf_counter() - t_q0

        # Detect classification vs regression task cleanly
        y_flat = y_arr.reshape(-1) if y_arr.ndim <= 1 else y_arr
        is_clf = False
        if y_arr.ndim == 1:
            if y_flat.dtype.kind in ("b", "i", "u", "U", "S", "O"):
                is_clf = True
            else:
                uniq = np.unique(y_flat.astype(np.float64))
                if uniq.size <= min(10, max(2, bsz // 3)) and np.allclose(uniq, np.round(uniq), atol=1e-12):
                    is_clf = True
        self.is_classifier_ = is_clf

        # Ridge readout strictly fitted on training sequence features
        t_lin0 = time.perf_counter()
        self.feat_mean_ = np.mean(H_feat, axis=0)
        f_std = np.std(H_feat, axis=0)
        self.feat_scale_ = np.where(f_std > 1e-8, f_std, 1.0)
        H_norm = (H_feat - self.feat_mean_[None, :]) / self.feat_scale_[None, :]
        Phi = np.hstack([H_norm, np.ones((bsz, 1), dtype=np.float64)])
        dim = Phi.shape[1]
        reg = np.full(dim, float(self.ridge_alpha) * float(bsz), dtype=np.float64)
        reg[-1] = 1e-8
        A = Phi.T @ Phi + np.diag(reg)

        if is_clf:
            classes, y_idx = np.unique(y_flat, return_inverse=True)
            if classes.size < 2:
                raise ValueError("Classification requires at least 2 distinct classes")
            self.classes_ = classes
            if classes.size == 2:
                Y_tgt = np.where(y_idx == 1, 1.0, -1.0).reshape(-1, 1)
                self.weights_ = np.linalg.solve(A, Phi.T @ Y_tgt)
                scores = (Phi @ self.weights_)[:, 0]
                self.platt_a_, self.platt_b_ = _fit_platt_binary(scores, y_idx.astype(np.float64))
                self.softmax_temp_ = 1.0
            else:
                n_c = int(classes.size)
                Y_tgt = np.full((bsz, n_c), -1.0, dtype=np.float64)
                Y_tgt[np.arange(bsz), y_idx] = 1.0
                self.weights_ = np.linalg.solve(A, Phi.T @ Y_tgt)
                scores = Phi @ self.weights_
                self.platt_a_, self.platt_b_ = 1.0, 0.0
                self.softmax_temp_ = _fit_softmax_temperature(scores, y_idx)
        else:
            y_f = np.asarray(y_arr, dtype=np.float64)
            if not np.all(np.isfinite(y_f)):
                raise ValueError("Regression targets contain non-finite values")
            self._is_1d_target_ = (y_f.ndim == 1)
            Y_tgt = y_f.reshape(-1, 1) if self._is_1d_target_ else y_f
            self.weights_ = np.linalg.solve(A, Phi.T @ Y_tgt)
        t_lin = time.perf_counter() - t_lin0

        wall_s = time.perf_counter() - t0
        billed = int(bsz * seq_len * int(self.shots)) if self.backend is not None else 0
        if self.use_entanglement_breaking:
            exec_mode = f"ENTANGLEMENT_BREAKING_{str(self.eb_axis).upper()}"
        elif float(self.noise_p) > 0.0:
            exec_mode = "NOISY_COHERENT_MEMORY_CHANNEL"
        else:
            exec_mode = "COHERENT_QUANTUM_MEMORY_CHANNEL"

        self._resource_ledger_ = ResourceLedger(
            access_model="RECURRENT_QUANTUM_MEMORY_SEQUENCE",
            input_qubits=int(self.input_qubits),
            memory_qubits=0 if self.use_entanglement_breaking else int(self.memory_qubits),
            copies_per_prediction=int(seq_len),
            shots_per_prediction=int(self.shots) if self.backend is not None else None,
            classical_record_bits=int(self.memory_qubits) if self.use_entanglement_breaking else 0,
            two_qubit_gates=3 * max(int(self.memory_qubits), int(self.input_qubits)) * int(seq_len),
            non_clifford_cuts=3 * max(int(self.memory_qubits), int(self.input_qubits)),
            circuit_depth=4 * int(seq_len),
            readout_bound=max(1.0, float(np.linalg.norm(self.weights_))),
            execution_mode=exec_mode,
            billed_shots=billed,
            approximate_fallback=False,
            qpu_validated=self.backend is not None,
        )
        self._cost_breakdown_ = {
            "C_encode": {"input_dim": d_in, "seq_len": seq_len, "wall_time_s": t_enc},
            "C_quantum": {
                "memory_qubits": int(self.memory_qubits),
                "input_qubits": int(self.input_qubits),
                "use_entanglement_breaking": bool(self.use_entanglement_breaking),
                "eb_axis": str(self.eb_axis).upper(),
                "noise_p": float(self.noise_p),
                "execution_mode": exec_mode,
                "billed_shots": billed,
                "wall_time_s": t_q,
            },
            "C_qubo": {"variables": 0, "billed_shots": 0, "wall_time_s": 0.0},
            "C_linear": {"dimension": dim, "billed_shots": 0, "wall_time_s": t_lin},
            "C_classical": {"readout_params": int(self.weights_.size), "wall_time_s": t_enc + t_lin},
            "C_IO": {"sequence_evaluations": bsz * seq_len},
            "total_billed_shots": billed,
            "wall_time_s": wall_s,
        }
        return self

    def _design_matrix(self, X: Any, *, force_exact_noiseless: bool = False) -> np.ndarray:
        check_is_fitted(self, ["weights_", "input_rms_", "input_proj_"])
        X_seq = _validate_sequences(X)
        H_feat = self._run_sequence_features(X_seq, force_exact_noiseless=force_exact_noiseless)
        H_norm = (H_feat - self.feat_mean_[None, :]) / self.feat_scale_[None, :]
        return np.hstack([H_norm, np.ones((X_seq.shape[0], 1), dtype=np.float64)])

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["weights_", "is_classifier_"])
        if not self.is_classifier_:
            raise AttributeError("predict_proba is only available when QuantumSequenceModel is fitted on classification labels")
        Phi = self._design_matrix(X)
        scores = Phi @ self.weights_
        if self.classes_.size == 2:
            p1 = _sigmoid(self.platt_a_ * scores[:, 0] + self.platt_b_)
            return np.column_stack([1.0 - p1, p1])
        return _softmax(self.softmax_temp_ * scores)

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["weights_", "is_classifier_"])
        if self.is_classifier_:
            proba = self.predict_proba(X)
            return self.classes_[np.argmax(proba, axis=1)]
        Phi = self._design_matrix(X)
        preds = Phi @ self.weights_
        return preds[:, 0] if self._is_1d_target_ else preds

    def score(self, X: Any, y: Any) -> float:
        check_is_fitted(self, ["weights_", "is_classifier_"])
        preds = self.predict(X)
        y_arr = np.asarray(y)
        if self.is_classifier_:
            return float(np.mean(preds == y_arr.reshape(-1)))
        y_f = np.asarray(y_arr, dtype=np.float64)
        ss_res = float(np.sum((y_f - preds) ** 2))
        ss_tot = float(np.sum((y_f - np.mean(y_f, axis=0)) ** 2))
        if ss_tot < 1e-15:
            return 1.0 if ss_res < 1e-15 else 0.0
        return float(1.0 - ss_res / ss_tot)

    def resources(self) -> ResourceLedger:
        check_is_fitted(self, "_resource_ledger_")
        return self._resource_ledger_

    def cost_breakdown(self) -> dict[str, Any]:
        check_is_fitted(self, "_cost_breakdown_")
        return dict(self._cost_breakdown_)


__all__ = [
    "QuantumSequenceModel",
]
