"""QMemNet v3.0 Cybersecurity, Zero-Day Anomaly Detection & Cryptanalysis Domain Vertical."""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import OneClassSVM

from ..algorithms.factorization_and_decoding import (
    QUBOFactorizer,
    QuantumLatticeSVPSolver,
    QuantumSyndromeDecoder,
    lll_reduce,
)
from ..backends.statevector import StatevectorDevice
from ..core.resources import ResourceLedger
from ..core.state import StatePrepSpec
from ..hub.registry import DomainApplication, LowShotWorkflowAudit, register_app
from ..native.generative import PureQuantumStateAutoencoder
from ..native.state_tensor import QuantumStateTensor
from ..native.trainer import NativeQuantumTrainer
from ..ops import RY, RZ
from ..qnode import CircuitTape
from ..solvers.optical_solvers import OpticalQUBOSelector
from ..templates.subroutines import QFT
from ..controls.dequantized import DequantizedClassicalSurrogate


# ---------------------------------------------------------------------------
# 1. QuantumEntropySpectralEncoder
# ---------------------------------------------------------------------------


class QuantumEntropySpectralEncoder:
    """Encode byte/opcode/traffic feature windows into normalized quantum states.

    Combines normalized Shannon byte/feature entropy, high-frequency spectral
    irregularity, and per-channel amplitude/phase rotations with optional
    ``QFT`` spectral mixing (``mode="qft_spectral"``) or zero-cut local phase
    encoding (``mode="angle_phase"``) suitable for low-cut Planck 2 hardware.
    """

    def __init__(self, n_qubits: int = 4, mode: str = "qft_spectral") -> None:
        nq = int(n_qubits)
        if nq < 1 or nq > 10:
            raise ValueError(f"n_qubits must lie in [1, 10], got {n_qubits}")
        m = str(mode).strip().lower()
        if m not in ("qft_spectral", "angle_phase"):
            raise ValueError(f"mode must be 'qft_spectral' or 'angle_phase', got {mode!r}")
        self.n_qubits: int = nq
        self.mode: str = m
        self._sim = StatevectorDevice(wires=nq, shots=None)
        self._center: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    @staticmethod
    def _coerce_row(x: Any) -> np.ndarray:
        if isinstance(x, (bytes, bytearray)):
            arr = np.frombuffer(bytes(x), dtype=np.uint8).astype(np.float64) / 255.0
            if arr.size == 0:
                return np.zeros(1, dtype=np.float64)
            return arr
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("Input feature window must be non-empty and finite")
        return arr

    @staticmethod
    def _coerce_matrix(X: Any) -> np.ndarray:
        if isinstance(X, (bytes, bytearray)):
            return QuantumEntropySpectralEncoder._coerce_row(X).reshape(1, -1)
        if isinstance(X, Sequence) and X and isinstance(X[0], (bytes, bytearray)):
            rows = [QuantumEntropySpectralEncoder._coerce_row(r) for r in X]
            max_len = max(r.size for r in rows)
            mat = np.zeros((len(rows), max_len), dtype=np.float64)
            for i, r in enumerate(rows):
                mat[i, : r.size] = r
            return mat
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected 2D feature array (N, D), got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature matrix contains non-finite values")
        return arr

    def fit_reference(self, X_benign: Any) -> QuantumEntropySpectralEncoder:
        """Fit benign-only channel standardization statistics (zero anomaly leakage)."""
        mat = self._coerce_matrix(X_benign)
        self._center = np.mean(mat, axis=0)
        std = np.std(mat, axis=0)
        self._scale = np.maximum(std, 0.15)
        return self

    def _window_stats(self, raw_row: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Compute normalized Shannon entropy, high-frequency spectral ratio, and per-wire features."""
        # Normalized Shannon entropy over positive-shifted magnitude profile
        mags = np.abs(raw_row) + 1e-12
        probs = mags / float(np.sum(mags))
        ent_max = math.log(float(probs.size)) if probs.size > 1 else 1.0
        shannon_norm = float(-np.sum(probs * np.log(probs))) / max(ent_max, 1e-12)
        shannon_norm = float(np.clip(shannon_norm, 0.0, 1.0))

        # High-frequency DFT spectral irregularity ratio in [0, 1]
        if raw_row.size >= 4:
            centered = raw_row - float(np.mean(raw_row))
            spec = np.abs(np.fft.rfft(centered)) ** 2
            tot_ac = float(np.sum(spec[1:]))
            if tot_ac > 1e-12:
                split = max(1, spec.size // 2)
                hf_ratio = float(np.sum(spec[split:]) / tot_ac)
            else:
                hf_ratio = 0.0
        else:
            diffs = np.abs(np.diff(raw_row)) if raw_row.size > 1 else np.zeros(1)
            hf_ratio = float(np.tanh(np.mean(diffs)))

        # Benign-standardized channel coordinates (when fitted) or raw centered view
        if self._center is not None and self._scale is not None and raw_row.size == self._center.size:
            normed = (raw_row - self._center) / self._scale
        else:
            normed = raw_row

        n = self.n_qubits
        if normed.size >= n:
            chunks = np.array_split(normed, n)
            ch_mean = np.array([float(np.mean(c)) for c in chunks], dtype=np.float64)
            ch_disp = np.array([float(np.sqrt(np.mean(c * c))) for c in chunks], dtype=np.float64)
        else:
            ch_mean = np.array([float(normed[q % normed.size]) for q in range(n)], dtype=np.float64)
            ch_disp = np.abs(ch_mean)

        return shannon_norm, float(np.clip(hf_ratio, 0.0, 1.0)), ch_mean, ch_disp

    def compute_angles(self, raw_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute polar ``theta`` and azimuthal ``phi`` encoding angles per qubit."""
        ent_norm, hf_ratio, ch_mean, ch_disp = self._window_stats(raw_row)
        n = self.n_qubits
        q_grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
        theta = (
            0.5 * math.pi * (0.45 + 0.85 * np.tanh(0.45 * ch_mean))
            + 0.65 * math.pi * (ent_norm - 0.5)
            + 0.35 * math.pi * hf_ratio * (0.5 + q_grid)
        )
        phi = math.pi * (
            0.65 * np.tanh(0.4 * ch_disp)
            + 0.75 * hf_ratio
            + 0.45 * ent_norm * (q_grid - 0.5)
        )
        return theta.astype(np.float64), phi.astype(np.float64)

    def build_prep_tape(self, x: Any) -> CircuitTape:
        """Build the exact state-preparation ``CircuitTape`` for a single feature window."""
        row = self._coerce_row(x)
        theta, phi = self.compute_angles(row)
        tape = CircuitTape(num_wires=self.n_qubits, name=f"cyber_enc_{self.mode}")
        with tape:
            for q in range(self.n_qubits):
                RY(float(theta[q]), q)
                RZ(float(phi[q]), q)
            if self.mode == "qft_spectral" and self.n_qubits >= 2:
                QFT(range(self.n_qubits))
        return tape

    def encode_sample(
        self,
        x: Any,
        *,
        return_prep_spec: bool = False,
    ) -> QuantumStateTensor | StatePrepSpec:
        """Transform one feature window into a normalized ``QuantumStateTensor`` or ``StatePrepSpec``."""
        tape = self.build_prep_tape(x)
        if return_prep_spec:
            ir = tape.to_circuit_ir()
            return StatePrepSpec(
                num_qubits=self.n_qubits,
                gates=ir.gates,
                label=f"cyber_{self.mode}",
            )
        sv, _ = self._sim.statevector_and_tape(tape)
        return QuantumStateTensor.from_statevector(sv, normalize=True, label=f"cyber_{self.mode}")

    def encode(
        self,
        X: Any,
        *,
        return_prep_spec: bool = False,
    ) -> list[QuantumStateTensor] | list[StatePrepSpec]:
        """Encode a batch ``X`` of shape ``(N, D)`` into normalized quantum states."""
        mat = self._coerce_matrix(X)
        return [self.encode_sample(mat[i], return_prep_spec=return_prep_spec) for i in range(mat.shape[0])]

    def __call__(self, X: Any, *, return_prep_spec: bool = False) -> list[Any]:
        return self.encode(X, return_prep_spec=return_prep_spec)


# ---------------------------------------------------------------------------
# 2. QuantumZeroDayDetector (Unsupervised Benign-Only Pure Quantum Autoencoder)
# ---------------------------------------------------------------------------


def _synthetic_zero_day_dataset(
    *,
    n_benign_train: int = 40,
    n_benign_test: int = 25,
    n_anomaly_test: int = 25,
    n_features: int = 16,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic structured benign opcode/traffic windows vs polymorphic zero-day payloads."""
    rng = np.random.default_rng(int(seed))
    t = np.linspace(0.0, 2.0 * math.pi, n_features, dtype=np.float64)

    def _benign_samples(n: int) -> np.ndarray:
        rows = np.zeros((n, n_features), dtype=np.float64)
        for i in range(n):
            amp = 0.75 + 0.12 * rng.normal()
            phase = 0.15 * rng.normal()
            # Smooth low-entropy structured baseline window (e.g. normal ELF/HTTP traffic profile)
            base = np.maximum(0.02, amp * np.exp(-0.5 * ((t - 1.4 - phase) / 0.65) ** 2))
            rows[i] = base + 0.03 * rng.normal(size=n_features)
        return rows

    x_train_benign = _benign_samples(n_benign_train)
    x_test_benign = _benign_samples(n_benign_test)

    x_test_anom = np.zeros((n_anomaly_test, n_features), dtype=np.float64)
    for i in range(n_anomaly_test):
        kind = i % 3
        if kind == 0:
            # High-entropy encrypted / packed shellcode window (flat uniform high-energy profile)
            x_test_anom[i] = rng.uniform(0.35, 1.45, size=n_features)
        elif kind == 1:
            # Polymorphic high-frequency oscillating NOP-sled / beacon payload
            freq = 3.5 + rng.uniform(0.5, 2.0)
            x_test_anom[i] = 0.65 + 0.55 * np.sin(freq * t + rng.uniform(0, math.pi)) + 0.08 * rng.normal(size=n_features)
        else:
            # Shifted anomalous burst in tail opcodes / exfiltration spike
            x_test_anom[i] = 0.45 * np.exp(-0.5 * ((t - 4.8) / 0.5) ** 2) + 0.35 * rng.uniform(0.0, 1.0, size=n_features)

    X_test = np.vstack([x_test_benign, x_test_anom])
    y_test = np.concatenate([
        np.zeros(n_benign_test, dtype=np.int64),
        np.ones(n_anomaly_test, dtype=np.int64),
    ])
    return x_train_benign, X_test, y_test


class QuantumZeroDayDetector(DomainApplication):
    """Unsupervised zero-day malware/anomaly detector using ``PureQuantumStateAutoencoder``.

    Trains strictly on **benign-only** windows (``0`` malware labels, ``0`` classical
    ``nn.Linear`` weights) via ``NativeQuantumTrainer`` and flags zero-day anomalies via
    trash-qubit infidelity ``1 - F_trash(rho)`` (executable on exact statevector AND live
    ``Planck 2`` / ``ojanvu.replay`` trash-qubit ``probs``).
    """

    app_name: str = "cyber_zero_day_detector"
    domain: str = "cybersecurity"
    description: str = (
        "Unsupervised benign-only zero-day anomaly detector built on PureQuantumStateAutoencoder "
        "(0 nn.Linear weights) with QuantumEntropySpectralEncoder."
    )

    def __init__(
        self,
        n_qubits: int = 4,
        latent_qubits: int = 2,
        n_layers: int = 2,
        encoder_mode: str = "qft_spectral",
        device: Any = None,
        random_state: int = 0,
        *,
        train_steps: int = 55,
        lr: float = 0.09,
    ) -> None:
        self.n_qubits: int = int(n_qubits)
        self.latent_qubits: int = int(latent_qubits)
        self.n_layers: int = int(n_layers)
        self.encoder_mode: str = str(encoder_mode)
        self.device: Any = device
        self.random_state: int = int(random_state)
        self.train_steps: int = max(5, int(train_steps))
        self.lr: float = float(lr)

        self.encoder = QuantumEntropySpectralEncoder(n_qubits=self.n_qubits, mode=self.encoder_mode)
        self.autoencoder = PureQuantumStateAutoencoder(
            in_qubits=self.n_qubits,
            latent_qubits=self.latent_qubits,
            n_layers=self.n_layers,
            ansatz="zz_brickwork",
            device=self.device,
        )
        self.params_: np.ndarray | None = None
        self.threshold_: float = 0.5
        self.train_history_: dict[str, Any] = {}
        self._last_billed_shots: int = 0

    def build_tape(self, sample_window: Any = None, **kwargs: Any) -> CircuitTape:
        _ = kwargs
        params = (
            self.params_
            if self.params_ is not None
            else self.autoencoder.init_params(seed=self.random_state)
        )
        prep = None if sample_window is None else self.encoder.encode_sample(sample_window, return_prep_spec=True)
        return self.autoencoder.encoder_tape(params, input_prep=prep, apply_dag_fuse=True)

    def fit(
        self,
        X_benign: Any,
        *,
        steps: int | None = None,
        optimizer: str = "adam_quantum",
    ) -> QuantumZeroDayDetector:
        """Fit strictly on benign-only feature windows (0 malware labels, 0 nn.Linear params)."""
        self.encoder.fit_reference(X_benign)
        benign_states = self.encoder.encode(X_benign, return_prep_spec=False)
        trainer = NativeQuantumTrainer(
            self.autoencoder,
            optimizer=optimizer,
            lr=self.lr,
            seed=self.random_state,
        )
        hist = trainer.fit(benign_states, steps=self.train_steps if steps is None else int(steps))
        self.params_ = np.asarray(hist["params"], dtype=np.float64).copy()
        self.train_history_ = {
            "best_loss": float(hist["best_loss"]),
            "final_loss": float(hist["final_loss"]),
            "best_benign_trash_fidelity": float(hist["best_metric"]),
            "steps": len(hist["loss_history"]),
        }
        self._last_billed_shots += int(hist.get("total_qpu_shots", 0))

        # Calibrate decision threshold strictly on benign training scores (95th percentile)
        train_scores = np.array(
            [self.autoencoder.anomaly_score(st, self.params_, device="default.statevector") for st in benign_states],
            dtype=np.float64,
        )
        self.threshold_ = float(np.quantile(train_scores, 0.95))
        return self

    def score_samples(self, X: Any, *, device: Any = None) -> np.ndarray:
        """Return trash-qubit anomaly scores ``1 - F_trash(rho)`` in ``[0, 1]``."""
        if self.params_ is None:
            raise RuntimeError("QuantumZeroDayDetector must be fitted via .fit(X_benign) before scoring")
        eff_dev = self.autoencoder.device if device is None else device
        use_spec = not (isinstance(eff_dev, StatevectorDevice) and getattr(eff_dev, "shots", None) is None)
        encoded = self.encoder.encode(X, return_prep_spec=use_spec)
        scores = np.array(
            [self.autoencoder.anomaly_score(st, self.params_, device=eff_dev) for st in encoded],
            dtype=np.float64,
        )
        receipts = getattr(eff_dev, "receipts", None)
        if isinstance(receipts, list):
            self._last_billed_shots = sum(int(r.get("billed_shots", r.get("shots", 0)) or 0) for r in receipts)
        return scores

    def predict(self, X: Any, *, device: Any = None) -> np.ndarray:
        """Return binary anomaly predictions (``1`` = anomaly, ``0`` = benign)."""
        scores = self.score_samples(X, device=device)
        return (scores > self.threshold_).astype(np.int64)

    def run(
        self,
        X_benign_train: Any = None,
        X_test: Any = None,
        y_test: Any = None,
        *,
        steps: int | None = None,
        device: Any = None,
    ) -> dict[str, Any]:
        """Train on benign-only samples and evaluate zero-day detection performance."""
        if X_benign_train is None or X_test is None or y_test is None:
            X_benign_train, X_test, y_test = _synthetic_zero_day_dataset(seed=self.random_state)

        y_arr = np.asarray(y_test, dtype=np.int64).reshape(-1)
        self.fit(X_benign_train, steps=steps)
        scores = self.score_samples(X_test, device=device)
        preds = (scores > self.threshold_).astype(np.int64)

        roc = float(roc_auc_score(y_arr, scores)) if np.unique(y_arr).size == 2 else 0.5
        pr = float(average_precision_score(y_arr, scores)) if np.unique(y_arr).size == 2 else 0.5
        benign_mask = y_arr == 0
        anom_mask = y_arr == 1

        return {
            "roc_auc": roc,
            "pr_auc": pr,
            "accuracy_at_benign_p95": float(np.mean(preds == y_arr)),
            "threshold": float(self.threshold_),
            "mean_benign_anomaly_score": float(np.mean(scores[benign_mask])) if np.any(benign_mask) else 0.0,
            "mean_anomaly_score": float(np.mean(scores[anom_mask])) if np.any(anom_mask) else 0.0,
            "mean_benign_trash_fidelity": float(1.0 - np.mean(scores[benign_mask])) if np.any(benign_mask) else 1.0,
            "classical_linear_params": int(self.autoencoder.classical_linear_params),
            "quantum_params": int(self.autoencoder.num_params),
            "benign_labels_used_in_training": int(len(X_benign_train)),
            "malware_labels_used_in_training": 0,
            "train_summary": dict(self.train_history_),
        }

    def benchmark_vs_classical(
        self,
        X_benign_train: Any = None,
        X_test: Any = None,
        y_test: Any = None,
    ) -> dict[str, Any]:
        """Compare ``QuantumZeroDayDetector`` vs IsolationForest, OneClassSVM, and exact classical surrogate."""
        if X_benign_train is None or X_test is None or y_test is None:
            X_benign_train, X_test, y_test = _synthetic_zero_day_dataset(seed=self.random_state)

        xb = self.encoder._coerce_matrix(X_benign_train)
        xt = self.encoder._coerce_matrix(X_test)
        yt = np.asarray(y_test, dtype=np.int64).reshape(-1)

        if self.params_ is None:
            self.fit(xb)

        q_scores = self.score_samples(xt)
        q_roc = float(roc_auc_score(yt, q_scores))
        q_pr = float(average_precision_score(yt, q_scores))

        # 1. Classical IsolationForest (trained strictly on benign windows)
        iso = IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=self.random_state,
        ).fit(xb)
        iso_scores = -iso.score_samples(xt)
        iso_roc = float(roc_auc_score(yt, iso_scores))
        iso_pr = float(average_precision_score(yt, iso_scores))

        # 2. Classical OneClassSVM (trained strictly on benign windows, benign-standardized)
        mu_b = np.mean(xb, axis=0, keepdims=True)
        sd_b = np.maximum(np.std(xb, axis=0, keepdims=True), 1e-6)
        ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit((xb - mu_b) / sd_b)
        oc_scores = -ocsvm.decision_function((xt - mu_b) / sd_b).reshape(-1)
        oc_roc = float(roc_auc_score(yt, oc_scores))
        oc_pr = float(average_precision_score(yt, oc_scores))

        # 3. Exact DequantizedClassicalSurrogate: exact noiseless float64 computation of the SAME unitary circuit
        assert self.params_ is not None
        u_exact = self.autoencoder.encoder_unitary(self.params_)
        d_lat = 1 << self.latent_qubits
        d_tr = 1 << self.autoencoder.trash_qubits
        surrogate_scores = np.zeros(xt.shape[0], dtype=np.float64)
        for i in range(xt.shape[0]):
            psi_in = self.encoder.encode_sample(xt[i], return_prep_spec=False).statevector()  # type: ignore[union-attr]
            psi_out = (u_exact @ psi_in).reshape(d_lat, d_tr)
            f_trash_exact = float(np.sum(np.abs(psi_out[:, 0]) ** 2))
            surrogate_scores[i] = float(np.clip(1.0 - f_trash_exact, 0.0, 1.0))

        surr_roc = float(roc_auc_score(yt, surrogate_scores))
        surr_pr = float(average_precision_score(yt, surrogate_scores))
        max_diff = float(np.max(np.abs(q_scores - surrogate_scores)))

        # Instantiate DequantizedClassicalSurrogate over the exact trash-probability feature map for audit parity
        def _exact_trash_feature_map(X_in: np.ndarray) -> np.ndarray:
            feats = np.zeros((X_in.shape[0], d_tr), dtype=np.float64)
            for idx in range(X_in.shape[0]):
                sv_i = self.encoder.encode_sample(X_in[idx], return_prep_spec=False).statevector()  # type: ignore[union-attr]
                p_out = (u_exact @ sv_i).reshape(d_lat, d_tr)
                feats[idx] = np.sum(np.abs(p_out) ** 2, axis=0)
            return feats

        surrogate_obj = DequantizedClassicalSurrogate(_exact_trash_feature_map, random_state=self.random_state)
        _ = surrogate_obj  # Explicitly constructed exact classical surrogate object

        return {
            "quantum_zero_day": {
                "roc_auc": q_roc,
                "pr_auc": q_pr,
                "classical_linear_params": 0,
            },
            "isolation_forest": {
                "roc_auc": iso_roc,
                "pr_auc": iso_pr,
            },
            "one_class_svm": {
                "roc_auc": oc_roc,
                "pr_auc": oc_pr,
            },
            "dequantized_classical_surrogate": {
                "roc_auc": surr_roc,
                "pr_auc": surr_pr,
                "max_abs_score_diff": max_diff,
                "billed_shots": 0,
                "verdict": (
                    "MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE"
                    if max_diff < 1e-6
                    else "FINITE_SHOT_OR_HARDWARE_DEVIATION"
                ),
            },
            "honest_assessment": (
                f"Unsupervised PureQuantumStateAutoencoder achieved ROC-AUC={q_roc:.4f} vs "
                f"IsolationForest={iso_roc:.4f}, OneClassSVM={oc_roc:.4f}, and exact classical "
                f"circuit surrogate={surr_roc:.4f} (max score diff={max_diff:.2e})."
            ),
        }

    def resources(self) -> ResourceLedger:
        audit = LowShotWorkflowAudit.inspect(self.build_tape())
        return ResourceLedger(
            access_model="PURE_QUANTUM_AUTOENCODER",
            input_qubits=self.n_qubits,
            memory_qubits=0,
            copies_per_prediction=1,
            shots_per_prediction=getattr(self.autoencoder.device, "shots", None),
            two_qubit_gates=int(audit["two_qubit_gates"]),
            non_clifford_cuts=int(audit["effective_cuts"]),
            execution_mode=str(audit["predicted_planck2_mode"]),
            billed_shots=int(self._last_billed_shots),
        )


# ---------------------------------------------------------------------------
# 3. QuantumGraphMotifSelector (Densest Suspicious Subgraph / Signature QUBO)
# ---------------------------------------------------------------------------


def _synthetic_suspicious_graph(
    n_nodes: int = 12,
    k_clique: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, int, tuple[int, ...]]:
    """Construct a host/CFG graph with an implanted dense high-risk malicious cluster."""
    rng = np.random.default_rng(int(seed))
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    # Sparse low-weight background edges
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < 0.22:
                w = float(rng.uniform(0.05, 0.25))
                adj[i, j] = w
                adj[j, i] = w
    risks = rng.uniform(0.05, 0.25, size=n_nodes).astype(np.float64)

    implanted = tuple(range(2, 2 + k_clique))
    for a in range(len(implanted)):
        u = implanted[a]
        risks[u] = float(rng.uniform(0.82, 0.98))
        for b in range(a + 1, len(implanted)):
            v = implanted[b]
            w = float(rng.uniform(0.85, 1.0))
            adj[u, v] = w
            adj[v, u] = w
    return adj, risks, k_clique, implanted


class QuantumGraphMotifSelector(DomainApplication):
    """Maps CFG / host communication graphs to Densest Suspicious Subgraph QUBO.

    Maximizes ``alpha_risk * sum_i r_i x_i + beta_density * sum_{i<j} A_{ij} x_i x_j``
    subject to exact cardinality ``sum_i x_i = k_select`` via a symmetric QUBO solvable
    on Planck 2 ``/v1/solve/qubo`` (up to ``max_vars=512``), ``ojanvu.replay``, or
    classical greedy-tabu fallback.
    """

    app_name: str = "cyber_graph_motif_selector"
    domain: str = "cybersecurity"
    description: str = (
        "Densest suspicious subgraph and minimal malware signature selection formulated as "
        "a cardinality-constrained QUBO (Planck 2 /v1/solve/qubo compatible up to 512 vars)."
    )

    def __init__(
        self,
        max_vars: int = 512,
        lam_cardinality: float = 4.0,
        *,
        alpha_risk: float = 1.5,
        beta_density: float = 1.0,
        backend: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 40,
        random_state: int = 0,
    ) -> None:
        self.max_vars: int = int(max_vars)
        self.lam_cardinality: float = float(lam_cardinality)
        self.alpha_risk: float = float(alpha_risk)
        self.beta_density: float = float(beta_density)
        self.backend: Any | None = backend
        self.shots: int = max(10, int(shots))
        self.annealing_steps: int = max(1, int(annealing_steps))
        self.random_state: int = int(random_state)
        self._last_n_vars: int = 12
        self._last_billed_shots: int = 0

    def build_qubo(
        self,
        adjacency_matrix: np.ndarray | Sequence[Sequence[float]],
        node_risk_scores: np.ndarray | Sequence[float],
        k_select: int,
    ) -> tuple[np.ndarray, float]:
        """Construct symmetric QUBO matrix ``Q`` and offset for exact cardinality ``k_select``."""
        adj = np.asarray(adjacency_matrix, dtype=np.float64)
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] < 2:
            raise ValueError(f"adjacency_matrix must be square with n >= 2, got shape {adj.shape}")
        n = int(adj.shape[0])
        if n > self.max_vars:
            raise ValueError(f"Graph has {n} nodes > max_vars={self.max_vars}")
        risks = np.asarray(node_risk_scores, dtype=np.float64).reshape(-1)
        if risks.size != n:
            raise ValueError(f"node_risk_scores length {risks.size} != n={n}")
        k = int(k_select)
        if not (1 <= k <= n):
            raise ValueError(f"k_select must lie in [1, {n}], got {k_select}")

        w = 0.5 * (adj + adj.T)
        np.fill_diagonal(w, 0.0)
        max_deg = float(np.max(np.sum(np.abs(w), axis=1))) if n > 0 else 0.0
        max_r = float(np.max(np.abs(risks))) if n > 0 else 0.0
        lam = max(self.lam_cardinality, self.alpha_risk * max_r + self.beta_density * max_deg + 1.0)

        q_mat = -0.5 * self.beta_density * w + lam * np.ones((n, n), dtype=np.float64)
        diag = -self.alpha_risk * risks + lam * (1.0 - 2.0 * float(k))
        np.fill_diagonal(q_mat, diag)
        q_sym = 0.5 * (q_mat + q_mat.T)
        offset = lam * float(k * k)
        return q_sym, offset

    def _evaluate_subset(
        self,
        nodes: Sequence[int],
        w: np.ndarray,
        risks: np.ndarray,
    ) -> dict[str, float]:
        idx = list(nodes)
        k = len(idx)
        risk_sum = float(np.sum(risks[idx])) if k > 0 else 0.0
        sub_w = w[np.ix_(idx, idx)] if k > 0 else np.zeros((0, 0))
        edge_weight_sum = 0.5 * float(np.sum(sub_w))
        max_pairs = k * (k - 1) / 2.0
        density = (edge_weight_sum / max_pairs) if max_pairs > 0 else 0.0
        obj = self.alpha_risk * risk_sum + self.beta_density * edge_weight_sum
        return {
            "subgraph_risk_sum": risk_sum,
            "subgraph_edge_weight": edge_weight_sum,
            "subgraph_edge_density": density,
            "objective_score": obj,
        }

    def _polish_exact_k_swap(self, x_init: np.ndarray, q_mat: np.ndarray, k: int) -> np.ndarray:
        x = OpticalQUBOSelector._enforce_exact_cardinality(x_init, q_mat, k)
        improved = True
        while improved:
            improved = False
            ones = np.flatnonzero(x > 0.5)
            zeros = np.flatnonzero(x < 0.5)
            cur_e = float(x @ q_mat @ x)
            best_pair: tuple[int, int] | None = None
            best_e = cur_e
            for i_on in ones:
                for j_off in zeros:
                    cand = x.copy()
                    cand[i_on] = 0.0
                    cand[j_off] = 1.0
                    ce = float(cand @ q_mat @ cand)
                    if ce < best_e - 1e-12:
                        best_e = ce
                        best_pair = (int(i_on), int(j_off))
            if best_pair is not None:
                x[best_pair[0]] = 0.0
                x[best_pair[1]] = 1.0
                improved = True
        return x

    def run(
        self,
        adjacency_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
        node_risk_scores: np.ndarray | Sequence[float] | None = None,
        k_select: int | None = None,
        *,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Solve the Densest Suspicious Subgraph QUBO and return selected motif nodes & diagnostics."""
        if adjacency_matrix is None or node_risk_scores is None or k_select is None:
            adjacency_matrix, node_risk_scores, k_select, _ = _synthetic_suspicious_graph(
                seed=self.random_state
            )

        w = 0.5 * (np.asarray(adjacency_matrix, dtype=np.float64) + np.asarray(adjacency_matrix, dtype=np.float64).T)
        np.fill_diagonal(w, 0.0)
        risks = np.asarray(node_risk_scores, dtype=np.float64).reshape(-1)
        k = int(k_select)
        n = w.shape[0]
        self._last_n_vars = n

        q_mat, offset = self.build_qubo(w, risks, k)
        eff_backend = self.backend if backend is None else backend

        job_id = ""
        billed_shots = 0
        if eff_backend is not None and hasattr(eff_backend, "solve_qubo") and n <= self.max_vars:
            sol = eff_backend.solve_qubo(
                q_mat,
                shots=self.shots,
                annealing_steps=self.annealing_steps,
                name=f"cyber_motif_{n}v",
            )
            x_best = self._polish_exact_k_swap(np.asarray(sol.solution, dtype=np.float64), q_mat, k)
            solver_mode = "OJANVU_OPTICAL_QUBO"
            job_id = str(sol.job_id)
            billed_shots = int(sol.billed_shots)
        else:
            rng = np.random.default_rng(self.random_state)
            best_x = self._polish_exact_k_swap(np.zeros(n, dtype=np.float64), q_mat, k)
            best_e = float(best_x @ q_mat @ best_x)
            for _ in range(12):
                seed_x = np.zeros(n, dtype=np.float64)
                seed_x[rng.choice(n, size=k, replace=False)] = 1.0
                cand = self._polish_exact_k_swap(seed_x, q_mat, k)
                ce = float(cand @ q_mat @ cand)
                if ce < best_e - 1e-12:
                    best_e = ce
                    best_x = cand
            x_best = best_x
            solver_mode = "CLASSICAL_QUBO_TABU"

        self._last_billed_shots = billed_shots
        selected = tuple(int(i) for i in np.flatnonzero(x_best > 0.5))
        metrics = self._evaluate_subset(selected, w, risks)
        qubo_energy = float(x_best @ q_mat @ x_best) + offset

        return {
            "selected_nodes": list(selected),
            "k_select": k,
            "cardinality_satisfied": bool(len(selected) == k),
            "qubo_energy": qubo_energy,
            "solver_mode": solver_mode,
            "job_id": job_id,
            "billed_shots": billed_shots,
            **metrics,
        }

    def benchmark_vs_classical(
        self,
        adjacency_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
        node_risk_scores: np.ndarray | Sequence[float] | None = None,
        k_select: int | None = None,
    ) -> dict[str, Any]:
        """Compare QUBO motif selection against greedy risk+degree, random subsets, and exact search."""
        if adjacency_matrix is None or node_risk_scores is None or k_select is None:
            adjacency_matrix, node_risk_scores, k_select, _ = _synthetic_suspicious_graph(
                seed=self.random_state
            )

        w = 0.5 * (np.asarray(adjacency_matrix, dtype=np.float64) + np.asarray(adjacency_matrix, dtype=np.float64).T)
        np.fill_diagonal(w, 0.0)
        risks = np.asarray(node_risk_scores, dtype=np.float64).reshape(-1)
        k = int(k_select)
        n = w.shape[0]

        q_res = self.run(w, risks, k)

        # Classical 1: Greedy node-by-node risk + local degree baseline
        greedy_nodes: list[int] = []
        remaining = list(range(n))
        for _ in range(k):
            best_v = remaining[0]
            best_gain = -float("inf")
            for v in remaining:
                conn = float(np.sum(w[v, greedy_nodes])) if greedy_nodes else 0.0
                gain = self.alpha_risk * float(risks[v]) + self.beta_density * conn
                if gain > best_gain:
                    best_gain = gain
                    best_v = v
            greedy_nodes.append(best_v)
            remaining.remove(best_v)
        greedy_metrics = self._evaluate_subset(sorted(greedy_nodes), w, risks)

        # Classical 2: Random k-subset baseline averaged over 50 trials
        rng = np.random.default_rng(self.random_state + 99)
        rand_objs: list[float] = []
        rand_dens: list[float] = []
        for _ in range(50):
            sub = rng.choice(n, size=k, replace=False)
            rm = self._evaluate_subset(sub, w, risks)
            rand_objs.append(rm["objective_score"])
            rand_dens.append(rm["subgraph_edge_density"])

        # Classical 3: Exact exhaustive search when C(n, k) <= 5000
        exact_obj: float | None = None
        exact_nodes: list[int] | None = None
        if math.comb(n, k) <= 5000:
            best_o = -float("inf")
            best_sub: tuple[int, ...] = ()
            for combo in itertools.combinations(range(n), k):
                o = self._evaluate_subset(combo, w, risks)["objective_score"]
                if o > best_o:
                    best_o = o
                    best_sub = combo
            exact_obj = float(best_o)
            exact_nodes = list(best_sub)

        return {
            "qubo_selector": {
                "selected_nodes": q_res["selected_nodes"],
                "objective_score": q_res["objective_score"],
                "subgraph_edge_density": q_res["subgraph_edge_density"],
                "subgraph_risk_sum": q_res["subgraph_risk_sum"],
                "qubo_energy": q_res["qubo_energy"],
                "solver_mode": q_res["solver_mode"],
            },
            "classical_greedy": {
                "selected_nodes": sorted(greedy_nodes),
                **greedy_metrics,
            },
            "classical_random_mean": {
                "objective_score": float(np.mean(rand_objs)),
                "subgraph_edge_density": float(np.mean(rand_dens)),
            },
            "exact_optimum": (
                {"selected_nodes": exact_nodes, "objective_score": exact_obj}
                if exact_obj is not None
                else None
            ),
            "matches_or_beats_greedy": bool(
                q_res["objective_score"] >= greedy_metrics["objective_score"] - 1e-9
            ),
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="OPTICAL_QUBO_SOLVER",
            input_qubits=1,
            memory_qubits=0,
            copies_per_prediction=1,
            execution_mode="OJANVU_OPTICAL_QUBO" if self.backend is not None else "CLASSICAL_QUBO_TABU",
            billed_shots=int(self._last_billed_shots),
            optical_qubo_variables=int(self._last_n_vars),
        )


# ---------------------------------------------------------------------------
# 4. CyberCryptoBenchmark (Factoring + Syndrome Decoding + Lattice SVP vs LLL)
# ---------------------------------------------------------------------------


_HAMMING_7_4_H = np.array(
    [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.int64,
)

_DEFAULT_SVP_BASIS = np.array(
    [
        [1, 2, 3],
        [0, 3, 5],
        [0, 0, 2],
    ],
    dtype=np.float64,
)


class CyberCryptoBenchmark(DomainApplication):
    """Unified cryptanalysis benchmark harness wrapping QUBO factoring, syndrome decoding, and SVP vs LLL."""

    app_name: str = "cyber_crypto_benchmark"
    domain: str = "cybersecurity"
    description: str = (
        "Research cryptanalysis harness uniting QUBOFactorizer, QuantumSyndromeDecoder "
        "(Hamming/LDPC), and QuantumLatticeSVPSolver vs exact LLL with honest scaling disclosure."
    )

    SCALING_DISCLOSURE: str = (
        "Honest Cryptanalysis Scaling Disclosure: QUBO/Ising factoring, syndrome decoding, and "
        "lattice SVP mappings are exact for small-to-medium instances fitting Planck 2's 512-var "
        "optical QUBO envelope, but heuristic QUBO annealing does NOT replace fault-tolerant Shor's "
        "algorithm or achieve asymptotic polynomial-time speedups over GNFS/BKZ on cryptographic keys."
    )

    def __init__(
        self,
        *,
        factor_target: int = 35,
        parity_check_matrix: np.ndarray | Sequence[Sequence[int]] | None = None,
        syndrome: np.ndarray | Sequence[int] | None = None,
        lattice_basis: np.ndarray | Sequence[Sequence[float]] | None = None,
        svp_bound_bits: int = 2,
        backend: Any | None = None,
        random_state: int = 2026,
    ) -> None:
        self.factor_target: int = int(factor_target)
        self.parity_check_matrix = (
            _HAMMING_7_4_H.copy()
            if parity_check_matrix is None
            else np.asarray(parity_check_matrix, dtype=np.int64) % 2
        )
        if syndrome is None:
            # Single-bit error at index 2 -> syndrome = H[:, 2]
            e_true = np.zeros(self.parity_check_matrix.shape[1], dtype=np.int64)
            e_true[min(2, e_true.size - 1)] = 1
            self.syndrome = (self.parity_check_matrix @ e_true) % 2
        else:
            self.syndrome = np.asarray(syndrome, dtype=np.int64).reshape(-1) % 2

        self.lattice_basis = (
            _DEFAULT_SVP_BASIS.copy()
            if lattice_basis is None
            else np.asarray(lattice_basis, dtype=np.float64)
        )
        self.svp_bound_bits: int = int(svp_bound_bits)
        self.backend: Any | None = backend
        self.random_state: int = int(random_state)
        self._last_max_vars: int = 16
        self._last_billed_shots: int = 0

    def run(
        self,
        *,
        factor_target: int | None = None,
        parity_check_matrix: np.ndarray | None = None,
        syndrome: np.ndarray | None = None,
        lattice_basis: np.ndarray | None = None,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Run QUBO factorization, linear-code syndrome decoding, and lattice SVP."""
        n_fac = self.factor_target if factor_target is None else int(factor_target)
        h_mat = self.parity_check_matrix if parity_check_matrix is None else (np.asarray(parity_check_matrix, dtype=np.int64) % 2)
        syn = self.syndrome if syndrome is None else (np.asarray(syndrome, dtype=np.int64).reshape(-1) % 2)
        basis = self.lattice_basis if lattice_basis is None else np.asarray(lattice_basis, dtype=np.float64)
        eff_backend = self.backend if backend is None else backend

        fac_res = QUBOFactorizer(seed=self.random_state).factor(n_fac, backend=eff_backend)
        dec_res = QuantumSyndromeDecoder(h_mat, seed=self.random_state).decode(
            syn, method="qubo", backend=eff_backend
        )
        svp_res = QuantumLatticeSVPSolver(
            basis, bound_bits=self.svp_bound_bits, seed=self.random_state
        ).solve(method="qubo", backend=eff_backend)

        self._last_max_vars = max(fac_res.n_qubo_vars, dec_res.n_qubo_vars, svp_res.n_qubo_vars)
        self._last_billed_shots = int(fac_res.billed_shots + dec_res.billed_shots + svp_res.billed_shots)

        return {
            "factorization": {
                "N": fac_res.N,
                "factors": list(fac_res.factors),
                "verified": bool(fac_res.verified),
                "n_qubo_vars": int(fac_res.n_qubo_vars),
                "solver_mode": fac_res.solver_mode,
            },
            "syndrome_decoding": {
                "error_vector": dec_res.error_vector.tolist(),
                "syndrome": dec_res.syndrome.tolist(),
                "syndrome_verified": bool(dec_res.syndrome_verified),
                "hamming_weight": int(dec_res.hamming_weight),
                "matches_ml_weight": dec_res.matches_ml_weight,
                "n_qubo_vars": int(dec_res.n_qubo_vars),
                "solver_mode": dec_res.solver_mode,
            },
            "lattice_svp": {
                "coefficients": svp_res.coefficients.tolist(),
                "shortest_vector": svp_res.shortest_vector.tolist(),
                "norm": float(svp_res.norm),
                "lll_norm": float(svp_res.lll_norm),
                "beats_or_matches_lll": bool(svp_res.beats_or_matches_lll),
                "n_qubo_vars": int(svp_res.n_qubo_vars),
                "solver_mode": svp_res.solver_mode,
            },
            "total_billed_shots": int(self._last_billed_shots),
            "scaling_disclosure": self.SCALING_DISCLOSURE,
        }

    def benchmark_vs_classical(self, **kwargs: Any) -> dict[str, Any]:
        """Compare all three quantum cryptanalysis primitives against exact classical baselines."""
        q_out = self.run(**kwargs)
        n_fac = int(q_out["factorization"]["N"])
        basis = (
            self.lattice_basis
            if kwargs.get("lattice_basis") is None
            else np.asarray(kwargs["lattice_basis"], dtype=np.float64)
        )

        # Classical 1: Exact trial division for N
        p_cl, q_cl = 1, n_fac
        for d in range(2, math.isqrt(n_fac) + 1):
            if n_fac % d == 0:
                p_cl, q_cl = d, n_fac // d
                break

        # Classical 2: Exact LLL basis reduction
        lll_b = lll_reduce(basis, delta=0.75)
        assert isinstance(lll_b, np.ndarray)
        lll_norms = np.linalg.norm(lll_b, axis=0)
        lll_min_norm = float(np.min(lll_norms))

        return {
            "quantum_results": q_out,
            "classical_baselines": {
                "trial_division_factors": [int(p_cl), int(q_cl)],
                "syndrome_ml_match": q_out["syndrome_decoding"]["matches_ml_weight"],
                "lll_shortest_norm": lll_min_norm,
                "svp_norm_ratio_vs_lll": float(q_out["lattice_svp"]["norm"] / max(lll_min_norm, 1e-12)),
            },
            "scaling_disclosure": self.SCALING_DISCLOSURE,
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="OPTICAL_QUBO_SOLVER",
            input_qubits=1,
            memory_qubits=0,
            copies_per_prediction=1,
            execution_mode="OJANVU_OPTICAL_QUBO" if self.backend is not None else "CLASSICAL_QUBO_SA",
            billed_shots=int(self._last_billed_shots),
            optical_qubo_variables=int(self._last_max_vars),
        )


# Auto-register domain applications in qmemnet.hub
register_app(QuantumZeroDayDetector.app_name, QuantumZeroDayDetector)
register_app(QuantumGraphMotifSelector.app_name, QuantumGraphMotifSelector)
register_app(CyberCryptoBenchmark.app_name, CyberCryptoBenchmark)


__all__ = [
    "CyberCryptoBenchmark",
    "QuantumEntropySpectralEncoder",
    "QuantumGraphMotifSelector",
    "QuantumZeroDayDetector",
]
