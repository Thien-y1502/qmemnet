"""Scikit-Learn compatible Quantum Kernel Support Vector Machine (Fidelity / PQK / Stabilizer)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from ..core.resources import ResourceLedger
from ..kernels.kernels import (
    FidelityKernel,
    ProjectedQuantumKernel,
    StabilizerKernel,
    kernel_target_alignment,
    project_psd_gram,
)
from .classifiers import _validate_xy


class QuantumKernelSVM(ClassifierMixin, BaseEstimator):
    """Quantum Kernel SVM combining QMemNet quantum kernels, spectral PSD projection, and SVC.

    Supports ``kernel='fidelity'`` (``FidelityKernel``), ``kernel='projected'``
    (``ProjectedQuantumKernel``), ``kernel='stabilizer'`` (``StabilizerKernel`` at ``k_eff = 0``),
    or a pre-instantiated QMemNet kernel object.
    """

    def __init__(
        self,
        kernel: str | FidelityKernel | ProjectedQuantumKernel | StabilizerKernel = "fidelity",
        n_qubits: int = 4,
        C: float = 1.0,
        gamma: float = 1.0,
        device: Any = None,
        shots: int | None = None,
        random_state: int = 0,
    ) -> None:
        self.kernel = kernel
        self.n_qubits = n_qubits
        self.C = C
        self.gamma = gamma
        self.device = device
        self.shots = shots
        self.random_state = random_state

    def _build_kernel(self) -> FidelityKernel | ProjectedQuantumKernel | StabilizerKernel:
        if isinstance(self.kernel, (FidelityKernel, ProjectedQuantumKernel, StabilizerKernel)):
            return self.kernel
        kind = str(self.kernel).strip().lower()
        nq = int(self.n_qubits)
        if kind == "fidelity":
            return FidelityKernel(
                n_qubits=nq,
                device=self.device,
                shots=self.shots,
                use_bell_overlap=True,
                seed=int(self.random_state),
            )
        if kind in ("projected", "pqk"):
            return ProjectedQuantumKernel(
                n_qubits=nq,
                gamma=float(self.gamma),
                n_layers=1,
                device=self.device,
                seed=int(self.random_state),
            )
        if kind == "stabilizer":
            return StabilizerKernel(
                n_qubits=nq,
                depth=2,
                gamma=float(self.gamma),
                seed=int(self.random_state),
                device=self.device,
            )
        raise ValueError(f"Unsupported kernel {self.kernel!r}; expected 'fidelity', 'projected', or 'stabilizer'")

    def _fit_transform_features(self, X: np.ndarray, kernel_obj: Any) -> np.ndarray:
        self.n_features_in_ = int(X.shape[1])
        self.scaler_mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scaler_scale_ = np.where(std > 1e-12, std, 1.0)
        X_std = (X - self.scaler_mean_[None, :]) / self.scaler_scale_[None, :]

        if isinstance(kernel_obj, StabilizerKernel):
            self._use_svd_ = False
            self.svd_components_ = None
            self.svd_scale_ = None
            kernel_obj.fit(X_std)
            return X_std

        nq = int(getattr(kernel_obj, "n_qubits", self.n_qubits))
        if X_std.shape[1] > nq:
            self._use_svd_ = True
            _, _, vt = np.linalg.svd(X_std, full_matrices=False)
            k_svd = min(nq, vt.shape[0])
            self.svd_components_ = vt[:k_svd].T.copy()
            proj = X_std @ self.svd_components_
            p_std = np.std(proj, axis=0)
            self.svd_scale_ = np.where(p_std > 1e-12, p_std, 1.0)
            z = proj / self.svd_scale_[None, :]
        else:
            self._use_svd_ = False
            self.svd_components_ = None
            self.svd_scale_ = None
            z = X_std
        return (0.75 * math.pi) * np.tanh(z / 2.0)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        X_std = (X - self.scaler_mean_[None, :]) / self.scaler_scale_[None, :]
        if isinstance(self.kernel_, StabilizerKernel):
            return X_std
        if self._use_svd_ and self.svd_components_ is not None and self.svd_scale_ is not None:
            z = (X_std @ self.svd_components_) / self.svd_scale_[None, :]
        else:
            z = X_std
        return (0.75 * math.pi) * np.tanh(z / 2.0)

    def fit(self, X: Any, y: Any) -> QuantumKernelSVM:
        t0 = time.perf_counter()
        X_arr, y_raw = _validate_xy(X, y)
        assert y_raw is not None
        y_flat = y_raw.reshape(-1)
        classes = np.unique(y_flat)
        if classes.size < 2:
            raise ValueError(f"QuantumKernelSVM requires at least 2 classes, got {classes.size}")

        self.kernel_ = self._build_kernel()
        t_enc0 = time.perf_counter()
        X_enc = self._fit_transform_features(X_arr, self.kernel_)
        t_enc = time.perf_counter() - t_enc0
        self.X_train_encoded_ = X_enc

        t_k0 = time.perf_counter()
        K_raw = self.kernel_(X_enc)
        K_psd = project_psd_gram(K_raw, eps=1e-9)
        t_kern = time.perf_counter() - t_k0

        self.train_gram_ = K_psd
        self.train_kta_ = kernel_target_alignment(K_psd, y_flat, centered=True)

        t_svm0 = time.perf_counter()
        self.svc_ = SVC(
            kernel="precomputed",
            C=float(self.C),
            probability=True,
            random_state=int(self.random_state),
        )
        self.svc_.fit(K_psd, y_flat)
        t_svm = time.perf_counter() - t_svm0

        self.classes_ = self.svc_.classes_
        wall_s = time.perf_counter() - t0
        billed = int(getattr(self.kernel_, "last_billed_shots", 0))
        exec_mode = str(getattr(self.kernel_, "last_execution_mode", "EXACT_STATEVECTOR"))
        n_evals = int(getattr(self.kernel_, "last_circuit_evals", X_arr.shape[0]))
        nq = int(getattr(self.kernel_, "n_qubits", self.n_qubits))
        cuts = 0 if isinstance(self.kernel_, StabilizerKernel) else max(0, nq - 1)
        copies = 2 if (isinstance(self.kernel_, FidelityKernel) and self.shots is not None and self.kernel_.use_bell_overlap) else 1

        self._resource_ledger_ = ResourceLedger(
            access_model=f"QUANTUM_KERNEL_{type(self.kernel_).__name__.upper()}",
            input_qubits=nq,
            memory_qubits=0,
            copies_per_prediction=copies,
            shots_per_prediction=self.shots,
            two_qubit_gates=max(0, 2 * cuts),
            non_clifford_cuts=cuts,
            circuit_depth=3 + nq,
            readout_bound=1.0,
            execution_mode=exec_mode,
            billed_shots=billed,
            approximate_fallback=False,
            qpu_validated=billed > 0,
        )
        self._cost_breakdown_ = {
            "C_encode": {"input_dim": self.n_features_in_, "encoded_dim": int(X_enc.shape[1]), "wall_time_s": t_enc},
            "C_quantum": {
                "kernel_type": type(self.kernel_).__name__,
                "n_qubits": nq,
                "circuit_evals": n_evals,
                "execution_mode": exec_mode,
                "billed_shots": billed,
                "wall_time_s": t_kern,
            },
            "C_qubo": {"variables": 0, "billed_shots": 0, "wall_time_s": 0.0},
            "C_linear": {"dimension": 0, "billed_shots": 0, "wall_time_s": 0.0},
            "C_classical": {
                "gram_shape": list(K_psd.shape),
                "n_support_vectors": int(np.sum(self.svc_.n_support_)),
                "train_kta": float(self.train_kta_),
                "wall_time_s": t_svm,
            },
            "C_IO": {"circuit_evals": n_evals},
            "total_billed_shots": billed,
            "wall_time_s": wall_s,
        }
        return self

    def _test_gram(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["svc_", "kernel_", "X_train_encoded_"])
        X_arr, _ = _validate_xy(X)
        X_enc = self._transform_features(X_arr)
        return self.kernel_(X_enc, self.X_train_encoded_)

    def decision_function(self, X: Any) -> np.ndarray:
        K_test = self._test_gram(X)
        return self.svc_.decision_function(K_test)

    def predict_proba(self, X: Any) -> np.ndarray:
        K_test = self._test_gram(X)
        return self.svc_.predict_proba(K_test)

    def predict(self, X: Any) -> np.ndarray:
        K_test = self._test_gram(X)
        return self.svc_.predict(K_test)

    def resources(self) -> ResourceLedger:
        check_is_fitted(self, "_resource_ledger_")
        return self._resource_ledger_

    def cost_breakdown(self) -> dict[str, Any]:
        check_is_fitted(self, "_cost_breakdown_")
        return dict(self._cost_breakdown_)


__all__ = [
    "QuantumKernelSVM",
]
