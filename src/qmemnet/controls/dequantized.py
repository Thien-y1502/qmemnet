"""Built-in Scientific Falsification Control: Exact Dequantized Classical Surrogate."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ..ai.classifiers import (
    QuantumClassifier,
    QuantumRegressor,
    _fit_platt_binary,
    _fit_softmax_temperature,
    _sigmoid,
    _softmax,
    _validate_xy,
)
from ..ai.kernel_svm import QuantumKernelSVM
from ..ai.qboost import QBoostClassifier
from ..ai.sequence import QuantumSequenceModel
from ..core.resources import ResourceLedger


class DequantizedClassicalSurrogate(BaseEstimator):
    """Exact noiseless classical surrogate for scientific falsification of QMemNet models.

    Matches the exact mathematical feature map of any low-magic (``k_eff <= 5``), pure-Clifford
    (``k_eff = 0``), or exact-statevector QMemNet model (or custom callable ``feature_map(X)``)
    in pure IEEE-754 float64 with **0 QPU shots** and **0 hardware noise**.

    Use ``.compare_against(quantum_model, X_test, y_test)`` to compute the exact accuracy/MSE
    delta, 95% paired bootstrap confidence interval, and an explicit falsification verdict:
    - ``'MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE'``: paired 95% CI includes 0.
    - ``'HARDWARE_NOISE_GAP'``: quantum model significantly underperforms its noiseless classical surrogate.
    - ``'EXCEEDS_SURROGATE_CHECK_CONFOUNDER'``: quantum model appears to beat its own exact noiseless
      mathematical map (audit for regularization noise, leakage, or hyperparameter mismatch).
    """

    def __init__(
        self,
        model_or_feature_map: Any,
        ridge_alpha: float = 1e-2,
        random_state: int = 0,
    ) -> None:
        self.model_or_feature_map = model_or_feature_map
        self.ridge_alpha = ridge_alpha
        self.random_state = random_state

    def _build_noiseless_surrogate(self) -> Any | None:
        obj = self.model_or_feature_map
        if isinstance(obj, QuantumClassifier):
            return QuantumClassifier(
                n_qubits=int(obj.n_qubits),
                memory_qubits=int(obj.memory_qubits),
                n_features=int(obj.n_features),
                ridge_alpha=float(obj.ridge_alpha),
                use_stabilizer_cortex=bool(obj.use_stabilizer_cortex),
                use_qubo_selection=bool(obj.use_qubo_selection),
                use_optical_linear=False,
                backend=None,
                shots=int(obj.shots),
                random_state=int(obj.random_state),
            )
        if isinstance(obj, QuantumRegressor):
            return QuantumRegressor(
                n_qubits=int(obj.n_qubits),
                memory_qubits=int(obj.memory_qubits),
                n_features=int(obj.n_features),
                ridge_alpha=float(obj.ridge_alpha),
                use_stabilizer_cortex=bool(obj.use_stabilizer_cortex),
                use_qubo_selection=bool(obj.use_qubo_selection),
                use_optical_linear=False,
                backend=None,
                shots=int(obj.shots),
                random_state=int(obj.random_state),
            )
        if isinstance(obj, QuantumKernelSVM):
            k_spec = obj.kernel
            if not isinstance(k_spec, str):
                name = type(k_spec).__name__.lower()
                if "projected" in name:
                    k_spec = "projected"
                elif "stabilizer" in name:
                    k_spec = "stabilizer"
                else:
                    k_spec = "fidelity"
            return QuantumKernelSVM(
                kernel=k_spec,
                n_qubits=int(obj.n_qubits),
                C=float(obj.C),
                gamma=float(obj.gamma),
                device=None,
                shots=None,
                random_state=int(obj.random_state),
            )
        if isinstance(obj, QuantumSequenceModel):
            return QuantumSequenceModel(
                memory_qubits=int(obj.memory_qubits),
                input_qubits=int(obj.input_qubits),
                hidden_features=int(obj.hidden_features),
                ridge_alpha=float(obj.ridge_alpha),
                use_entanglement_breaking=bool(obj.use_entanglement_breaking),
                eb_axis=str(obj.eb_axis),
                noise_p=0.0,
                backend=None,
                shots=int(obj.shots),
                random_state=int(obj.random_state),
            )
        if isinstance(obj, QBoostClassifier):
            return QBoostClassifier(
                n_weak_learners=int(obj.n_weak_learners),
                lam_reg=float(obj.lam_reg),
                solver=str(obj.solver),
                backend=None,
                shots=int(obj.shots),
                max_depth=int(obj.max_depth),
                random_state=int(obj.random_state),
            )
        if callable(obj):
            return None
        raise TypeError(
            "model_or_feature_map must be a QMemNet AI estimator or a callable feature_map(X) -> np.ndarray, "
            f"got {type(obj).__name__}"
        )

    def fit(self, X: Any, y: Any) -> DequantizedClassicalSurrogate:
        if float(self.ridge_alpha) < 0.0 or not math.isfinite(float(self.ridge_alpha)):
            raise ValueError(f"ridge_alpha must be finite and >= 0, got {self.ridge_alpha}")

        surrogate = self._build_noiseless_surrogate()
        self.surrogate_estimator_ = surrogate

        if surrogate is not None:
            surrogate.fit(X, y)
            self.is_classifier_ = bool(
                getattr(surrogate, "is_classifier_", hasattr(surrogate, "predict_proba"))
            )
            if hasattr(surrogate, "classes_"):
                self.classes_ = surrogate.classes_
            self.dequantizable_regime_ = self._describe_regime()
            return self

        # Generic callable feature_map(X) -> np.ndarray (N, P)
        X_arr, y_raw = _validate_xy(X, y)
        assert y_raw is not None
        feature_map: Callable[[np.ndarray], np.ndarray] = self.model_or_feature_map
        Z = np.asarray(feature_map(X_arr), dtype=np.float64)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        if Z.shape[0] != X_arr.shape[0] or not np.all(np.isfinite(Z)):
            raise ValueError(f"feature_map returned invalid matrix of shape {Z.shape}")

        self.feat_mean_ = np.mean(Z, axis=0)
        std = np.std(Z, axis=0)
        self.feat_scale_ = np.where(std > 1e-8, std, 1.0)
        Z_norm = (Z - self.feat_mean_[None, :]) / self.feat_scale_[None, :]
        Phi = np.hstack([Z_norm, np.ones((Z.shape[0], 1), dtype=np.float64)])
        dim = Phi.shape[1]
        reg = np.full(dim, float(self.ridge_alpha) * float(Z.shape[0]), dtype=np.float64)
        reg[-1] = 1e-8
        A = Phi.T @ Phi + np.diag(reg)

        y_flat = y_raw.reshape(-1) if y_raw.ndim <= 1 else y_raw
        is_clf = False
        if y_raw.ndim == 1:
            if y_flat.dtype.kind in ("b", "i", "u", "U", "S", "O"):
                is_clf = True
            else:
                uniq = np.unique(y_flat.astype(np.float64))
                if uniq.size <= min(15, max(2, Z.shape[0] // 3)) and np.allclose(uniq, np.round(uniq), atol=1e-12):
                    is_clf = True
        self.is_classifier_ = is_clf

        if is_clf:
            classes, y_idx = np.unique(y_flat, return_inverse=True)
            if classes.size < 2:
                raise ValueError("Classification requires at least 2 classes")
            self.classes_ = classes
            if classes.size == 2:
                Y_t = np.where(y_idx == 1, 1.0, -1.0).reshape(-1, 1)
                self.weights_ = np.linalg.solve(A, Phi.T @ Y_t)
                scores = (Phi @ self.weights_)[:, 0]
                self.platt_a_, self.platt_b_ = _fit_platt_binary(scores, y_idx.astype(np.float64))
                self.softmax_temp_ = 1.0
            else:
                n_c = int(classes.size)
                Y_t = np.full((Z.shape[0], n_c), -1.0, dtype=np.float64)
                Y_t[np.arange(Z.shape[0]), y_idx] = 1.0
                self.weights_ = np.linalg.solve(A, Phi.T @ Y_t)
                scores = Phi @ self.weights_
                self.platt_a_, self.platt_b_ = 1.0, 0.0
                self.softmax_temp_ = _fit_softmax_temperature(scores, y_idx)
        else:
            y_f = np.asarray(y_raw, dtype=np.float64)
            self._is_1d_target_ = (y_f.ndim == 1)
            Y_t = y_f.reshape(-1, 1) if self._is_1d_target_ else y_f
            self.weights_ = np.linalg.solve(A, Phi.T @ Y_t)

        self.dequantizable_regime_ = "EXACT_CLASSICAL_FEATURE_MAP"
        return self

    def _describe_regime(self) -> str:
        obj = self.model_or_feature_map
        if isinstance(obj, (QuantumClassifier, QuantumRegressor)):
            if obj.use_stabilizer_cortex:
                return f"LOW_MAGIC_K_LE_5_PLUS_CLIFFORD_{obj.n_qubits}Q"
            return f"EXACT_STATEVECTOR_LOW_MAGIC_{obj.n_qubits}Q"
        if isinstance(obj, QuantumKernelSVM):
            k_name = obj.kernel if isinstance(obj.kernel, str) else type(obj.kernel).__name__
            return f"EXACT_CLASSICAL_KERNEL_{str(k_name).upper()}_{obj.n_qubits}Q"
        if isinstance(obj, QuantumSequenceModel):
            return f"EXACT_DENSITY_MATRIX_RECURRENT_{obj.memory_qubits + obj.input_qubits}Q"
        if isinstance(obj, QBoostClassifier):
            return f"CLASSICAL_SA_QBOOST_{obj.n_weak_learners}V"
        return "EXACT_CLASSICAL_FEATURE_MAP"

    def _generic_design(self, X: Any) -> np.ndarray:
        X_arr, _ = _validate_xy(X)
        Z = np.asarray(self.model_or_feature_map(X_arr), dtype=np.float64)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        Z_norm = (Z - self.feat_mean_[None, :]) / self.feat_scale_[None, :]
        return np.hstack([Z_norm, np.ones((Z.shape[0], 1), dtype=np.float64)])

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["surrogate_estimator_", "is_classifier_"])
        if not self.is_classifier_:
            raise AttributeError("predict_proba is only defined for classification surrogates")
        if self.surrogate_estimator_ is not None:
            return self.surrogate_estimator_.predict_proba(X)
        Phi = self._generic_design(X)
        scores = Phi @ self.weights_
        if self.classes_.size == 2:
            p1 = _sigmoid(self.platt_a_ * scores[:, 0] + self.platt_b_)
            return np.column_stack([1.0 - p1, p1])
        return _softmax(self.softmax_temp_ * scores)

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["surrogate_estimator_", "is_classifier_"])
        if self.surrogate_estimator_ is not None:
            return self.surrogate_estimator_.predict(X)
        if self.is_classifier_:
            proba = self.predict_proba(X)
            return self.classes_[np.argmax(proba, axis=1)]
        Phi = self._generic_design(X)
        preds = Phi @ self.weights_
        return preds[:, 0] if self._is_1d_target_ else preds

    def score(self, X: Any, y: Any) -> float:
        check_is_fitted(self, ["surrogate_estimator_", "is_classifier_"])
        if self.surrogate_estimator_ is not None:
            return float(self.surrogate_estimator_.score(X, y))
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
        check_is_fitted(self, "surrogate_estimator_")
        return ResourceLedger(
            access_model="DEQUANTIZED_CLASSICAL_SURROGATE",
            input_qubits=1,
            memory_qubits=0,
            copies_per_prediction=1,
            shots_per_prediction=None,
            two_qubit_gates=0,
            non_clifford_cuts=0,
            circuit_depth=0,
            execution_mode="EXACT_CLASSICAL_FLOAT64",
            billed_shots=0,
            qpu_validated=False,
        )

    def compare_against(
        self,
        quantum_model: Any,
        X_test: Any,
        y_test: Any,
        *,
        n_bootstrap: int = 500,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Paired bootstrap falsification test comparing ``quantum_model`` vs this exact classical surrogate.

        Returns exact accuracy/MSE delta, ``(1 - alpha)`` paired bootstrap CI, agreement diagnostics,
        and an explicit falsification verdict:
        ``'MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE'``, ``'HARDWARE_NOISE_GAP'``, or
        ``'EXCEEDS_SURROGATE_CHECK_CONFOUNDER'``.
        """
        check_is_fitted(self, ["surrogate_estimator_", "is_classifier_"])
        nb = max(50, int(n_bootstrap))
        if not (0.0 < float(alpha) < 0.5):
            raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")

        y_true = np.asarray(y_test)
        y_pred_q = np.asarray(quantum_model.predict(X_test))
        y_pred_c = np.asarray(self.predict(X_test))
        n_test = int(y_true.shape[0])
        if n_test < 1:
            raise ValueError("X_test / y_test must contain at least 1 sample")

        rng = np.random.default_rng(int(self.random_state) + 4242)
        boot_idx = rng.integers(0, n_test, size=(nb, n_test))

        if self.is_classifier_:
            yt = y_true.reshape(-1)
            q_correct = (y_pred_q.reshape(-1) == yt).astype(np.float64)
            c_correct = (y_pred_c.reshape(-1) == yt).astype(np.float64)
            q_score = float(np.mean(q_correct))
            c_score = float(np.mean(c_correct))
            delta = q_score - c_score
            # Paired per-sample advantage: positive means quantum beats classical surrogate
            paired_adv = q_correct - c_correct
            boot_deltas = np.mean(paired_adv[boot_idx], axis=1)
            ci_low = float(np.quantile(boot_deltas, 0.5 * alpha))
            ci_high = float(np.quantile(boot_deltas, 1.0 - 0.5 * alpha))
            adv_low, adv_high = ci_low, ci_high
            agreement = float(np.mean(y_pred_q.reshape(-1) == y_pred_c.reshape(-1)))

            mean_proba_diff: float | None = None
            if hasattr(quantum_model, "predict_proba") and hasattr(self, "predict_proba"):
                try:
                    pq = np.asarray(quantum_model.predict_proba(X_test), dtype=np.float64)
                    pc = np.asarray(self.predict_proba(X_test), dtype=np.float64)
                    if pq.shape == pc.shape:
                        mean_proba_diff = float(np.mean(np.abs(pq - pc)))
                except Exception:
                    mean_proba_diff = None

            extra_metrics: dict[str, Any] = {
                "metric": "accuracy",
                "quantum_score": q_score,
                "surrogate_score": c_score,
                "delta": delta,
                "ci_95": (ci_low, ci_high),
                "prediction_agreement": agreement,
                "mean_abs_proba_diff": mean_proba_diff,
            }
        else:
            yt = np.asarray(y_true, dtype=np.float64).reshape(n_test, -1)
            yq = np.asarray(y_pred_q, dtype=np.float64).reshape(n_test, -1)
            yc = np.asarray(y_pred_c, dtype=np.float64).reshape(n_test, -1)
            q_se = np.mean((yq - yt) ** 2, axis=1)
            c_se = np.mean((yc - yt) ** 2, axis=1)
            q_mse = float(np.mean(q_se))
            c_mse = float(np.mean(c_se))
            delta = q_mse - c_mse  # negative delta = lower MSE (better)
            boot_mse_deltas = np.mean((q_se - c_se)[boot_idx], axis=1)
            ci_low = float(np.quantile(boot_mse_deltas, 0.5 * alpha))
            ci_high = float(np.quantile(boot_mse_deltas, 1.0 - 0.5 * alpha))
            # Advantage = c_mse - q_mse = -delta
            adv_low, adv_high = -ci_high, -ci_low

            ss_tot = float(np.sum((yt - np.mean(yt, axis=0)) ** 2))
            q_r2 = 1.0 - float(np.sum((yt - yq) ** 2)) / ss_tot if ss_tot > 1e-15 else 1.0
            c_r2 = 1.0 - float(np.sum((yt - yc) ** 2)) / ss_tot if ss_tot > 1e-15 else 1.0

            extra_metrics = {
                "metric": "mse",
                "quantum_mse": q_mse,
                "surrogate_mse": c_mse,
                "quantum_score": q_r2,
                "surrogate_score": c_r2,
                "delta": delta,
                "r2_delta": q_r2 - c_r2,
                "ci_95": (ci_low, ci_high),
                "mean_abs_pred_diff": float(np.mean(np.abs(yq - yc))),
                "max_abs_pred_diff": float(np.max(np.abs(yq - yc))),
            }

        tol = 1e-12
        if adv_low > tol:
            verdict = "EXCEEDS_SURROGATE_CHECK_CONFOUNDER"
            explanation = (
                "Quantum model appears statistically better than its own exact noiseless classical surrogate "
                "(95% paired bootstrap CI strictly > 0); audit for stochastic regularization, leakage, or hyperparameter mismatch."
            )
        elif adv_high < -tol:
            verdict = "HARDWARE_NOISE_GAP"
            explanation = (
                "Quantum model statistically underperforms its exact noiseless classical surrogate "
                "(95% paired bootstrap CI strictly < 0), attributable to shot noise, depolarizing noise, or solver quantization."
            )
        else:
            verdict = "MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE"
            explanation = (
                "Quantum model performance is statistically indistinguishable from its exact noiseless classical surrogate "
                "(95% paired bootstrap CI spans 0), confirming classical dequantizability in this regime."
            )

        return {
            **extra_metrics,
            "verdict": verdict,
            "explanation": explanation,
            "dequantizable_regime": self.dequantizable_regime_,
            "n_test": n_test,
            "n_bootstrap": nb,
            "alpha": float(alpha),
            "surrogate_billed_shots": 0,
        }


__all__ = [
    "DequantizedClassicalSurrogate",
]
