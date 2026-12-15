"""Scikit-Learn compatible Optical Quantum Boosting Classifier (QBoost via QUBO & Ising)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from ..core.resources import ResourceLedger
from ..solvers.optical_solvers import OpticalIsingSolver
from .classifiers import _fit_platt_binary, _fit_softmax_temperature, _sigmoid, _softmax, _validate_xy


def _qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact bijection mapping ``w^T Q w`` (``w in {0,1}^M``) to ``s^T J s + h^T s + const`` (``s in {-1,+1}^M``)."""
    q_sym = 0.5 * (Q + Q.T)
    diag_q = np.diag(q_sym)
    j_mat = 0.25 * (q_sym - np.diag(diag_q))
    h_vec = 0.5 * (q_sym @ np.ones(q_sym.shape[0], dtype=np.float64))
    const = 0.25 * float(np.sum(q_sym) + np.sum(diag_q))
    return j_mat, h_vec, const


def _solve_qubo_classical_sa(Q: np.ndarray, *, shots: int, seed: int) -> np.ndarray:
    """Deterministic multi-start simulated annealing + exact 1-bit greedy polish for QUBO."""
    q_sym = 0.5 * (Q + Q.T)
    m = q_sym.shape[0]
    rng = np.random.default_rng(seed)
    n_restarts = max(8, min(32, int(shots)))
    n_steps = max(80, 6 * m)
    scale = max(1e-3, float(np.max(np.abs(q_sym))))

    best_w = np.ones(m, dtype=np.float64)
    best_e = float(best_w @ q_sym @ best_w)

    for _ in range(n_restarts):
        w = rng.integers(0, 2, size=m).astype(np.float64)
        e = float(w @ q_sym @ w)
        for step in range(n_steps):
            temp = max(1e-3 * scale, 1.5 * scale * (1.0 - step / float(n_steps)))
            idx = int(rng.integers(0, m))
            cross = float(np.dot(q_sym[idx], w) - q_sym[idx, idx] * w[idx])
            delta = (1.0 - 2.0 * w[idx]) * (float(q_sym[idx, idx]) + 2.0 * cross)
            if delta <= 0.0 or rng.random() < math.exp(-min(60.0, delta / temp)):
                w[idx] = 1.0 - w[idx]
                e += delta

        # Exact 1-bit greedy descent polish
        improved = True
        while improved:
            improved = False
            grad = q_sym @ w
            diag = np.diag(q_sym)
            cross_all = grad - diag * w
            deltas = (1.0 - 2.0 * w) * (diag + 2.0 * cross_all)
            best_i = int(np.argmin(deltas))
            if deltas[best_i] < -1e-12:
                w[best_i] = 1.0 - w[best_i]
                e += float(deltas[best_i])
                improved = True

        if e < best_e:
            best_e = e
            best_w = w.copy()
    return best_w


class QBoostClassifier(ClassifierMixin, BaseEstimator):
    """Optical Quantum Boosting Classifier solving the exact QBoost quadratic ensemble objective.

    Trains ``n_weak_learners`` shallow decision trees ``h_m(x) in {-1, +1}`` strictly on training
    data, builds the exact QBoost quadratic objective:
    ``min_{w in {0,1}^M} (1/N) sum_i ((1/M) sum_m w_m h_m(x_i) - y_i)^2 + (lam_reg / M) sum_m w_m``
    and solves it natively via Planck 2 ``solve_qubo`` (``solver='qubo'``), ``OpticalIsingSolver``
    (``solver='ising'``), or deterministic classical simulated annealing fallback.
    """

    def __init__(
        self,
        n_weak_learners: int = 32,
        lam_reg: float = 0.05,
        solver: str = "qubo",
        backend: Any = None,
        shots: int = 20,
        max_depth: int = 2,
        random_state: int = 0,
    ) -> None:
        self.n_weak_learners = n_weak_learners
        self.lam_reg = lam_reg
        self.solver = solver
        self.backend = backend
        self.shots = shots
        self.max_depth = max_depth
        self.random_state = random_state

    def _resolve_solver_backend(self) -> Any | None:
        if self.backend is None:
            return None
        inner = getattr(self.backend, "backend", None)
        if inner is not None and (hasattr(inner, "solve_qubo") or hasattr(inner, "solve_ising")):
            return inner
        return self.backend

    @staticmethod
    def build_qboost_qubo(H: np.ndarray, y_pm: np.ndarray, lam_reg: float) -> np.ndarray:
        """Build exact symmetric M x M QBoost QUBO matrix minimizing ``w^T Q w`` for ``w in {0,1}^M``."""
        n_samples, m = H.shape
        # Exact M-scaled QBoost objective (identical argmin to 1/M^2 formulation, O(1) optical dynamic range):
        # M * [ (1/N) ||(1/M) H w - y||^2 + (lam_reg / M) 1^T w - 1 ]
        # = (1 / (N * M)) w^T (H^T H) w - (2 / N) (H^T y)^T w + lam_reg * 1^T w
        q_mat = (H.T @ H) / float(n_samples * m)
        lin = (-2.0 / float(n_samples)) * (H.T @ y_pm) + float(lam_reg)
        q_mat = q_mat + np.diag(lin)
        return 0.5 * (q_mat + q_mat.T)

    def _fit_binary_ensemble(
        self,
        X: np.ndarray,
        y_pm: np.ndarray,
        *,
        head_idx: int,
        solver_backend: Any | None,
    ) -> tuple[list[DecisionTreeClassifier], np.ndarray, np.ndarray, dict[str, Any]]:
        n_samples, n_feats = X.shape
        m = int(self.n_weak_learners)
        rng = np.random.default_rng(int(self.random_state) + 1009 * head_idx)

        learners: list[DecisionTreeClassifier] = []
        H = np.zeros((n_samples, m), dtype=np.float64)
        y_bin = (y_pm > 0.0).astype(np.int64)

        t_tree0 = time.perf_counter()
        for k in range(m):
            # Diverse bootstrap + max_features='sqrt' shallow decision trees strictly on training data
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            # Ensure both classes appear in bootstrap sample
            if np.unique(y_bin[boot_idx]).size < 2:
                boot_idx = np.arange(n_samples)
            depth_k = 1 if (k % 3 == 0 and int(self.max_depth) > 1) else int(self.max_depth)
            max_f: str | int = "sqrt" if n_feats >= 4 else n_feats
            clf = DecisionTreeClassifier(
                max_depth=depth_k,
                max_features=max_f,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            clf.fit(X[boot_idx], y_bin[boot_idx])
            preds = clf.predict(X)
            H[:, k] = np.where(preds > 0, 1.0, -1.0)
            learners.append(clf)
        t_trees = time.perf_counter() - t_tree0

        Q = self.build_qboost_qubo(H, y_pm, float(self.lam_reg))
        t_opt0 = time.perf_counter()
        mode_name = str(self.solver).strip().lower()
        billed = 0
        job_id = ""

        if mode_name == "qubo":
            if solver_backend is not None and m <= 512 and hasattr(solver_backend, "solve_qubo"):
                res = solver_backend.solve_qubo(
                    Q,
                    shots=max(10, int(self.shots)),
                    annealing_steps=30,
                    name=f"qmemnet_qboost_qubo_h{head_idx}",
                )
                w = np.asarray(res.solution, dtype=np.float64).reshape(-1)
                # 1-bit deterministic local polish preserving hardware basin
                improved = True
                while improved:
                    improved = False
                    grad = Q @ w
                    diag = np.diag(Q)
                    deltas = (1.0 - 2.0 * w) * (diag + 2.0 * (grad - diag * w))
                    bi = int(np.argmin(deltas))
                    if deltas[bi] < -1e-12:
                        w[bi] = 1.0 - w[bi]
                        improved = True
                billed = int(res.billed_shots)
                job_id = str(res.job_id)
                solver_mode = "OJANVU_OPTICAL_QUBO"
            elif solver_backend is not None and m > 512 and hasattr(solver_backend, "solve_bqm_hybrid"):
                linear = np.diag(Q).tolist()
                edges = [
                    [i, j, 2.0 * float(Q[i, j])]
                    for i in range(m)
                    for j in range(i + 1, m)
                    if abs(Q[i, j]) > 1e-12
                ]
                res = solver_backend.solve_bqm_hybrid(
                    n_vars=m,
                    linear=linear,
                    edges=edges,
                    shots_per_block=max(10, int(self.shots) // 2),
                    name=f"qmemnet_qboost_bqm_h{head_idx}",
                )
                w = np.asarray(res.solution, dtype=np.float64).reshape(-1)
                billed = int(res.billed_shots)
                job_id = str(res.job_id)
                solver_mode = "OJANVU_OPTICAL_BQM_HYBRID"
            else:
                w = _solve_qubo_classical_sa(Q, shots=max(10, int(self.shots)), seed=int(self.random_state) + head_idx)
                solver_mode = "CLASSICAL_SA_QUBO_FALLBACK"
        elif mode_name == "ising":
            J, h_vec, _ = _qubo_to_ising(Q)
            ising_solver = OpticalIsingSolver(
                shots=max(10, int(self.shots)),
                annealing_steps=30,
                local_polish=True,
                seed=int(self.random_state) + head_idx,
            )
            ires = ising_solver.solve(J, h_vec, backend=solver_backend, name=f"qmemnet_qboost_ising_h{head_idx}")
            w = np.where(ires.spins > 0, 1.0, 0.0).astype(np.float64)
            billed = int(ires.billed_shots)
            job_id = str(ires.job_id)
            solver_mode = ires.solver_mode
        else:
            raise ValueError(f"solver must be 'qubo' or 'ising', got {self.solver!r}")

        t_opt = time.perf_counter() - t_opt0

        # Non-empty ensemble safeguard (if extreme lam_reg pruned all learners, keep highest-margin tree)
        if int(np.sum(w > 0.5)) == 0:
            margins = (H.T @ y_pm) / float(n_samples)
            w[int(np.argmax(margins))] = 1.0

        energy = float(w @ Q @ w)
        info = {
            "solver_mode": solver_mode,
            "billed_shots": billed,
            "job_id": job_id,
            "energy": energy,
            "n_active": int(np.sum(w > 0.5)),
            "tree_time_s": t_trees,
            "opt_time_s": t_opt,
        }
        return learners, w, Q, info

    def fit(self, X: Any, y: Any) -> QBoostClassifier:
        t0 = time.perf_counter()
        if int(self.n_weak_learners) < 1:
            raise ValueError(f"n_weak_learners must be >= 1, got {self.n_weak_learners}")
        if float(self.lam_reg) < 0.0 or not math.isfinite(float(self.lam_reg)):
            raise ValueError(f"lam_reg must be finite and >= 0, got {self.lam_reg}")
        if str(self.solver).strip().lower() not in ("qubo", "ising"):
            raise ValueError(f"solver must be 'qubo' or 'ising', got {self.solver!r}")

        X_arr, y_raw = _validate_xy(X, y)
        assert y_raw is not None
        y_flat = y_raw.reshape(-1)
        classes, y_idx = np.unique(y_flat, return_inverse=True)
        if classes.size < 2:
            raise ValueError(f"QBoostClassifier requires at least 2 classes, got {classes.size}")

        self.classes_ = classes
        self.n_features_in_ = int(X_arr.shape[1])
        solver_backend = self._resolve_solver_backend()

        self.estimators_: list[list[DecisionTreeClassifier]] = []
        self.weights_: list[np.ndarray] = []
        self.qubo_matrices_: list[np.ndarray] = []
        total_billed = 0
        job_ids: list[str] = []
        solver_modes: list[str] = []
        tree_time = 0.0
        opt_time = 0.0

        if classes.size == 2:
            y_pm = np.where(y_idx == 1, 1.0, -1.0)
            learners, w, Q, info = self._fit_binary_ensemble(
                X_arr, y_pm, head_idx=0, solver_backend=solver_backend
            )
            self.estimators_.append(learners)
            self.weights_.append(w)
            self.qubo_matrices_.append(Q)
            total_billed += info["billed_shots"]
            if info["job_id"]:
                job_ids.append(info["job_id"])
            solver_modes.append(info["solver_mode"])
            tree_time += info["tree_time_s"]
            opt_time += info["opt_time_s"]

            train_scores = self._raw_head_score(X_arr, 0)
            self.platt_a_, self.platt_b_ = _fit_platt_binary(train_scores, y_idx.astype(np.float64))
            self.softmax_temp_ = 1.0
        else:
            n_c = int(classes.size)
            train_scores_mat = np.zeros((X_arr.shape[0], n_c), dtype=np.float64)
            for c_idx in range(n_c):
                y_pm = np.where(y_idx == c_idx, 1.0, -1.0)
                learners, w, Q, info = self._fit_binary_ensemble(
                    X_arr, y_pm, head_idx=c_idx, solver_backend=solver_backend
                )
                self.estimators_.append(learners)
                self.weights_.append(w)
                self.qubo_matrices_.append(Q)
                total_billed += info["billed_shots"]
                if info["job_id"]:
                    job_ids.append(info["job_id"])
                solver_modes.append(info["solver_mode"])
                tree_time += info["tree_time_s"]
                opt_time += info["opt_time_s"]
                train_scores_mat[:, c_idx] = self._raw_head_score(X_arr, c_idx)
            self.platt_a_, self.platt_b_ = 1.0, 0.0
            self.softmax_temp_ = _fit_softmax_temperature(train_scores_mat, y_idx)

        self.qubo_matrix_ = self.qubo_matrices_[0]
        self.selected_weights_ = self.weights_[0]
        self.n_active_learners_ = int(np.sum(self.weights_[0] > 0.5))
        wall_s = time.perf_counter() - t0
        primary_mode = solver_modes[0] if solver_modes else "CLASSICAL_SA_QUBO_FALLBACK"

        self._resource_ledger_ = ResourceLedger(
            access_model="OPTICAL_QBOOST_ENSEMBLE",
            input_qubits=1,
            memory_qubits=0,
            copies_per_prediction=1,
            shots_per_prediction=int(self.shots) if solver_backend is not None else None,
            two_qubit_gates=0,
            non_clifford_cuts=0,
            circuit_depth=0,
            readout_bound=1.0,
            execution_mode=primary_mode,
            billed_shots=total_billed,
            optical_qubo_variables=int(self.n_weak_learners),
            optical_linear_refinement_rounds=0,
            approximate_fallback=False,
            qpu_validated=solver_backend is not None,
            provider_job_ids=tuple(job_ids),
        )
        self._cost_breakdown_ = {
            "C_encode": {"input_dim": self.n_features_in_, "wall_time_s": 0.0},
            "C_quantum": {"n_qubits": 0, "billed_shots": 0, "execution_mode": "NONE_OPTICAL_ANNEALER"},
            "C_qubo": {
                "solver": str(self.solver).lower(),
                "solver_mode": primary_mode,
                "variables": int(self.n_weak_learners),
                "active_learners_head0": self.n_active_learners_,
                "billed_shots": total_billed,
                "wall_time_s": opt_time,
            },
            "C_linear": {"dimension": 0, "billed_shots": 0, "wall_time_s": 0.0},
            "C_classical": {
                "weak_learners_trained": int(self.n_weak_learners) * len(self.estimators_),
                "max_depth": int(self.max_depth),
                "wall_time_s": tree_time,
            },
            "C_IO": {"solver_jobs": len(job_ids), "total_jobs": len(job_ids)},
            "total_billed_shots": total_billed,
            "wall_time_s": wall_s,
        }
        return self

    def _raw_head_score(self, X: np.ndarray, head_idx: int) -> np.ndarray:
        learners = self.estimators_[head_idx]
        w = self.weights_[head_idx]
        active_idx = np.flatnonzero(w > 0.5)
        if active_idx.size == 0:
            return np.zeros(X.shape[0], dtype=np.float64)
        acc = np.zeros(X.shape[0], dtype=np.float64)
        for k in active_idx:
            preds = learners[int(k)].predict(X)
            acc += np.where(preds > 0, 1.0, -1.0)
        return acc / float(active_idx.size)

    def decision_function(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimators_", "weights_", "classes_"])
        X_arr, _ = _validate_xy(X)
        if self.classes_.size == 2:
            return self._raw_head_score(X_arr, 0)
        return np.column_stack([self._raw_head_score(X_arr, c) for c in range(self.classes_.size)])

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimators_", "weights_", "classes_"])
        scores = self.decision_function(X)
        if self.classes_.size == 2:
            p1 = _sigmoid(self.platt_a_ * scores + self.platt_b_)
            return np.column_stack([1.0 - p1, p1])
        return _softmax(self.softmax_temp_ * scores)

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def resources(self) -> ResourceLedger:
        check_is_fitted(self, "_resource_ledger_")
        return self._resource_ledger_

    def cost_breakdown(self) -> dict[str, Any]:
        check_is_fitted(self, "_cost_breakdown_")
        return dict(self._cost_breakdown_)


__all__ = [
    "QBoostClassifier",
]
