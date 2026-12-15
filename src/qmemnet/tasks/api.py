"""High-level task APIs (Families A, B, and C) with unified fit/predict/evaluate/resources/capabilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from ..core.encoder import (
    IdentityEncoder,
    KeepQubitsEncoder,
    MemoryEncoder,
    ZZFusedBrickworkEncoder,
)
from ..core.neuron import QuantumMemoryNeuron, SharedQuantumMemoryNetwork, ShotEstimate
from ..core.observables import (
    Observable,
    ObservableDictionary,
    bell_swap_observable,
    paired_bell_swap_observable,
)
from ..core.resources import ResourceLedger
from ..core.state import StatePrepSpec, validate_density


def _is_single_state(obj: Any) -> bool:
    if isinstance(obj, StatePrepSpec):
        return True
    if isinstance(obj, np.ndarray) and obj.ndim == 2:
        return True
    return False


def _extract_scalar_and_estimate(val: float | ShotEstimate) -> tuple[float, ShotEstimate | None]:
    if isinstance(val, ShotEstimate):
        return float(val.value), val
    return float(val), None


class BaseTaskModel(ABC):
    """Unified QMemNet task interface across Family A, Family B, and Family C."""

    @abstractmethod
    def fit(self, X: Any = None, y: Any = None) -> BaseTaskModel:
        """Fit or calibrate model parameters (no-op for parameter-free Family A estimators)."""

    @abstractmethod
    def predict(self, X: Any) -> Any:
        """Run exact, finite-shot, or hardware-backed prediction."""

    @abstractmethod
    def evaluate(self, X: Any, y: Any) -> dict[str, Any]:
        """Evaluate predictions against ground-truth targets with task-appropriate metrics."""

    @abstractmethod
    def resources(self) -> dict[str, Any]:
        """Return explicit copy, memory, shot, cut, and solver resource accounting."""

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """Return honest scientific scope, degree ceiling, and hardware execution flags."""


# ---------------------------------------------------------------------------
# Family A: Direct Two-Copy State Estimation
# ---------------------------------------------------------------------------


class PurityTaskModel(BaseTaskModel):
    """Two-copy state purity estimator ``Tr(rho^2)`` compiled via 1-cut-per-pair Destructive Bell."""

    def __init__(
        self,
        num_qubits: int = 1,
        *,
        shots: int | None = None,
        backend: Any | None = None,
        allow_bloch_fallback: bool = False,
        seed: int | None = None,
    ) -> None:
        self.num_qubits = int(num_qubits)
        self.shots = None if shots is None else int(shots)
        self.backend = backend
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.rng = np.random.default_rng(seed)
        self.neuron = QuantumMemoryNeuron(
            IdentityEncoder(self.num_qubits),
            bell_swap_observable(self.num_qubits, name=f"bell_swap_{self.num_qubits}q"),
            name=f"purity_{self.num_qubits}q",
        )
        self.last_estimates: list[ShotEstimate] = []

    def fit(self, X: Any = None, y: Any = None) -> PurityTaskModel:
        return self

    def predict_one(self, state: np.ndarray | StatePrepSpec) -> float | ShotEstimate:
        res = self.neuron.predict(
            state,
            shots=self.shots,
            backend=self.backend,
            rng=self.rng,
            allow_bloch_fallback=self.allow_bloch_fallback,
        )
        if isinstance(res, ShotEstimate):
            self.last_estimates.append(res)
        return res

    def predict(self, X: Any) -> Any:
        if _is_single_state(X):
            val, _ = _extract_scalar_and_estimate(self.predict_one(X))
            return val
        out = []
        for s in X:
            val, _ = _extract_scalar_and_estimate(self.predict_one(s))
            out.append(val)
        return np.asarray(out, dtype=np.float64)

    def evaluate(self, X: Sequence[np.ndarray | StatePrepSpec], y: Sequence[float] | np.ndarray | None = None) -> dict[str, Any]:
        preds = np.asarray(self.predict(X), dtype=np.float64)
        if y is None:
            mats = [s.to_density() if isinstance(s, StatePrepSpec) else validate_density(s) for s in X]
            targets = np.array([float(np.real(np.trace(m @ m))) for m in mats], dtype=np.float64)
        else:
            targets = np.asarray(y, dtype=np.float64)
        err = preds - targets
        return {
            "mse": float(np.mean(err**2)),
            "mae": float(np.mean(np.abs(err))),
            "max_abs_error": float(np.max(np.abs(err))),
            "n_samples": int(targets.size),
        }

    def resources(self) -> dict[str, Any]:
        return self.neuron.resources(shots=self.shots).as_dict()

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "A_DIRECT_TWO_COPY_ESTIMATION",
            "estimand": "Tr(rho^2)",
            "polynomial_degree_in_rho": 2,
            "compilation": "destructive_bell_1_cx_per_pair",
            "supports_planck2_hardware": True,
            "allow_bloch_fallback": self.allow_bloch_fallback,
        }


class OverlapTaskModel(BaseTaskModel):
    """Two-state Hilbert-Schmidt overlap estimator ``Tr(rho sigma)`` via Destructive-Bell readout."""

    def __init__(
        self,
        num_qubits: int = 1,
        *,
        shots: int | None = None,
        backend: Any | None = None,
        allow_bloch_fallback: bool = False,
        seed: int | None = None,
    ) -> None:
        self.num_qubits = int(num_qubits)
        self.shots = None if shots is None else int(shots)
        self.backend = backend
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.rng = np.random.default_rng(seed)
        self._swap = bell_swap_observable(self.num_qubits, name=f"overlap_swap_{self.num_qubits}q")
        self.last_estimate: ShotEstimate | None = None

    def fit(self, X: Any = None, y: Any = None) -> OverlapTaskModel:
        return self

    def predict_pair(
        self,
        rho: np.ndarray | StatePrepSpec,
        sigma: np.ndarray | StatePrepSpec,
    ) -> float | ShotEstimate:
        if self.backend is not None:
            if not (isinstance(rho, StatePrepSpec) and isinstance(sigma, StatePrepSpec)):
                raise TypeError("Hardware overlap estimation requires two StatePrepSpec instances")
            from ..circuits.compiler import Planck2CutCompiler

            eff_shots = 256 if self.shots is None else self.shots
            compiler = Planck2CutCompiler(allow_bloch_fallback=self.allow_bloch_fallback)
            est = compiler.execute_two_state_overlap(
                rho,
                sigma,
                backend=self.backend,
                shots=eff_shots,
            )
            self.last_estimate = est
            return est

        mat_a = validate_density(rho.to_density() if isinstance(rho, StatePrepSpec) else rho)
        mat_b = validate_density(sigma.to_density() if isinstance(sigma, StatePrepSpec) else sigma)
        dim = 2**self.num_qubits
        if mat_a.shape != (dim, dim) or mat_b.shape != (dim, dim):
            raise ValueError("State dimension mismatch in OverlapTaskModel")
        joint = np.kron(mat_a, mat_b)
        if self.shots is None:
            return float(np.real(np.trace(self._swap.matrix @ joint)))

        vals, vecs = np.linalg.eigh(self._swap.matrix)
        probs = np.clip(np.real(np.diag(vecs.conj().T @ joint @ vecs)), 0.0, None)
        probs /= float(probs.sum())
        draws = self.rng.choice(vals, size=self.shots, p=probs)
        var = float(np.var(draws, ddof=1)) if self.shots > 1 else 0.0
        est = ShotEstimate(
            value=float(np.mean(draws)),
            sample_variance=var,
            standard_error=float(np.sqrt(var / self.shots)),
            shots=self.shots,
            execution_mode="FINITE_SHOT_SIMULATOR",
            billed_shots=self.shots,
        )
        self.last_estimate = est
        return est

    def predict(self, X: Any) -> Any:
        if isinstance(X, tuple) and len(X) == 2 and _is_single_state(X[0]) and _is_single_state(X[1]):
            val, _ = _extract_scalar_and_estimate(self.predict_pair(X[0], X[1]))
            return val
        out = []
        for rho, sigma in X:
            val, _ = _extract_scalar_and_estimate(self.predict_pair(rho, sigma))
            out.append(val)
        return np.asarray(out, dtype=np.float64)

    def evaluate(self, X: Sequence[tuple[Any, Any]], y: Sequence[float] | np.ndarray | None = None) -> dict[str, Any]:
        preds = np.asarray(self.predict(X), dtype=np.float64)
        if y is None:
            targets_list = []
            for a, b in X:
                ma = a.to_density() if isinstance(a, StatePrepSpec) else validate_density(a)
                mb = b.to_density() if isinstance(b, StatePrepSpec) else validate_density(b)
                targets_list.append(float(np.real(np.trace(ma @ mb))))
            targets = np.asarray(targets_list, dtype=np.float64)
        else:
            targets = np.asarray(y, dtype=np.float64)
        err = preds - targets
        return {
            "mse": float(np.mean(err**2)),
            "mae": float(np.mean(np.abs(err))),
            "max_abs_error": float(np.max(np.abs(err))),
            "n_pairs": int(targets.size),
        }

    def resources(self) -> dict[str, Any]:
        hw = self.last_estimate
        ledger = ResourceLedger(
            access_model="TWO_STATE_OVERLAP_PAIR",
            input_qubits=self.num_qubits,
            memory_qubits=self.num_qubits,
            copies_per_prediction=2,
            shots_per_prediction=self.shots if hw is None else hw.shots,
            two_qubit_gates=self.num_qubits,
            non_clifford_cuts=0 if hw is None else hw.non_clifford_cuts,
            circuit_depth=2,
            readout_bound=1.0,
            execution_mode="EXACT_SIMULATOR" if (self.shots is None and hw is None) else (hw.execution_mode if hw else "FINITE_SHOT_SIMULATOR"),
            billed_shots=0 if hw is None else hw.billed_shots,
            qpu_validated=bool(hw and hw.provider_job_ids and not str(hw.provider_job_ids[0]).startswith("oj_replay_")),
            provider_job_ids=() if hw is None else hw.provider_job_ids,
        )
        return ledger.as_dict()

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "A_DIRECT_TWO_COPY_ESTIMATION",
            "estimand": "Tr(rho * sigma)",
            "bilinear_in_pair": True,
            "compilation": "destructive_bell_1_cx_per_pair",
            "supports_planck2_hardware": True,
        }


class SubsystemPurityTaskModel(BaseTaskModel):
    """Estimate subsystem purity ``Tr(rho_A^2)`` using only ``|A|`` quantum memory qubits."""

    def __init__(
        self,
        input_qubits: int,
        keep: Sequence[int],
        *,
        shots: int | None = None,
        backend: Any | None = None,
        allow_bloch_fallback: bool = False,
        seed: int | None = None,
    ) -> None:
        self.encoder = KeepQubitsEncoder(int(input_qubits), tuple(int(q) for q in keep))
        self.observable = paired_bell_swap_observable(
            self.encoder.memory_qubits,
            self.encoder.input_qubits,
            self.encoder.keep,
            name=f"subsys_swap_{self.encoder.keep}",
        )
        self.neuron = QuantumMemoryNeuron(self.encoder, self.observable, name="subsystem_purity")
        self.shots = None if shots is None else int(shots)
        self.backend = backend
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.rng = np.random.default_rng(seed)

    def fit(self, X: Any = None, y: Any = None) -> SubsystemPurityTaskModel:
        return self

    def predict_one(self, state: np.ndarray | StatePrepSpec) -> float | ShotEstimate:
        return self.neuron.predict(
            state,
            shots=self.shots,
            backend=self.backend,
            rng=self.rng,
            allow_bloch_fallback=self.allow_bloch_fallback,
        )

    def predict(self, X: Any) -> Any:
        if _is_single_state(X):
            val, _ = _extract_scalar_and_estimate(self.predict_one(X))
            return val
        return np.array([_extract_scalar_and_estimate(self.predict_one(s))[0] for s in X], dtype=np.float64)

    def evaluate(self, X: Sequence[np.ndarray | StatePrepSpec], y: Sequence[float] | np.ndarray) -> dict[str, Any]:
        preds = np.asarray(self.predict(X), dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64)
        err = preds - targets
        return {
            "mse": float(np.mean(err**2)),
            "mae": float(np.mean(np.abs(err))),
            "n_samples": int(targets.size),
        }

    def resources(self) -> dict[str, Any]:
        return self.neuron.resources(shots=self.shots).as_dict()

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "A_DIRECT_TWO_COPY_ESTIMATION",
            "estimand": f"Tr(rho_A^2) for A={self.encoder.keep}",
            "memory_compression": f"{self.encoder.input_qubits} -> {self.encoder.memory_qubits} qubits",
            "supports_planck2_hardware": True,
        }


class Renyi2EntropyTaskModel(BaseTaskModel):
    """Derived Renyi-2 entropy ``S_2(rho_A) = -log2 Tr(rho_A^2)`` with plug-in floor safeguard."""

    def __init__(
        self,
        input_qubits: int = 1,
        *,
        keep: Sequence[int] | None = None,
        shots: int | None = None,
        backend: Any | None = None,
        purity_floor: float = 1e-6,
        allow_bloch_fallback: bool = False,
        seed: int | None = None,
    ) -> None:
        eff_keep = tuple(range(int(input_qubits))) if keep is None else tuple(int(q) for q in keep)
        self.purity_model = SubsystemPurityTaskModel(
            int(input_qubits),
            eff_keep,
            shots=shots,
            backend=backend,
            allow_bloch_fallback=allow_bloch_fallback,
            seed=seed,
        )
        self.purity_floor = float(purity_floor)

    def fit(self, X: Any = None, y: Any = None) -> Renyi2EntropyTaskModel:
        return self

    def predict_with_uncertainty(self, state: np.ndarray | StatePrepSpec) -> dict[str, float]:
        raw = self.purity_model.predict_one(state)
        p_hat, est = _extract_scalar_and_estimate(raw)
        clamped = min(1.0, max(self.purity_floor, p_hat))
        s2 = -math.log2(clamped)
        se_p = 0.0 if est is None else est.standard_error
        se_s2 = se_p / (math.log(2.0) * clamped) if se_p > 0.0 else 0.0
        return {"renyi2_bits": s2, "purity_estimate": p_hat, "delta_method_se_bits": se_s2}

    def predict(self, X: Any) -> Any:
        if _is_single_state(X):
            return self.predict_with_uncertainty(X)["renyi2_bits"]
        return np.array([self.predict_with_uncertainty(s)["renyi2_bits"] for s in X], dtype=np.float64)

    def evaluate(self, X: Sequence[np.ndarray | StatePrepSpec], y: Sequence[float] | np.ndarray) -> dict[str, Any]:
        preds = np.asarray(self.predict(X), dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64)
        err = preds - targets
        return {
            "mse": float(np.mean(err**2)),
            "mae": float(np.mean(np.abs(err))),
            "n_samples": int(targets.size),
        }

    def resources(self) -> dict[str, Any]:
        return self.purity_model.resources()

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "A_DERIVED_NONLINEAR_FUNCTIONAL",
            "estimand": "S_2(rho_A) = -log2(Tr(rho_A^2))",
            "finite_shot_note": "Plug-in -log2(P_hat) has upward convexity bias O(Var(P_hat) / P^2) at small shot counts.",
            "purity_floor": self.purity_floor,
            "supports_planck2_hardware": True,
        }


class WitnessTaskModel(BaseTaskModel):
    """Evaluate a bounded two-copy witness ``W(rho) = b + Tr[H (E(rho) tensor rho)]``."""

    def __init__(
        self,
        witness: Observable,
        *,
        encoder: MemoryEncoder | None = None,
        bias: float = 0.0,
        shots: int | None = None,
        backend: Any | None = None,
        allow_bloch_fallback: bool = False,
        seed: int | None = None,
    ) -> None:
        if encoder is None:
            if witness.qubits % 2 != 0:
                raise ValueError("Default IdentityEncoder requires witness.qubits to be even")
            encoder = IdentityEncoder(witness.qubits // 2)
        self.neuron = QuantumMemoryNeuron(encoder, witness, bias=bias, name="two_copy_witness")
        self.shots = None if shots is None else int(shots)
        self.backend = backend
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.rng = np.random.default_rng(seed)

    def fit(self, X: Any = None, y: Any = None) -> WitnessTaskModel:
        return self

    def predict(self, X: Any) -> Any:
        if _is_single_state(X):
            val, _ = _extract_scalar_and_estimate(
                self.neuron.predict(
                    X,
                    shots=self.shots,
                    backend=self.backend,
                    rng=self.rng,
                    allow_bloch_fallback=self.allow_bloch_fallback,
                )
            )
            return val
        return np.array([self.predict(s) for s in X], dtype=np.float64)

    def evaluate(self, X: Sequence[np.ndarray | StatePrepSpec], y: Sequence[float] | np.ndarray) -> dict[str, Any]:
        preds = np.asarray(self.predict(X), dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64)
        err = preds - targets
        return {"mse": float(np.mean(err**2)), "mae": float(np.mean(np.abs(err))), "n_samples": int(targets.size)}

    def resources(self) -> dict[str, Any]:
        return self.neuron.resources(shots=self.shots).as_dict()

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "A_DIRECT_TWO_COPY_WITNESS",
            "polynomial_degree_in_rho": 2,
            "readout_bound": self.neuron.observable.bound,
            "supports_planck2_hardware": True,
        }


class ObservableFamilyTaskModel(BaseTaskModel):
    """Estimate a dictionary of two-copy observables sharing one memory encoder (QWC-pooled on QPU)."""

    def __init__(
        self,
        observables: dict[str, Observable],
        *,
        encoder: MemoryEncoder | None = None,
        shots: int | None = None,
        backend: Any | None = None,
        allow_bloch_fallback: bool = False,
        seed: int = 0,
    ) -> None:
        if not observables:
            raise ValueError("observables must not be empty")
        first_obs = next(iter(observables.values()))
        if encoder is None:
            if first_obs.qubits % 2 != 0:
                raise ValueError("Default IdentityEncoder requires even observable qubit count")
            encoder = IdentityEncoder(first_obs.qubits // 2)
        neurons = {
            name: QuantumMemoryNeuron(encoder, obs, name=name)
            for name, obs in observables.items()
        }
        self.network = SharedQuantumMemoryNetwork(neurons)
        self.shots = None if shots is None else int(shots)
        self.backend = backend
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.seed = int(seed)

    def fit(self, X: Any = None, y: Any = None) -> ObservableFamilyTaskModel:
        return self

    def predict_one(self, state: np.ndarray | StatePrepSpec) -> dict[str, float]:
        if self.backend is not None:
            if not isinstance(state, StatePrepSpec):
                raise TypeError("Hardware execution requires StatePrepSpec")
            eff_shots = 256 if self.shots is None else self.shots
            ests = self.network.predict_backend(
                state,
                self.backend,
                shots=eff_shots,
                allow_bloch_fallback=self.allow_bloch_fallback,
            )
            return {k: float(v.value) for k, v in ests.items()}
        if self.shots is None:
            return self.network.predict_exact(state)
        ests = self.network.predict_shots(state, self.shots, seed=self.seed)
        return {k: float(v.value) for k, v in ests.items()}

    def predict(self, X: Any) -> Any:
        if _is_single_state(X):
            return self.predict_one(X)
        return [self.predict_one(s) for s in X]

    def evaluate(self, X: Sequence[np.ndarray | StatePrepSpec], y: Sequence[dict[str, float]]) -> dict[str, Any]:
        preds = self.predict(X)
        keys = list(self.network.neurons.keys())
        sq_errs = []
        for p_dict, t_dict in zip(preds, y):
            for k in keys:
                sq_errs.append((p_dict[k] - float(t_dict[k])) ** 2)
        return {"mse": float(np.mean(sq_errs)), "n_heads": len(keys), "n_samples": len(preds)}

    def resources(self) -> dict[str, Any]:
        return self.network.resources(shots=self.shots)

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "A_SHARED_MEMORY_OBSERVABLE_FAMILY",
            "qwc_circuit_pooling": True,
            "n_heads": len(self.network.neurons),
            "supports_planck2_hardware": True,
        }


# ---------------------------------------------------------------------------
# Family B: Learned Shared-Memory & Tri-Modal Optical QML
# ---------------------------------------------------------------------------


class StatePropertyTaskModel(BaseTaskModel):
    """Tri-Modal two-copy quantum-memory learning model for regression, classification, and multitask.

    Coordinates all three Ojanvu Planck 2 execution modalities when ``backend`` is supplied:
    1. ``selector='ojanvu_qubo'``: selects ``num_features`` optimal two-copy observables from a
       candidate Pauli/Bell dictionary via ``POST /v1/solve/qubo`` (up to 512 variables).
    2. ``feature_backend=backend``: evaluates the selected observables via QWC-pooled circuits on
       ``POST /v1/jobs`` under ``Planck2CutCompiler`` (``k_eff <= 5`` cuts).
    3. ``head_solver='ojanvu_linear_refined'``: solves the closed-form ridge readout system
       ``(G + ridge * I) W = Phi^T Y`` via ``OpticalIterativeRefinementSolver`` on
       ``POST /v1/solve/linear`` (up to 26x26 dense optical inversion with iterative defect correction).
    """

    def __init__(
        self,
        *,
        mode: str = "regression",
        input_qubits: int = 2,
        keep: Sequence[int] | None = None,
        encoder: MemoryEncoder | None = None,
        num_features: int = 6,
        max_candidates: int = 64,
        ridge: float = 1e-3,
        shots: int | None = None,
        backend: Any | None = None,
        selector: str = "auto",
        head_solver: str = "auto",
        train_encoder_steps: int = 0,
        learning_rate: float = 0.25,
        linear_refinement_rounds: int = 3,
        linear_iters_per_round: int = 15,
        qubo_shots: int = 20,
        allow_bloch_fallback: bool = False,
        seed: int = 0,
    ) -> None:
        if mode not in ("regression", "classification", "multitask"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = mode
        self.input_qubits = int(input_qubits)
        eff_keep = (0,) if (keep is None and self.input_qubits >= 2) else (tuple(range(self.input_qubits)) if keep is None else tuple(int(q) for q in keep))
        self.encoder: MemoryEncoder = (
            ZZFusedBrickworkEncoder(self.input_qubits, eff_keep, n_layers=1, seed=seed)
            if encoder is None
            else encoder
        )
        self.num_features = int(num_features)
        if self.num_features < 1 or self.num_features > 25:
            raise ValueError("num_features must lie in [1, 25] so (num_features + 1) <= 26 for Planck 2 linear solver")
        self.max_candidates = int(max_candidates)
        self.ridge = float(ridge)
        self.shots = None if shots is None else int(shots)
        self.backend = backend
        self.selector = selector
        self.head_solver = head_solver
        self.train_encoder_steps = int(train_encoder_steps)
        self.learning_rate = float(learning_rate)
        self.linear_refinement_rounds = int(linear_refinement_rounds)
        self.linear_iters_per_round = int(linear_iters_per_round)
        self.qubo_shots = int(qubo_shots)
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.seed = int(seed)

        self.dictionary = ObservableDictionary.build_two_copy_dictionary(
            self.encoder.memory_qubits,
            self.encoder.input_qubits,
            max_weight=min(4, self.encoder.memory_qubits + self.encoder.input_qubits),
            max_candidates=self.max_candidates,
        )
        self.selected_indices_: tuple[int, ...] = ()
        self.selected_labels_: tuple[str, ...] = ()
        self.network_: SharedQuantumMemoryNetwork | None = None
        self.weights_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.provider_job_ids_: list[str] = []
        self.qubo_variables_used_: int = 0
        self.linear_rounds_used_: int = 0
        self.billed_shots_total_: int = 0
        self.linear_residual_history_: list[list[float]] = []

    def _format_targets(self, y: Any, *, fitting: bool = False) -> np.ndarray:
        arr = np.asarray(y)
        if self.mode == "classification":
            flat = arr.reshape(-1)
            if fitting:
                self.classes_ = np.unique(flat)
                if self.classes_.size < 2:
                    raise ValueError("Classification requires at least 2 distinct classes")
            assert self.classes_ is not None
            if self.classes_.size == 2:
                return np.where(flat == self.classes_[1], 1.0, -1.0).reshape(-1, 1).astype(np.float64)
            one_hot = np.full((flat.size, self.classes_.size), -1.0, dtype=np.float64)
            for c_idx, cls_val in enumerate(self.classes_):
                one_hot[flat == cls_val, c_idx] = 1.0
            return one_hot
        arr_f = np.asarray(y, dtype=np.float64)
        if arr_f.ndim == 1:
            return arr_f.reshape(-1, 1)
        return arr_f

    def _candidate_matrix_exact(self, states: Sequence[np.ndarray | StatePrepSpec], enc: MemoryEncoder) -> np.ndarray:
        mats = [s.to_density() if isinstance(s, StatePrepSpec) else validate_density(s) for s in states]
        n_samples = len(mats)
        n_cands = len(self.dictionary.candidates)
        z_mat = np.zeros((n_samples, n_cands), dtype=np.float64)
        for i, rho in enumerate(mats):
            mem = enc.encode(rho)
            joint = np.kron(mem, rho)
            for j, obs in enumerate(self.dictionary.candidates):
                z_mat[i, j] = float(np.real(np.trace(obs.matrix @ joint)))
        return z_mat

    def _build_network(self, indices: Sequence[int]) -> SharedQuantumMemoryNetwork:
        neurons = {
            self.dictionary.labels[idx]: QuantumMemoryNeuron(
                self.encoder,
                self.dictionary.candidates[idx],
                name=f"feat_{self.dictionary.labels[idx]}",
            )
            for idx in indices
        }
        return SharedQuantumMemoryNetwork(neurons)

    def _extract_selected_features(
        self,
        states: Sequence[np.ndarray | StatePrepSpec],
        *,
        record_jobs: bool = True,
    ) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fit before feature extraction")
        labels = list(self.selected_labels_)
        feats = np.zeros((len(states), len(labels)), dtype=np.float64)
        for i, s in enumerate(states):
            if self.backend is not None:
                if not isinstance(s, StatePrepSpec):
                    raise TypeError("Tri-Modal hardware feature extraction requires StatePrepSpec inputs")
                eff_shots = 256 if self.shots is None else self.shots
                ests = self.network_.predict_backend(
                    s,
                    self.backend,
                    shots=eff_shots,
                    allow_bloch_fallback=self.allow_bloch_fallback,
                )
                for j, lbl in enumerate(labels):
                    feats[i, j] = float(ests[lbl].value)
                if record_jobs:
                    seen_in_sample: set[str] = set()
                    for est in ests.values():
                        for jid in est.provider_job_ids:
                            if jid not in seen_in_sample:
                                seen_in_sample.add(jid)
                                if jid not in self.provider_job_ids_:
                                    self.provider_job_ids_.append(jid)
                    # Sum unique job billed shots
                    if ests:
                        first_est = next(iter(ests.values()))
                        self.billed_shots_total_ += int(first_est.billed_shots)
            elif self.shots is not None:
                ests = self.network_.predict_shots(s, self.shots, seed=self.seed + i)
                for j, lbl in enumerate(labels):
                    feats[i, j] = float(ests[lbl].value)
            else:
                vals = self.network_.predict_exact(s)
                for j, lbl in enumerate(labels):
                    feats[i, j] = float(vals[lbl])
        return feats

    def fit(self, X: Sequence[np.ndarray | StatePrepSpec], y: Any) -> StatePropertyTaskModel:
        from ..solvers.optical_solvers import OpticalIterativeRefinementSolver, OpticalQUBOSelector

        states = list(X)
        if not states:
            raise ValueError("Training set X must not be empty")
        y_mat = self._format_targets(y, fitting=True)
        if y_mat.shape[0] != len(states):
            raise ValueError("Length mismatch between X and y")

        self.provider_job_ids_.clear()
        self.qubo_variables_used_ = 0
        self.linear_rounds_used_ = 0
        self.billed_shots_total_ = 0
        self.linear_residual_history_.clear()

        # Optional Step 0: Parameter-shift encoder optimization in exact simulation prior to dictionary lock
        if self.train_encoder_steps > 0 and isinstance(self.encoder, ZZFusedBrickworkEncoder):
            enc = self.encoder
            top_m = min(self.num_features, len(self.dictionary.candidates))
            mats = [s.to_density() if isinstance(s, StatePrepSpec) else validate_density(s) for s in states]

            def _enc_loss(cand_enc: ZZFusedBrickworkEncoder) -> float:
                z_all = self._candidate_matrix_exact(mats, cand_enc)[:, :top_m]
                phi = np.column_stack([np.ones(len(mats)), z_all])
                gram = phi.T @ phi + self.ridge * np.eye(phi.shape[1])
                w = np.linalg.solve(gram, phi.T @ y_mat)
                return float(np.mean((phi @ w - y_mat) ** 2))

            for _ in range(self.train_encoder_steps):
                grads = enc.parameter_shift_gradients(_enc_loss)
                gnorm = float(np.linalg.norm(grads))
                if gnorm > 1e-12:
                    enc = enc.with_parameters(enc.params - self.learning_rate * grads)
            self.encoder = enc

        # Stage 1: Candidate Observable Dictionary Selection (QUBO or Classical Orthogonal Greedy)
        z_candidates = self._candidate_matrix_exact(states, self.encoder)
        eff_m = min(self.num_features, z_candidates.shape[1])
        use_qubo = (
            self.selector == "ojanvu_qubo"
            or (self.selector == "auto" and self.backend is not None and hasattr(self.backend, "solve_qubo"))
        )
        q_selector = OpticalQUBOSelector(n_select=eff_m, qubo_shots=self.qubo_shots)
        if use_qubo and self.backend is not None:
            sel_res = q_selector.select(z_candidates, y_mat, backend=self.backend)
            self.qubo_variables_used_ = int(z_candidates.shape[1])
            if sel_res.job_id:
                self.provider_job_ids_.append(sel_res.job_id)
            self.billed_shots_total_ += int(sel_res.billed_shots)
            chosen = sel_res.selected_indices
        else:
            sel_res = q_selector.select(z_candidates, y_mat, backend=None)
            chosen = sel_res.selected_indices

        self.selected_indices_ = tuple(int(i) for i in chosen)
        self.selected_labels_ = tuple(self.dictionary.labels[i] for i in self.selected_indices_)
        self.network_ = self._build_network(self.selected_indices_)

        # Stage 2: Quantum Two-Copy Feature Extraction (Exact, Finite-Shot, or Planck 2 /v1/jobs)
        z_train = self._extract_selected_features(states, record_jobs=True)
        phi = np.column_stack([np.ones(len(states), dtype=np.float64), z_train])
        gram = phi.T @ phi + self.ridge * np.eye(phi.shape[1], dtype=np.float64)
        rhs = phi.T @ y_mat

        # Stage 3: Closed-Form Multi-Head Readout Solve (Optical Iterative Refinement or NumPy Cholesky)
        use_opt_lin = (
            self.head_solver == "ojanvu_linear_refined"
            or (self.head_solver == "auto" and self.backend is not None and hasattr(self.backend, "solve_linear_raw"))
        )
        if use_opt_lin and self.backend is not None:
            refiner = OpticalIterativeRefinementSolver(
                max_rounds=self.linear_refinement_rounds,
                iters_per_round=self.linear_iters_per_round,
            )
            w_cols: list[np.ndarray] = []
            for col_idx in range(rhs.shape[1]):
                lin_res = refiner.solve(self.backend, gram, rhs[:, col_idx])
                w_cols.append(lin_res.x)
                self.linear_rounds_used_ += lin_res.rounds_executed
                self.billed_shots_total_ += lin_res.billed_shots
                self.linear_residual_history_.append(list(lin_res.residual_history))
                for jid in lin_res.job_ids:
                    if jid and jid not in self.provider_job_ids_:
                        self.provider_job_ids_.append(jid)
            self.weights_ = np.column_stack(w_cols)
        else:
            self.weights_ = np.linalg.solve(gram, rhs)

        return self

    def decision_function(self, X: Any) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model must be fit before calling predict")
        single = _is_single_state(X)
        states = [X] if single else list(X)
        z_feat = self._extract_selected_features(states, record_jobs=True)
        phi = np.column_stack([np.ones(len(states), dtype=np.float64), z_feat])
        raw = phi @ self.weights_
        return raw[0] if single else raw

    def predict(self, X: Any) -> Any:
        single = _is_single_state(X)
        states = [X] if single else list(X)
        z_feat = self._extract_selected_features(states, record_jobs=True)
        assert self.weights_ is not None
        phi = np.column_stack([np.ones(len(states), dtype=np.float64), z_feat])
        raw = phi @ self.weights_

        if self.mode == "classification":
            assert self.classes_ is not None
            if self.classes_.size == 2:
                preds = np.where(raw[:, 0] >= 0.0, self.classes_[1], self.classes_[0])
            else:
                preds = self.classes_[np.argmax(raw, axis=1)]
            return preds[0] if single else preds

        if self.mode == "regression" and raw.shape[1] == 1:
            vals = raw[:, 0]
            return float(vals[0]) if single else vals
        return raw[0] if single else raw

    def evaluate(self, X: Sequence[np.ndarray | StatePrepSpec], y: Any) -> dict[str, Any]:
        preds = self.predict(X)
        if self.mode == "classification":
            y_arr = np.asarray(y).reshape(-1)
            p_arr = np.asarray(preds).reshape(-1)
            acc = float(np.mean(p_arr == y_arr))
            return {"accuracy": acc, "error_rate": 1.0 - acc, "n_samples": int(y_arr.size)}

        y_mat = self._format_targets(y, fitting=False)
        p_mat = np.asarray(preds, dtype=np.float64).reshape(y_mat.shape)
        err = p_mat - y_mat
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((y_mat - np.mean(y_mat, axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-15)
        return {
            "mse": float(np.mean(err**2)),
            "mae": float(np.mean(np.abs(err))),
            "r2": float(r2),
            "n_samples": int(y_mat.shape[0]),
            "n_targets": int(y_mat.shape[1]),
        }

    def resources(self) -> dict[str, Any]:
        enc_meta = self.encoder.resources()
        return {
            "mode": self.mode,
            "access_model": "STATE_TWO_COPY_SHARED_MEMORY",
            "input_qubits": self.encoder.input_qubits,
            "memory_qubits": self.encoder.memory_qubits,
            "copies_per_sample": 2,
            "selected_observables": list(self.selected_labels_),
            "num_selected_features": len(self.selected_labels_),
            "encoder_non_clifford_cuts": enc_meta.get("non_clifford_cuts", 0),
            "optical_qubo_variables": self.qubo_variables_used_,
            "optical_linear_refinement_rounds": self.linear_rounds_used_,
            "linear_residual_history": self.linear_residual_history_,
            "billed_shots_total": self.billed_shots_total_,
            "provider_job_ids": list(self.provider_job_ids_),
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "B_TRI_MODAL_SHARED_MEMORY_QML",
            "mode": self.mode,
            "polynomial_degree_in_rho": 2,
            "tri_modal_engines": ["/v1/solve/qubo", "/v1/jobs", "/v1/solve/linear"],
            "supports_planck2_hardware": True,
            "supports_offline_replay": True,
        }


# ---------------------------------------------------------------------------
# Family C: Classical-to-Quantum Adapters (Explicit State-Prep Cost Accounting)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassicalAngleEmbedding:
    """Explicit gate-level classical feature embedding into ``num_qubits`` qubits.

    Bills every single-qubit rotation and ``ZZ``-fused entangling block transparently in
    ``encoding_resources()`` so classical benchmarks never hide state-preparation cost.
    """

    num_qubits: int
    entangle_zz: bool = True

    def encode_spec(self, x: Sequence[float] | np.ndarray, *, label: str = "embedded_x") -> StatePrepSpec:
        vec = np.asarray(x, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(vec)) or vec.size == 0:
            raise ValueError("Classical feature vector must be finite and non-empty")
        ops: list[tuple[object, ...]] = []
        for q in range(self.num_qubits):
            v1 = float(vec[q % vec.size])
            v2 = float(vec[(q + self.num_qubits) % vec.size])
            ops.append(("ry", q, math.atan(v1) * 2.0))
            ops.append(("rz", q, math.atan(v2) * 2.0))
        if self.entangle_zz and self.num_qubits >= 2:
            for q in range(self.num_qubits - 1):
                prod = float(vec[q % vec.size] * vec[(q + 1) % vec.size])
                gamma = math.atan(prod)
                ops.append(("cx", q, q + 1))
                ops.append(("rz", q + 1, gamma))
                ops.append(("cx", q, q + 1))
        return StatePrepSpec(num_qubits=self.num_qubits, gates=tuple(ops), label=label)

    def encoding_resources(self) -> dict[str, int]:
        n_zz = (self.num_qubits - 1) if (self.entangle_zz and self.num_qubits >= 2) else 0
        return {
            "encoding_qubits": self.num_qubits,
            "encoding_single_qubit_gates": 2 * self.num_qubits + n_zz,
            "encoding_two_qubit_gates": 2 * n_zz,
            "encoding_zz_cuts_per_copy": n_zz,
        }


class ClassicalAdapterTaskModel(BaseTaskModel):
    """Classical supervised learning adapter wrapping ``ClassicalAngleEmbedding`` + ``StatePropertyTaskModel``."""

    def __init__(
        self,
        *,
        mode: str = "classification",
        num_qubits: int = 2,
        keep: Sequence[int] | None = (0,),
        entangle_zz: bool = False,
        num_features: int = 6,
        ridge: float = 1e-2,
        shots: int | None = None,
        backend: Any | None = None,
        selector: str = "auto",
        head_solver: str = "auto",
        seed: int = 0,
    ) -> None:
        self.embedding = ClassicalAngleEmbedding(num_qubits=int(num_qubits), entangle_zz=bool(entangle_zz))
        self.inner = StatePropertyTaskModel(
            mode=mode,
            input_qubits=int(num_qubits),
            keep=keep,
            num_features=num_features,
            ridge=ridge,
            shots=shots,
            backend=backend,
            selector=selector,
            head_solver=head_solver,
            seed=seed,
        )

    def _embed_batch(self, X: Sequence[Sequence[float]] | np.ndarray) -> list[StatePrepSpec]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            return [self.embedding.encode_spec(arr, label="x_0")]
        return [self.embedding.encode_spec(row, label=f"x_{i}") for i, row in enumerate(arr)]

    def fit(self, X: Any, y: Any) -> ClassicalAdapterTaskModel:
        specs = self._embed_batch(X)
        self.inner.fit(specs, y)
        return self

    def predict(self, X: Any) -> Any:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            return self.inner.predict(self.embedding.encode_spec(arr))
        return self.inner.predict(self._embed_batch(arr))

    def evaluate(self, X: Any, y: Any) -> dict[str, Any]:
        return self.inner.evaluate(self._embed_batch(X), y)

    def resources(self) -> dict[str, Any]:
        res = self.inner.resources()
        res["classical_embedding_cost_per_copy"] = self.embedding.encoding_resources()
        return res

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "C_CLASSICAL_TO_QUANTUM_ADAPTER",
            "mode": self.inner.mode,
            "explicit_encoding_cost_billed": True,
            "supports_planck2_hardware": True,
        }


class QuantumMemoryKernelModel(BaseTaskModel):
    """Two-copy quantum-memory Hilbert-Schmidt kernel ``K(x, x') = Tr[E(rho(x)) E(rho(x'))]``."""

    def __init__(
        self,
        num_qubits: int = 2,
        *,
        encoder: MemoryEncoder | None = None,
        entangle_zz: bool = False,
        shots: int | None = None,
        backend: Any | None = None,
        allow_bloch_fallback: bool = False,
        seed: int | None = None,
    ) -> None:
        self.embedding = ClassicalAngleEmbedding(num_qubits=int(num_qubits), entangle_zz=bool(entangle_zz))
        self.encoder = IdentityEncoder(int(num_qubits)) if encoder is None else encoder
        self.overlap = OverlapTaskModel(
            num_qubits=self.encoder.memory_qubits,
            shots=shots,
            backend=backend if isinstance(self.encoder, IdentityEncoder) else None,
            allow_bloch_fallback=allow_bloch_fallback,
            seed=seed,
        )
        self.train_specs_: list[StatePrepSpec] = []

    def fit(self, X: Any, y: Any = None) -> QuantumMemoryKernelModel:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("Kernel fit expects a 2D feature array (n_samples, n_features)")
        self.train_specs_ = [self.embedding.encode_spec(row, label=f"train_{i}") for i, row in enumerate(arr)]
        return self

    def _encoded_pair_state(self, spec: StatePrepSpec) -> np.ndarray | StatePrepSpec:
        if isinstance(self.encoder, IdentityEncoder) and self.overlap.backend is not None:
            return spec
        return self.encoder.encode(spec.to_density())

    def predict(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        query_specs = [self.embedding.encode_spec(row, label=f"q_{i}") for i, row in enumerate(arr)]
        ref_specs = self.train_specs_ if self.train_specs_ else query_specs
        same_grid = (ref_specs is query_specs)
        k_mat = np.zeros((len(query_specs), len(ref_specs)), dtype=np.float64)
        q_states = [self._encoded_pair_state(s) for s in query_specs]
        r_states = q_states if same_grid else [self._encoded_pair_state(s) for s in ref_specs]

        for i, qs in enumerate(q_states):
            for j, rs in enumerate(r_states):
                if same_grid and j < i:
                    k_mat[i, j] = k_mat[j, i]
                else:
                    val, _ = _extract_scalar_and_estimate(self.overlap.predict_pair(qs, rs))
                    k_mat[i, j] = val
        return k_mat

    def evaluate(self, X: Any, y: Any = None) -> dict[str, Any]:
        gram = self.predict(X)
        is_square = gram.shape[0] == gram.shape[1]
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (gram + gram.T)))) if is_square else 0.0
        return {
            "shape": list(gram.shape),
            "min_symmetric_eigenvalue": min_eig,
            "psd_within_shot_noise": bool(min_eig >= -0.15),
        }

    def resources(self) -> dict[str, Any]:
        res = self.overlap.resources()
        res["classical_embedding_cost_per_copy"] = self.embedding.encoding_resources()
        return res

    def capabilities(self) -> dict[str, Any]:
        return {
            "family": "C_TWO_COPY_MEMORY_KERNEL",
            "estimand": "K(x, x') = Tr[E(rho(x)) E(rho(x'))]",
            "explicit_encoding_cost_billed": True,
            "supports_planck2_hardware": isinstance(self.encoder, IdentityEncoder),
        }


# ---------------------------------------------------------------------------
# Public Factory Functions
# ---------------------------------------------------------------------------


def estimate_purity(
    num_qubits: int = 1,
    *,
    shots: int | None = None,
    backend: Any | None = None,
    allow_bloch_fallback: bool = False,
    seed: int | None = None,
) -> PurityTaskModel:
    return PurityTaskModel(
        num_qubits=num_qubits,
        shots=shots,
        backend=backend,
        allow_bloch_fallback=allow_bloch_fallback,
        seed=seed,
    )


def estimate_overlap(
    num_qubits: int = 1,
    *,
    shots: int | None = None,
    backend: Any | None = None,
    allow_bloch_fallback: bool = False,
    seed: int | None = None,
) -> OverlapTaskModel:
    return OverlapTaskModel(
        num_qubits=num_qubits,
        shots=shots,
        backend=backend,
        allow_bloch_fallback=allow_bloch_fallback,
        seed=seed,
    )


def estimate_subsystem_purity(
    input_qubits: int,
    keep: Sequence[int],
    *,
    shots: int | None = None,
    backend: Any | None = None,
    allow_bloch_fallback: bool = False,
    seed: int | None = None,
) -> SubsystemPurityTaskModel:
    return SubsystemPurityTaskModel(
        input_qubits=input_qubits,
        keep=keep,
        shots=shots,
        backend=backend,
        allow_bloch_fallback=allow_bloch_fallback,
        seed=seed,
    )


def estimate_renyi2_entropy(
    input_qubits: int = 1,
    *,
    keep: Sequence[int] | None = None,
    shots: int | None = None,
    backend: Any | None = None,
    purity_floor: float = 1e-6,
    allow_bloch_fallback: bool = False,
    seed: int | None = None,
) -> Renyi2EntropyTaskModel:
    return Renyi2EntropyTaskModel(
        input_qubits=input_qubits,
        keep=keep,
        shots=shots,
        backend=backend,
        purity_floor=purity_floor,
        allow_bloch_fallback=allow_bloch_fallback,
        seed=seed,
    )


def estimate_witness(
    witness: Observable,
    *,
    encoder: MemoryEncoder | None = None,
    bias: float = 0.0,
    shots: int | None = None,
    backend: Any | None = None,
    allow_bloch_fallback: bool = False,
    seed: int | None = None,
) -> WitnessTaskModel:
    return WitnessTaskModel(
        witness=witness,
        encoder=encoder,
        bias=bias,
        shots=shots,
        backend=backend,
        allow_bloch_fallback=allow_bloch_fallback,
        seed=seed,
    )


def estimate_observable_family(
    observables: dict[str, Observable],
    *,
    encoder: MemoryEncoder | None = None,
    shots: int | None = None,
    backend: Any | None = None,
    allow_bloch_fallback: bool = False,
    seed: int = 0,
) -> ObservableFamilyTaskModel:
    return ObservableFamilyTaskModel(
        observables=observables,
        encoder=encoder,
        shots=shots,
        backend=backend,
        allow_bloch_fallback=allow_bloch_fallback,
        seed=seed,
    )


def regress_state_property(**kwargs: Any) -> StatePropertyTaskModel:
    return StatePropertyTaskModel(mode="regression", **kwargs)


def classify_states(**kwargs: Any) -> StatePropertyTaskModel:
    return StatePropertyTaskModel(mode="classification", **kwargs)


def multitask_states(**kwargs: Any) -> StatePropertyTaskModel:
    return StatePropertyTaskModel(mode="multitask", **kwargs)


def classify_classical(**kwargs: Any) -> ClassicalAdapterTaskModel:
    return ClassicalAdapterTaskModel(mode="classification", **kwargs)


def regress_classical(**kwargs: Any) -> ClassicalAdapterTaskModel:
    return ClassicalAdapterTaskModel(mode="regression", **kwargs)


def quantum_kernel(
    num_qubits: int = 2,
    *,
    encoder: MemoryEncoder | None = None,
    entangle_zz: bool = False,
    shots: int | None = None,
    backend: Any | None = None,
    allow_bloch_fallback: bool = False,
    seed: int | None = None,
) -> QuantumMemoryKernelModel:
    return QuantumMemoryKernelModel(
        num_qubits=num_qubits,
        encoder=encoder,
        entangle_zz=entangle_zz,
        shots=shots,
        backend=backend,
        allow_bloch_fallback=allow_bloch_fallback,
        seed=seed,
    )
