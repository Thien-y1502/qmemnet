"""Job, Result, Receipt, and Secret-Redacted Error types for the qmemnet.ojanvu SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import re
from typing import Any, Callable, Mapping

import numpy as np

_OJ_SECRET_RE = re.compile(r"oj_(?:live|test)_[A-Za-z0-9_\-]+")


def canonical_sha256(payload: Any) -> str:
    """Compute a deterministic canonical JSON SHA-256 hex digest."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def redact_secret(text: str, api_key: str | None = None) -> str:
    """Scrub any Ojanvu secret key from exception messages, headers, and logs."""
    out = _OJ_SECRET_RE.sub("[REDACTED]", str(text))
    candidates = [api_key, os.environ.get("OJANVU_API_KEY")]
    for secret in candidates:
        if isinstance(secret, str) and secret.strip():
            out = out.replace(secret.strip(), "[REDACTED]")
    return out


class OjanvuAPIError(RuntimeError):
    """Fail-closed Ojanvu API / transport exception with automatic API-key redaction."""

    def __init__(self, message: str, *, status_code: int | None = None, api_key: str | None = None) -> None:
        clean = redact_secret(message, api_key=api_key)
        super().__init__(clean)
        self.status_code = status_code


@dataclass(frozen=True)
class OjanvuQUBOResult:
    """Result returned by ``backend.solve_qubo`` and ``backend.solve_bqm_hybrid``."""

    job_id: str
    bitstring: str
    solution: np.ndarray
    energy: float
    billed_shots: int
    execution_time_s: float | None = None
    receipt_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def receipt(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "solver": "qubo",
            "n_vars": len(self.bitstring),
            "bitstring": self.bitstring,
            "energy": self.energy,
            "billed_shots": self.billed_shots,
            "execution_time_s": self.execution_time_s,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class OjanvuIsingResult:
    """Result returned by ``backend.solve_ising`` (minimizing ``-s^T J s - h^T s``)."""

    job_id: str
    spins: np.ndarray
    bitstring: str
    energy: float
    billed_shots: int
    execution_time_s: float | None = None
    receipt_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def receipt(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "solver": "ising",
            "n_spins": int(self.spins.size),
            "spins": [int(v) for v in self.spins],
            "bitstring": self.bitstring,
            "energy": self.energy,
            "billed_shots": self.billed_shots,
            "execution_time_s": self.execution_time_s,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class OjanvuLinearRawResult:
    """Single-round raw result returned by ``backend.solve_linear_raw`` (``POST /v1/solve/linear``)."""

    job_id: str
    x: np.ndarray
    residual_norm: float
    iterations: int
    billed_shots: int
    execution_time_s: float | None = None
    receipt_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def receipt(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "solver": "linear_cv_inv",
            "dimension": int(self.x.size),
            "residual_norm": self.residual_norm,
            "iterations": self.iterations,
            "billed_shots": self.billed_shots,
            "execution_time_s": self.execution_time_s,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class OjanvuHamiltonianResult:
    """Result returned by ``backend.solve_hamiltonian`` (``POST /v1/solve/hamiltonian``)."""

    job_id: str
    ground_energy: float
    optimal_params: tuple[float, ...]
    billed_shots: int
    execution_time_s: float | None = None
    receipt_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def receipt(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "solver": "hamiltonian",
            "ground_energy": self.ground_energy,
            "num_params": len(self.optimal_params),
            "billed_shots": self.billed_shots,
            "execution_time_s": self.execution_time_s,
            "receipt_sha256": self.receipt_sha256,
        }


@dataclass(frozen=True)
class OjanvuCircuitAnalysisResult:
    """Zero-shot pre-flight circuit analysis returned by ``POST /v1/analyze``."""

    feasibility: str
    badge: str
    execution_regime: str
    summary: str
    qubits: int
    depth: int = 0
    two_qubit_gates: int = 0
    non_clifford_ops: int = 0
    uses_circuit_cutting: bool = False
    cut_count: int = 0
    max_cut_budget: int = 40
    gamma_overhead: float | None = None
    packed_subcircuits: int | None = None
    readout_twirled: bool | None = None
    estimated_runtime_sec: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def will_fallback(self) -> bool:
        return self.execution_regime.upper() in {
            "NATIVE_BLOCH",
            "NATIVE_BLOCH_FALLBACK",
            "CQO_BLOCH_OPTICAL",
            "BLOCH_FALLBACK",
        }


@dataclass(frozen=True)
class OjanvuDeviceCapabilities:
    """Live processor capability profile parsed from ``GET /v1/devices``."""

    device_id: str
    name: str
    device_model: str
    status: str
    optical_status: str
    max_qubits: int
    max_qubo_vars: int
    max_hybrid_qubo_vars: int
    default_bit_order: str
    supported_bit_orders: tuple[str, ...]
    native_gates: tuple[str, ...]
    hybrid_max_cuts: int = 40
    verified_quantum_volume: int = 16
    verified_quops_q: int = 30
    dense_qubo_vars: int = 512
    max_linear_dim: int = 64
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OjanvuCircuitExperimentResult:
    """Single compiled circuit result normalized to Qiskit little-endian bitstrings ``c[N-1]...c[0]``."""

    name: str
    job_id: str
    num_qubits: int
    shots: int
    billed_shots: int
    counts: dict[str, int]
    execution_mode: str
    non_clifford_cuts: int
    qasm_sha256: str
    receipt_sha256: str
    qec_telemetry: dict[str, Any] = field(default_factory=dict)
    execution_time_s: float | None = None
    device_id: str = "planck2"
    gamma_overhead: float | None = None
    packed_subcircuits: int | None = None
    readout_twirled: bool | None = None

    def receipt(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "name": self.name,
            "job_id": self.job_id,
            "device_id": self.device_id,
            "num_qubits": self.num_qubits,
            "shots": self.shots,
            "billed_shots": self.billed_shots,
            "counts": dict(self.counts),
            "counts_sha256": canonical_sha256(self.counts),
            "qasm_sha256": self.qasm_sha256,
            "receipt_sha256": self.receipt_sha256,
            "execution_mode": self.execution_mode,
            "non_clifford_cuts": self.non_clifford_cuts,
            "qec_telemetry": dict(self.qec_telemetry),
            "execution_time_s": self.execution_time_s,
        }
        if self.gamma_overhead is not None:
            rec["gamma_overhead"] = self.gamma_overhead
        if self.packed_subcircuits is not None:
            rec["packed_subcircuits"] = self.packed_subcircuits
        if self.readout_twirled is not None:
            rec["readout_twirled"] = self.readout_twirled
        return rec


@dataclass(frozen=True)
class OjanvuResult:
    """Qiskit-idiomatic circuit execution result container returned by ``OjanvuJob.result()``."""

    backend_name: str
    experiments: tuple[OjanvuCircuitExperimentResult, ...]
    bit_order: str = "little"

    @property
    def success(self) -> bool:
        return len(self.experiments) > 0

    @property
    def billed_shots(self) -> int:
        return sum(exp.billed_shots for exp in self.experiments)

    def _resolve_exp(self, experiment: int | str = 0) -> OjanvuCircuitExperimentResult:
        if isinstance(experiment, int):
            if not (0 <= experiment < len(self.experiments)):
                raise IndexError(f"Experiment index {experiment} out of range (count={len(self.experiments)})")
            return self.experiments[experiment]
        for exp in self.experiments:
            if exp.name == experiment or exp.job_id == experiment:
                return exp
        raise KeyError(f"No experiment matching {experiment!r}")

    def get_counts(self, experiment: int | str | None = None) -> dict[str, int] | list[dict[str, int]]:
        """Return histogram counts in standard Qiskit ``c[N-1]...c[0]`` order."""
        if experiment is None:
            if len(self.experiments) == 1:
                return dict(self.experiments[0].counts)
            return [dict(e.counts) for e in self.experiments]
        return dict(self._resolve_exp(experiment).counts)

    def quasi_dists(self, experiment: int | str | None = None) -> dict[str, float] | list[dict[str, float]]:
        """Return normalized empirical probability distributions."""
        def _norm(c: Mapping[str, int]) -> dict[str, float]:
            tot = max(1, sum(c.values()))
            return {k: float(v) / tot for k, v in c.items()}

        if experiment is None:
            if len(self.experiments) == 1:
                return _norm(self.experiments[0].counts)
            return [_norm(e.counts) for e in self.experiments]
        return _norm(self._resolve_exp(experiment).counts)

    def execution_mode(self, experiment: int | str = 0) -> str:
        return self._resolve_exp(experiment).execution_mode

    def qec_telemetry(self, experiment: int | str = 0) -> dict[str, Any]:
        return dict(self._resolve_exp(experiment).qec_telemetry)

    def receipt(self, experiment: int | str | None = None) -> dict[str, Any] | list[dict[str, Any]]:
        if experiment is None:
            if len(self.experiments) == 1:
                return self.experiments[0].receipt()
            return [e.receipt() for e in self.experiments]
        return self._resolve_exp(experiment).receipt()


class OjanvuJob:
    """Qiskit-idiomatic handle for an Ojanvu Planck 2 or Replay circuit execution."""

    def __init__(
        self,
        job_ids: tuple[str, ...],
        *,
        backend_name: str,
        resolver: Callable[[float], OjanvuResult],
        canceller: Callable[[], bool] | None = None,
        status_fn: Callable[[], str] | None = None,
    ) -> None:
        self._job_ids = tuple(job_ids)
        self._backend_name = backend_name
        self._resolver = resolver
        self._canceller = canceller
        self._status_fn = status_fn
        self._cached_result: OjanvuResult | None = None

    def job_id(self) -> str:
        return ",".join(self._job_ids)

    @property
    def job_ids(self) -> tuple[str, ...]:
        return self._job_ids

    def status(self) -> str:
        if self._cached_result is not None:
            return "COMPLETED"
        if self._status_fn is not None:
            return self._status_fn()
        return "COMPLETED"

    def done(self) -> bool:
        return self.status().upper() == "COMPLETED"

    def cancel(self) -> bool:
        if self._canceller is not None:
            return self._canceller()
        return False

    def result(self, timeout: float = 120.0) -> OjanvuResult:
        if self._cached_result is None:
            self._cached_result = self._resolver(float(timeout))
        return self._cached_result

    def __repr__(self) -> str:
        return f"OjanvuJob(id={self.job_id()!r}, backend={self._backend_name!r}, status={self.status()!r})"
