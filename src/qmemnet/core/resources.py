"""Explicit resource ledgers and shot-budget guards for auditable quantum comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import threading
from typing import Any


class ShotBudgetExceededError(RuntimeError):
    """Raised fail-closed when a job would exceed the configured live shot budget."""


@dataclass(frozen=True)
class ResourceLedger:
    """Complete operational resource accounting for a QMemNet evaluation or comparison."""

    access_model: str = "STATE_TWO_COPY"
    input_qubits: int = 1
    memory_qubits: int = 1
    copies_per_prediction: int = 2
    shots_per_prediction: int | None = None
    ancilla_qubits: int = 0
    classical_record_bits: int = 0
    two_qubit_gates: int | None = 0
    non_clifford_cuts: int = 0
    circuit_depth: int | None = 0
    readout_bound: float = 1.0
    execution_mode: str = "EXACT_SIMULATOR"
    billed_shots: int = 0
    optical_qubo_variables: int = 0
    optical_linear_refinement_rounds: int = 0
    approximate_fallback: bool = False
    qpu_validated: bool = False
    provider_job_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.input_qubits < 1 or self.memory_qubits < 0 or self.ancilla_qubits < 0:
            raise ValueError("qubit counts are invalid")
        if self.copies_per_prediction < 1:
            raise ValueError("copies_per_prediction must be positive")
        if self.shots_per_prediction is not None and self.shots_per_prediction < 1:
            raise ValueError("shots_per_prediction must be positive when provided")
        if self.classical_record_bits < 0 or self.non_clifford_cuts < 0 or self.billed_shots < 0:
            raise ValueError("resource counts must be non-negative")
        if self.readout_bound <= 0:
            raise ValueError("readout_bound must be positive")

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["provider_job_ids"] = list(self.provider_job_ids)
        return out


@dataclass
class ShotBudgetGuard:
    """Thread-safe shot-quota limiter enforcing a strict upper bound on live cloud QPU usage."""

    max_shots: int = 4500
    consumed_shots: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.max_shots < 0:
            raise ValueError("max_shots must be non-negative")

    @property
    def remaining_shots(self) -> int:
        with self._lock:
            return max(0, self.max_shots - self.consumed_shots)

    def check_available(self, estimated_shots: int, *, endpoint: str = "/v1/jobs") -> None:
        est = int(estimated_shots)
        if est < 0:
            raise ValueError("estimated_shots must be non-negative")
        with self._lock:
            if self.consumed_shots + est > self.max_shots:
                raise ShotBudgetExceededError(
                    f"ShotBudgetGuard blocked {endpoint}: requesting {est} shots with "
                    f"{self.consumed_shots}/{self.max_shots} already consumed."
                )

    def record(self, actual_shots: int, *, endpoint: str, job_id: str) -> None:
        act = max(0, int(actual_shots))
        with self._lock:
            self.consumed_shots += act
            self.events.append(
                {
                    "endpoint": endpoint,
                    "job_id": job_id,
                    "billed_shots": act,
                    "cumulative_shots": self.consumed_shots,
                }
            )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_shots": self.max_shots,
                "consumed_shots": self.consumed_shots,
                "remaining_guard_shots": max(0, self.max_shots - self.consumed_shots),
                "job_count": len(self.events),
                "events": list(self.events),
            }
