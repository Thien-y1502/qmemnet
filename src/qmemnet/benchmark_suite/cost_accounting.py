"""Six-term quantum/classical operational cost accounting for QMemNet benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.resources import ResourceLedger


def _require_nonneg_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got bool")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative integer, got bool")
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"{name} must be an exact integer, got {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return iv


@dataclass(frozen=True)
class SixTermCostRecord:
    """Explicit six-term operational cost record separating encoding, shots, jobs, fallback, and classical time."""

    c_encode: float = 0.0
    c_quantum_shots: int = 0
    c_optical_linear_shots: int = 0
    c_optical_qubo_ising_shots: int = 0
    c_hardware_jobs: int = 0
    c_fallback_rate: float = 0.0
    c_classical_time_s: float = 0.0
    fallback_count: int = 0
    total_executions: int = 1
    notes: str = ""

    def __post_init__(self) -> None:
        c_encode = _require_nonneg_finite_float(self.c_encode, "c_encode")
        c_quantum_shots = _require_nonneg_int(self.c_quantum_shots, "c_quantum_shots")
        c_opt_lin = _require_nonneg_int(self.c_optical_linear_shots, "c_optical_linear_shots")
        c_opt_qubo = _require_nonneg_int(self.c_optical_qubo_ising_shots, "c_optical_qubo_ising_shots")
        c_hw_jobs = _require_nonneg_int(self.c_hardware_jobs, "c_hardware_jobs")
        c_fb_rate = _require_nonneg_finite_float(self.c_fallback_rate, "c_fallback_rate")
        c_cls_t = _require_nonneg_finite_float(self.c_classical_time_s, "c_classical_time_s")
        fb_cnt = _require_nonneg_int(self.fallback_count, "fallback_count")
        tot_exec = _require_nonneg_int(self.total_executions, "total_executions")

        if c_fb_rate > 1.0:
            raise ValueError(f"c_fallback_rate must be in [0.0, 1.0], got {c_fb_rate!r}")
        if fb_cnt > 0 and tot_exec < 1:
            raise ValueError("total_executions must be >= 1 when fallback_count > 0")
        if fb_cnt > tot_exec:
            raise ValueError(
                f"fallback_count ({fb_cnt}) cannot exceed total_executions ({tot_exec})"
            )
        if fb_cnt > 0 and c_fb_rate > 0.0:
            expected_rate = float(fb_cnt) / float(tot_exec)
            if not math.isclose(c_fb_rate, expected_rate, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"c_fallback_rate ({c_fb_rate}) disagrees with fallback_count/total_executions "
                    f"({fb_cnt}/{tot_exec}={expected_rate:.9g})"
                )

        object.__setattr__(self, "c_encode", c_encode)
        object.__setattr__(self, "c_quantum_shots", c_quantum_shots)
        object.__setattr__(self, "c_optical_linear_shots", c_opt_lin)
        object.__setattr__(self, "c_optical_qubo_ising_shots", c_opt_qubo)
        object.__setattr__(self, "c_hardware_jobs", c_hw_jobs)
        object.__setattr__(self, "c_fallback_rate", c_fb_rate)
        object.__setattr__(self, "c_classical_time_s", c_cls_t)
        object.__setattr__(self, "fallback_count", fb_cnt)
        object.__setattr__(self, "total_executions", tot_exec)
        object.__setattr__(self, "notes", str(self.notes))

    @property
    def total_hardware_shots(self) -> int:
        return int(
            self.c_quantum_shots
            + self.c_optical_linear_shots
            + self.c_optical_qubo_ising_shots
        )

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["total_hardware_shots"] = self.total_hardware_shots
        return out


def compute_six_term_cost(
    *,
    c_encode: float = 0.0,
    c_quantum_shots: int = 0,
    c_optical_linear_shots: int = 0,
    c_optical_qubo_ising_shots: int = 0,
    c_hardware_jobs: int = 0,
    c_fallback_rate: float | None = None,
    c_classical_time_s: float = 0.0,
    fallback_count: int = 0,
    total_executions: int = 1,
    notes: str = "",
) -> SixTermCostRecord:
    """Construct a validated ``SixTermCostRecord``, deriving fallback rate if omitted."""
    fb_cnt = _require_nonneg_int(fallback_count, "fallback_count")
    tot_exec = _require_nonneg_int(total_executions, "total_executions")
    if c_fallback_rate is None:
        if fb_cnt > 0 and tot_exec < 1:
            raise ValueError("total_executions must be >= 1 when fallback_count > 0")
        derived_rate = float(fb_cnt) / float(max(1, tot_exec))
    else:
        derived_rate = float(c_fallback_rate)

    return SixTermCostRecord(
        c_encode=c_encode,
        c_quantum_shots=c_quantum_shots,
        c_optical_linear_shots=c_optical_linear_shots,
        c_optical_qubo_ising_shots=c_optical_qubo_ising_shots,
        c_hardware_jobs=c_hardware_jobs,
        c_fallback_rate=derived_rate,
        c_classical_time_s=c_classical_time_s,
        fallback_count=fb_cnt,
        total_executions=tot_exec,
        notes=notes,
    )


class CostAccountant:
    """Accumulator and comparative auditor for six-term cost records across workflows."""

    def __init__(self) -> None:
        self._entries: dict[str, SixTermCostRecord] = {}

    def record(
        self,
        label: str,
        record: SixTermCostRecord | None = None,
        **kwargs: Any,
    ) -> SixTermCostRecord:
        key = str(label).strip()
        if not key:
            raise ValueError("CostAccountant label must be a non-empty string")
        if record is not None:
            if kwargs:
                raise ValueError("Pass either a SixTermCostRecord or keyword fields, not both")
            if not isinstance(record, SixTermCostRecord):
                raise TypeError(f"Expected SixTermCostRecord, got {type(record).__name__}")
            rec = record
        else:
            rec = compute_six_term_cost(**kwargs)
        self._entries[key] = rec
        return rec

    def from_resource_ledger(
        self,
        label: str,
        ledger: ResourceLedger,
        *,
        classical_time_s: float = 0.0,
        c_encode: float = 0.0,
        hardware_jobs: int = 1,
        optical_linear_shots: int = 0,
        optical_qubo_ising_shots: int = 0,
    ) -> SixTermCostRecord:
        if not isinstance(ledger, ResourceLedger):
            raise TypeError(f"Expected ResourceLedger, got {type(ledger).__name__}")
        jobs = _require_nonneg_int(hardware_jobs, "hardware_jobs")
        tot_exec = max(1, jobs)
        fb_cnt = tot_exec if ledger.approximate_fallback else 0
        rec = compute_six_term_cost(
            c_encode=c_encode,
            c_quantum_shots=int(ledger.billed_shots),
            c_optical_linear_shots=optical_linear_shots,
            c_optical_qubo_ising_shots=optical_qubo_ising_shots,
            c_hardware_jobs=jobs,
            c_fallback_rate=1.0 if ledger.approximate_fallback else 0.0,
            c_classical_time_s=classical_time_s,
            fallback_count=fb_cnt,
            total_executions=tot_exec,
            notes=f"execution_mode={ledger.execution_mode}; access_model={ledger.access_model}",
        )
        return self.record(label, rec)

    def summarize(self) -> dict[str, Any]:
        c_encode_total = sum(r.c_encode for r in self._entries.values())
        c_q_shots = sum(r.c_quantum_shots for r in self._entries.values())
        c_opt_lin = sum(r.c_optical_linear_shots for r in self._entries.values())
        c_opt_qubo = sum(r.c_optical_qubo_ising_shots for r in self._entries.values())
        c_hw_jobs = sum(r.c_hardware_jobs for r in self._entries.values())
        c_cls_t = sum(r.c_classical_time_s for r in self._entries.values())
        fb_cnt = sum(r.fallback_count for r in self._entries.values())
        tot_exec = sum(r.total_executions for r in self._entries.values())

        if tot_exec > 0:
            weighted_fb = sum(
                r.c_fallback_rate * r.total_executions for r in self._entries.values()
            ) / float(tot_exec)
        else:
            weighted_fb = 0.0

        tot_hw_shots = int(c_q_shots + c_opt_lin + c_opt_qubo)
        totals = {
            "c_encode": float(c_encode_total),
            "c_quantum_shots": int(c_q_shots),
            "c_optical_linear_shots": int(c_opt_lin),
            "c_optical_qubo_ising_shots": int(c_opt_qubo),
            "total_hardware_shots": tot_hw_shots,
            "c_hardware_jobs": int(c_hw_jobs),
            "c_fallback_rate": float(weighted_fb),
            "c_classical_time_s": float(c_cls_t),
            "fallback_count": int(fb_cnt),
            "total_executions": int(tot_exec),
        }
        return {
            "num_entries": len(self._entries),
            **totals,
            "totals": totals,
            "entries": {k: v.as_dict() for k, v in self._entries.items()},
        }

    def compare(self, baseline: CostAccountant | SixTermCostRecord) -> dict[str, Any]:
        proposed_sum = self.summarize()
        if isinstance(baseline, SixTermCostRecord):
            base_acc = CostAccountant()
            base_acc.record("baseline", baseline)
            base_sum = base_acc.summarize()
        elif isinstance(baseline, CostAccountant):
            base_sum = baseline.summarize()
        else:
            raise TypeError(
                f"compare expects CostAccountant or SixTermCostRecord, got {type(baseline).__name__}"
            )

        p_shots = int(proposed_sum["total_hardware_shots"])
        b_shots = int(base_sum["total_hardware_shots"])
        if p_shots > 0:
            shot_compression: float | None = float(b_shots) / float(p_shots)
        elif b_shots == 0:
            shot_compression = 1.0
        else:
            shot_compression = None

        p_jobs = int(proposed_sum["c_hardware_jobs"])
        b_jobs = int(base_sum["c_hardware_jobs"])
        if p_jobs > 0:
            job_reduction: float | None = float(b_jobs) / float(p_jobs)
        elif b_jobs == 0:
            job_reduction = 1.0
        else:
            job_reduction = None

        return {
            "proposed_totals": proposed_sum["totals"],
            "baseline_totals": base_sum["totals"],
            "shot_compression_ratio": shot_compression,
            "job_reduction_ratio": job_reduction,
            "fallback_rate_delta": float(proposed_sum["c_fallback_rate"] - base_sum["c_fallback_rate"]),
            "classical_time_delta_s": float(
                proposed_sum["c_classical_time_s"] - base_sum["c_classical_time_s"]
            ),
        }

    def export_json(
        self,
        path: str | Path,
        *,
        sha256_path: str | Path | None = None,
    ) -> dict[str, str]:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summarize()
        canonical = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)
        out_path.write_text(canonical + "\n", encoding="utf-8")
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        res = {"json_path": str(out_path), "sha256": digest}
        if sha256_path is not None:
            s_path = Path(sha256_path)
            s_path.parent.mkdir(parents=True, exist_ok=True)
            s_path.write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")
            res["sha256_path"] = str(s_path)
        return res


__all__ = [
    "CostAccountant",
    "SixTermCostRecord",
    "compute_six_term_cost",
]
