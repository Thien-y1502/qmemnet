"""Standardized 6-baseline evaluation harness and split-leakage guard for QMemNet v3.1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from ..core.resources import ResourceLedger
from .cost_accounting import CostAccountant, SixTermCostRecord
from .statistics import (
    PairedComparisonResult,
    holm_bonferroni_adjust,
    paired_statistical_comparison,
)

if TYPE_CHECKING:  # pragma: no cover
    from ..hub.registry import BenchmarkHarness, DomainApplication


def _to_json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays, dataclasses, tuples, sets, and Paths into canonical JSON types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Benchmark report contains non-finite float: {obj!r}")
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Benchmark report contains non-finite NumPy float: {val!r}")
        return val
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, ResourceLedger):
        return _to_json_safe(obj.as_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_to_json_safe(x) for x in obj), key=lambda x: json.dumps(x, sort_keys=True))
    return repr(obj)


def _canonical_sha256(payload: Any) -> str:
    canonical = json.dumps(
        _to_json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

STANDARD_BASELINE_ROLES: tuple[str, ...] = (
    "naive_heuristic",
    "closest_prior",
    "dequantized_or_classical_memory",
    "strong_classical",
    "isolated_ablation",
    "negative_control",
)


class SplitLeakageError(ValueError):
    """Raised fail-closed when train/val/cal/test splits are empty, mismatched, or overlapping."""


def _canonical_id_token(item: Any) -> str:
    if isinstance(item, (str, int, np.integer)):
        return f"{type(item).__name__}:{item}"
    return json.dumps(_to_json_safe(item), sort_keys=True, separators=(",", ":"))


class SplitLeakageGuard:
    """Fail-closed verification of disjoint sample IDs and feature arrays across splits."""

    @staticmethod
    def check_disjoint_ids(
        train_ids: Sequence[Any],
        test_ids: Sequence[Any],
        *,
        val_ids: Sequence[Any] = (),
        cal_ids: Sequence[Any] = (),
        allow_empty_val: bool = True,
    ) -> dict[str, Any]:
        tr_tokens = [_canonical_id_token(x) for x in train_ids]
        te_tokens = [_canonical_id_token(x) for x in test_ids]
        va_tokens = [_canonical_id_token(x) for x in val_ids]
        ca_tokens = [_canonical_id_token(x) for x in cal_ids]

        if not tr_tokens:
            raise SplitLeakageError("train_ids must not be empty")
        if not te_tokens:
            raise SplitLeakageError("test_ids must not be empty")
        if not allow_empty_val and not va_tokens:
            raise SplitLeakageError("val_ids must not be empty when allow_empty_val=False")

        sets = {
            "train": set(tr_tokens),
            "val": set(va_tokens),
            "cal": set(ca_tokens),
            "test": set(te_tokens),
        }

        pairs = [
            ("train", "test"),
            ("val", "test"),
            ("cal", "test"),
            ("train", "val"),
            ("train", "cal"),
            ("val", "cal"),
        ]
        for left, right in pairs:
            overlap = sets[left] & sets[right]
            if overlap:
                sample = sorted(overlap)[:5]
                raise SplitLeakageError(
                    f"Split leakage detected: {left} and {right} share {len(overlap)} ID(s), e.g. {sample}"
                )

        split_sha256 = hashlib.sha256(
            json.dumps(
                {
                    "train": sorted(sets["train"]),
                    "val": sorted(sets["val"]),
                    "cal": sorted(sets["cal"]),
                    "test": sorted(sets["test"]),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        return {
            "passed": True,
            "overlap_count": 0,
            "n_train": len(tr_tokens),
            "n_val": len(va_tokens),
            "n_cal": len(ca_tokens),
            "n_test": len(te_tokens),
            "split_sha256": split_sha256,
        }

    @staticmethod
    def _normalize_2d_float64(arr: Any, name: str) -> np.ndarray:
        mat = np.asarray(arr, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat.reshape(-1, 1)
        if mat.ndim != 2:
            raise SplitLeakageError(f"{name} must be 2D, got shape {mat.shape}")
        if mat.shape[0] < 1 or mat.shape[1] < 1:
            raise SplitLeakageError(f"{name} must be non-empty, got shape {mat.shape}")
        if not np.all(np.isfinite(mat)):
            raise SplitLeakageError(f"{name} contains non-finite values (NaN or Inf)")
        return mat

    @staticmethod
    def _check_pair_disjoint(
        left: np.ndarray,
        right: np.ndarray,
        left_name: str,
        right_name: str,
        atol: float,
    ) -> float:
        # Continuous Euclidean cKDTree check guarantees zero grid-boundary misses
        tree = cKDTree(left)
        dists, _ = tree.query(right, k=1)
        min_dist = float(np.min(dists))
        overlap_mask = dists <= atol
        n_overlap = int(np.sum(overlap_mask))
        if n_overlap > 0:
            raise SplitLeakageError(
                f"Feature array leakage detected between {left_name} and {right_name}: "
                f"{n_overlap} sample(s) within Euclidean atol={atol} (min_dist={min_dist:.3e})"
            )
        return min_dist

    @staticmethod
    def check_disjoint_arrays(
        X_train: np.ndarray,
        X_test: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        atol: float = 1e-12,
    ) -> dict[str, Any]:
        atol_f = float(atol)
        if not np.isfinite(atol_f) or atol_f < 0.0:
            raise SplitLeakageError(f"atol must be finite and >= 0, got {atol!r}")

        tr = SplitLeakageGuard._normalize_2d_float64(X_train, "X_train")
        te = SplitLeakageGuard._normalize_2d_float64(X_test, "X_test")
        if tr.shape[1] != te.shape[1]:
            raise SplitLeakageError(
                f"Feature dimension mismatch: X_train has {tr.shape[1]} features, "
                f"X_test has {te.shape[1]}"
            )

        min_dists = [SplitLeakageGuard._check_pair_disjoint(tr, te, "X_train", "X_test", atol_f)]
        n_val = 0
        if X_val is not None:
            va = SplitLeakageGuard._normalize_2d_float64(X_val, "X_val")
            if va.shape[1] != tr.shape[1]:
                raise SplitLeakageError(
                    f"Feature dimension mismatch: X_train has {tr.shape[1]} features, "
                    f"X_val has {va.shape[1]}"
                )
            n_val = int(va.shape[0])
            min_dists.append(SplitLeakageGuard._check_pair_disjoint(va, te, "X_val", "X_test", atol_f))
            min_dists.append(SplitLeakageGuard._check_pair_disjoint(tr, va, "X_train", "X_val", atol_f))

        return {
            "passed": True,
            "overlap_count": 0,
            "n_train": int(tr.shape[0]),
            "n_val": n_val,
            "n_test": int(te.shape[0]),
            "n_features": int(tr.shape[1]),
            "atol": atol_f,
            "min_pair_distance": float(min(min_dists)),
        }


@dataclass(frozen=True)
class BaselineEntry:
    """Typed container binding a baseline trajectory/vector to one of the 6 standard roles."""

    role: str
    name: str
    values: np.ndarray
    cost: SixTermCostRecord | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        role_s = str(self.role).strip()
        if role_s not in STANDARD_BASELINE_ROLES:
            raise ValueError(
                f"Invalid baseline role {self.role!r}. Expected one of {STANDARD_BASELINE_ROLES}"
            )
        name_s = str(self.name).strip()
        if not name_s:
            raise ValueError("BaselineEntry.name must be a non-empty string")
        arr = np.asarray(self.values, dtype=np.float64)
        if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"BaselineEntry {name_s!r} values must be a finite 1D array with length >= 2"
            )
        if self.cost is not None and not isinstance(self.cost, SixTermCostRecord):
            raise TypeError(f"cost must be SixTermCostRecord or None, got {type(self.cost).__name__}")

        object.__setattr__(self, "role", role_s)
        object.__setattr__(self, "name", name_s)
        object.__setattr__(self, "values", arr)
        object.__setattr__(self, "notes", str(self.notes))


class StandardizedBenchmarkSuite:
    """Reproducible 6-baseline paired statistical and six-term cost benchmark suite."""

    SCHEMA_VERSION: str = "qmemnet.benchmark_suite.v3.1"

    def __init__(
        self,
        *,
        seed: int = 2026,
        n_resamples: int = 10_000,
        alpha: float = 0.05,
        require_all_six_roles: bool = True,
    ) -> None:
        self.seed = int(seed)
        self.n_resamples = int(n_resamples)
        self.alpha = float(alpha)
        self.require_all_six_roles = bool(require_all_six_roles)
        if self.n_resamples < 1:
            raise ValueError(f"n_resamples must be >= 1, got {n_resamples!r}")
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    @staticmethod
    def _coerce_baseline(
        key: str,
        raw: BaselineEntry | Mapping[str, Any] | Sequence[float] | np.ndarray,
    ) -> BaselineEntry:
        if isinstance(raw, BaselineEntry):
            return raw
        if isinstance(raw, Mapping):
            role = str(raw.get("role", key)).strip()
            name = str(raw.get("name", key)).strip()
            vals = raw["values"]
            cost = raw.get("cost")
            notes = str(raw.get("notes", ""))
            return BaselineEntry(role=role, name=name, values=vals, cost=cost, notes=notes)
        return BaselineEntry(role=str(key).strip(), name=str(key).strip(), values=raw)

    def evaluate(
        self,
        proposed_name: str,
        proposed_values: Sequence[float] | np.ndarray,
        baselines: Mapping[str, BaselineEntry | Mapping[str, Any] | Sequence[float] | np.ndarray],
        *,
        suite_id: str = "benchmark",
        metric_name: str = "metric",
        orientation: str = "minimize",
        statistical_unit: str = "sample",
        proposed_cost: SixTermCostRecord | None = None,
        split_audit: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        p_name = str(proposed_name).strip()
        if not p_name:
            raise ValueError("proposed_name must be a non-empty string")
        p_arr = np.asarray(proposed_values, dtype=np.float64)
        if p_arr.ndim != 1 or p_arr.size < 2 or not np.all(np.isfinite(p_arr)):
            raise ValueError("proposed_values must be a finite 1D array with length >= 2")

        orient = str(orientation).strip().lower()
        if orient not in ("minimize", "maximize"):
            raise ValueError(f"orientation must be 'minimize' or 'maximize', got {orientation!r}")

        if split_audit is not None:
            if not isinstance(split_audit, Mapping) or split_audit.get("passed") is not True:
                raise SplitLeakageError(
                    "split_audit failed or is invalid: SplitLeakageGuard verification required"
                )

        if not baselines:
            raise ValueError("baselines mapping must not be empty")

        entries: list[BaselineEntry] = []
        for k, v in baselines.items():
            entry = self._coerce_baseline(str(k), v)
            if entry.values.size != p_arr.size:
                raise ValueError(
                    f"Length mismatch between {p_name!r} ({p_arr.size}) and baseline "
                    f"{entry.name!r} ({entry.values.size})"
                )
            entries.append(entry)

        covered_roles = {e.role for e in entries}
        if self.require_all_six_roles:
            missing = [r for r in STANDARD_BASELINE_ROLES if r not in covered_roles]
            if missing:
                raise ValueError(
                    f"StandardizedBenchmarkSuite requires all 6 baseline roles; missing: {missing}"
                )

        raw_comparisons: list[PairedComparisonResult] = []
        for idx, entry in enumerate(entries):
            cmp_res = paired_statistical_comparison(
                p_arr,
                entry.values,
                name_a=p_name,
                name_b=entry.name,
                role_b=entry.role,
                metric=metric_name,
                orientation=orient,
                n_resamples=self.n_resamples,
                alpha=self.alpha,
                seed=self.seed + idx,
            )
            raw_comparisons.append(cmp_res)

        adjusted_comparisons = holm_bonferroni_adjust(
            raw_comparisons,
            p_key="wilcoxon_p_raw",
            alpha=self.alpha,
        )

        # Six-term cost accounting summary
        prop_acc = CostAccountant()
        if proposed_cost is not None:
            prop_acc.record(p_name, proposed_cost)
        base_costs: dict[str, Any] = {}
        cost_comparisons: dict[str, Any] = {}
        for entry in entries:
            if entry.cost is not None:
                base_costs[entry.name] = entry.cost.as_dict()
                if proposed_cost is not None:
                    cost_comparisons[entry.name] = prop_acc.compare(entry.cost)

        input_payload = _to_json_safe(
            {
                "suite_id": str(suite_id),
                "seed": self.seed,
                "n_resamples": self.n_resamples,
                "alpha": self.alpha,
                "metric_name": str(metric_name),
                "orientation": orient,
                "statistical_unit": str(statistical_unit),
                "proposed_name": p_name,
                "proposed_values": p_arr,
                "baselines": [
                    {
                        "role": e.role,
                        "name": e.name,
                        "values": e.values,
                        "notes": e.notes,
                    }
                    for e in entries
                ],
                "split_audit": dict(split_audit or {}),
                "metadata": dict(metadata or {}),
            }
        )
        input_sha256 = _canonical_sha256(input_payload)

        proposed_summary = _to_json_safe(
            {
                "name": p_name,
                "n_units": int(p_arr.size),
                "mean": float(np.mean(p_arr)),
                "sd": float(np.std(p_arr, ddof=1)),
                "median": float(np.median(p_arr)),
                "min": float(np.min(p_arr)),
                "max": float(np.max(p_arr)),
                "values": p_arr,
            }
        )
        baselines_summary = _to_json_safe(
            {
                e.name: {
                    "role": e.role,
                    "name": e.name,
                    "n_units": int(e.values.size),
                    "mean": float(np.mean(e.values)),
                    "sd": float(np.std(e.values, ddof=1)),
                    "median": float(np.median(e.values)),
                    "notes": e.notes,
                }
                for e in entries
            }
        )
        cost_accounting_payload = _to_json_safe(
            {
                "proposed_cost": proposed_cost.as_dict() if proposed_cost is not None else None,
                "proposed_summary": prop_acc.summarize() if proposed_cost is not None else None,
                "baseline_costs": base_costs,
                "cost_comparisons": cost_comparisons,
            }
        )
        output_payload = _to_json_safe(
            {
                "proposed": proposed_summary,
                "baselines": baselines_summary,
                "comparisons": adjusted_comparisons,
                "cost_accounting": cost_accounting_payload,
            }
        )
        output_sha256 = _canonical_sha256(output_payload)

        report_core = _to_json_safe(
            {
                "schema_version": self.SCHEMA_VERSION,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "suite_id": str(suite_id),
                "seed": self.seed,
                "n_resamples": self.n_resamples,
                "alpha": self.alpha,
                "metric_name": str(metric_name),
                "orientation": orient,
                "statistical_unit": str(statistical_unit),
                "n_paired_units": int(p_arr.size),
                "roles_covered": sorted(covered_roles),
                "proposed": output_payload["proposed"],
                "baselines": output_payload["baselines"],
                "comparisons": output_payload["comparisons"],
                "cost_accounting": output_payload["cost_accounting"],
                "split_audit": dict(split_audit) if split_audit is not None else None,
                "metadata": dict(metadata or {}),
            }
        )
        report_sha256 = _canonical_sha256(report_core)
        report = dict(report_core)
        report["integrity"] = {
            "algorithm": "sha256",
            "input_sha256": input_sha256,
            "output_sha256": output_sha256,
            "report_sha256": report_sha256,
        }
        return report

    def run_app_with_controls(
        self,
        app: DomainApplication,
        *,
        proposed_values: Sequence[float] | np.ndarray,
        baselines: Mapping[str, BaselineEntry | Mapping[str, Any] | Sequence[float] | np.ndarray],
        hub_harness: BenchmarkHarness | None = None,
        suite_id: str | None = None,
        metric_name: str = "metric",
        orientation: str = "minimize",
        statistical_unit: str = "sample",
        proposed_cost: SixTermCostRecord | None = None,
        split_audit: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        from ..hub.registry import BenchmarkHarness, DomainApplication

        if not isinstance(app, DomainApplication):
            raise TypeError(f"Expected DomainApplication, got {type(app).__name__}")

        harness = BenchmarkHarness(seed=self.seed) if hub_harness is None else hub_harness
        hub_report = harness.run(app)
        ledger = app.resources()

        eff_cost = proposed_cost
        if eff_cost is None:
            acc = CostAccountant()
            eff_cost = acc.from_resource_ledger(
                app.app_name,
                ledger,
                classical_time_s=float(hub_report.get("timing", {}).get("total_seconds", 0.0)),
                c_encode=float(ledger.two_qubit_gates or 0),
                hardware_jobs=max(1, len(ledger.provider_job_ids)) if ledger.qpu_validated else 0,
            )

        merged_meta = dict(metadata or {})
        merged_meta["hub_application"] = app.metadata()
        merged_meta["hub_report_integrity"] = hub_report.get("integrity")
        merged_meta["hub_preflight_verdict"] = hub_report.get("preflight_audit", {}).get("verdict")
        merged_meta["hub_classical_comparison"] = hub_report.get("classical_comparison")

        return self.evaluate(
            proposed_name=app.app_name,
            proposed_values=proposed_values,
            baselines=baselines,
            suite_id=suite_id or app.app_name,
            metric_name=metric_name,
            orientation=orientation,
            statistical_unit=statistical_unit,
            proposed_cost=eff_cost,
            split_audit=split_audit,
            metadata=merged_meta,
        )

    @staticmethod
    def verify_report_sha256(report: Mapping[str, Any]) -> bool:
        integrity = report.get("integrity")
        if not isinstance(integrity, Mapping):
            return False
        expected_out = integrity.get("output_sha256")
        expected_rep = integrity.get("report_sha256")
        if not expected_out or not expected_rep:
            return False

        output_payload = {
            "proposed": report.get("proposed"),
            "baselines": report.get("baselines"),
            "comparisons": report.get("comparisons"),
            "cost_accounting": report.get("cost_accounting"),
        }
        if _canonical_sha256(output_payload) != expected_out:
            return False

        core = {k: v for k, v in report.items() if k != "integrity"}
        return _canonical_sha256(core) == expected_rep

    @staticmethod
    def export_report(
        report: Mapping[str, Any],
        json_path: str | Path,
        *,
        csv_path: str | Path | None = None,
        sha256_path: str | Path | None = None,
    ) -> dict[str, str]:
        import csv

        j_path = Path(json_path)
        j_path.parent.mkdir(parents=True, exist_ok=True)
        safe_report = _to_json_safe(report)
        j_path.write_text(
            json.dumps(safe_report, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        out: dict[str, str] = {"json_path": str(j_path)}

        if csv_path is not None:
            c_path = Path(csv_path)
            c_path.parent.mkdir(parents=True, exist_ok=True)
            rows = safe_report.get("comparisons") or []
            if rows:
                fieldnames = list(rows[0].keys())
                with c_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
            else:
                c_path.write_text("", encoding="utf-8")
            out["csv_path"] = str(c_path)

        rep_sha = str((safe_report.get("integrity") or {}).get("report_sha256") or _canonical_sha256(safe_report))
        out["report_sha256"] = rep_sha
        if sha256_path is not None:
            s_path = Path(sha256_path)
            s_path.parent.mkdir(parents=True, exist_ok=True)
            s_path.write_text(f"{rep_sha}  {j_path.name}\n", encoding="utf-8")
            out["sha256_path"] = str(s_path)

        return out


__all__ = [
    "BaselineEntry",
    "STANDARD_BASELINE_ROLES",
    "SplitLeakageError",
    "SplitLeakageGuard",
    "StandardizedBenchmarkSuite",
]
