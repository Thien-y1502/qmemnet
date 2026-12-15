"""Shared infrastructure, fail-closed ShotBudgetGuard, receipt ledger, and statistics for QMemNet v2.0 Campaign."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from qmemnet.ojanvu import OjanvuBackend, OjanvuProvider
from qmemnet.ojanvu.job import canonical_sha256, redact_secret

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results_v2"
AUDITS_DIR = RESULTS_DIR / "audits"
PREFLIGHT_PATH = RESULTS_DIR / "preflight_calibration.json"
RECEIPTS_JSONL = RESULTS_DIR / "live_receipts.jsonl"
FIXTURE_PATH = REPO_ROOT / "src" / "qmemnet" / "ojanvu" / "fixtures" / "recorded_planck2_replay.json"

HARD_SHOT_CAP = 9500
FROZEN_SEED = 20261215
BOOTSTRAP_RESAMPLES = 10000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return sha256_file(path)


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = redact_secret(json.dumps(obj, indent=2)) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def load_preflight() -> dict[str, Any]:
    if not PREFLIGHT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {PREFLIGHT_PATH}. Run preflight_planck2_v2.py first before executing live suites."
        )
    return json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))


def get_campaign_baseline_used_shots() -> int:
    pf = load_preflight()
    return int(pf["auth_me_before"]["used_shots"])


def get_calibrated_bit_order() -> str:
    pf = load_preflight()
    bo_2q = str(pf["canary_2q"]["endian_analysis"]["detected_bit_order"])
    bo_336 = str(pf["canary_336q"]["endian_analysis"]["detected_bit_order"])
    if bo_2q != bo_336 or bo_2q not in ("little", "big"):
        raise RuntimeError(f"Ambiguous or mismatched bit order in preflight: 2Q={bo_2q}, 336Q={bo_336}")
    return bo_2q


def append_receipt(entry: Mapping[str, Any]) -> None:
    """Append one sanitized live hardware receipt to results_v2/live_receipts.jsonl."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": utc_now(),
        **{k: v for k, v in entry.items() if k not in ("api_key", "counts")},
    }
    line = redact_secret(json.dumps(record, separators=(",", ":"), sort_keys=True))
    with RECEIPTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def record_backend_job_receipts(raw_backend: Any, suite_id: str, job_ids: Sequence[str]) -> None:
    """Log receipts from raw OjanvuBackend.recorded_circuits matching job_ids into live_receipts.jsonl."""
    wanted = {str(j) for j in job_ids if j}
    if not wanted:
        return
    for rec in getattr(raw_backend, "recorded_circuits", {}).values():
        if str(rec.get("job_id", "")) in wanted:
            append_receipt(
                {
                    "suite": suite_id,
                    "endpoint": "/v1/jobs",
                    "job_id": rec.get("job_id"),
                    "name": rec.get("name"),
                    "num_qubits": rec.get("num_qubits"),
                    "requested_shots": rec.get("shots"),
                    "billed_shots": rec.get("billed_shots"),
                    "execution_mode": rec.get("execution_mode"),
                    "non_clifford_cuts": rec.get("non_clifford_cuts"),
                    "execution_time_s": rec.get("execution_time_s"),
                    "qasm_sha256": rec.get("qasm_sha256"),
                    "receipt_sha256": rec.get("receipt_sha256"),
                    "device_id": rec.get("device_id", "planck2"),
                }
            )


def load_all_receipts() -> list[dict[str, Any]]:
    if not RECEIPTS_JSONL.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in RECEIPTS_JSONL.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s:
            out.append(json.loads(s))
    return out


class ReceiptTrackingBackend:
    """Thin proxy around OjanvuBackend that logs every live Planck 2 receipt immediately to disk."""

    def __init__(self, backend: OjanvuBackend, suite_id: str) -> None:
        self._inner = backend
        self.suite_id = suite_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def max_qubits(self) -> int:
        return self._inner.max_qubits

    @property
    def budget_guard(self) -> Any:
        return self._inner.budget_guard

    def run(self, circuits: Any, *, shots: int = 256, allow_bloch_fallback: bool = False, name: str | None = None, priority: int = 1) -> Any:
        job = self._inner.run(
            circuits,
            shots=int(shots),
            allow_bloch_fallback=bool(allow_bloch_fallback),
            name=name,
            priority=int(priority),
        )
        res = job.result()
        for idx, exp in enumerate(res.experiments):
            append_receipt(
                {
                    "suite": self.suite_id,
                    "endpoint": "/v1/jobs",
                    "job_id": exp.job_id,
                    "name": exp.name,
                    "num_qubits": exp.num_qubits,
                    "requested_shots": exp.shots,
                    "billed_shots": exp.billed_shots,
                    "execution_mode": exp.execution_mode,
                    "non_clifford_cuts": exp.non_clifford_cuts,
                    "execution_time_s": exp.execution_time_s,
                    "qasm_sha256": exp.qasm_sha256,
                    "receipt_sha256": exp.receipt_sha256,
                    "device_id": exp.device_id,
                }
            )
            _ = idx
        return job

    def solve_qubo(self, matrix: Any, *, shots: int = 20, annealing_steps: int = 30, algo_type: str = "coherent", name: str = "qmemnet_qubo") -> Any:
        out = self._inner.solve_qubo(
            matrix,
            shots=int(shots),
            annealing_steps=int(annealing_steps),
            algo_type=algo_type,
            name=name,
        )
        append_receipt(
            {
                "suite": self.suite_id,
                "endpoint": "/v1/solve/qubo",
                "job_id": out.job_id,
                "name": name,
                "num_qubits": int(np.asarray(matrix).shape[0]),
                "requested_shots": max(10, int(shots)),
                "billed_shots": out.billed_shots,
                "execution_mode": "OPTICAL_QUBO",
                "non_clifford_cuts": 0,
                "execution_time_s": out.execution_time_s,
                "receipt_sha256": out.receipt_sha256,
                "device_id": "planck2",
            }
        )
        return out

    def solve_ising(self, J: Any, h: Any, *, shots: int = 20, annealing_steps: int = 30, algo_type: str = "coherent", name: str = "qmemnet_ising") -> Any:
        out = self._inner.solve_ising(
            J,
            h,
            shots=int(shots),
            annealing_steps=int(annealing_steps),
            algo_type=algo_type,
            name=name,
        )
        append_receipt(
            {
                "suite": self.suite_id,
                "endpoint": "/v1/solve/ising",
                "job_id": out.job_id,
                "name": name,
                "num_qubits": int(np.asarray(h).size),
                "requested_shots": max(10, int(shots)),
                "billed_shots": out.billed_shots,
                "execution_mode": "OPTICAL_ISING",
                "non_clifford_cuts": 0,
                "execution_time_s": out.execution_time_s,
                "receipt_sha256": out.receipt_sha256,
                "device_id": "planck2",
            }
        )
        return out

    def solve_linear_raw(self, A: Any, b: Any, *, iterations: int = 15, algo_type: str = "cv_inv", name: str = "qmemnet_linear_raw") -> Any:
        out = self._inner.solve_linear_raw(
            A,
            b,
            iterations=int(iterations),
            algo_type=algo_type,
            name=name,
        )
        append_receipt(
            {
                "suite": self.suite_id,
                "endpoint": "/v1/solve/linear",
                "job_id": out.job_id,
                "name": name,
                "num_qubits": int(np.asarray(b).size),
                "requested_shots": 10 * int(iterations),
                "billed_shots": out.billed_shots,
                "execution_mode": f"OPTICAL_LINEAR_{algo_type.upper()}",
                "non_clifford_cuts": 0,
                "execution_time_s": out.execution_time_s,
                "receipt_sha256": out.receipt_sha256,
                "device_id": "planck2",
            }
        )
        return out

    def solve_linear(self, A: Any, b: Any, *, refine: bool = True, max_rounds: int = 3, tol: float = 1e-8, iterations: int = 15, name: str = "qmemnet_linear") -> Any:
        if not refine:
            return self.solve_linear_raw(A, b, iterations=iterations, name=name)
        from qmemnet.solvers.optical_solvers import OpticalIterativeRefinementSolver

        solver = OpticalIterativeRefinementSolver(max_rounds=max_rounds, tol=tol, iters_per_round=iterations)
        return solver.solve(self, np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64), name=name)


def open_guarded_provider() -> tuple[OjanvuProvider, OjanvuBackend, dict[str, Any]]:
    """Open live OjanvuProvider strictly capped so cumulative campaign spend <= HARD_SHOT_CAP (9,500)."""
    base_used = get_campaign_baseline_used_shots()
    bit_order = get_calibrated_bit_order()

    # Probe current used_shots (0 shots) before setting exact remaining guard cap
    probe = OjanvuProvider(max_session_shots=1)
    try:
        q_now = probe.quota()
    finally:
        probe.close()

    already_spent = int(q_now["used_shots"]) - base_used
    remaining_cap = HARD_SHOT_CAP - already_spent
    if remaining_cap < 0:
        raise RuntimeError(
            f"Campaign hard shot cap exceeded! used_now={q_now['used_shots']} - base={base_used} = {already_spent} > {HARD_SHOT_CAP}"
        )
    provider = OjanvuProvider(max_session_shots=max(1, remaining_cap))
    backend = provider.get_backend("planck2", raw_provider_bit_order=bit_order, enable_cache=False)
    assert isinstance(backend, OjanvuBackend)
    return provider, backend, {
        "campaign_base_used_shots": base_used,
        "current_used_shots": int(q_now["used_shots"]),
        "already_spent_shots": already_spent,
        "remaining_campaign_cap": remaining_cap,
        "calibrated_bit_order": bit_order,
    }


def suite_checkpoint_path(suite_id: str) -> Path:
    return RESULTS_DIR / f"suite_{suite_id}_done.json"


def is_suite_done(suite_id: str) -> bool:
    return suite_checkpoint_path(suite_id).is_file()


def load_suite_checkpoint(suite_id: str) -> dict[str, Any]:
    return json.loads(suite_checkpoint_path(suite_id).read_text(encoding="utf-8"))


def save_suite_checkpoint(suite_id: str, summary: Mapping[str, Any]) -> None:
    write_json(suite_checkpoint_path(suite_id), dict(summary))


# ---------------------------------------------------------------------------
# Rigorous Paired Statistics (10,000 Bootstrap CI + Wilcoxon + Holm-Bonferroni)
# ---------------------------------------------------------------------------


def paired_comparison(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    name_a: str = "proposed",
    name_b: str = "baseline",
    metric: str = "metric",
    orientation: str = "minimize",
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = FROZEN_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired mean difference (a - b), 95% bootstrap CI, Wilcoxon p-value, and effect sizes."""
    arr_a = np.asarray(a, dtype=np.float64).reshape(-1)
    arr_b = np.asarray(b, dtype=np.float64).reshape(-1)
    if arr_a.size != arr_b.size or arr_a.size < 2:
        raise ValueError(f"Paired arrays must have identical length >= 2, got {arr_a.size} vs {arr_b.size}")
    n = int(arr_a.size)
    diff = arr_a - arr_b  # For minimize, negative diff means `a` is better; for maximize, positive diff means `a` is better

    mean_a = float(np.mean(arr_a))
    sd_a = float(np.std(arr_a, ddof=1))
    mean_b = float(np.mean(arr_b))
    sd_b = float(np.std(arr_b, ddof=1))
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    sd_diff = float(np.std(diff, ddof=1))

    # 10,000 paired bootstrap resamples
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    # Chunked vectorized bootstrap to keep peak RAM tiny
    chunk = 2000
    for start in range(0, int(n_resamples), chunk):
        sz = min(chunk, int(n_resamples) - start)
        idx = rng.integers(0, n, size=(sz, n))
        boot_means[start : start + sz] = np.mean(diff[idx], axis=1)
    ci_low = float(np.quantile(boot_means, 0.5 * alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - 0.5 * alpha))

    # Paired Cohen's d_z and Hedges' g_z (small-sample correction J)
    cohens_dz = float(mean_diff / sd_diff) if sd_diff > 1e-15 else (0.0 if abs(mean_diff) < 1e-15 else math.copysign(float("inf"), mean_diff))
    j_corr = 1.0 - 3.0 / max(1.0, (4.0 * (n - 1) - 1.0)) if n > 2 else 1.0
    hedges_gz = float(cohens_dz * j_corr) if math.isfinite(cohens_dz) else cohens_dz

    # Wilcoxon signed-rank two-sided test
    nonzero = diff[np.abs(diff) > 1e-15]
    if nonzero.size == 0:
        w_stat, p_val = 0.0, 1.0
        w_note = "all_differences_zero"
    else:
        try:
            res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            w_stat = float(res.statistic)
            p_val = float(res.pvalue)
            w_note = "exact_or_asymptotic_two_sided"
        except Exception as exc:
            w_stat, p_val = float("nan"), 1.0
            w_note = f"wilcoxon_fallback:{exc}"

    ratio = (mean_b / mean_a) if (orientation == "minimize" and abs(mean_a) > 1e-15) else None
    if orientation == "minimize":
        favored = name_a if ci_high < -1e-15 else (name_b if ci_low > 1e-15 else "INDISTINGUISHABLE_95CI")
    else:
        favored = name_a if ci_low > 1e-15 else (name_b if ci_high < -1e-15 else "INDISTINGUISHABLE_95CI")

    return {
        "comparison": f"{name_a}_vs_{name_b}",
        "name_a": name_a,
        "name_b": name_b,
        "metric": metric,
        "orientation": orientation,
        "n_paired_units": n,
        "mean_a": mean_a,
        "sd_a": sd_a,
        "mean_b": mean_b,
        "sd_b": sd_b,
        "mean_diff_a_minus_b": mean_diff,
        "median_diff_a_minus_b": median_diff,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "bootstrap_resamples": int(n_resamples),
        "cohens_dz": cohens_dz if math.isfinite(cohens_dz) else None,
        "hedges_gz": hedges_gz if math.isfinite(hedges_gz) else None,
        "improvement_ratio_b_over_a": ratio,
        "wilcoxon_stat": w_stat if math.isfinite(w_stat) else None,
        "wilcoxon_p_raw": p_val,
        "wilcoxon_note": w_note,
        "favored_by_95ci": favored,
    }


def apply_holm_bonferroni(comparisons: list[dict[str, Any]], *, p_key: str = "wilcoxon_p_raw") -> list[dict[str, Any]]:
    """Attach exact step-down Holm-Bonferroni adjusted p-values across a family of comparisons."""
    m = len(comparisons)
    if m == 0:
        return comparisons
    indexed = sorted(enumerate(comparisons), key=lambda kv: float(kv[1].get(p_key, 1.0)))
    running_max = 0.0
    adj_vals = [1.0] * m
    for rank, (orig_idx, item) in enumerate(indexed):
        raw_p = float(item.get(p_key, 1.0))
        adj = min(1.0, max(running_max, (m - rank) * raw_p))
        running_max = adj
        adj_vals[orig_idx] = adj
    out = []
    for i, item in enumerate(comparisons):
        cp = dict(item)
        cp["holm_bonferroni_p_adj"] = adj_vals[i]
        cp["significant_holm_005"] = bool(adj_vals[i] < 0.05)
        out.append(cp)
    return out
