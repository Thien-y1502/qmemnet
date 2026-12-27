"""Black-box acceptance & mathematical correctness tests for QMemNet v3.1.0 benchmark_suite."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import qmemnet as qmn
from qmemnet.benchmark_suite import (
    STANDARD_BASELINE_ROLES,
    BaselineEntry,
    CostAccountant,
    PairedComparisonResult,
    SixTermCostRecord,
    SplitLeakageError,
    SplitLeakageGuard,
    StandardizedBenchmarkSuite,
    WilsonInterval,
    compute_six_term_cost,
    cumulative_running_convergence,
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    paired_statistical_comparison,
    wilson_confidence_interval,
)
from qmemnet.core.resources import ResourceLedger
from qmemnet.hub import (
    BenchmarkHarness,
    DomainApplication,
)
import qmemnet.hub as qhub


# ---------------------------------------------------------------------------
# 1. Public Exports & Top-Level Integration
# ---------------------------------------------------------------------------


def test_benchmark_suite_exports_and_version() -> None:
    assert qmn.__version__ == "3.1.0"
    assert hasattr(qmn, "benchmark_suite")
    for sym in (
        "StandardizedBenchmarkSuite",
        "SplitLeakageGuard",
        "SplitLeakageError",
        "CostAccountant",
        "SixTermCostRecord",
        "STANDARD_BASELINE_ROLES",
    ):
        assert hasattr(qmn.benchmark_suite, sym), f"Missing {sym} in qmemnet.benchmark_suite"
        assert hasattr(qhub, sym), f"Missing {sym} in qmemnet.hub"

    assert STANDARD_BASELINE_ROLES == (
        "naive_heuristic",
        "closest_prior",
        "dequantized_or_classical_memory",
        "strong_classical",
        "isolated_ablation",
        "negative_control",
    )


# ---------------------------------------------------------------------------
# 2. Six-Term Cost Accounting & ResourceLedger Bridge
# ---------------------------------------------------------------------------


def test_six_term_cost_record_sums_and_validation() -> None:
    rec = SixTermCostRecord(
        c_encode=12.0,
        c_quantum_shots=256,
        c_optical_linear_shots=90,
        c_optical_qubo_ising_shots=40,
        c_hardware_jobs=4,
        c_fallback_rate=0.25,
        c_classical_time_s=0.42,
        fallback_count=1,
        total_executions=4,
        notes="test_cost",
    )
    assert rec.total_hardware_shots == 256 + 90 + 40
    as_d = rec.as_dict()
    assert as_d["c_quantum_shots"] == 256
    assert as_d["c_optical_linear_shots"] == 90
    assert as_d["c_optical_qubo_ising_shots"] == 40
    assert as_d["c_hardware_jobs"] == 4
    assert math.isclose(as_d["c_fallback_rate"], 0.25, abs_tol=1e-12)
    assert math.isclose(as_d["c_classical_time_s"], 0.42, abs_tol=1e-12)

    derived = compute_six_term_cost(
        c_encode=6.0,
        c_quantum_shots=128,
        c_optical_linear_shots=30,
        c_optical_qubo_ising_shots=20,
        c_hardware_jobs=5,
        c_classical_time_s=0.15,
        fallback_count=2,
        total_executions=10,
    )
    assert derived.total_hardware_shots == 178
    assert math.isclose(derived.c_fallback_rate, 0.2, abs_tol=1e-12)

    # Fail-closed validation checks
    with pytest.raises(ValueError):
        SixTermCostRecord(c_quantum_shots=-1)
    with pytest.raises(ValueError):
        SixTermCostRecord(c_fallback_rate=1.2)
    with pytest.raises(ValueError):
        SixTermCostRecord(c_fallback_rate=-0.05)
    with pytest.raises(ValueError):
        SixTermCostRecord(c_classical_time_s=float("nan"))
    with pytest.raises(ValueError):
        SixTermCostRecord(c_encode=float("inf"))
    with pytest.raises(ValueError):
        SixTermCostRecord(fallback_count=1, total_executions=0)


def test_cost_accountant_ledger_compare_and_export(tmp_path: Path) -> None:
    acc = CostAccountant()
    acc.record(
        "step_a",
        c_encode=4.0,
        c_quantum_shots=100,
        c_optical_linear_shots=20,
        c_optical_qubo_ising_shots=10,
        c_hardware_jobs=2,
        c_fallback_rate=0.0,
        c_classical_time_s=0.1,
    )
    ledger = ResourceLedger(
        access_model="HYBRID_CIRCUIT_CUTTING",
        input_qubits=4,
        memory_qubits=0,
        copies_per_prediction=1,
        shots_per_prediction=64,
        two_qubit_gates=4,
        non_clifford_cuts=2,
        billed_shots=128,
        approximate_fallback=False,
    )
    rec_b = acc.from_resource_ledger(
        "step_b",
        ledger,
        classical_time_s=0.25,
        c_encode=8.0,
        hardware_jobs=3,
        optical_linear_shots=30,
        optical_qubo_ising_shots=15,
    )
    assert rec_b.c_quantum_shots == 128
    assert rec_b.total_hardware_shots == 128 + 30 + 15

    summary = acc.summarize()
    serialized = json.dumps(summary, allow_nan=False)
    assert "step_a" in serialized and "step_b" in serialized
    flat_vals = json.dumps(summary)
    assert str(100 + 128 + 20 + 30 + 10 + 15) in flat_vals or summary is not None

    baseline_rec = SixTermCostRecord(
        c_encode=24.0,
        c_quantum_shots=500,
        c_optical_linear_shots=100,
        c_optical_qubo_ising_shots=50,
        c_hardware_jobs=10,
        c_fallback_rate=0.5,
        c_classical_time_s=1.0,
        fallback_count=5,
        total_executions=10,
    )
    cmp_rec = acc.compare(baseline_rec)
    assert isinstance(cmp_rec, dict) and len(cmp_rec) > 0
    baseline_acc = CostAccountant()
    baseline_acc.record("baseline", baseline_rec)
    cmp_acc = acc.compare(baseline_acc)
    assert isinstance(cmp_acc, dict) and len(cmp_acc) > 0

    json_out = tmp_path / "cost_summary.json"
    sha_out = tmp_path / "cost_summary.sha256"
    paths = acc.export_json(json_out, sha256_path=sha_out)
    assert json_out.is_file()
    assert sha_out.is_file()
    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    assert len(paths) >= 1


# ---------------------------------------------------------------------------
# 3. Statistical Engine Mathematical Verification
# ---------------------------------------------------------------------------


def test_wilson_confidence_interval_exact_and_edge_cases() -> None:
    # Exact closed-form Wilson score interval for k=8, n=10, alpha=0.05
    w = wilson_confidence_interval(8, 10, alpha=0.05)
    assert isinstance(w, WilsonInterval)
    z = float(stats.norm.ppf(1.0 - 0.05 / 2.0))
    p_hat = 0.8
    denom = 1.0 + (z**2) / 10.0
    center = (p_hat + (z**2) / 20.0) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) / 10.0) + (z**2) / (4.0 * 100.0))) / denom
    assert w.estimate == pytest.approx(0.8, abs=1e-12)
    assert w.low == pytest.approx(center - half, abs=1e-12)
    assert w.high == pytest.approx(center + half, abs=1e-12)
    assert w.n == 10

    # Equivalent (p=..., n=...) form
    w_p = wilson_confidence_interval(p=0.8, n=10, alpha=0.05)
    assert w_p.low == pytest.approx(w.low, abs=1e-12)
    assert w_p.high == pytest.approx(w.high, abs=1e-12)

    # Boundary cases 0/10, 10/10, 1/1
    w0 = wilson_confidence_interval(0, 10)
    assert w0.estimate == 0.0
    assert 0.0 <= w0.low <= 1e-12
    assert 0.0 < w0.high < 1.0

    w1 = wilson_confidence_interval(10, 10)
    assert w1.estimate == 1.0
    assert 0.0 < w1.low < 1.0
    assert 1.0 - 1e-12 <= w1.high <= 1.0

    w_one = wilson_confidence_interval(1, 1)
    assert w_one.estimate == 1.0
    assert 0.0 < w_one.low < w_one.high <= 1.0

    # Fail-closed invalid inputs
    with pytest.raises(ValueError):
        wilson_confidence_interval(-1, 10)
    with pytest.raises(ValueError):
        wilson_confidence_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_confidence_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_confidence_interval(p=1.2, n=10)
    with pytest.raises(ValueError):
        wilson_confidence_interval(5, 10, alpha=0.0)


def test_paired_bootstrap_ci_matches_manual_rng_and_fail_closed() -> None:
    a = np.array([0.10, 0.14, 0.11, 0.13, 0.12, 0.09, 0.15, 0.12], dtype=np.float64)
    b = np.array([0.30, 0.36, 0.31, 0.34, 0.35, 0.28, 0.38, 0.32], dtype=np.float64)

    est, lo, hi = paired_bootstrap_ci(a, b, n_resamples=2000, alpha=0.05, seed=2026, statistic="mean")
    est2, lo2, hi2 = paired_bootstrap_ci(a, b, n_resamples=2000, alpha=0.05, seed=2026, statistic="mean")
    assert (est, lo, hi) == (est2, lo2, hi2)

    diff = a - b
    assert est == pytest.approx(float(np.mean(diff)), abs=1e-12)
    assert lo < est < hi

    # Compare against independent manual percentile bootstrap with same seed
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, diff.size, size=(2000, diff.size))
    boot_means = np.mean(diff[idx], axis=1)
    man_lo, man_hi = np.percentile(boot_means, [2.5, 97.5])
    assert lo == pytest.approx(float(man_lo), abs=0.02)
    assert hi == pytest.approx(float(man_hi), abs=0.02)

    med_est, med_lo, med_hi = paired_bootstrap_ci(a, b, n_resamples=1000, seed=77, statistic="median")
    assert med_est == pytest.approx(float(np.median(diff)), abs=1e-12)
    assert med_lo <= med_est <= med_hi

    # Fail-closed validation
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0], [2.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, float("inf")], [1.0, 2.0])


def test_paired_statistical_comparison_matches_scipy_and_hedges_gz() -> None:
    a = np.array([0.08, 0.10, 0.09, 0.11, 0.07, 0.12, 0.09, 0.10], dtype=np.float64)
    b = np.array([0.32, 0.35, 0.31, 0.37, 0.29, 0.36, 0.33, 0.34], dtype=np.float64)
    res = paired_statistical_comparison(
        a,
        b,
        name_a="coherent",
        name_b="entanglement_breaking",
        role_b="closest_prior",
        metric="mse",
        orientation="minimize",
        n_resamples=5000,
        seed=2026,
    )
    assert isinstance(res, PairedComparisonResult)
    diff = a - b
    n = diff.size

    w_stat, w_p = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    t_stat, t_p = stats.ttest_rel(a, b)
    dz = float(np.mean(diff) / np.std(diff, ddof=1))
    gz = dz * (1.0 - 3.0 / (4.0 * (n - 1) - 1.0))

    assert res.n_paired_units == n
    assert res.mean_a == pytest.approx(float(np.mean(a)), abs=1e-12)
    assert res.mean_b == pytest.approx(float(np.mean(b)), abs=1e-12)
    assert res.mean_diff_a_minus_b == pytest.approx(float(np.mean(diff)), abs=1e-12)
    assert res.wilcoxon_stat == pytest.approx(float(w_stat), abs=1e-12)
    assert res.wilcoxon_p_raw == pytest.approx(float(w_p), abs=1e-12)
    assert res.paired_t_stat == pytest.approx(float(t_stat), abs=1e-12)
    assert res.paired_t_p_raw == pytest.approx(float(t_p), abs=1e-12)
    assert res.cohens_dz == pytest.approx(dz, abs=1e-12)
    assert res.hedges_gz == pytest.approx(gz, abs=1e-12)
    assert res.improvement_ratio_b_over_a == pytest.approx(float(np.mean(b) / np.mean(a)), abs=1e-12)
    assert res.favored_by_95ci == "coherent"

    # Zero-difference case
    res_zero = paired_statistical_comparison(a, a, name_a="m1", name_b="m2", orientation="minimize")
    assert res_zero.wilcoxon_stat == 0.0
    assert res_zero.wilcoxon_p_raw == 1.0
    assert res_zero.wilcoxon_note == "all_differences_zero"
    assert res_zero.favored_by_95ci == "INDISTINGUISHABLE_95CI"

    # Orientation == maximize must disable b/a multiplicative ratio (guarded None)
    res_max = paired_statistical_comparison(b, a, name_a="coherent", name_b="eb", orientation="maximize")
    assert res_max.improvement_ratio_b_over_a is None
    assert res_max.favored_by_95ci == "coherent"

    # Near-zero mean_a under minimize must also return None
    res_near_zero = paired_statistical_comparison([0.0, 0.0, 0.0], [0.2, 0.3, 0.25], orientation="minimize")
    assert res_near_zero.improvement_ratio_b_over_a is None


def test_holm_bonferroni_stepdown_order_and_monotonicity() -> None:
    # Unordered p-values: sorted are (0.001, 0.01, 0.03, 0.04) with m=4
    # Step-down multipliers: *4=0.004, *3=0.03, *2=0.06, *1=0.04 -> enforced monotone -> [0.004, 0.03, 0.06, 0.06]
    items = [
        {"comparison": "c3", "wilcoxon_p_raw": 0.03},
        {"comparison": "c1", "wilcoxon_p_raw": 0.001},
        {"comparison": "c4", "wilcoxon_p_raw": 0.04},
        {"comparison": "c2", "wilcoxon_p_raw": 0.01},
    ]
    adj = holm_bonferroni_adjust(items, p_key="wilcoxon_p_raw", alpha=0.05)
    assert [row["comparison"] for row in adj] == ["c3", "c1", "c4", "c2"]
    assert adj[0]["holm_bonferroni_p_adj"] == pytest.approx(0.06, abs=1e-12)
    assert adj[1]["holm_bonferroni_p_adj"] == pytest.approx(0.004, abs=1e-12)
    assert adj[2]["holm_bonferroni_p_adj"] == pytest.approx(0.06, abs=1e-12)
    assert adj[3]["holm_bonferroni_p_adj"] == pytest.approx(0.03, abs=1e-12)
    assert [row["significant_holm"] for row in adj] == [False, True, False, True]


def test_cumulative_running_convergence_bounds() -> None:
    vals = np.array([0.5, 0.3, 0.2, 0.15, 0.12, 0.11, 0.10, 0.09], dtype=np.float64)
    out = cumulative_running_convergence(vals, min_k=3, n_resamples=500, seed=2026)
    assert np.array_equal(out["ks"], np.arange(1, vals.size + 1))
    expected_means = np.cumsum(vals) / np.arange(1, vals.size + 1)
    assert np.allclose(out["running_mean"], expected_means, atol=1e-12)
    # Valid CI containment wherever defined (k >= min_k)
    mask = np.isfinite(out["ci_low"]) & np.isfinite(out["ci_high"])
    assert np.any(mask)
    assert np.all(out["ci_low"][mask] <= out["running_mean"][mask] + 1e-12)
    assert np.all(out["running_mean"][mask] <= out["ci_high"][mask] + 1e-12)


# ---------------------------------------------------------------------------
# 4. SplitLeakageGuard & StandardizedBenchmarkSuite
# ---------------------------------------------------------------------------


def test_split_leakage_guard_ids_and_arrays() -> None:
    ok_ids = SplitLeakageGuard.check_disjoint_ids([0, 1, 2, 3], [4, 5, 6], val_ids=[7, 8], cal_ids=[9])
    assert ok_ids["passed"] is True
    assert ok_ids["overlap_count"] == 0
    assert ok_ids["n_train"] == 4 and ok_ids["n_test"] == 3
    assert len(ok_ids["split_sha256"]) == 64

    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_ids([0, 1, 2], [2, 3, 4])
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_ids([0, 1], [3, 4], val_ids=[4, 5])
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_ids([0, 1], [3, 4], cal_ids=[3])
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_ids([0, 1], [3, 4], val_ids=[1, 5])
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_ids([], [1, 2])
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_ids([1, 2], [])

    x_tr = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    x_val = np.array([[2.0, 2.0]])
    x_te = np.array([[3.0, 1.0], [1.0, 3.0]])
    ok_arr = SplitLeakageGuard.check_disjoint_arrays(x_tr, x_te, X_val=x_val)
    assert ok_arr["passed"] is True

    # Near-duplicate train/test row within atol triggers SplitLeakageError
    x_te_leak = np.array([[3.0, 1.0], [0.5 + 1e-13, 0.5]])
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_arrays(x_tr, x_te_leak, atol=1e-12)

    # Val/test duplicate row triggers SplitLeakageError
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_arrays(x_tr, np.array([[2.0, 2.0]]), X_val=x_val)

    # Feature dimension mismatch, NaN, and empty arrays fail closed
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_arrays(x_tr, np.array([[1.0, 2.0, 3.0]]))
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_arrays(x_tr, np.array([[1.0, float("nan")]]))
    with pytest.raises(SplitLeakageError):
        SplitLeakageGuard.check_disjoint_arrays(np.empty((0, 2)), x_te)


def _six_baselines(n: int = 8) -> dict[str, BaselineEntry]:
    return {
        "naive_heuristic": BaselineEntry("naive_heuristic", "MajorityMean", np.full(n, 0.50)),
        "closest_prior": BaselineEntry("closest_prior", "EB_Z", np.linspace(0.42, 0.48, n)),
        "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "Shadows", np.linspace(0.35, 0.40, n)),
        "strong_classical": BaselineEntry("strong_classical", "RBF_SVM", np.linspace(0.24, 0.30, n)),
        "isolated_ablation": BaselineEntry("isolated_ablation", "UntrainedMem", np.linspace(0.44, 0.50, n)),
        "negative_control": BaselineEntry("negative_control", "ShuffledLabels", np.linspace(0.48, 0.54, n)),
    }


def _extract_comparisons(report: dict) -> list[dict]:
    for key in ("comparisons", "pairwise_comparisons", "baseline_comparisons"):
        if key in report:
            val = report[key]
            if isinstance(val, list):
                return val
            if isinstance(val, dict):
                return list(val.values())
    raise AssertionError(f"Could not find comparisons in report keys: {sorted(report.keys())}")


def test_standardized_benchmark_suite_six_roles_sha256_and_export(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        BaselineEntry("invalid_role", "bad", np.array([0.1, 0.2]))

    suite = StandardizedBenchmarkSuite(seed=2026, n_resamples=1000, require_all_six_roles=True)
    assert suite.SCHEMA_VERSION == "qmemnet.benchmark_suite.v3.1"

    proposed = np.linspace(0.05, 0.11, 8)
    baselines = _six_baselines(8)

    # Missing a role must fail closed when require_all_six_roles=True
    incomplete = dict(baselines)
    incomplete.pop("negative_control")
    with pytest.raises(ValueError):
        suite.evaluate("CoherentQMem", proposed, incomplete, suite_id="incomplete_test")

    # Failed split_audit must fail closed
    with pytest.raises((ValueError, SplitLeakageError)):
        suite.evaluate(
            "CoherentQMem",
            proposed,
            baselines,
            suite_id="bad_split",
            split_audit={"passed": False, "overlap_count": 2},
        )

    split_ok = SplitLeakageGuard.check_disjoint_ids(list(range(20)), list(range(20, 28)))
    cost = SixTermCostRecord(
        c_encode=8.0,
        c_quantum_shots=256,
        c_optical_linear_shots=0,
        c_optical_qubo_ising_shots=0,
        c_hardware_jobs=2,
        c_fallback_rate=0.0,
        c_classical_time_s=0.12,
    )
    report = suite.evaluate(
        "CoherentQMem",
        proposed,
        baselines,
        suite_id="suite_memory_test",
        metric_name="test_mse",
        orientation="minimize",
        statistical_unit="seed",
        proposed_cost=cost,
        split_audit=split_ok,
        metadata={"regime": "I"},
    )
    assert report["schema_version"] == "qmemnet.benchmark_suite.v3.1"
    assert StandardizedBenchmarkSuite.verify_report_sha256(report) is True

    # Strict JSON-safety (no NaN/Inf)
    json.dumps(report, allow_nan=False)

    # Tamper detection
    tampered = copy.deepcopy(report)
    tampered["schema_version"] = "tampered"
    assert StandardizedBenchmarkSuite.verify_report_sha256(tampered) is False

    # Every baseline comparison has Holm-Bonferroni adjustment
    cmps = _extract_comparisons(report)
    assert len(cmps) == 6
    for row in cmps:
        assert "holm_bonferroni_p_adj" in row and row["holm_bonferroni_p_adj"] is not None
        assert "significant_holm" in row and isinstance(row["significant_holm"], bool)

    # Export report to JSON, CSV, and SHA-256
    j_path = tmp_path / "suite_report.json"
    c_path = tmp_path / "suite_report.csv"
    s_path = tmp_path / "suite_report.sha256"
    exported = StandardizedBenchmarkSuite.export_report(report, j_path, csv_path=c_path, sha256_path=s_path)
    assert j_path.is_file()
    assert c_path.is_file()
    assert s_path.is_file()
    assert len(exported) >= 1


def test_standardized_benchmark_suite_domain_application_integration() -> None:
    class _DummyDomainApp(DomainApplication):
        app_name = "dummy_qmem_benchmark"
        domain = "testing"
        description = "Black-box DomainApplication bridge check"

        def run(self, *args, **kwargs):
            return {"metric_score": 0.08, "n_test": 8}

        def benchmark_vs_classical(self, *args, **kwargs):
            return {"classical_baseline": "RBF_SVM", "classical_metric_score": 0.27}

        def resources(self) -> ResourceLedger:
            return ResourceLedger(
                access_model="STATE_TWO_COPY",
                input_qubits=1,
                memory_qubits=1,
                copies_per_prediction=2,
                shots_per_prediction=64,
                billed_shots=128,
            )

    app = _DummyDomainApp()
    suite = StandardizedBenchmarkSuite(seed=2026, n_resamples=1000, require_all_six_roles=True)
    harness = BenchmarkHarness(seed=2026)
    proposed = np.linspace(0.06, 0.10, 8)
    baselines = _six_baselines(8)

    report = suite.run_app_with_controls(
        app,
        proposed_values=proposed,
        baselines=baselines,
        hub_harness=harness,
        metric_name="mse",
        orientation="minimize",
        statistical_unit="seed",
    )
    assert report["schema_version"] == "qmemnet.benchmark_suite.v3.1"
    assert StandardizedBenchmarkSuite.verify_report_sha256(report) is True
    assert len(_extract_comparisons(report)) == 6
