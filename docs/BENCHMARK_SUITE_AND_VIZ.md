# Standardized Benchmark Suite & Process Visualization Guide (`qmemnet` v3.1.0)

`qmemnet` v3.1.0 introduces `qmemnet.benchmark_suite` and `qmemnet.viz.process_viz` to enforce reproducible six-baseline scientific evaluations, leak-free split validation, six-term quantum/classical cost accounting, and publication-grade pure-vector plotting.

---

## 1. `qmemnet.benchmark_suite`

### Six Standardized Baseline Roles (`STANDARD_BASELINE_ROLES`)
Every evaluation in `StandardizedBenchmarkSuite` (when `require_all_six_roles=True`) enforces coverage across six complementary baseline roles:
1. `naive_heuristic`: simple majority/mean or constant predictor using zero quantum or learned structure.
2. `closest_prior`: closest prior quantum or domain baseline (e.g., local Pauli logistic regression or entanglement-breaking control).
3. `dequantized_or_classical_memory`: matched-feature classical memory or classical shadow / product surrogate.
4. `strong_classical`: strong modern classical challenger (e.g., RBF SVM, MLP, or exact classical solver).
5. `isolated_ablation`: structural ablation isolating the contribution of coherence, entanglement, or training.
6. `negative_control`: label-shuffled, random-target, or analytic polynomial-floor control verifying absence of spurious signal.

### Statistical Engine (`qmemnet.benchmark_suite.statistics`)
- `wilson_confidence_interval(successes, total)` / `(p=..., n=..., alpha=0.05)`: exact Wilson score binomial interval returning `WilsonInterval(estimate, low, high, n, alpha)`.
- `paired_bootstrap_ci(a, b, n_resamples=10_000, alpha=0.05, seed=2026, statistic="mean")`: deterministic paired percentile bootstrap confidence interval on `a - b` via `np.random.default_rng(seed)`.
- `paired_statistical_comparison(...)`: computes paired bootstrap CI, two-sided Wilcoxon signed-rank test (`zero_method="wilcox"`), paired $t$-test, Cohen's $d_z$, small-sample Hedges' $g_z = d_z(1 - 3/(4(n-1)-1))$, orientation-guarded `improvement_ratio_b_over_a` (computed strictly when `orientation == "minimize"`, `mean_a > 1e-15`, and `mean_b >= 0`), and `favored_by_95ci`.
- `holm_bonferroni_adjust(comparisons, p_key="wilcoxon_p_raw", alpha=0.05)`: step-down Holm–Bonferroni multiplicity correction preserving input order.
- `cumulative_running_convergence(values, min_k=3, n_resamples=2500, seed=2026)`: cumulative running mean and empirical bootstrap 95% CI funnel for $k = 1 \dots N$.

### Split-Leakage Guard (`SplitLeakageGuard`)
- `SplitLeakageGuard.check_disjoint_ids(train_ids, test_ids, val_ids=(), cal_ids=())`: fails closed with `SplitLeakageError` if `train` or `test` is empty or if any split pair shares an identifier.
- `SplitLeakageGuard.check_disjoint_arrays(X_train, X_test, X_val=None, atol=1e-12)`: normalizes inputs to finite 2D `float64` arrays, enforces feature-dimension equality, and verifies continuous Euclidean separation (`cKDTree` pairwise minimum distance $> \text{atol}$) across `(train, test)`, `(val, test)`, and `(train, val)` with zero grid-boundary misses.

### Six-Term Cost Accounting (`SixTermCostRecord`, `CostAccountant`)
Tracks:
1. `c_encode` (state preparation / encoding complexity),
2. `c_quantum_shots` (circuit shots),
3. `c_optical_linear_shots` (optical linear solver shots),
4. `c_optical_qubo_ising_shots` (optical QUBO/Ising shots),
5. `c_hardware_jobs` (total hardware job count),
6. `c_fallback_rate` and `c_classical_time_s` (fallback fraction in $[0, 1]$ and classical wall-clock seconds).

`CostAccountant.from_resource_ledger(...)` bridges existing `qmemnet.core.ResourceLedger` objects into six-term records, and `CostAccountant.export_json(...)` writes deterministic canonical JSON with SHA-256 verification.

---

## 2. `qmemnet.viz.process_viz`

All plotting utilities enforce:
- **Lazy `matplotlib` import**: `OKABE_ITO_PALETTE` is pure Python; `import qmemnet` and `import qmemnet.viz.process_viz` succeed without `[viz]` installed.
- **Pure vector output**: zero raster images (`imgs == 0`), Type-42 font embedding (`pdf.fonttype=42`, `ps.fonttype=42`, `svg.fonttype="none"`), Okabe–Ito colorblind-safe palette on `#FFFFFF` white background, outside-above legends, and zero `twinx()`.
- **Fail-closed validation**: raises `ValueError` on empty inputs, mismatched array lengths, or non-finite (`NaN`/`Inf`) entries.

### Available Functions
- `apply_publication_style(context="nature", font_size=8.0)`
- `plot_training_convergence(epochs, train_loss, val_loss=None, val_metric=None, ...)`
- `plot_process_convergence_2layer(series_dict, ...)`
- `plot_paired_ecdf(series_dict, ...)`
- `plot_ablation_paired_shifts(ablation_labels, full_values, ablated_values, ...)`
- `plot_pareto_frontier(points, ...)`
