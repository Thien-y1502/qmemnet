# Changelog

All notable changes to `qmemnet` are documented in this file.

## [3.1.0] - 2026-12-27

### Added
- **`qmemnet.benchmark_suite` subpackage**:
  - `StandardizedBenchmarkSuite` enforcing six standardized baseline roles (`naive_heuristic`, `closest_prior`, `dequantized_or_classical_memory`, `strong_classical`, `isolated_ablation`, `negative_control`), paired statistical comparisons, six-term cost accounting, SHA-256 tamper-evident reports, and `BenchmarkHarness` / `DomainApplication` integration via `run_app_with_controls`.
  - `SplitLeakageGuard` and `SplitLeakageError` verifying disjoint split IDs and continuous Euclidean feature separation via `cKDTree` (eliminating grid-boundary misses) with fail-closed validation.
  - `statistics` module providing `wilson_confidence_interval`, `paired_bootstrap_ci`, `paired_statistical_comparison` (exact Wilcoxon signed-rank test, paired t-test, Cohen's $d_z$, Hedges' $g_z$, orientation-guarded multiplicative improvement ratio), `holm_bonferroni_adjust`, and `cumulative_running_convergence`.
  - `cost_accounting` module providing `SixTermCostRecord`, `compute_six_term_cost`, and `CostAccountant` (including `from_resource_ledger`, `compare`, and `export_json` with SHA-256 digest).
- **`qmemnet.viz.process_viz` module**:
  - Pure-Python `OKABE_ITO_PALETTE` with strictly lazy `matplotlib` imports so `import qmemnet` and `import qmemnet.viz.process_viz` succeed in minimal `[core]` environments without `[viz]` installed.
  - Pure-vector (`imgs == 0`), Type-42 font (`pdf.fonttype=42`, `ps.fonttype=42`, `svg.fonttype="none"`), white-background plotting functions with outside-above legends and zero `twinx()`:
    - `apply_publication_style`
    - `plot_training_convergence`
    - `plot_process_convergence_2layer`
    - `plot_paired_ecdf`
    - `plot_ablation_paired_shifts`
    - `plot_pareto_frontier`
- **Documentation & Tests**:
  - Added `docs/BENCHMARK_SUITE_AND_VIZ.md` and updated `docs/API_REFERENCE.md`, `README.md`, and `CHANGELOG.md`.
  - Re-exported `benchmark_suite` and `process_viz` symbols in `qmemnet`, `qmemnet.hub`, and `qmemnet.viz`.

### Changed
- Updated package version from `3.0.1` to `3.1.0` across `pyproject.toml`, `src/qmemnet/__init__.py`, and `src/qmemnet/ojanvu/backend.py`.

## [3.0.1] - 2026-12-16

### Added
- Live Ojanvu Planck 2 hardware safeguards for `/v1/solve/ising` sign convention (`ising_energy_convention`), connected-4Q circuit cutting ceiling (`k_eff <= 4`), and `13x13` optical linear block tiling (`BlockOpticalLinearSolver`).

## [3.0.0] - 2026-12-16

### Added
- Pure-quantum `qmemnet.native` subpackage (`0` classical `nn.Linear` weights), `default.mps` 64-qubit non-Clifford MPS simulator, `OpenQASM 3.0` round-trip, `17` quantum algorithms (`qmemnet.algorithms`), `18` `DomainApplication` verticals (`qmemnet.apps`), and `qmemnet.hub` plugin registries.
