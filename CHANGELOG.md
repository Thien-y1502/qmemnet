# Changelog

All notable changes to `qmemnet` are documented in this file.

## [3.2.0] - 2027-01-01

### Added
- **Upgraded Ojanvu Planck 2 (`QED-C v2.1.1` / post-Dec-23) Hardware Support**:
  - `OjanvuBackend.analyze(circuit)` & `OjanvuDevice.analyze(...)` calling zero-shot `POST /v1/analyze` and returning typed `OjanvuCircuitAnalysisResult` (including `cut_count`, `max_cut_budget`, `gamma_overhead`, `packed_subcircuits`, `readout_twirled`, and `will_fallback`).
  - `OjanvuBackend.get_device_capabilities()` and `OjanvuBackend.sync_capabilities()` querying zero-shot `GET /v1/devices` into `OjanvuDeviceCapabilities` (`hybrid_max_cuts=40`, `verified_quantum_volume=16`, `max_linear_dim=64`, `max_qubo_vars=8192`, `default_bit_order="lsb"`).
  - Server-side pre-billing fallback protection: `OjanvuBackend` now sends `"allow_fallback": bool(allow_bloch_fallback)` directly to `POST /v1/jobs`, mapping HTTP 422 pre-billing rejections cleanly to `CutBudgetExceededError` with `0` billed shots, and catching `"NATIVE_BLOCH"` fail-closed.
  - Optional `preflight_analyze=True` and `max_gamma` QPD variance guard on `OjanvuBackend` to block high-`gamma_overhead` circuits at `0` shots before job submission.
  - Extended `OjanvuCircuitExperimentResult` & receipts with `gamma_overhead`, `packed_subcircuits`, and `readout_twirled` telemetry fields.
  - Native Planck 2 two-qubit OpenQASM 2.0 support: `QuantumCircuitIR.to_openqasm2(..., emit_native_rzz=True)` and `QuantumCircuitIR.from_openqasm()` parsing for `rzz`, `cp`, `cu1`, `crz`, `sxdg`, and `u2`.
  - Upgraded optical linear dimension cap from `26` to **`64`** across `OjanvuBackend.solve_linear_raw`, `RecordedReplayBackend.solve_linear_raw`, `OpticalIterativeRefinementSolver` (`max_dim=64`), and `BlockOpticalLinearSolver` (`block_size` up to `64`, plus `BlockOpticalLinearSolver.for_planck2_v2()` factory preset for `128x128+` block-FGMRES).
  - Added `tests/test_v320_planck2_upgrade.py` covering all new endpoints, fail-closed `0`-shot guards, native `rzz` round-trips, `64x64` refinement, and `128x128` block-FGMRES.

### Changed
- `OjanvuBackend` now defaults to `max_cuts=40`, `connected_4q_cut_limit=None`, and `max_linear_dim=64` (matching upgraded Planck 2), while `RecordedReplayBackend` and `count_effective_zz_cuts` preserve `max_cuts=5` / `connected_4q_limit=4` defaults for 100% backward compatibility with frozen Dec-16 replay benchmarks.
- `OjanvuDevice` now inherits `self.backend.max_cuts` automatically when `max_cuts=None` (`40` on live `OjanvuBackend`, `5` on `OjanvuReplayDevice`).
- Updated package version to `3.2.0` across `pyproject.toml`, `src/qmemnet/__init__.py`, `src/qmemnet/ojanvu/backend.py`, and `CITATION.cff`.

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
