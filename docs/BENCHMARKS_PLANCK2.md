# Live Ojanvu Planck 2 Hardware Benchmark Report (`QMemNet` v1.0)

All four flagship benchmarks in `benchmarks/run_planck2_flagship_benchmarks.py` were executed live on **Ojanvu Quantum Labs' `Planck 2`** 336-mode optical quantum processor (`device_id: qpu_254f9eac3455`, lab `HYD-01`, `https://api.ojanvu.com`) under `ShotBudgetGuard`.

- **Authoritative 4-Benchmark Shot Audit (`/v1/auth/me`):** `4,088` shots total (`896 + 1,024 + 1,080 + 1,088 <= 4,500` budget cap).
- **Offline Reproducibility (`0` API Keys Required):** Sanitized `oj_job_...` SHA-256 receipts are bundled in `src/qmemnet/ojanvu/fixtures/recorded_planck2_replay.json` and replayed automatically via `OjanvuProvider().get_backend("planck2_replay")`.

---

## Benchmark 1 — Qiskit `BackendV2` Drop-In & 1-Cut Destructive-Bell vs Textbook `CSWAP`

![Benchmark 1](../assets/figures/fig1_planck2_bell_vs_cswap.png)

| Case | Protocol | Physical Wires | $k_{\mathrm{eff}}$ Cuts | Planck 2 Execution Mode | Exact Target | Planck 2 Estimate | Abs Error / TVD | Live Job ID |
|---|---|---:|---:|---|---:|---:|---:|---|
| `1A_Qiskit_4Q_GHZ` | `qiskit.transpile` + `BackendV2` | 4 | `0` | `NATIVE_CLIFFORD_MBQC` | `1.0000` | `1.0000` | `0.0625` (TVD) | `oj_job_c1d8b0a24e02465f` |
| `1B_1Q_Pure_Plus` | `Destructive_Bell_1Cut` | 2 | `0` | `NATIVE_CLIFFORD_MBQC` | `1.0000` | `0.9219` | `0.0781` | `oj_job_a354271477f347e2` |
| `1B_1Q_Tilted_Pure` | `Destructive_Bell_1Cut` | 2 | `1` | `HYBRID_CIRCUIT_CUTTING` | `1.0000` | `0.9531` | **`0.0469`** | `oj_job_6e08f8d58da64ba3` |
| `1B_1Q_Purified_Mixed_082` | `Destructive_Bell_1Cut` | 4 | `3` | `HYBRID_CIRCUIT_CUTTING` | `0.8200` | `0.8594` | `0.0394` | `oj_job_50d32cbf54af4750` |
| `1B_1Q_Purified_Mixed_058` | `Destructive_Bell_1Cut` | 4 | `3` | `HYBRID_CIRCUIT_CUTTING` | `0.5800` | `0.5469` | `0.0331` | `oj_job_0bb5f6bfac35466d` |
| `1B_2Q_Entangled_Overlap` | `Destructive_Bell_2Pair` | 4 | `4` | `HYBRID_CIRCUIT_CUTTING` | `0.9840` | `0.9844` | **`0.0004`** | `oj_job_46eba52f8ef04daa` |
| `1C_1Q_Tilted_CSWAP_Control` | `Naive_Hadamard_CSWAP` | 3 | **`8`** | **`NATIVE_BLOCH_FALLBACK`** | `1.0000` | `0.7500` | **`0.2500`** | `oj_job_bc6da82377744a8c` |

**Key Takeaway:** On the identical tilted 1-qubit state, replacing textbook Hadamard-`CSWAP` ($k_{\mathrm{eff}} = 8 \implies \text{Bloch fallback}$) with `QMemNet`'s 1-cut Destructive-Bell compilation ($k_{\mathrm{eff}} = 1 \implies \text{Hybrid cutting}$) reduces live hardware estimation error by **`5.33x`** (`0.2500 -> 0.0469`). By default, `Planck2CutCompiler(allow_bloch_fallback=False)` blocks the $k_{\mathrm{eff}} = 8$ `CSWAP` circuit fail-closed before spending any shots.

---

## Benchmark 2 — Shared Coherent Quantum Memory ($n=2 \to k=1$) vs Matched Controls

![Benchmark 2](../assets/figures/fig2_coherent_memory_and_controls.png)

Across 8 entangled two-qubit states (`16` live Planck 2 QWC jobs, all executing in `HYBRID_CIRCUIT_CUTTING` at $k_{\mathrm{eff}} = 3 \le 5$, `128` two-copy shots/state = `256` single copies/state), a single compressed $k=1$-qubit shared quantum memory (`ZZFusedBrickworkEncoder`) serves two anticommuting memory-axis heads ($X_M$-correlated `0.65 XXZ + 0.35 XIZ` and $Y_M$-correlated `0.60 YZY + 0.40 YIY`):

| Protocol (Matched 256 Single-Copy Budget / State) | Quantum Memory Qubits | Classical Record Bits | Joint Dual-Head MSE | Error Ratio vs Planck 2 Shared Q-Memory |
|---|---:|---:|---:|---:|
| **Live Planck 2 `SharedQuantumMemoryNetwork`** | **`1`** | `0` | **`0.002462`** | **`1.00x`** |
| Best Fixed-Axis `EntanglementBreakingControl` (`EB-X`) | `0` | `1` | `0.011676` | `4.74x` |
| `ClassicalRecordProductControl` ($\operatorname{Tr}(A\rho)\operatorname{Tr}(B\rho)$) | `0` | `1` | `0.045127` | `18.33x` |
| `EntanglementBreakingControl` (`EB-Y`) | `0` | `1` | `0.091489` | `37.16x` |
| `EntanglementBreakingControl` (`EB-Z`) | `0` | `1` | `0.118725` | `48.22x` |
| `ClassicalShadowControl` (Paired Local Pauli Shadows) | `0` | `4` | `0.414253` | `168.26x` |

**Honest Degree-2 Boundary (`CubicDegreeNegativeControl`):** On the degree-3 odd polynomial target $\rho_z = \frac{I + z Z}{2} \mapsto z^3$, every two-copy affine-readout protocol is bounded below by the analytical Legendre $P_3$ projection floor $\mathrm{MSE} \ge \frac{4}{175} \approx 0.022857$ (grid audit: `0.023543`).

---

## Benchmark 3 — Mixed-Precision Optical Iterative Refinement on `/v1/solve/linear`

![Benchmark 3](../assets/figures/fig3_optical_linear_refinement.png)

Executed live on `POST /v1/solve/linear` (`dimension = 10`, `algo_type = "cv_inv"`, `12` optical iterations/round, `3` rounds = `360` shots/system):

| Condition Number $\kappa_2(A)$ | Round-1 Raw Relative Residual | Round-3 Refined Relative Residual | Residual Gain | Round-1 Solution Error | Round-3 Solution Error | Live Planck 2 Job IDs |
|---:|---:|---:|---:|---:|---:|---|
| **`87.5`** | `4.690e-3` | **`4.902e-4`** | **`9.57x`** | `15.58%` | **`0.45%`** (`34.8x` gain) | `oj_job_b09ac7f2e4e146fb`, `oj_job_ea2a91c077d3499b`, `oj_job_818d8d5e13ea42aa` |
| **`255.8`** | `3.180e-2` | **`5.311e-3`** | **`5.99x`** | `77.49%` | **`9.80%`** (`7.9x` gain) | `oj_job_2e25526eeb384848`, `oj_job_54ca8803cb9b4fa6`, `oj_job_215a6eeb58f74dd2` |
| **`830.0`** | `3.166e-2` | **`7.197e-3`** | **`4.40x`** | `75.00%` | **`42.70%`** | `oj_job_cc5dca847a284869`, `oj_job_baff4f1689d94c8d`, `oj_job_66408850596544ce` |

*(On well-conditioned ridge Gram matrices in Benchmark 4 below, 3 live optical refinement rounds drive the relative residual from `1.084e-3` down to **`2.412e-6`** — a **`449x`** precision improvement.)*

---

## Benchmark 4 — End-to-End Tri-Modal `QMemNet` Learning Pipeline

![Benchmark 4](../assets/figures/fig4_trimodal_pipeline_and_budget.png)

A single `regress_state_property(...).fit(train_specs, y_train)` call chained **`28` physical Planck 2 jobs** across all three optical engines (`1,088` shots total):
1. **Engine 1 (`POST /v1/solve/qubo`, `45` binary variables, `oj_job_2a711521ae8947a5`):** Selected 3 low-redundancy two-copy observables `['XXI', 'XZI', 'ZXZ']`.
2. **Engine 2 (`POST /v1/jobs`, `24` QWC-pooled circuits at `32` shots, $k_{\mathrm{eff}} = 3 \le 5$):** Extracted two-copy quantum-memory features across training and held-out states.
3. **Engine 3 (`POST /v1/solve/linear`, `3` optical refinement rounds, `oj_job_6ae9be4ddb034c1d` -> `oj_job_35611a9b6fee45bf` -> `oj_job_3e6e066e212141b2`):** Solved the closed-form ridge readout system to **`2.412e-6` relative residual**, achieving **`Train MSE = 0.003868`** and **`Held-Out Test MSE = 0.026731`**.
