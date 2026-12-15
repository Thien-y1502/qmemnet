# Live Ojanvu `Planck 2` 336Q Hardware Benchmark Report (`QMemNet v2.0.0`)

All six experimental suites (`S1`–`S6`) in `benchmarks/run_planck2_v2_campaign.py` were executed live on **Ojanvu Quantum Labs' `Planck 2`** 336-mode optical quantum processor (`device_id: qpu_254f9eac3455`, device name `alpha`, lab `HYD-01`, `336` qubits / `512` dense QUBO variables, `https://api.ojanvu.com`).

### Authoritative Shot & Receipt Reconciliation (`/v1/auth/me`)

| Audit Field | Verified Value |
|---|---|
| **Campaign Timestamp (UTC)** | `2026-12-15T18:42:37.881634+00:00` |
| **Calibrated Bit Order** | `little` (verified on 2Q `oj_job_0b772e6192f44e0a` & 336Q `oj_job_0cd78760135646d7`) |
| **Total Live Jobs Executed** | **`282`** (`/v1/jobs`: `158`, `/v1/solve/linear`: `108`, `/v1/solve/qubo`: `11`, `/v1/solve/ising`: `5`) |
| **Execution Mode Breakdown** | `HYBRID_CIRCUIT_CUTTING`: `117`, `OPTICAL_LINEAR_CV_INV`: `108`, `NATIVE_CLIFFORD_MBQC`: `35`, `OPTICAL_QUBO`: `11`, `OPTICAL_ISING`: `5`, `NATIVE_BLOCH_FALLBACK` (intentional raw controls): `4`, `NATIVE_OPTICAL_1Q`: `2` |
| **Account Shot Counter (`/v1/auth/me`)** | `41,158` before $\to$ `50,506` after (`49,494` remaining of `100,000` quota) |
| **Authoritative Total Billed Shots** | **`9,348`** (`<= 9,500` hard cap) |
| **Exact Reconciliation Gap** | **`0` shots** (`sum(suite deltas) = sum(receipt billed_shots) = 9,348`) |
| **Shots by Suite** | Preflight: `62`, S1: `1,600`, S2: `1,568`, S3: `3,200`, S4 probe+suite: `50 + 1,172`, S5: `1,080`, S6: `616` |
| **Statistical Rigor** | `10,000`-resample paired bootstrap 95% CIs (`seed=20261215`) + two-sided Wilcoxon signed-rank + step-down Holm–Bonferroni correction |

All frozen CSV datasets, `campaign_summary.json`, `statistics_report.json`, and the complete `282`-job `receipt_ledger.json` reside in [`benchmarks/results_v2/`](../benchmarks/results_v2/). *(The v1.0 legacy 4,088-shot 4-benchmark campaign remains archived in [`benchmarks/results/`](../benchmarks/results/).)*

---

## Suite S1 — Regime-I Coherent Quantum Memory Separation & Boundary Controls (`1,600` Shots)

Across **`N = 24`** independent paired two-qubit entangled states (`48` two-copy Bell-Frame shots/state in `HYBRID_CIRCUIT_CUTTING`, $k_{\mathrm{eff}} = 4 \le 5$), a single $k = 1$-qubit coherent quantum memory (`ZZFusedBrickworkEncoder`) serves three anticommuting heads simultaneously:

| Protocol (`N = 24` Independent States) | Joint 3-Head MSE ($\pm$ SD) | Ratio vs Planck 2 | Paired 95% Bootstrap CI ($\Delta$) | Cohen's $d_z$ | Wilcoxon $p_{\text{Holm}}$ |
|---|---:|---:|---|---:|---:|
| **Live `Planck 2` Coherent Memory (`k = 1`)** | **`0.024477 ± 0.031985`** | **`1.00×`** | *(Reference)* | — | — |
| Ideal 48-Shot Simulator Coherent Memory | `0.014987 ± 0.011719` | `0.61×` | `[-0.0014, +0.0233]` (Indist.) | `+0.299` | `0.6431` (n.s.) |
| Shot-Matched Classical Product Control | `0.058049 ± 0.041789` | **`2.37×`** | `[-0.0531, -0.0141]` | `-0.674` | `6.00 × 10⁻³` |
| Exact $\infty$-Shot Best Entanglement-Breaking (`EB-Y`) | `0.069543 ± 0.082063` | **`2.84×`** | `[-0.0766, -0.0172]` | `-0.590` | `0.0808` (`p_raw = 0.0269`) |
| Shot-Matched Best Entanglement-Breaking (`EB-Y`) | `0.110844 ± 0.109255` | **`4.53×`** | `[-0.1314, -0.0480]` | `-0.807` | **`2.56 × 10⁻⁴`** |
| Shot-Matched `EB-Z` / `EB-X` | `0.157408` / `0.172259` | `6.43×` / `7.04×` | — | — | — |
| Shot-Matched Classical Shadows | `0.266364 ± 0.196261` | **`10.88×`** | `[-0.3279, -0.1666]` | `-1.195` | **`5.01 × 10⁻⁶`** |

- **Key Live Job IDs (sample of 24):** `oj_job_6753fd772ce54973` (`s1_bell_s00`), `oj_job_57a699eec4b343b8` (`s1_bell_s01`), `oj_job_dedb1b68bc154cb4` (`s1_bell_s02`), `oj_job_1379ee599f384b67` (`s1_bell_s03`).
- **Honest Depolarizing Noise Crossover ($p^* = 0.6654$):** Live Pauli-twirled `Planck 2` checkpoints (`N = 6`) beat exact `EB-Y` (`0.069543`) at $p = 0.0$ (`0.030788`), $p = 0.25$ (`0.022096`), and $p = 0.60$ (`0.048346`), then **cross over and lose at $p = 0.80$** (`0.083469 > 0.069543`; exact density-matrix MSE = `0.100525`).
- **Honest Degree-2 Negative Control ($f^*(\rho_z) = z^3$):** Analytical Legendre $P_3$ floor $= 4/175 = 0.022857$; exact 201-pt best degree-2 MSE $= 0.023543$; 5-pt exact $= 0.023964$; live 5-pt Planck 2 $= 0.011372$ (degree ceiling confirmed).

---

## Suite S2 — 336Q Multi-Basis Scaling, `dag_zz_fuse` Rescue, Bell-Frame & Barren Plateau (`1,568` Shots)

### 2A. Full 336-Qubit Multi-Basis & `84×` Spatial Multiplexing (`NATIVE_CLIFFORD_MBQC`, $k_{\mathrm{eff}} = 0$)

| Family | Qubits | Pairs / Stabilizers | Ideal Exp. | Live `Planck 2` Exp. | Abs Error | Shots | Exec Time (s) | Live Job ID |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Parallel_Bell_ZZ` | **336** | 168 | `+1.0000` | **`+1.000000`** | `0.000000` | 32 | `3.115` | `oj_job_55c014b1e32c4de3` |
| `Parallel_Bell_XX` | **336** | 168 | `+1.0000` | **`+0.999628`** | `0.000372` | 32 | `3.971` | `oj_job_4b3c4773a351408b` |
| `Parallel_Bell_YY` | **336** | 168 | `-1.0000` | **`-0.999256`** | `0.000744` | 32 | `5.013` | `oj_job_2b01d516d7c64c39` |
| `2D_Cluster_16x21` | **336** | 168 | `+1.0000` | **`+1.000000`** | `0.000000` | 32 | `16.364` | `oj_job_8dca0732af094979` |
| **`SpatialMultiplex_84x4Q_GHZ`** | **336** | 252 (`84` circs) | `+1.0000` | **`+0.993180`** | `0.006820` | **64** (`5,376` eq., **`84.0×`**) | `4.819` | `oj_job_3fff9f627c41424d` |

### 2B. `dag_zz_fuse` Compiler Rescue (`20/20` Circuits Rescued, `0.0%` Fallback, Max Frobenius Error `9.848e-15`)

| Live-Tested Circuit (`4Q`) | $k_{\text{raw}} \to k_{\text{fused}}$ | Live Raw Mode $\to$ Fused Mode | Live Raw TVD | Live Fused TVD | Live Raw $\to$ Fused Job IDs |
|---|---|---|---:|---:|---|
| `qaoa_interleaved_00_4q` | `9 -> 3` | `BLOCH_FALLBACK -> HYBRID` | `0.166667` | **`0.062500`** | `oj_job_8d8c396060334611` $\to$ `oj_job_0a714b0650904f6c` |
| `trotter_ising_00_4q` | `9 -> 3` | `BLOCH_FALLBACK -> HYBRID` | `0.153890` | **`0.071410`** | `oj_job_00354096d23a4ea9` $\to$ `oj_job_1d3d26429e2648e8` |
| `qdl_brickwork_00_4q` | `12 -> 3` | `HYBRID -> HYBRID` | `0.035782` | **`0.019514`** | `oj_job_67669a2875624a61` $\to$ `oj_job_36b62dd2cb184b66` |
| `iqp_chem_00_4q` | `12 -> 3` | `BLOCH_FALLBACK -> HYBRID` | `0.296072` | **`0.107359`** | `oj_job_f9e6e9690dc04b84` $\to$ `oj_job_5858267171494a63` |
| **Mean (`N = 4` Live)** | **`10.5 -> 3.0`** | **0.0% Fallback** | **`0.163103`** | **`0.065196` (`2.50×` lower)** | 95% CI `[-0.1622, -0.0382]`, $d_z = -1.376$ |

### 2C. `BellFrameEstimatorV2` & Barren-Plateau Scaling
- **4Q Heisenberg (`9` terms):** `1` Bell-Frame circuit (`64` shots, `oj_job_af311c1ba8514b46`, `|err| = 0.16075`) vs `3` QWC circuits (`192` shots, `|err| = 0.097062`) $\implies$ **`3.0×` circuit compression**.
- **2Q Bravyi–Kitaev H$_2$ (`6` terms):** `2` Bell-Frame circuits (`64` shots, `oj_job_19f17f17d0ce4a8d; oj_job_121e41fd354845bb`, `|err| = 0.045359`) vs `3` QWC (`96` shots, `|err| = 0.013297`) $\implies$ **`1.5×` compression**.
- **Honest Structural Boundary (4Q Jordan–Wigner H$_2$):** Compresses from `5` QWC groups to `4` Bell-Frame groups (`1` Bell circuit + `3` QWC fallback circuits = **`1.25×`**).
- **Barren Plateau Audit:** Naive global ansatz decays exponentially with $\alpha = 0.5874$ (`Var(n=10) = 7.632e-22`, barren plateau indicated); local `QMemNet` ansatz maintains $\alpha = 0.0133$ (`Var(n=10) = 0.5119`, barren plateau avoided).

---

## Suite S3 — Optical Linear Refinement, Sub-Budget Showdown & `13×13` Hardware Discovery (`3,200` Shots)

### 3A. Live $\kappa$-Sweep (`N = 16` Live `10×10` Systems, `[3, 3, 3]` = `90` Shots Each)
Across all `16` live matrices, Round-3 refinement improves log-residual significantly over Round-1 (`Wilcoxon W = 0.0`, **`p_Holm = 1.53 × 10⁻⁴`**, Cohen's $d_z = -1.063$, overall live median improvement **`14.49×`**; quantized float64 model `N = 40` median improvement `3,667,598.54×`):
- $\kappa \approx 20$ (`n = 4`): median `3.307e-3` $\to$ **`1.826e-7`** (**`26,193.78×`** median gain)
- $\kappa \approx 88$ (`n = 4`): median `1.712e-2` $\to$ **`8.179e-4`** (**`38.71×`** median gain)
- $\kappa \approx 256$ (`n = 4`): median `1.038e-2` $\to$ **`1.902e-3`** (**`4.18×`** median gain)
- $\kappa \approx 830$ (`n = 4`): median `6.307e-3` $\to$ **`2.452e-3`** (**`3.75×`** median gain)

### 3B. Live Sub-Budget Showdown (`90`-Shot Refinement vs `90`-Shot & `270`/`360`-Shot Raw Calls)

| $\kappa_2(A)$ | Protocol | Rounds × Iters | Total Shots | Relative Residual $\ell_2$ | Solution Rel. Error | Live Job IDs |
|---:|---|---:|---:|---:|---:|---|
| **`90.762`** | **`SubBudget_Refined_[3,3,3]`** | `3 × 3` | **`90`** | **`2.318e-4`** | **`0.321%`** | `oj_job_0d44186a12a14764; oj_job_f59018f4b5254ebb; oj_job_586eea7816aa4a18` |
| `90.762` | `Single_Raw_Call_iters=9` | `1 × 9` | `90` | `9.929e-3` (`42.8×` worse) | `25.515%` (`79.4×` worse) | `oj_job_6ab3b1f4c1634a53` |
| `90.762` | `Single_Raw_Call_iters=27` | `1 × 27` | **`270` (`3×`)** | `5.562e-3` (**`24.0×` worse**) | `17.720%` (**`55.1×` worse**) | `oj_job_59f568e912cd4db4` |
| **`474.357`** | **`SubBudget_Refined_[3,3,3]`** | `3 × 3` | **`90`** | **`1.616e-3`** | **`10.398%`** | `oj_job_db282f026cd248af; oj_job_a205d4d0c24a4a02; oj_job_a309a587e1cd47c0` |
| `474.357` | `Single_Raw_Call_iters=9` | `1 × 9` | `90` | `5.872e-3` (`3.63×` worse) | `34.580%` (`3.33×` worse) | `oj_job_6e99a0d3f12349dc` |
| `474.357` | `Single_Raw_Call_iters=36` | `1 × 36` | **`360` (`4×`)** | `2.241e-3` (`1.39×` worse) | `24.284%` (`2.34×` worse) | `oj_job_493265e2d71749e4` |

### 3C. Live Hardware Stability Discovery: `13×13` Optical Tiling Rescues `D = 52` & `D = 104`

| Dimension $D$ | Tile Size | Blocks | Sweeps | Residual Trajectory | Final Rel. Residual | Final Sol. Error | Shots / Jobs | Representative Job IDs |
|---:|---:|---:|---:|---|---:|---:|---:|---|
| Diagnostic `26×26` | `26` (`iters=8`) | 1 | 1 | `1.0 -> 2.2859` (diverges!) | `2.2859` | — | `80` / 1 | `oj_job_c5edfb27ddb3409f` |
| Diagnostic `13×13` | **`13`** (`iters=3`) | 1 | 1 | `1.0 -> 1.27e-4` (converges!) | **`1.27e-4`** | — | `30` / 1 | `oj_job_fea0f9fc776d489f` |
| `52` ($\kappa = 7.39$) | `26` (stalled) | 2 | 2 | `1.0 -> 0.9694 -> 0.9694` | `0.96938` | `102.80%` | `120` / 4 | `oj_job_469a327bb0744d09` ... `oj_job_3838e7466211420f` |
| **`52`** ($\kappa = 7.39$) | **`13` (rescued!)** | 4 | 2 | **`1.0 -> 0.1593 -> 0.0297`** | **`0.02966` (`32.7×` drop)** | **`4.73%`** | `240` / 8 | `oj_job_d761d4eaefd6401e` ... `oj_job_6b76c08e1a5b44a6` |
| `104` ($\kappa = 7.40$) | `26` (stalled) | 4 | 2 | `1.0 -> 0.9304 -> 0.9304` | `0.93035` | `99.01%` | `240` / 8 | `oj_job_2f687e7ae29d49f9` ... `oj_job_e81ebb0c25404945` |
| **`104`** ($\kappa = 7.40$) | **`13` (rescued!)** | 8 | 1 | **`1.0 -> 0.1433`** | **`0.14326` (`6.5×` drop)** | **`28.25%`** | `240` / 8 | `oj_job_6872572cd97a4719` ... `oj_job_7658d56969fe47ff` |

---

## Suite S4 — PyTorch QDL Vision on UCI Digits `8×8` (`5`-Fold CV `N = 1,797`, `1,172 + 50` Shots)

| Model | Params | 5-Fold Mean Accuracy ($\pm$ SD) | Paired Comparison vs `QMemNet_PyTorch_QDL` |
|---|---:|---:|---|
| **`QMemNet_PyTorch_QDL`** | `456` | **`87.70% ± 1.84%`** | Reference |
| **`Dequantized_Surrogate`** | `456` | **`87.15% ± 1.87%`** | **Indistinguishable 95% CI `[-0.17%, +1.28%]`, $p_{\text{Holm}} = 0.2456$** (honest Regime-II parity!) |
| `ClassicalConv2D_Matched` | `434` | `92.15% ± 1.72%` | Classical beats QDL ($p_{\text{Holm}} = 1.38 \times 10^{-7}$) |
| `LogisticRegression` / `RandomForest` / `MLP` / `RBF_SVM` | — | `96.83%` / `97.61%` / `97.66%` / `98.11%` | Strong classical baselines reported transparently |

- **Live Fold-0 on `Planck 2`:**
  - `336` test images evaluated live via **4 multiplexed 336Q jobs** (`oj_job_4aa105a55e0a4101`, `oj_job_4e076f98f4254789`, `oj_job_5587eda0346a47ff`, `oj_job_b106bc5d3ec04bf0`): **`128` billed shots** vs `10,752` unbatched (**`84.0×` compression**, MAE vs Clifford Tableau = **`0.003767`**).
  - Live `BatchedSPSA` (`3` steps): **`384` shots** vs `4,224` PennyLane parameter-shift equivalent (**`11.0×` compression**; full training equivalent `991,232` shots vs `1,172` live shots).
  - Live `OpticalLinearReadout` (`10` heads, `16×16` Gram, `500` shots, max rel. residual `0.0616`): Fold-0 test acc **`85.00%`** vs exact surrogate `84.72%`.

---

## Suite S5 — WDBC (`N = 569`), Phase-Memory Sequences (`N = 45`) & QDL Ecosystem Zoo (`1,080` Shots)

- **WDBC 5-Fold CV (`N = 569`):**
  - `QuantumClassifier_TriModal_LiveOpt`: **`91.39%`** (`AUC 0.9720`) vs `Dequantized_Surrogate`: **`91.56%`** (`AUC 0.9735`, 95% CI `[-1.41%, +1.05%]`, $p_{\text{Holm}} = 0.7815$ — exact Regime-II parity!). Live Fold-0 evaluated all `114` test patients in `5` 336Q cortex jobs (`160` shots, **`22.8×` compression**, MAE `0.000457`, e.g., `oj_job_ea764d2d993d4248` ... `oj_job_cba661e9d3c54944`).
  - `QBoost` Live QUBO & Live Ising (`10` live jobs across folds, e.g., `oj_job_f0049bb98a8d4fae`, `oj_job_f7654590560c4f64`): both **`94.55%`** (`AUC 0.9783`, identical to surrogate; statistically indistinguishable from `RandomForest` `95.61%`, $p_{\text{Holm}} = 0.5345$).
  - `QuantumKernelSVM`: Projected **`95.78%`** (`AUC 0.9912`), Fidelity `93.85%` (`AUC 0.9873`), Stabilizer `92.79%` (`AUC 0.9808`), vs `LogisticRegression` `97.89%` and `RBF_SVM` `98.07%`.
- **Sequence Phase-Memory (`N = 45` trajectories):**
  - `QuantumSequence_Coherent` MSE = **`0.018685`** beats `EB-Z` (`0.574666`, **`30.76×`**, $p_{\text{Holm}} = 3.98 \times 10^{-13}$) and `EB-X` (`0.377125`, **`20.18×`**, $p_{\text{Holm}} = 2.97 \times 10^{-10}$).
  - `QuantumTransformerBlock` MSE = **`0.005520`** (vs matched `Classical_GRU` `0.003159` and `Classical_MLP` `0.129093`); live `Planck 2` readout MSE = **`0.001368`**.
- **PyTorch QDL Ecosystem Zoo:**
  - `QuantumGraphConv` (6-node graph topology, 3 seeds, `29` params): **`100.0% ± 0.0%`**.
  - `QuantumLoRA` (frozen `128×64` classifier shift adaptation, **`389 / 8,645 = 4.5%`** trainable params): **`0.0% -> 100.0%`**.
  - `QuantumBilinearLayer` (1D Helmholtz PDE $k=2$, exact 2nd-order autograd, `32` params): **`rel L2 = 0.015895`** (`PDE residual 0.5635 -> 0.00176`).

---

## Suite S6 — 6 Live Component Ablations & End-to-End Pareto Cost Audit (`616` Shots)

| Stack | Quantum Shots | QUBO Shots | Linear Shots | Cloud Jobs | Total Shots | Fallback Rate | Shot Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1_Naive_PennyLane_Qiskit_VQC` | `7,008` | `0` | `0` | `351` | **`7,008`** | `100.0%` | `1.00×` |
| `2_Raw_Ojanvu_API_No_QMemNet` | `3,216` | `20` | `270` | `114` | **`3,506`** | `100.0%` | `2.00×` |
| **`3_QMemNet_v2_Full_Stack`** | **`496`** | **`20`** | **`90`** | **`31`** | **`606`** | **`0.0%`** | **`11.56×`** *(5.79× vs Raw Ojanvu)* |

**Live Ablation Highlights (`A1`–`A6`):**
- `A1_minus_BellFrame`: `3.0×` shot overhead (`32 -> 96` shots, `oj_job_80ffd05606ef4b6e`).
- `A2_minus_dag_zz_fuse`: `10.0×` live TVD degradation (`0.020833 -> 0.208333`, `HYBRID -> BLOCH_FALLBACK`, `oj_job_3aaceeeb6dcf495a` vs `oj_job_90f8c24fb3364c97`).
- `A3_minus_336Q_SpatialMultiplex`: **`84.0×`** shot overhead (`32 -> 2,688` shots for `84×4Q GHZ`, `oj_job_7cb77da52e3c45df`).
- `A4_minus_CutBinPacker`: `2.0×` shot overhead (`32 -> 64` shots for $2\times 2Q$ non-Clifford batch, `oj_job_15114c1883c54b59`).
- `A5_minus_OpticalQUBO`: WDBC `8/30` feature selection accuracy `96.49%` (`E = -223.76`, `oj_job_5054dd43d9af4880`) vs random subset mean `94.43%` (`E = -217.43`).
- `A6_minus_SubBudgetRefinement`: Matched `90`-shot $\kappa = 120$ linear residual worsens **`2.96×`** (`9.951e-3 -> 2.942e-2`, `oj_job_3a79879118724253` ... `oj_job_45070c5cbe574a52`).

---

## Frozen Artifact SHA-256 Manifest (`benchmarks/results_v2/receipt_ledger.sha256`)

| Artifact | SHA-256 Digest |
|---|---|
| `receipt_ledger.json` | `a440dddc5c6c63df30a2a9a27bbeb6133da7d62b06d13782fd782085bbe2d9c6` |
| `suite_s1_memory_separation.csv` | `bc345522b98a80db4fdacfb3ba03e026a093e4b6280e5b4cc9c4146087b3c4b9` |
| `suite_s1_noise_crossover.csv` | `42219a5ad5a598ac553160cf9ee5ad29eb05a9c04f2fa0c020cdcb2fb1f2555b` |
| `suite_s1_cubic_control.csv` | `33dd5b18265edf4eb1eadc841ff15144917b5535a25a4bb06a1028806cd6c1ed` |
| `suite_s2_width_scaling_336q.csv` | `76542df81b076defa78da2cb27e56e5c526bf9253c3225df9bd9ab58745533b5` |
| `suite_s2_compiler_rescue.csv` | `eab9a042055287ef761a5fa4d664dab44fe6dac81561dd4cc1cb11791b47510a` |
| `suite_s2_bell_estimator.csv` | `e8a3ac8b4b45101061b0557c69468a08eefd09add26649da25a0b69769b4c019` |
| `suite_s2_barren_plateau.csv` | `c16c334e8d7ff7082634a646bd1a37f14f204c72ceb28ab5b9334693c3a4d8cb` |
| `suite_s3_linear_kappa_sweep.csv` | `7b5b77088c903814072d53256fe8a388e39c84087378a12681694e6561b2731d` |
| `suite_s3_subbudget_showdown.csv` | `bb41809bad1e3ae9782cd8c0cb33167028a2098384c048b91df9448c422d8760` |
| `suite_s3_block_tiling_52_104.csv` | `004cc1123b9c19aba5054359731ffaab6e4a67622b9fad07f466e58bd52f6286` |
| `suite_s4_digits_5fold.csv` | `108f14bec376446f83545cac2d3a0209de01119899dbb54b5fb595174f2fd858` |
| `suite_s4_training_trajectory.csv` | `65d6b1093cbaa2303efe91cfc86c9a8ab6534529f1774ea5e405174c78f5c378` |
| `suite_s5_breast_cancer_5fold.csv` | `8ea95a80b49414bf0729efe2d799987ee898eeb5415e3d695ec3fcb6d4ff4cb6` |
| `suite_s5_sequence_phase_memory.csv` | `a65aadd4dc8e0e82df3238ebc6a8ac1fc41d2261e7f491ccdf91909edaec10b3` |
| `suite_s5_ecosystem_zoo.csv` | `a01c596171a820d71a21f229f44c5b0d9342c19f7b6e991bb440bcbd71ab9649` |
| `suite_s6_ablations.csv` | `8f8b1ffc96f235e6c7fc4008025b4a1862e648f2f324ca0d166d490d1d9b0b12` |
| `suite_s6_pareto_cost.csv` | `4a18190ac391b2a40116db082247692e9c782996632d5a570de9aab93da6f45e` |
