# Combined Live Ojanvu `Planck 2` 336Q Hardware Benchmark Report (`QMemNet v2.0 + v3.0`: `S1–S7`)

All seven experimental suites (`S1–S6` in `benchmarks/run_planck2_v2_campaign.py` and `S7a–S7e` in `benchmarks/run_planck2_v3_suite_s7.py`) were executed live on **Ojanvu Quantum Labs' `Planck 2`** 336-mode optical quantum processor (`device_id: qpu_254f9eac3455`, device name `alpha`, lab `HYD-01`, `336` qubits / `512` dense QUBO variables, `https://api.ojanvu.com`).

### Combined Authoritative Shot & Receipt Reconciliation (`/v1/auth/me`: `S1–S7`)

| Audit Field | Combined `S1–S7` (`v2.0 + v3.0`) | Frozen `v2.0` (`S1–S6`) | Frozen `v3.0` (`Suite S7`) |
|---|---|---|---|
| **Timestamp (UTC)** | `2026-12-16T10:34:49.394840+00:00` | `2026-12-15T18:42:37.881634+00:00` | `2026-12-16T10:34:49.388101+00:00` |
| **Calibrated Bit Order** | `little` | `little` | `little` |
| **Total Live Jobs Executed** | **`322`** | `282` | **`40`** |
| **Endpoint Breakdown (Jobs / Shots)** | `/v1/jobs`: `184 / 5,424`; `/v1/solve/linear`: `108 / 4,260`; `/v1/solve/qubo`: `23 / 460`; `/v1/solve/ising`: `7 / 140` | `/v1/jobs`: `158`; `/v1/solve/linear`: `108`; `/v1/solve/qubo`: `11`; `/v1/solve/ising`: `5` | `/v1/jobs`: `26 / 656`; `/v1/solve/qubo`: `12 / 240`; `/v1/solve/ising`: `2 / 40` |
| **Execution Mode Breakdown (Jobs)** | `HYBRID_CIRCUIT_CUTTING`: `141`, `OPTICAL_LINEAR_CV_INV`: `108`, `NATIVE_CLIFFORD_MBQC`: `35`, `OPTICAL_QUBO`: `23`, `OPTICAL_ISING`: `7`, `NATIVE_BLOCH_FALLBACK` (diagnostic/control): `6`, `NATIVE_OPTICAL_1Q`: `2` | `HYBRID`: `117`, `CV_INV`: `108`, `CLIFFORD`: `35`, `QUBO`: `11`, `ISING`: `5`, `BLOCH`: `4`, `1Q`: `2` | `HYBRID`: `24`, `QUBO`: `12`, `ISING`: `2`, `BLOCH` (cut diagnostic): `2` |
| **Authoritative Total Billed Shots** | **`10,284`** | `9,348` (`<= 9,500` cap) | **`936`** (`<= 950` hard cap) |
| **Exact Reconciliation Gap** | **`0` shots** | `0` shots | **`0` shots** |
| **Shots by Suite / Sub-Suite** | Combined `S1–S7` = `10,284` | Preflight `62`, S1 `1,600`, S2 `1,568`, S3 `3,200`, S4 `50+1,172`, S5 `1,080`, S6 `616` | Cut diag `48`, S7a `272`, S7b `0`, S7c `212`, S7d `180`, S7e `224` |
| **Statistical Rigor** | `10,000`-resample paired bootstrap 95% CIs + Wilcoxon signed-rank + Holm–Bonferroni | `10,000` bootstrap (`seed=20261215`) | `10,000` bootstrap + Holm–Bonferroni |
| **Ledger SHA-256 Digest** | Pair: `c5eeeb54a4de75f6a2d0ae6d17a07dc71f75fc6710b18dc7b4872a8e6ea59cbc` | `a440dddc5c6c63df30a2a9a27bbeb6133da7d62b06d13782fd782085bbe2d9c6` | `09f32f340b82571a41b22de089acc119411b815f4002b3ac4797ac320776dbc1` |

All frozen CSV datasets, JSON summaries, statistical reports, and complete `282`-job + `40`-job receipt ledgers reside in [`benchmarks/results_v2/`](../benchmarks/results_v2/) and [`benchmarks/results_v3/`](../benchmarks/results_v3/). *(The v1.0 legacy 4,088-shot 4-benchmark campaign remains archived in [`benchmarks/results/`](../benchmarks/results/).)*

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

## Suite S7 — `QMemNet v3.0.0` Native QDL, 64Q MPS, Cryptanalysis & 6-Domain Live Campaign (`40` Jobs, `936` Shots)

Suite S7 validates every new `v3.0.0` pillar on live **Ojanvu `Planck 2`** (`qpu_254f9eac3455`, `40` live jobs, `936` authoritative billed shots strictly under the `950`-shot hard cap, **`0`-shot reconciliation gap**; concurrent external account traffic of `3,058` shots cleanly isolated via per-job receipt accounting).

### S7a — Native Quantum-to-Quantum Deep Learning (`0` `nn.Linear` Weights, `12` Jobs / `320` Shots)

#### 7a.1. Connected-4Q Hardware Cut-Ceiling Diagnostic (`48` Shots)
Two live 24-shot diagnostic jobs isolated Planck 2's connected-4Q cutting threshold:
- `oj_job_7b04508653f3421e` (`s7a_qcnn_h010_unstripped_zero_zz`, `k_eff = 7`, unstripped `cx; rz(0); cx`) $\to$ `NATIVE_BLOCH_FALLBACK`.
- `oj_job_d37ab17932e64470` (`s7a_qcnn_h010_keff5_boundary_probe`, `k_eff = 5`, `7` 2Q gates, `3.054 s`) $\to$ `NATIVE_BLOCH_FALLBACK`.
- Fusing the exact 3-cut ring preparation into Stage-1 `NativeQCNN` `ZZ` interactions lowered the full 4Q circuit to **`k_eff = 4` (`6` CX gates)**, unlocking **`8/8` (`100%`) `HYBRID_CIRCUIT_CUTTING`** execution below!

#### 7a.2. `NativeQCNN` (`4Q -> 2Q -> 1Q`, `0` Linear Params, `38` Quantum Params, `8` Live Jobs / `192` Shots)
- **Held-out Exact Cluster-Ising Benchmark (`N = 20`):** `NativeQCNN_Coherent` **`95.00%`** vs `MeasureAndReencode_Ablation` **`50.00%`** (`+45.0%`, 95% CI `[+0.20, +0.70]`, Cohen's $d_z = 0.744$, Wilcoxon $p_{\text{Holm}} = 0.0266$), `Local_Z_LogisticRegression` `50.00%`, `Local_XZ_LogisticRegression` `95.00%`.
- **Live `Planck 2` Evaluation (`N = 8`, `24` shots/state, `8/8` `HYBRID_CIRCUIT_CUTTING`):** Live accuracy **`75.00%`** (`6/8`) vs exact `100.0%` and ablation `50.0%` (mean abs $\langle Z\rangle$ error vs exact = **`0.147942`**, max = `0.301357`; 24-shot binomial sampling noise near $h_c=1.0$ transparently visible on $h=1.35, 1.55$).

| Case ($h$) | True Phase | Exact $\langle Z\rangle$ | Live `Planck 2` $\langle Z\rangle$ | Ablation $\langle Z\rangle$ | `|Live - Exact|` | Live Pred OK? | Cuts / Mode | Exec Time (s) | Live Job ID |
|---|---|---:|---:|---:|---:|---|---|---:|---|
| `h=0.10` | SPT | `+0.57597` | **`+0.583333`** | `+0.583205` | `0.007363` | Yes | `4` / `HYBRID` | `12.539` | `oj_job_faa2b64f182c44b1` |
| `h=0.25` | SPT | `+0.451531` | **`+0.666667`** | `+0.533958` | `0.215136` | Yes | `4` / `HYBRID` | `12.468` | `oj_job_9cd42fe8c32943f1` |
| `h=0.45` | SPT | `+0.286532` | **`+0.166667`** | `+0.468792` | `0.119865` | Yes | `4` / `HYBRID` | `12.153` | `oj_job_d2b0b10f50c44b6b` |
| `h=0.65` | SPT | `+0.136655` | **`+0.083333`** | `+0.410409` | `0.053322` | Yes | `4` / `HYBRID` | `12.514` | `oj_job_2da0a5a1de1a4bb2` |
| `h=1.35` | Paramagnetic | `-0.218023` | `+0.083333` | `+0.281090` | `0.301357` | No (near $h_c$) | `4` / `HYBRID` | `12.598` | `oj_job_a09597036e284a32` |
| `h=1.55` | Paramagnetic | `-0.280554` | `0.000000` | `+0.260638` | `0.280554` | No (near $h_c$) | `4` / `HYBRID` | `12.634` | `oj_job_2df033de26c04448` |
| `h=1.75` | Paramagnetic | `-0.331781` | **`-0.166667`** | `+0.244692` | `0.165115` | Yes | `4` / `HYBRID` | `12.663` | `oj_job_47dd3a8a13bd47db` |
| `h=1.95` | Paramagnetic | `-0.374155` | **`-0.333333`** | `+0.232142` | `0.040822` | Yes | `4` / `HYBRID` | `12.019` | `oj_job_31a9bfdda4e74c29` |

#### 7a.3. `QuantumBornMachine` (`4Q` Bars-and-Stripes `2×2`, `0` Linear Params, `15` Quantum Params, `2` Live Jobs / `80` Shots)

| Stage | Cuts / Mode | Shots | Exact MMD | Live `Planck 2` MMD | Exact $1 - \mathrm{TVD}$ | Live $1 - \mathrm{TVD}$ | Live vs Exact TVD | Exec Time (s) | Live Job ID |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Untrained | `3` / `HYBRID` | 40 | `0.068427` | `0.067032` | `0.358453` | `0.375` | `0.086204` | `13.506` | `oj_job_41110a3cc1f9419d` |
| **Trained** | `3` / `HYBRID` | 40 | **`0.015895`** | **`0.019121` (`3.51×` drop!)** | **`0.555170`** | **`0.525` (`+0.150`)** | `0.092786` | `11.214` | `oj_job_fec690ea68aa427b` |

---

### S7b — 64-Qubit Non-Clifford `default.mps` Scaling & Native QDL Audit (`0` Cloud Shots)

- **Exact Statevector Verification (`8Q` / `10Q`, $\chi_{\max}=64$):** Max statevector diff `9.95e-16` (`8Q`) and `4.98e-15` (`10Q`), expval diff `<= 2.22e-15`.
- **64-Qubit Non-Clifford Scaling (`2.9515e+11 GB` dense statevector equivalent):**
  - `ZZBrickwork_6L_NonClifford` ($\chi_{\max}=32$, `1,146` gates): **`0.3032 s`**, max bond $\chi = 22$, truncation error **`5.790e-19`**, RAM **`0.5368 MB`** (**`5.498e+14×`** compression), 256-shot Ferris–Vidal sampling **`0.0430 s`**.
  - `NativeQCNN_Hierarchical` ($\chi_{\max}=32$, `758` gates): **`0.3773 s`**, max bond $\chi = 32$, truncation error **`5.852e-06`**, RAM **`0.5782 MB`** (**`5.105e+14×`** compression), 256-shot Ferris–Vidal sampling **`0.0211 s`**.
- **Native Architecture Verification (`0` classical linear params across all models):**
  - `PureQuantumMemoryStack` (`N = 32` test sequences): Coherent MSE **`0.043459`** beats best EB-Z (`0.136407`, **`3.14×`**, Cohen's $d_z = -1.299$, Wilcoxon $W = 0.0$, **`p_Holm = 2.79 × 10⁻⁹`**), EB-X (`0.175720`), and EB-Y (`0.229967`).
  - `DissipativeQNN_[1,2,1]` (`42` params): Train fidelity `0.917912`, unseen Haar test fidelity `0.657137`.
  - `QuantumEquivariantLayer` (`4Q`): Max commutator Frobenius errors **`0.0`** (`Z2`), **`1.820e-15`** (`SU2`), **`2.431e-15`** (`permutation`).
  - `QuantumBoltzmannMachine` (`3Q`, `9` params): Relative entropy `1.595203 -> 0.002287`, final Gibbs fidelity **`0.998988`**.
  - `QuantumDiffusionModel` (`2Q`, `38` params): Diffused Bell fidelity `0.4300 -> 0.618031` (`+0.188031` gain).

---

### S7c — Cybersecurity: Unsupervised `QuantumZeroDayDetector` & 12-Node CFG Motif (`9` Jobs / `212` Shots)

- **Unsupervised `QuantumZeroDayDetector` (`4Q -> 2Q` `PureQuantumStateAutoencoder`, `0` linear params, `0` malware training labels, `22` quantum params):**
  - **Held-out `N = 40`:** `ROC-AUC = 1.0000`, `PR-AUC = 1.0000` (anomaly vs benign Wilcoxon $W = 0.0$, $d_z = 3.511$, $p_{\text{Holm}} = 9.54 \times 10^{-6}$). **Honest Regime-II Parity:** Matches `DequantizedClassicalSurrogate` (`1.0000`, max diff `4.44e-16`), `IsolationForest` (`1.0000`), and `OneClassSVM` (`1.0000`).
  - **Live `Planck 2` (`N = 8`, `24` shots/sample, `8/8` `HYBRID_CIRCUIT_CUTTING`, $k_{\mathrm{eff}} = 4$):** Live **`ROC-AUC = 1.0000`**, **`PR-AUC = 1.0000`**, live vs surrogate MAE **`0.042923`**, mean benign score **`0.0000`** vs mean zero-day score **`0.677083`** (95% CI `[0.53125, 0.8125]`).
  - Live Job IDs (benign): `oj_job_196c08b9feac4a37`, `oj_job_fd7792d50ca74d3e`, `oj_job_a67f728214394d07`, `oj_job_a267a6209eb94024`; (zero-day): `oj_job_b5b8d38f282c4b94`, `oj_job_5081a29c39284b3d`, `oj_job_c90f601b14764a79`, `oj_job_bd96610337bc4927`.
- **12-Node CFG Suspicious Motif (`QuantumGraphMotifSelector`, `/v1/solve/qubo`, `20` shots, `0.450 s`, `oj_job_7521af7f8bcf483f`):** **RAW** hardware selected exact implanted clique **`[2, 3, 4, 5]`** (`cardinality_exact = True`, `E = -10.905598`, **`Precision = 1.000`**, **`Recall = 1.000`**, matching exact exhaustive optimum and beating 50-trial random mean `0.315` precision).

---

### S7d — Cryptanalysis & Error Decoding (`/v1/solve/qubo`, `9` Jobs / `180` Shots — **`9/9` RAW Exact Global Optima!**)

Every instance below solved to its **exact global optimum in RAW 20-shot optical QUBO hardware output** (`~0.45 s`/job, zero discrepancy between RAW, 1-flip polish, and cluster polish):

| Task / Instance | QUBO Vars | Shots | RAW Hardware Outcome | RAW Exact? | 1-Flip / Cluster | Classical Baseline | Exec Time (s) | Live Job ID |
|---|---:|---:|---|---:|---|---|---:|---|
| `QUBOFactorizer N = 15` | 5 | 20 | **`3 × 5 = 15`** (`resE = 0.0`) | **Yes** | `3 × 5` / `3 × 5` | Exact `3 × 5` | `0.449` | `oj_job_bc90d308153a4cf3` |
| `QUBOFactorizer N = 21` | 11 | 20 | **`3 × 7 = 21`** (`resE = 0.0`) | **Yes** | `3 × 7` / `3 × 7` | Exact `3 × 7` | `0.451` | `oj_job_59bc2fb8daa74c2a` |
| `QUBOFactorizer N = 35` | 15 | 20 | **`5 × 7 = 35`** (`resE = 0.0`) | **Yes** | `5 × 7` / `5 × 7` | Exact `5 × 7` | `0.451` | `oj_job_39fbe76dd9a5434a` |
| `QUBOFactorizer N = 77` | 25 | 20 | **`7 × 11 = 77`** (`resE = 0.0`) | **Yes** | `7 × 11` / `7 × 11` | Exact `7 × 11` | `0.454` | `oj_job_f817fd32f3334634` |
| `QUBOFactorizer N = 143` | 30 | 20 | **`11 × 13 = 143`** (`resE = 0.0`) | **Yes** | `11 × 13` / `11 × 13` | Exact `11 × 13` | `0.455` | `oj_job_0cf62644eff54565` |
| `Hamming(7,4) s = [1,0,0]` | 12 | 20 | **`e = 1000000`** (`wt = 1`, ML) | **Yes** | ML exact | ML `wt = 1` | `0.450` | `oj_job_d4e94eb1068045da` |
| `Hamming(7,4) s = [1,1,0]` | 11 | 20 | **`e = 0010000`** (`wt = 1`, ML) | **Yes** | ML exact | ML `wt = 1` | `0.451` | `oj_job_39ac4eab414b423d` |
| `Hamming(7,4) s = [1,1,1]` | 10 | 20 | **`e = 0000001`** (`wt = 1`, ML) | **Yes** | ML exact | ML `wt = 1` | `0.450` | `oj_job_d4b175537ecc409a` |
| `3D Skewed Lattice SVP` | 8 | 20 | **`z = [3, 1, -2]`**, **`‖v‖ = 1.0000`** | **Yes** | `‖v‖ = 1.0000` | LLL `1.0000` (input `6.48..14.53`) | `0.450` | `oj_job_c85dd0aa32f44d20` |

*(Honest Scaling Boundary: QUBO integer factoring uses $O(\log^2 N)$ binary variables with heuristic optical annealing and does **not** achieve Shor's asymptotic polynomial-time scaling.)*

---

### S7e — Chemistry (`H2` VQE), Optimization (`MaxCut-64`) & Finance (`Portfolio-20`) (`10` Jobs / `224` Shots)

| Task & Endpoint | Problem Size | Shots | RAW Live Metric | Polished / SE Metric | Exact / Classical Baseline | Honest Verdict & Live Job IDs |
|---|---:|---:|---:|---:|---|---|
| **`MaxCut-64` (`/v1/solve/qubo`)** | 64 nodes | 20 | **`623.548`** (`0.468 s`) | **`623.548`** (`1-flip = SA`) | Greedy `599.777` (**`+3.96%`**); GW `573.219` (**`+8.78%`**) | **Beats both Greedy & GW RAW!** `oj_job_df32c8eb93984b56` |
| `MaxCut-64` (`/v1/solve/ising`) | 64 nodes | 20 | `0.0` *(negated sign!)* | `605.546` (1-flip) / `623.548` (SA) | Greedy `599.777`; GW `573.219` | **Reveals `-s^T J s - h^T s` API sign!** `oj_job_1da0e3c11dc84c59` |
| **`Portfolio-20` (`B=5`, `/v1/solve/qubo`)** | 20 assets | 20 | `k=5` RAW (`obj=-0.6139`, `Sharpe=1.2232`) | **`obj=-0.723089`**, **`Sharpe=1.65052`** | Exact global `-0.723089` / `1.65052`; Greedy `-0.7098` / `1.6314` | **RAW exact `k=5`; `0.0` gap vs exact!** `oj_job_4854dfb4e75c4181` |
| `Portfolio-20` (`B=5`, `/v1/solve/ising`) | 20 assets | 20 | `k=20` *(negated sign!)* | `obj=-0.723089`, `Sharpe=1.65052` | Exact global `-0.723089` / `1.65052` | **Confirms `-s^T J s - h^T s` API sign!** `oj_job_c9b92aec53954615` |
| **`H2` 2Q BK `BellFrame` (`R = 0.500 Å`)** | 2Q (`1.5×`) | 48 | `-1.071141 Ha` | `SE = 0.034719 Ha` (`within 2SE`) | FCI `-1.055160`, HF `-1.042996` (`|err|=0.01598 Ha`) | `2` vs `3` QWC circuits; `oj_job_1bfeed950b3a41b0`, `oj_job_d2b5f10b5aa44393` |
| **`H2` 2Q BK `BellFrame` (`R = 0.735 Å`)** | 2Q (`1.5×`) | 48 | `-0.965931 Ha` | `SE = 0.086131 Ha` (`within 2SE`) | FCI `-1.137306`, HF `-1.116999` (`|err|=0.17138 Ha`) | `2` vs `3` QWC circuits; `oj_job_5c3f77bacb844f27`, `oj_job_a572a2a870264473` |
| **`H2` 2Q BK `BellFrame` (`R = 1.500 Å`)** | 2Q (`1.5×`) | 48 | `-0.845105 Ha` | `SE = 0.058665 Ha` (`> 2SE`) | FCI `-0.998149`, HF `-0.910874` (`|err|=0.15304 Ha`) | Honest HF basin (`0.0399 Ha`) & 24-shot variance (`0.1135 Ha` mean err); `oj_job_9fc13bfad0db4054`, `oj_job_b311e0dd97e44229` |

---

## Frozen Artifact SHA-256 Manifests (`results_v2/` & `results_v3/`)

### Combined `S1–S7` & Suite S7 Manifest (`benchmarks/results_v3/suite_s7_receipt_ledger.sha256`)

| Artifact | SHA-256 Digest |
|---|---|
| **Combined `S1–S7` Ledger Pair Digest** | `c5eeeb54a4de75f6a2d0ae6d17a07dc71f75fc6710b18dc7b4872a8e6ea59cbc` |
| `suite_s7_receipt_ledger.json` (`40` live jobs, `936` shots, `0` gap) | `09f32f340b82571a41b22de089acc119411b815f4002b3ac4797ac320776dbc1` |
| `suite_s7_summary.json` | `2fcf40542d543a81042e28079dce4d62dc5b46034a220c02562135895d29800f` |
| `suite_s7a_native_qdl.csv` | `57a7561dc6f7b327b1633cc1c57a0d9102a442ae165d65d2801646acbf7cf757` |
| `suite_s7b_mps64_and_native_bench.csv` | `2b30476f124c204ca45f2826356cf3d239caad015c06f7d8103487961294ea01` |
| `suite_s7c_cyber_zeroday_cfg.csv` | `5b5d93cddd4b0ba8001c427e6b24d9583310a73c9409abb193920170fd9c824d` |
| `suite_s7d_factor_decode_svp.csv` | `974a8106759ba38af45e241cd3e137fb10f8a86cd7040b13f7dc6e5137880e2e` |
| `suite_s7e_chem_opt_finance.csv` | `2fe253eb5376cb161807eff396dd28c873c028e938a256f11f6edbe68005a14a` |

### Frozen `S1–S6` Manifest (`benchmarks/results_v2/receipt_ledger.sha256`)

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
