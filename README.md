# QMemNet v3.2 — Universal Native Quantum Deep Learning, 64Q MPS, Standardized Benchmark Suite & 336Q Ojanvu Planck 2 Platform

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI v3.2.0](https://img.shields.io/pypi/v/qmemnet.svg?color=0072B2)](https://pypi.org/project/qmemnet/)
[![Release v3.2.0](https://img.shields.io/badge/Release-v3.2.0-0072B2.svg)](https://github.com/Thien-y1502/qmemnet/releases/tag/v3.2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests 229/229](https://img.shields.io/badge/Tests-229%2F229_Passing-009E73.svg)](https://github.com/Thien-y1502/qmemnet/actions)
[![Native QDL](https://img.shields.io/badge/Native_QDL-0_nn.Linear_Pure_Quantum-D55E00.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/NATIVE_QDL_GUIDE.md)
[![64Q MPS](https://img.shields.io/badge/default.mps-64Q_in_0.303s-56B4E9.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/NATIVE_QDL_GUIDE.md#6-64-qubit-non-clifford-mps-simulation--low-shot-local-to-qpu-workflow)
[![Qiskit Runtime Drop-In](https://img.shields.io/badge/Qiskit-BackendV2_%7C_Runtime_V2-6929C4.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/OJANVU_QISKIT_GUIDE.md)
[![Planck 2 336Q Verified](https://img.shields.io/badge/Ojanvu_Planck_2-322_Live_Jobs_%7C_0_Gap-009E73.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md)

**`QMemNet` (`qmemnet` v3.2.0)** is an open-source (`Apache-2.0`), **4-layer Universal Quantum Computing, Native Quantum Deep Learning & Standardized Scientific Benchmarking Platform** engineered for **Ojanvu Quantum Labs' 336-mode `Planck 2`** optical quantum processor (`https://api.ojanvu.com`, supporting the upgraded 40-cut bounded non-Clifford engine, zero-shot `/v1/analyze` & server-side `allow_fallback=false`, `64×64` float64 optical linear solving, `128×128+` block-FGMRES, and `512` dense / `8,192` sparse optical QUBO), **64-qubit non-Clifford Matrix Product State (`default.mps`)** local simulation, **336-qubit Aaronson–Gottesman Clifford Tableau (`default.clifford`)**, **OpenQASM 3.0**, and multi-vendor cloud interoperability (**Qiskit**, **PennyLane**, **Amazon Braket**, **Azure Quantum**).

Across **21 modular subpackages** plus **3 PennyLane-idiomatic top-level modules** (`ops`, `measurements`, `qnode`), `QMemNet v3.2.0` unifies four complete layers and adds a publication-grade **Standardized Benchmark Suite** (`qmemnet.benchmark_suite`) and **Process-Convergence Visualization Engine** (`qmemnet.viz.process_viz`):

1. **Layer 1 — Universal Core, 64Q Non-Clifford MPS, 336Q Clifford & Multi-Vendor Interop (`ops`, `measurements`, `qnode`, `backends`, `templates`, `transforms`, `viz`):**
   - `45+` universal gates, CPTP noise channels, `adjoint`/`ctrl` modifiers, `10` measurement processes, `19` circuit templates, `18` composable transforms (`dag_zz_fuse`, `bell_frame_diagonalize`, `spatial_multiplex`, `zero_noise_extrapolation`, `readout_mitigation`, `cut_circuit_decompose`), and pure-vector circuit plotting (`draw`, `draw_mpl`, `specs`).
   - **`default.mps` (`MPSState`, `MPSDevice`)**: Genuine mixed-canonical SVD Matrix Product State simulator scaling to **64 non-Clifford qubits in `0.303 s` and `0.537 MB`** (`5.50×10¹⁴×` memory compression vs `2.95×10¹¹ GB` dense statevector) with exact vectorized Ferris–Vidal conditional sampling (`0.043 s` for 256 shots) and agreement `< 5×10⁻¹⁵` vs exact statevector.
   - **`default.clifford` (`336Q`)**, exact **`default.statevector`**, noisy **`default.mixed`**, **`ojanvu.planck2`**, zero-key **`ojanvu.replay`**, **`qiskit.backend`**, bidirectional **`OpenQASM 3.0`** (`tape_to_openqasm3`, `openqasm3_to_tape`), and zero-hard-dependency adapters (**`PennyLaneDeviceAdapter`**, **`BraketDeviceAdapter`**, **`AzureQuantumDeviceAdapter`**).
2. **Layer 2 — Native Quantum-to-Quantum Deep Learning (`qmemnet.native`) + Full PyTorch QDL Stack (`qmemnet.torch`, `gradients`, `optim`):**
   - **Pure-Quantum Native QDL (`qmemnet.native`, 0 classical `nn.Linear` weights, 100% PyTorch-optional):** `QuantumStateTensor`, `QuantumCircuitSequential`, `QuantumChannelSequential`, **`NativeQCNN`** (`QuantumConvLayer`, `QuantumPoolLayer`), **`DissipativeQNN`** (`DissipativeQNNLayer`, exact Stinespring CPTP adjoint backpropagation), **`PureQuantumMemoryStack`**, **`PureQuantumSwapAttention`**, **`QuantumBornMachine`**, **`PureQuantumStateAutoencoder`**, **`QuantumBoltzmannMachine`**, **`QuantumDiffusionModel`**, **`QuantumEquivariantLayer`** (`Z2`, `SU2`, `S_n` permutation with commutator Frobenius error `< 2.5×10⁻¹⁵`), **`QuantumReservoirComputer`**, **`TensorNetworkNativeLayer`** (`MPS`/`TTN`/`MERA`), `5` quantum-native losses (`PureStateFidelityLoss`, `TraceDistanceLoss`, `BuresDistanceLoss`, `QuantumRelativeEntropyLoss`, `MMDLoss`), and **`NativeQuantumTrainer`**.
   - **Full `v2.0` PyTorch QDL Zoo (`qmemnet.torch`):** All **15 PyTorch `nn.Module` layers** (`TorchLayer`, `QuantumLinear`, `QuantumResidualBlock`, `QuantumBilinearLayer` with exact 2nd-order `create_graph=True` PDE autograd, `OpticalLinearReadout`, `QuantumConv1D`/`2D`, `QuantumAutoencoder`, `QuantumMemoryCell`, `QuantumLSTM`/`GRU`, `QuantumAttention`, `QuantumTransformerBlock`, `QuantumGraphConv`, `QuantumLoRA`), `5` QDL losses, `6` differentiators (`adjoint`, `backprop`, `parameter-shift`, `cut-packed-ps`, `spsa`, `qng`), `5` optimizers, and two-stage **`SimToQPUTrainer`**.
3. **Layer 3 — 17 Foundational Quantum Algorithms & 1-Line `qiskit-ibm-runtime` Optical Bridge (`qmemnet.algorithms`, `qmemnet.ojanvu`, `qmemnet.solvers`):**
   - **17 Quantum Algorithms (`qmemnet.algorithms`):** `VQE` (Bell-Frame grouping), `ExcitedStateVQD`, `QAOA`, `RecursiveQAOA`, `QITE`, `VQLS`, `VariationalQuantumSVD`, `QuantumSignalProcessing` (`QSP`), `QSVT`, `QuantumPhaseEstimation` (`QPE`), `IterativeQAE` (`IQAE`), `GroverSearch`, `QuantumWalk` (continuous & discrete coined), `QUBOFactorizer`, `QuantumOrderFinder`, `QuantumSyndromeDecoder`, and `QuantumLatticeSVPSolver` (`lll_reduce`).
   - **1-Line `qiskit-ibm-runtime` Drop-In & Optical Solvers:** `OjanvuRuntimeService`, `Session`, `Batch` (`84×` 336Q spatial multiplexing), `generate_planck2_pass_manager`, `BellFrameEstimatorV2`, `RuntimeSamplerV2`, zero-shot `backend.analyze()` & `backend.sync_capabilities()`, `allow_fallback=false` server-side guard, optional `max_gamma` QPD variance guard, `OpticalQUBOSelector` (`512` dense / `8,192` sparse BQM), `OpticalIsingSolver`, `OpticalIterativeRefinementSolver` (up to `64×64`), and `BlockOpticalLinearSolver` (`13×13` legacy & `for_planck2_v2(block_size=64)` for `128×128+`).
4. **Layer 4 — 6 Research-Grade Domain Verticals (18 `DomainApplication` Classes), Plugin Hub & Scientific Falsification (`qmemnet.apps`, `qmemnet.hub`, `qmemnet.ai`, `qmemnet.kernels`, `qmemnet.controls`, `qmemnet.qinfo`):**
   - **6 Domains / 18 `DomainApplication` Classes (`qmemnet.apps`):**
     - **Cybersecurity & Cryptanalysis (`cyber`):** `QuantumZeroDayDetector`, `QuantumGraphMotifSelector`, `CyberCryptoBenchmark` (+ `QuantumEntropySpectralEncoder`).
     - **Quantum Chemistry & Biology (`chemistry`):** `MolecularVQESolver` (`JordanWignerMapper`, `BravyiKitaevMapper`, `H2`/`LiH`/`BeH2`/`H2O`), `LatticeProteinFolderQUBO`.
     - **Condensed-Matter Physics & Metrology (`physics`):** `QuantumPhaseRecognizer`, `QuantumPDESolver`, `QuantumMetrologyProbe` (+ `SpinChainHamiltonian`).
     - **Combinatorial Optimization (`optimization`):** `MaxCutSolver`, `TSPSolver`, `GraphColoringSolver`, `JobShopScheduler`.
     - **Quantitative Finance (`finance`):** `PortfolioQUBOSolver`, `QuantumOptionPricer` (`IQAE` vs `black_scholes_price`), `QuantumVaREstimator`.
     - **Bio, Vision & NLP PEFT (`bio_vision_nlp`):** `MedicalImageQCNN`, `MolecularGraphClassifier`, `QuantumLoRAFineTuner`.
   - **Plugin Hub, Standardized 6-Baseline Benchmark Suite & Built-In Falsification (`qmemnet.hub`, `qmemnet.benchmark_suite`, `qmemnet.controls`, `qmemnet.viz.process_viz`):** Every `DomainApplication` ships with `.run()`, `.benchmark_vs_classical()`, `.preflight_audit()`, and `.resources()`, executed via **`BenchmarkHarness`** (tamper-evident SHA-256 JSON reports), **`StandardizedBenchmarkSuite`** (mandatory 6-baseline role verification, `10,000`-resample paired bootstrap CIs, exact Wilcoxon, Hedges' $g_z$, Holm–Bonferroni multiplicity correction, Wilson binomial CIs, 6-term **`CostAccountant`**, and **`SplitLeakageGuard`**), **`LowShotWorkflowAudit`** (0-shot preflight guard), pure-vector **`process_viz`** (Type-42 fonts, Okabe–Ito palette, 2-layer cumulative convergence funnels, training loss/metric bands, ECDFs, ablation shifts, Pareto frontiers), and **`DequantizedClassicalSurrogate`**.

---

## Installation

```bash
# Minimal core (NumPy + SciPy; includes Native QDL, 64Q MPS, 336Q Clifford, 17 Algorithms & OpenQASM 3.0)
pip install qmemnet

# PyTorch Quantum Deep Learning (15 nn.Modules, 2nd-order PDE backprop, SimToQPUTrainer, Bio/NLP apps)
pip install "qmemnet[torch]"

# Qiskit BackendV2 / Runtime drop-in + HTTP/2 Keep-Alive Ojanvu transport
pip install "qmemnet[qiskit]"

# Scikit-learn Quantum AI estimators, Cyber baselines & DequantizedClassicalSurrogate
pip install "qmemnet[sklearn]"

# Complete Universal Platform (PyTorch + Qiskit + scikit-learn + Matplotlib + HTTP/2)
pip install "qmemnet[all]"
```

> **Zero-Key Offline Reproducibility:** Export `OJANVU_API_KEY` to target live Ojanvu `Planck 2` (`"ojanvu.planck2"` / `"planck2"`). Without a key, switch to `"ojanvu.replay"` / `"planck2_replay"` (or `"default.mps"` / `"default.clifford"`) to execute the entire platform, all `6` tutorials, and all **`229/229`** tests offline with `0` cloud shots.

---

## 60-Second Quickstart

### A. Pure-Quantum `NativeQCNN` (0 `nn.Linear`), 64Q `default.mps` & `OpenQASM 3.0`

```python
import numpy as np
import qmemnet as qmn
from qmemnet.native import NativeQCNN, QuantumEquivariantLayer, preflight_low_shot_audit

# 1. Pure-Quantum 4Q->2Q->1Q NativeQCNN (0 classical linear parameters, pure NumPy!)
qcnn = NativeQCNN(n_qubits=4, conv_ansatz="zz_brickwork", pool_mode="coherent_controlled")
params = qcnn.init_params(seed=7)
audit = preflight_low_shot_audit(qcnn)
print("NativeQCNN preflight:", audit.predicted_planck2_mode, "| classical linear params:", audit.classical_linear_params)

# 2. 64-Qubit Non-Clifford MPS Simulation (0.303s / 0.537 MB vs 295 billion GB dense statevector!)
dev_64 = qmn.device("default.mps", wires=64, chi_max=32)

@qmn.qnode(dev_64, interface="numpy")
def circuit_64q(theta):
    for q in range(64):
        qmn.RY(theta + 0.01 * q, wires=q)
    for q in range(0, 63, 2):
        qmn.IsingZZ(0.25, wires=(q, q + 1))
    for q in range(1, 63, 2):
        qmn.IsingZZ(-0.20, wires=(q, q + 1))
    return qmn.expval(qmn.PauliZ(31))

print("64Q non-Clifford <Z_31>:", f"{circuit_64q(0.4):.6f}", "| max bond dim:", dev_64.last_max_bond_dim)

# 3. Exact symmetry-preserving layer & OpenQASM 3.0 round-trip
eq_su2 = QuantumEquivariantLayer(wires=4, symmetry="SU2", n_layers=1)
print("SU(2) equivariance commutator err:", f"{eq_su2.verify_equivariance(eq_su2.init_params(seed=0)):.2e}")
```

### B. 6-Domain `DomainApplication` + Tamper-Evident `BenchmarkHarness` (SHA-256)

```python
import qmemnet as qmn

print("Registered apps (18):", qmn.list_apps())
print("Registered algorithms (17):", qmn.list_algorithms())

# Unsupervised Quantum Zero-Day Detector (0 nn.Linear, 0 malware labels during training!)
detector = qmn.apps.QuantumZeroDayDetector(n_qubits=4, latent_qubits=2, n_layers=1, train_steps=25)
harness = qmn.hub.BenchmarkHarness(seed=2026)
report = harness.run(detector)
print("Report SHA-256 verified:", qmn.hub.BenchmarkHarness.verify_report_integrity(report))
print("Classical benchmark:", report["classical_comparison"]["honest_assessment"])
```

### C. 1-Line `qiskit-ibm-runtime` Drop-In + `BellFrameEstimatorV2` + `Batch` 336Q Multiplexing

```python
import os
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qmemnet.ojanvu import Batch, BellFrameEstimatorV2, OjanvuRuntimeService, generate_planck2_pass_manager

target = "planck2" if os.environ.get("OJANVU_API_KEY") else "planck2_replay"
service = OjanvuRuntimeService(max_session_shots=2000)
backend = service.backend(target)

qc = QuantumCircuit(4)
qc.ry(0.6, 0); qc.ry(-0.4, 2)
qc.cx(0, 1); qc.rz(0.7, 1); qc.cx(0, 1)
qc.cx(2, 3); qc.rz(-0.5, 3); qc.cx(2, 3)

isa_qc = generate_planck2_pass_manager(optimization_level=3, backend=backend).run(qc)
ham = SparsePauliOp.from_list([("XXII", 0.5), ("YYII", 0.5), ("ZZII", 0.5), ("IIXX", 0.5), ("IIYY", 0.5), ("IIZZ", 0.5)])
with Batch(backend=backend, spatial_multiplex=True) as batch:
    est = BellFrameEstimatorV2(mode=batch, default_shots=128)
    pub_res = est.run([(isa_qc, ham)]).result()[0]
    print("Energy:", pub_res.data.evs, "| Circuits:", pub_res.metadata["total_measurement_circuits"])
```

### D. PyTorch Quantum Deep Learning + Built-In Falsification (`DequantizedClassicalSurrogate`)

```python
import torch, torch.nn as nn
import qmemnet as qmn

class QuantumVisionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.qconv = qmn.torch.QuantumConv2D(1, 2, kernel_size=2, stride=2, n_qubits=4, n_layers=1)
        self.qtfm = qmn.torch.QuantumTransformerBlock(embed_dim=2, num_heads=1, n_qubits=2, mode="bell_overlap")
        self.head = qmn.torch.OpticalLinearReadout(2, 3, ridge_alpha=1e-2)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        feat = self.qconv(img).flatten(2).transpose(1, 2)
        return self.head(self.qtfm(feat).mean(dim=1))

logits = QuantumVisionNet()(torch.randn(4, 1, 4, 4))
nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 2, 0])).backward()
print("PyTorch QDL backprop verified:", tuple(logits.shape))
```

---

## Combined Live Ojanvu `Planck 2` 336Q Validation Campaign (`S1–S7`: `322` Live Jobs / `10,284` Shots / `0` Gap)

All seven experimental suites (`S1–S6` from `v2.0.0` + `S7` from `v3.0.0`) were executed live on **Ojanvu Quantum Labs' `Planck 2`** (`qpu_254f9eac3455`, device `alpha`, lab `HYD-01`, `336` qubits / `512` dense QUBO variables, `https://api.ojanvu.com`). Authoritative `/v1/auth/me` reconciliation verifies **`322` live jobs** (`/v1/jobs`: `184`, `/v1/solve/linear`: `108`, `/v1/solve/qubo`: `23`, `/v1/solve/ising`: `7`) and **`10,284` billed shots** with **`0`-shot reconciliation gap** (`9,348` shots across `S1–S6` + `936` shots across `S7`, strictly under the `950`-shot S7 cap; combined ledger pair SHA-256 `c5eeeb54a4de75f6a2d0ae6d17a07dc71f75fc6710b18dc7b4872a8e6ea59cbc`).

All raw CSVs, `10,000`-resample paired bootstrap CIs, Holm–Bonferroni tests, and SHA-256 receipts are frozen in [`benchmarks/results_v2/`](https://github.com/Thien-y1502/qmemnet/tree/main/benchmarks/results_v2) and [`benchmarks/results_v3/`](https://github.com/Thien-y1502/qmemnet/tree/main/benchmarks/results_v3), and fully tabulated in [`docs/BENCHMARKS_PLANCK2.md`](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md).

| Suite | Focus & Modality | Live Jobs / Shots | Verified Live `Planck 2` Result | Honest Boundary / Parity / Hardware Discovery |
|---|---|---:|---|---|
| **S1** | **Regime-I Coherent Quantum Memory** (`N=24` states, `k=1` memory qubit, `/v1/jobs`) | `282` jobs / `9,348` shots *(S1–S6 total; S1 = `1,600`)* | Joint 3-head MSE **`0.024477`** — **`4.53×`** lower than shot-matched best EB (`EB-Y = 0.110844`, Holm $p = 2.56 \times 10^{-4}$), **`10.88×`** lower than Classical Shadows (`0.266364`, Holm $p = 5.01 \times 10^{-6}$), **`2.37×`** lower than Classical Product (`0.058049`, Holm $p = 6.00 \times 10^{-3}$), and **`2.84×`** lower than exact $\infty$-shot `EB-Y` (`0.069543`). | Live Pauli-twirl noise crossover confirmed at **`p = 0.80 > p* = 0.6654`** (`0.083469 > 0.069543`); cubic $z^3$ negative control respects the analytical Legendre floor $4/175 = 0.022857$. |
| **S2** | **336Q Multi-Basis, `84×` Mux, `dag_zz_fuse` & Bell-Frame** (`/v1/jobs`) | `1,568` shots | Full **336Q** multi-basis live verification (`Bell ZZ = +1.0000`, `XX = +0.999628`, `YY = -0.999256`, **`16×21` 2D Cluster = `+1.0000`** — all `>99.9%`); **`84×`** spatial multiplexing (`84×4Q GHZ` in 1 single `64`-shot job, `oj_job_3fff9f627c41424d`, err `0.00682`); `dag_zz_fuse` rescues **`20/20`** circuits (`0%` fallback, **`2.50×`** live TVD cut); local barren-plateau $\alpha = 0.0133$ vs global `0.5874`. | `BellFrameEstimatorV2` achieves `3.0×` compression on 4Q paired Heisenberg and `1.5×` on 2Q BK H$_2$, narrowing honestly to **`1.25×`** (`4` vs `5` groups) on 4Q Jordan–Wigner H$_2$. |
| **S3** | **Sub-Budget Optical Linear Refinement & `D=52/104` Tiling** (`/v1/solve/linear`) | `3,200` shots | Median **`14.49×`** residual gain across `N=16` live matrices (Holm $p = 1.53 \times 10^{-4}$; **`26,193.78×`** at $\kappa \approx 20$). At $\kappa = 90.76$, **`90`-shot** `[3,3,3]` refinement (`rel_res = 2.32e-4`, `sol_err = 0.321%`) beats a **`270`-shot (`3×`)** raw call (`5.56e-3`, `17.72%`) by **`24.0×` / `55.1×`**. | **Hardware Finding #1 (`cv_inv` `26×26` $\to$ `13×13`):** Dense `26×26` blocks stall at `rel_res = 2.2859` (`oj_job_c5edfb27ddb3409f`); switching to **`13×13` tiles** (`iters=3`, `1.27e-4`) rescues live convergence to **`2.97e-2`** (`D=52`, `32.7×`) & **`1.43e-1`** (`D=104`, `6.5×`). |
| **S4** | **PyTorch QDL Vision on UCI Digits `8×8`** (`5`-fold CV `N=1,797` + Live Fold-0) | `1,172` *(+50)* shots | 5-fold CV `QMemNet_PyTorch_QDL` (`456` params) = **`87.70% ± 1.84%`**; Fold-0 evaluated `336` images live in `4` multiplexed 336Q jobs (`128` shots -> **`84.0×`** compression, MAE `0.003767`), `11.0×` live SPSA shot compression, live optical readout acc **`85.00%`** vs surrogate `84.72%`. | **Honest Regime-II Parity:** `QMemNet_PyTorch_QDL` (`87.70%`) matches `Dequantized_Surrogate` (`87.15%`, Holm $p = 0.2456$) and sits below `RBF_SVM` (`98.11%`). |
| **S5** | **WDBC (`N=569`), Phase-Memory Sequences (`N=45`) & QDL Zoo** | `1,080` shots | WDBC: `QuantumClassifier` **`91.39%`** (`AUC 0.9720`), `QBoost` Live QUBO/Ising **`94.55%`**, `QuantumKernelSVM (Projected)` **`95.78%`**. Sequences: Coherent MSE **`0.018685`** beats `EB-Z` **`30.76×`** (Holm $p = 3.98 \times 10^{-13}$); live MSE **`0.001368`**. Zoo: `QuantumGraphConv` `100%`, `QuantumLoRA` `100%` (`4.5%` params), Helmholtz PDE `rel L2 = 0.015895`. | WDBC `QuantumClassifier` (`91.39%`) matches `Dequantized_Surrogate` (`91.56%`, Holm $p = 0.7815$), confirming Regime-II classical dequantizability. |
| **S6** | **6 Live Ablations (`A1`–`A6`) & End-to-End Pareto Cost Audit** | `616` shots *(+62 preflight)* | Full `QMemNet` stack (`606` shots, `31` jobs, **`0.0%` fallback**) delivers **`11.56×` shot reduction** vs naive VQC (`7,008` shots, `351` jobs, `100%` fallback) and **`5.79×`** vs raw Ojanvu API (`3,506` shots). | All 6 individual compiler/solver ablations quantified live with exact accuracy–shot trade-offs. |
| **S7a** | **Native QDL (`0` `nn.Linear`): `NativeQCNN` & `QuantumBornMachine` (`BAS 2×2`)** | `12` jobs / `320` shots *(incl. `48` cut diag.)* | `NativeQCNN` (`0` linear params, `38` quantum params): **`95.00%`** exact on `N=20` Cluster-Ising states vs **`50.00%`** measure-and-reencode ablation (Holm $p = 0.0266$), **`75.00%`** live on Planck 2 (`6/8`, `24` shots/state, MAE `0.1479`, `8/8` `HYBRID_CIRCUIT_CUTTING`). `QCBM` live MMD drops **`3.51×`** (`0.067032 -> 0.019121`, `1-TVD: 0.375 -> 0.525`, `oj_job_fec690ea68aa427b`). | **Hardware Finding #2 (Connected-4Q Cut Ceiling `k_eff <= 4`):** Diagnostic probes `oj_job_7b04508653f3421e` (`k_eff=7`) & `oj_job_d37ab17932e64470` (`k_eff=5`) hit `NATIVE_BLOCH_FALLBACK`; fusing ring prep into Stage-1 ZZ (`k_eff=4`, `6` CX) achieved `8/8` (`100%`) `HYBRID_CIRCUIT_CUTTING`. 24-shot binomial noise is visible near $h_c=1$. |
| **S7b** | **64-Qubit Non-Clifford `default.mps` Scaling & Native QDL Architecture Audit** | `0` shots *(local exact)* | **64Q `ZZBrickwork_6L` ($\chi_{\max}=32$):** **`0.303 s`**, **`0.537 MB`** (`5.50×10¹⁴×` compression vs `2.95×10¹¹ GB` dense), truncation err `5.79×10⁻¹⁹`, `256`-shot Ferris–Vidal sampling in `0.043 s`; **64Q `NativeQCNN`:** `0.377 s` / `0.578 MB`. `PureQuantumMemoryStack` beats best EB-Z by **`3.14×`** (`0.0435` vs `0.1364`, Holm $p = 2.79 \times 10^{-9}$); `Z2`/`SU2`/`S4` equivariance err `<= 2.43×10⁻¹⁵`; `QBM` fidelity `0.9990`; `QuantumDiffusionModel` fidelity gain `+0.1880`. | Exact agreement vs dense statevector verified at `8Q/10Q` (`max diff <= 4.98×10⁻¹⁵`); MPS scales polynomially in low-entanglement (area-law) circuits and incurs truncation error on volume-law deep circuits. |
| **S7c** | **Cybersecurity: Unsupervised `QuantumZeroDayDetector` & 12-Node CFG Motif** | `9` jobs / `212` shots | **Live `Zero-Day` (`N=8`, `24` shots, `0` linear params, `0` malware train labels):** **`ROC-AUC = 1.0000`**, **`PR-AUC = 1.0000`**, MAE vs surrogate **`0.0429`**, benign mean `0.0000` vs zero-day `0.6771` (`8/8` `HYBRID_CIRCUIT_CUTTING`). **12-Node CFG Motif (`oj_job_7521af7f8bcf483f`, `20` shots):** **RAW** exact implanted clique `[2,3,4,5]`, **`Precision = 1.000`**, **`Recall = 1.000`**, `E = -10.9056`. | **Honest Regime-II Parity:** On classical telemetry, `QuantumZeroDayDetector` (`ROC-AUC = 1.0000`) matches its `DequantizedClassicalSurrogate` (max diff `4.44×10⁻¹⁶`), `IsolationForest` (`1.000`), and `OneClassSVM` (`1.000`); no classical-data advantage claimed. |
| **S7d** | **Cryptanalysis & Decoding: `QUBOFactorizer`, `Hamming(7,4)` & `3D SVP`** (`/v1/solve/qubo`) | `9` jobs / `180` shots | **`9/9` (`100%`) RAW Exact Global Optima (`20` shots, `~0.45 s` each, zero polishing needed!):** `QUBOFactorizer` **`5/5` RAW** (`15=3×5`, `21=3×7`, `35=5×7`, `77=7×11`, `143=11×13`, `5..30` vars, `0.0` residual energy, `oj_job_bc90d308153a4cf3`..`oj_job_0cf62644eff54565`); `Hamming(7,4)` **`3/3` RAW ML-optimal** (`wt=1`); `3D SVP` (`oj_job_c85dd0aa32f44d20`) **RAW norm `1.0000`** matching LLL (`z=[3,1,-2]`, reduced from input norms `6.48..14.53`). | **Honest Scaling Boundary:** Raw, 1-flip, and cluster-polished outcomes are reported side-by-side (`9/9` raw exact). QUBO integer factoring uses $O(\log^2 N)$ variables and heuristic optical annealing — it does **not** achieve Shor's asymptotic polynomial-time complexity. |
| **S7e** | **Chemistry (`H2` VQE), Optimization (`MaxCut-64`) & Finance (`Portfolio-20`)** | `10` jobs / `224` shots | **`MaxCut-64` (`/v1/solve/qubo`, `oj_job_df32c8eb93984b56`, `20` shots, `0.468 s`):** **RAW `623.548`** — beating Classical Greedy (`599.777`, **`+3.96%`**) and Spectral GW (`573.219`, **`+8.78%`**)! **`Portfolio-20` (`B=5`, `oj_job_4854dfb4e75c4181`):** RAW exact cardinality `k=5` (`0.439 s`), polished exact global optimum **`Sharpe = 1.65052`** (`obj = -0.723089`, `0.0` gap vs exhaustive, beating Greedy `1.6314`). **`H2` VQE (`BellFrameEstimatorV2`):** **`1.5×`** circuit compression (`2` vs `3` QWC/geometry, `6/6` `HYBRID_CIRCUIT_CUTTING`). | **Honest Chemistry & Hardware Finding #3 (`/v1/solve/ising` Sign):** Real-only 5-angle `RY-ZZ-RY` ansatz converged to Hartree-Fock basin (`0.0399 Ha` > `1.6e-3 Ha` chemical accuracy; `24`-shot live mean abs err `0.1135 Ha`). Live **`/v1/solve/ising`** minimizes negated $-s^\top J s - h^\top s$, causing un-negated positive-$J$ calls (`oj_job_1da0e3c11dc84c59`, `oj_job_c9b92aec53954615`) to return all-aligned raw spins (`MaxCut = 0.0`, `Portfolio k = 20`) before local polish. |

---

## Developer Documentation & Executed Interactive Colab Notebooks

### Documentation (`docs/`)
- **[Standardized Benchmark Suite & Process Visualization Guide (`docs/BENCHMARK_SUITE_AND_VIZ.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARK_SUITE_AND_VIZ.md)** — **NEW v3.1:** 6-baseline evaluation protocol, paired bootstrap/Wilcoxon/Holm–Bonferroni/Wilson inference, `SplitLeakageGuard`, 6-term `CostAccountant`, and pure-vector `process_viz` functions.
- **[Native Quantum Deep Learning & 64Q MPS Guide (`docs/NATIVE_QDL_GUIDE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/NATIVE_QDL_GUIDE.md)** — Pure-quantum `qmemnet.native` (`0` `nn.Linear` weights), `QuantumStateTensor`, `NativeQCNN`, `DissipativeQNN`, `PureQuantumMemoryStack`, `PureQuantumSwapAttention`, `QuantumBornMachine`, `PureQuantumStateAutoencoder`, `QuantumBoltzmannMachine`, `QuantumDiffusionModel`, `QuantumEquivariantLayer`, `QuantumReservoirComputer`, `TensorNetworkNativeLayer`, `5` native losses, `NativeQuantumTrainer`, and `default.mps` 64Q local-to-QPU workflow.
- **[Quantum Algorithms, 6-Domain Apps, Hub & Interop Guide (`docs/ALGORITHMS_AND_APPS_GUIDE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/ALGORITHMS_AND_APPS_GUIDE.md)** — All `17` algorithms in `qmemnet.algorithms`, all `6` domains / `18` `DomainApplication` classes in `qmemnet.apps`, `qmemnet.hub` (`BenchmarkHarness`, `LowShotWorkflowAudit`), `OpenQASM 3.0`, and PennyLane/Braket/Azure adapters.
- **[Complete API Reference (`docs/API_REFERENCE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/API_REFERENCE.md)** — All **21 subpackages** + `ops`, `measurements`, and `qnode` (`253+` top-level symbols, `11` registered devices).
- **[PyTorch Quantum Deep Learning Guide (`docs/DEEP_LEARNING_GUIDE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/DEEP_LEARNING_GUIDE.md)** — All `15` PyTorch `nn.Module` layers, `5` QDL losses, `6` differentiators (`adjoint`, 2nd-order PDE `backprop`, `cut-packed-ps`, `spsa`, `qng`), `5` optimizers, and `SimToQPUTrainer`.
- **[Building Custom Models (`docs/BUILDING_CUSTOM_MODELS.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BUILDING_CUSTOM_MODELS.md)** — End-to-end custom architecture blueprints (Quantum Vision Transformer, Custom `@qmn.qnode` + `TorchLayer`, `QuantumLoRA` + Bilinear-Quantum 2nd-Order PDE + `DequantizedClassicalSurrogate`).
- **[Ojanvu Planck 2 & Qiskit Runtime Guide (`docs/OJANVU_QISKIT_GUIDE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/OJANVU_QISKIT_GUIDE.md)** — 1-line `OjanvuRuntimeService` migration, `Session`, `Batch`, `generate_planck2_pass_manager`, `BellFrameEstimatorV2`, 336Q multiplexing, and all **3 live hardware stability guides** (`13×13` optical linear tiling, connected-4Q `k_eff <= 4` cut ceiling, and `/v1/solve/ising` sign convention).
- **[Combined Live Planck 2 Benchmark Report (`docs/BENCHMARKS_PLANCK2.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md)** — Full `S1–S7` tables (`322` live jobs, `10,284` shots, `0` gap), statistical tests, `oj_job_...` receipts, and combined SHA-256 manifest.

### Executed Interactive Notebooks (`examples/`)
1. **[`01_custom_qnode_and_336q_planck2.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/01_custom_qnode_and_336q_planck2.ipynb)** — Custom `@qmn.qnode`, `dag_zz_fuse` cut rescue, `qmn.draw()`, `qmn.specs()`, 336Q Clifford Tableau, and `ojanvu.replay` / live `planck2` switch.
2. **[`02_quantum_deep_learning_pytorch.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/02_quantum_deep_learning_pytorch.ipynb)** — `QuantumConv2D`, `QuantumResidualBlock`, `QuantumTransformerBlock`, `QuantumLoRA`, `QuantumBilinearLayer` 2nd-order Helmholtz PDE, `OpticalLinearReadout`, and `SimToQPUTrainer`.
3. **[`03_scientific_benchmark_and_falsification.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/03_scientific_benchmark_and_falsification.ipynb)** — `QuantumClassifier`, `QBoostClassifier`, `QuantumKernelSVM`, `QuantumSequenceModel`, `DequantizedClassicalSurrogate`, `barren_plateau_variance`, `expressibility_kl`, and `ResourceLedger`.
4. **[`04_native_qdl_and_64q_mps.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/04_native_qdl_and_64q_mps.ipynb)** — **NEW v3.0:** Pure-Quantum `NativeQCNN` vs measure-and-reencode ablation, `DissipativeQNN`, `QuantumBornMachine` + `MMDLoss`, `QuantumEquivariantLayer` (`Z2`/`SU2`/`S4`), `default.mps` 32Q/64Q non-Clifford simulation + Ferris–Vidal sampling, and `OpenQASM 3.0` round-trip.
5. **[`05_six_domain_quantum_apps.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/05_six_domain_quantum_apps.ipynb)** — **NEW v3.0:** End-to-end runnable showcase across ALL `6` domains (`cyber` Zero-Day & CFG, `chemistry` $\mathrm{H}_2$ VQE `BellFrame`, `physics` Phase QCNN & Metrology, `optimization` MaxCut/TSP, `finance` Portfolio & `IQAE` Option Pricer, `bio_vision_nlp` `QuantumLoRA`) with `.benchmark_vs_classical()` & tamper-evident `BenchmarkHarness` SHA-256 verification.
6. **[`qmemnet_ojanvu_quickstart.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/qmemnet_ojanvu_quickstart.ipynb)** — Classic Tri-Modal QML & Qiskit `BackendV2` quickstart.

---

## License & Citation

Released under the **Apache License 2.0** (`Apache-2.0`). Authored by **Bui Phi Hung**.

```bibtex
@software{bui2026qmemnet,
  author  = {Bui, Phi Hung},
  title   = {{QMemNet}: Universal Native Quantum Deep Learning, 64-Qubit MPS, Quantum Algorithms, Standardized Benchmark Suite, and 336-Qubit Optical Compiler Platform for Ojanvu Planck 2},
  version = {3.1.0},
  year    = {2026},
  url     = {https://github.com/Thien-y1502/qmemnet}
}
```
