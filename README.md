# QMemNet v2.0 — PennyLane-Class Quantum Deep Learning, Quantum Memory & 336Q Ojanvu Planck 2 SDK

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Release v2.0.0](https://img.shields.io/badge/Release-v2.0.0-0072B2.svg)](https://github.com/Thien-y1502/qmemnet/releases/tag/v2.0.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-15_QDL_Modules-EE4C2C.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/DEEP_LEARNING_GUIDE.md)
[![Qiskit Runtime Drop-In](https://img.shields.io/badge/Qiskit-BackendV2_%7C_Runtime_V2-6929C4.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/OJANVU_QISKIT_GUIDE.md)
[![Planck 2 336Q Verified](https://img.shields.io/badge/Ojanvu_Planck_2-336Q_Live_Verified-009E73.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md)

**`QMemNet` (`qmemnet` v2.0.0)** is an open-source (`Apache-2.0`), **PennyLane-class Quantum Deep Learning, Quantum-Memory Computing, and 336-Qubit Hardware Compilation SDK** built for **Ojanvu Quantum Labs' 336-mode `Planck 2` optical quantum processor** (`https://api.ojanvu.com`), Qiskit `BackendV2` / Runtime backends, and exact local simulators.

Across **16 modular subpackages** plus **3 PennyLane-idiomatic top-level modules** (`ops`, `measurements`, `qnode`) exporting **207 top-level symbols** (**331 unique public symbols** across the full package, **88/88** offline-reproducible unit & integration tests), `QMemNet v2.0` unifies:

1. **PennyLane-Style Declarative Quantum Programming (`@qmn.qnode`, `qmn.device`):**
   - `45+` universal gates, CPTP noise channels, `adjoint`/`ctrl` modifiers, `10` measurement processes (`expval`, `var`, `probs`, `counts`, `sample`, `state`, `density_matrix`, `bell_overlap`, `purity`, `mutual_info`), and `19` circuit templates (`AngleEmbedding`, `IQPEmbedding`, `ZZBrickworkLayer`, `StabilizerCortexLayer`, `StronglyEntanglingLayers`, `TreeTensorLayer`, `MPSLayer`, `QFT`, `QAOALayer`, `TrotterizedEvolution`, etc.).
   - Pluggable device registry (`qmn.device(...)`, `qmn.register_device(...)`) spanning exact **`default.statevector`**, noisy **`default.mixed`**, **336-qubit Aaronson–Gottesman `default.clifford` tableau**, **`ojanvu.planck2`**, zero-key **`ojanvu.replay`**, and **`qiskit.backend`**.
   - Circuit visualization and telemetry (`qmn.draw`, pure-vector `qmn.draw_mpl`, `qmn.specs`) and `18` composable transforms (`dag_zz_fuse`, `bell_frame_diagonalize`, `spatial_multiplex`, `zero_noise_extrapolation`, `readout_mitigation`, `cut_circuit_decompose`).
2. **PyTorch Quantum Deep Learning Zoo (`qmemnet.torch`, `qmemnet.gradients`, `qmemnet.optim`):**
   - **15 PyTorch `nn.Module` architectures:** `TorchLayer`, `QuantumLinear`, `QuantumResidualBlock`, `QuantumBilinearLayer`, `OpticalLinearReadout`, `QuantumConv1D`, `QuantumConv2D`, `QuantumAutoencoder`, `QuantumMemoryCell`, `QuantumLSTM`, `QuantumGRU`, `QuantumAttention`, `QuantumTransformerBlock`, `QuantumGraphConv`, and `QuantumLoRA` — every layer supports `.set_device(...)` hot-swapping from simulator to QPU.
   - **5 specialized QDL losses:** `FidelityLoss`, `SwapOverlapLoss`, `KernelAlignmentLoss`, `PhysicsInformedPDELoss` (exact 1st & 2nd-order `create_graph=True` PDE autograd), and `MemoryDisturbanceLoss`.
   - **6 quantum differentiators:** `adjoint`, pure-PyTorch higher-order `backprop`, `parameter-shift`, `cut-packed-ps`, `spsa`, and `qng` (`qng_metric_tensor`), paired with `5` quantum-native optimizers (`QNGOptimizer`, `RotosolveOptimizer`, `ShotAdaptiveAdam`, `BatchedSPSAOptimizer`, `PyTorchOptimizerBridge`) and two-stage **`SimToQPUTrainer`**.
3. **1-Line `qiskit-ibm-runtime` Drop-In & Tri-Modal Optical Engines (`qmemnet.ojanvu`, `qmemnet.solvers`):**
   - Drop-in `OjanvuRuntimeService`, `Session`, `Batch` (automatic 336Q spatial multiplexing), `generate_planck2_pass_manager`, `BellFrameEstimatorV2` (up to `3×` fewer circuits at zero magic overhead), and `RuntimeSamplerV2` over persistent HTTP/2 Keep-Alive with SHA-256 job receipts and `ShotBudgetGuard`.
   - Coherent optical solvers for dense QUBO (`OpticalQUBOSelector`, up to `512` vars), Ising spin glasses (`OpticalIsingSolver`), mixed-precision iterative linear refinement (`OpticalIterativeRefinementSolver`), and tiled block-FGMRES linear solving (`BlockOpticalLinearSolver`) scaling beyond Planck 2's native `26×26` register.
4. **Scikit-Learn Quantum AI & Built-In Scientific Falsification (`qmemnet.ai`, `qmemnet.kernels`, `qmemnet.qinfo`, `qmemnet.controls`):**
   - Ready-to-fit estimators (`QuantumClassifier`, `QuantumRegressor`, `QBoostClassifier`, `QuantumKernelSVM`, `QuantumSequenceModel`) and quantum kernels (`FidelityKernel`, `ProjectedQuantumKernel`, `StabilizerKernel`, `kernel_target_alignment`, `project_psd_gram`).
   - Built-in falsification & trainability diagnostics: **`DequantizedClassicalSurrogate`** (exact float64 classical parity check with 95% paired bootstrap CI), `EntanglementBreakingControl`, `ClassicalShadowControl`, `CubicDegreeNegativeControl`, `barren_plateau_variance`, `expressibility_kl`, `meyer_wallach_entanglement`, and `ResourceLedger`.

---

## Installation

```bash
# Minimal core (NumPy + SciPy; includes Clifford Tableau, transforms & stdlib Ojanvu transport)
pip install qmemnet

# PyTorch Quantum Deep Learning (15 nn.Modules, 2nd-order PDE backprop, SimToQPUTrainer)
pip install "qmemnet[torch]"

# Qiskit BackendV2 / Runtime drop-in + HTTP/2 Keep-Alive Ojanvu transport
pip install "qmemnet[qiskit]"

# Scikit-learn Quantum AI estimators & DequantizedClassicalSurrogate
pip install "qmemnet[sklearn]"

# Complete PennyLane-class stack (PyTorch + Qiskit + scikit-learn + Matplotlib + HTTP/2)
pip install "qmemnet[all]"
```

> **Zero-Key Offline Reproducibility:** Export `OJANVU_API_KEY` to target live Ojanvu `Planck 2` (`"ojanvu.planck2"` / `"planck2"`). Without a key, switch to `"ojanvu.replay"` / `"planck2_replay"` to run the full SDK, Qiskit Runtime bridge, and all 88 tests offline with `0` cloud shots.

---

## 60-Second Quickstart

### A. Custom `@qmn.qnode`, Cut-Rescuing `dag_zz_fuse`, and 336-Qubit Clifford Tableau

```python
import numpy as np
import qmemnet as qmn

# 1. Exact 336-qubit Aaronson-Gottesman Clifford Tableau (matches Planck 2 width!)
dev_336 = qmn.device("default.clifford", wires=336)

@qmn.qnode(dev_336, interface="numpy")
def bell_336q():
    for pair in range(168):
        qmn.Hadamard(2 * pair)
        qmn.CNOT(wires=(2 * pair, 2 * pair + 1))
    return [
        qmn.expval(qmn.PauliZ(0) @ qmn.PauliZ(1)),
        qmn.expval(qmn.PauliX(168) @ qmn.PauliX(169)),
        qmn.expval(qmn.PauliZ(334) @ qmn.PauliZ(335)),
    ]

print("336Q Bell stabilizers:", bell_336q())  # [1.0, 1.0, 1.0]

# 2. Cut-rescuing @dag_zz_fuse + circuit diagram & hardware cut telemetry
dev_4q = qmn.device("default.statevector", wires=4)

@qmn.transforms.dag_zz_fuse
@qmn.qnode(dev_4q, interface="torch", diff_method="adjoint")
def custom_circuit(inputs, weights):
    qmn.AngleEmbedding(inputs, wires=range(4))
    qmn.ZZBrickworkLayer(weights, wires=range(4))
    return [qmn.expval(qmn.PauliZ(0) @ qmn.PauliZ(1)), qmn.expval(qmn.PauliX(2))]

import torch
x = torch.tensor([0.2, -0.4, 0.7, 0.1], dtype=torch.float64)
w = torch.tensor([[0.3, -0.2, 0.5, 0.1, 0.4, -0.3, 0.25]], dtype=torch.float64)
print(qmn.draw(custom_circuit)(x, w))
print("Specs:", qmn.specs(custom_circuit)(x, w))
```

### B. PyTorch Quantum Deep Learning (`QuantumConv2D` + `QuantumTransformerBlock` + `OpticalLinearReadout`)

```python
import torch
import torch.nn as nn
import qmemnet as qmn

class QuantumVisionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.qconv = qmn.torch.QuantumConv2D(1, 2, kernel_size=2, stride=2, n_qubits=4, n_layers=1)
        self.qres = qmn.torch.QuantumResidualBlock(dim=2, n_qubits=2, n_layers=1)
        self.qtfm = qmn.torch.QuantumTransformerBlock(embed_dim=2, num_heads=1, n_qubits=2, mode="bell_overlap")
        self.head = qmn.torch.OpticalLinearReadout(2, 3, ridge_alpha=1e-2)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        feat = self.qconv(img).flatten(2).transpose(1, 2)  # (B, 4, 2)
        feat = self.qtfm(self.qres(feat)).mean(dim=1)      # (B, 2)
        return self.head(feat)

model = QuantumVisionNet()
logits = model(torch.randn(4, 1, 4, 4))
nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 2, 0])).backward()
print("Logits shape:", tuple(logits.shape), "| Backprop verified!")
```

### C. 1-Line `qiskit-ibm-runtime` Drop-In + `BellFrameEstimatorV2` + `Batch` Spatial Multiplexing

```python
import os
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qmemnet.ojanvu import (
    Batch,
    BellFrameEstimatorV2,
    OjanvuRuntimeService,
    generate_planck2_pass_manager,
)

target = "planck2" if os.environ.get("OJANVU_API_KEY") else "planck2_replay"
service = OjanvuRuntimeService(max_session_shots=2000)
backend = service.backend(target)

qc = QuantumCircuit(4)
qc.ry(0.6, 0); qc.ry(-0.4, 2)
qc.cx(0, 1); qc.rz(0.7, 1); qc.cx(0, 1)
qc.cx(2, 3); qc.rz(-0.5, 3); qc.cx(2, 3)

pm = generate_planck2_pass_manager(optimization_level=3, backend=backend)
isa_qc = pm.run(qc)

# Paired Heisenberg {XX, YY, ZZ} collapses from 3 QWC circuits into 1 Bell-Frame circuit (3.0x)!
ham = SparsePauliOp.from_list([("XXII", 0.5), ("YYII", 0.5), ("ZZII", 0.5), ("IIXX", 0.5), ("IIYY", 0.5), ("IIZZ", 0.5)])
with Batch(backend=backend, spatial_multiplex=True) as batch:
    est = BellFrameEstimatorV2(mode=batch, default_shots=128)
    pub_res = est.run([(isa_qc, ham)]).result()[0]
    print("Energy:", pub_res.data.evs, "| Circuits:", pub_res.metadata["total_measurement_circuits"])
```

### D. Built-In Scientific Falsification (`DequantizedClassicalSurrogate`)

```python
import numpy as np
import qmemnet as qmn

rng = np.random.default_rng(11)
X = rng.normal(size=(40, 4))
y = (X[:, 0] * X[:, 1] + 0.5 * X[:, 2] > 0.0).astype(int)

clf = qmn.ai.QuantumClassifier(n_qubits=4, memory_qubits=1, n_features=6, use_optical_linear=False).fit(X[:28], y[:28])
surrogate = qmn.DequantizedClassicalSurrogate(clf).fit(X[:28], y[:28])
report = surrogate.compare_against(clf, X[28:], y[28:])
print("Verdict:", report["verdict"], "| Delta:", report["delta"], "| 95% CI:", report["ci_95"])
```

---

## Live Ojanvu `Planck 2` 336Q Validation Campaign (`v2.0.0`)

All six experimental suites were executed live on **Ojanvu Quantum Labs' `Planck 2`** (`qpu_254f9eac3455`, lab `HYD-01`, `336` qubits / `512` dense QUBO variables, `https://api.ojanvu.com`). Authoritative `/v1/auth/me` telemetry reconciled **`282` live jobs** and **`9,348` billed shots** (`41,158 -> 50,506`, exact reconciliation gap = **`0` shots**, strictly under the `9,500` campaign cap). All raw CSVs, `10,000`-resample paired bootstrap CIs, Holm–Bonferroni tests, and SHA-256 job receipts are frozen in [`benchmarks/results_v2/`](https://github.com/Thien-y1502/qmemnet/tree/main/benchmarks/results_v2) and fully tabulated in [`docs/BENCHMARKS_PLANCK2.md`](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md).

| Suite | Focus & Modality | Live Shots | Verified Live `Planck 2` Result | Honest Boundary / Parity Finding |
|---|---|---:|---|---|
| **S1** | **Regime-I Coherent Quantum Memory** (`N=24` states, `k=1` memory qubit, `/v1/jobs`) | `1,600` | Joint 3-head MSE **`0.024477`** — **`4.53×`** lower than shot-matched best EB (`EB-Y = 0.110844`, Holm $p = 2.56 \times 10^{-4}$), **`10.88×`** lower than Classical Shadows (`0.266364`, Holm $p = 5.01 \times 10^{-6}$), **`2.37×`** lower than Classical Product (`0.058049`, Holm $p = 6.00 \times 10^{-3}$), and **`2.84×`** lower than exact $\infty$-shot `EB-Y` (`0.069543`). | Live Pauli-twirl noise crossover confirmed at **`p = 0.80 > p* = 0.6654`** (`0.083469 > 0.069543`); cubic $z^3$ negative control respects the analytical Legendre floor $4/175 = 0.022857$. |
| **S2** | **336Q Scaling, `dag_zz_fuse`, `BellFrameEstimatorV2` & Barren Plateau** (`/v1/jobs`) | `1,568` | Full **336Q** multi-basis live verification (`Bell ZZ = 1.0000`, `XX = 0.999628`, `YY = -0.999256`, **`16×21` 2D Cluster = `1.0000`** — all `>99.9%`); **`84×`** spatial multiplexing (`84×4Q GHZ` in 1 single `64`-shot job, `oj_job_3fff9f627c41424d`, err `0.00682`); `dag_zz_fuse` rescues **`20/20`** circuits to $k_{\mathrm{eff}} \le 5$ (`0%` fallback, Frobenius err `<= 9.85e-15`, **`2.50×`** live TVD cut); local QMemNet barren-plateau decay $\alpha = 0.0133$ vs naive global $\alpha = 0.5874$. | `BellFrameEstimatorV2` achieves `3.0×` compression on 4Q paired Heisenberg and `1.5×` on 2Q BK H$_2$, narrowing honestly to **`1.25×`** (`4` vs `5` groups) on 4Q Jordan–Wigner H$_2$. |
| **S3** | **Sub-Budget Optical Linear Refinement & `D=52/104` Block Tiling** (`/v1/solve/linear`) | `3,200` | Median **`14.49×`** residual gain across `N=16` live matrices (Holm $p = 1.53 \times 10^{-4}$; **`26,193.78×`** at $\kappa \approx 20$). At $\kappa = 90.76$, **`90`-shot** `[3,3,3]` refinement (`rel_res = 2.32e-4`, `sol_err = 0.321%`) beats a **`270`-shot (`3×` budget!)** raw call (`5.56e-3`, `17.72%`) by **`24.0×` residual / `55.1×` solution error**. | **Hardware Stability Discovery:** Dense `26×26` optical blocks exceed live `cv_inv`'s convergence envelope (`rel_res = 2.2859` at `iters=8`, stalling `D=52/104` at `0.969/0.930`). Switching to **`13×13` tiles** (`iters=3`) hits `1.27e-4`/block and rescues live convergence to **`2.97e-2`** (`D=52`, `32.7×` drop) & **`1.43e-1`** (`D=104`, `6.5×` drop). |
| **S4** | **PyTorch QDL Vision on UCI Digits `8×8`** (`5`-fold CV `N=1,797` + Live Fold-0) | `1,172` *(+50 probe)* | 5-fold CV `QMemNet_PyTorch_QDL` (`456` params) = **`87.70% ± 1.84%`**; Fold-0 evaluated `336` test images live in `4` multiplexed 336Q jobs (`128` shots -> **`84.0×`** compression, MAE `0.003767`), `11.0×` live SPSA shot compression (`384` vs `4,224` eq.), live optical readout acc **`85.00%`** vs exact surrogate `84.72%`. | **Honest Regime-II Dequantized Parity:** `QMemNet_PyTorch_QDL` (`87.70%`) is statistically indistinguishable from `Dequantized_Surrogate` (`87.15%`, Holm $p = 0.2456$) and below classical `RBF_SVM` (`98.11%`); no classical-data quantum advantage is claimed. |
| **S5** | **WDBC (`N=569`), Phase-Memory Sequences (`N=45`) & QDL Ecosystem Zoo** | `1,080` | WDBC: `QuantumClassifier` **`91.39%`** (`AUC 0.9720`), `QBoost` Live QUBO/Ising **`94.55%`** (`AUC 0.9783`), `QuantumKernelSVM (Projected)` **`95.78%`** (`AUC 0.9912`). Sequences: Coherent MSE **`0.018685`** beats `EB-Z` **`30.76×`** (Holm $p = 3.98 \times 10^{-13}$) & `EB-X` **`20.18×`**; live Planck 2 MSE **`0.001368`**. Zoo: `QuantumGraphConv` **`100%`** (`29` params), `QuantumLoRA` **`100%`** (`4.5%` trainable params), `QuantumBilinearLayer` 2nd-order Helmholtz PDE **`rel L2 = 0.015895`**. | WDBC `QuantumClassifier` (`91.39%`) matches its `Dequantized_Surrogate` (`91.56%`, Holm $p = 0.7815$) and sits below `RBF_SVM` (`98.07%`), confirming classical dequantizability in Regime II. |
| **S6** | **6 Live Component Ablations (`A1`–`A6`) & End-to-End Pareto Cost Audit** | `616` | Full `QMemNet v2.0` stack (`606` total shots, `31` cloud jobs, **`0.0%` fallback**) delivers **`11.56×` end-to-end shot reduction** vs naive PennyLane/Qiskit VQC (`7,008` shots, `351` jobs, `100%` fallback) and **`5.79×`** vs raw Ojanvu API without QMemNet (`3,506` shots, `114` jobs, `100%` fallback). | Every individual compiler/solver module (`BellFrame`, `dag_zz_fuse`, `336Q Mux`, `CutBinPacker`, `OpticalQUBO`, `SubBudgetRefinement`) audited live with explicit accuracy–shot trade-offs. |

*(Plus `62` preflight calibration shots verifying little-endian bit ordering on `2Q`/`336Q` canaries and `/v1/solve/linear` billing `10` shots/iteration -> `62 + 1,600 + 1,568 + 3,200 + 50 + 1,172 + 1,080 + 616 = 9,348` exact total shots!)*

---

## Developer Documentation & Interactive Colab Notebooks

### Documentation (`docs/`)
- **[Complete API Reference (`docs/API_REFERENCE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/API_REFERENCE.md)** — All **16 subpackages** + `ops`, `measurements`, and `qnode` (`331` unique symbols).
- **[Quantum Deep Learning Guide (`docs/DEEP_LEARNING_GUIDE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/DEEP_LEARNING_GUIDE.md)** — All `15` PyTorch `nn.Module` layers, `5` QDL losses, `6` differentiators (`adjoint`, 2nd-order PDE `backprop`, `cut-packed-ps`, `spsa`, `qng`), `5` optimizers, and `SimToQPUTrainer`.
- **[Building Custom Models (`docs/BUILDING_CUSTOM_MODELS.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BUILDING_CUSTOM_MODELS.md)** — 3 end-to-end blueprints: Quantum Vision Transformer, Custom `@qmn.qnode` + `draw_mpl`/`specs`/`TorchLayer`, and `QuantumLoRA` + Bilinear-Quantum 2nd-Order PDE + `DequantizedClassicalSurrogate`.
- **[Ojanvu Planck 2 & Qiskit Runtime Guide (`docs/OJANVU_QISKIT_GUIDE.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/OJANVU_QISKIT_GUIDE.md)** — 1-line `OjanvuRuntimeService` migration, `Session`, `Batch`, `generate_planck2_pass_manager`, `BellFrameEstimatorV2`, 336Q multiplexing, and the `13×13` live optical tiling guide for `D > 26`.
- **[Live Planck 2 v2.0 Benchmark Report (`docs/BENCHMARKS_PLANCK2.md`)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md)** — Full 6-suite tables, `282`-job ledger highlights, key `oj_job_...` IDs, statistical tests, and SHA-256 checksums.

### Executed Interactive Notebooks (`examples/`)
1. **[`01_custom_qnode_and_336q_planck2.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/01_custom_qnode_and_336q_planck2.ipynb)** — Custom `@qmn.qnode`, `dag_zz_fuse` cut rescue, `qmn.draw()`, `qmn.specs()`, 336Q Clifford Tableau (`Bell` + `16×21` 2D Cluster), and `ojanvu.replay` / live `planck2` switch.
2. **[`02_quantum_deep_learning_pytorch.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/02_quantum_deep_learning_pytorch.ipynb)** — `QuantumConv2D`, `QuantumResidualBlock`, `QuantumTransformerBlock`, `QuantumLoRA`, `QuantumBilinearLayer` 2nd-order Helmholtz PDE, `OpticalLinearReadout`, and `SimToQPUTrainer`.
3. **[`03_scientific_benchmark_and_falsification.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/03_scientific_benchmark_and_falsification.ipynb)** — `QuantumClassifier`, `QBoostClassifier`, `QuantumKernelSVM`, `QuantumSequenceModel`, `DequantizedClassicalSurrogate`, `barren_plateau_variance`, `expressibility_kl`, and `ResourceLedger`.
4. **[`qmemnet_ojanvu_quickstart.ipynb`](https://github.com/Thien-y1502/qmemnet/blob/main/examples/qmemnet_ojanvu_quickstart.ipynb)** — Classic Tri-Modal QML & Qiskit `BackendV2` quickstart.

---

## License & Citation

Released under the **Apache License 2.0** (`Apache-2.0`). Authored by **Bui Phi Hung**.

```bibtex
@software{bui2026qmemnet,
  author  = {Bui, Phi Hung},
  title   = {{QMemNet}: PennyLane-Class Quantum Deep Learning, Quantum Memory, and Cut-Optimal 336-Qubit SDK for Ojanvu Planck 2},
  version = {2.0.0},
  year    = {2026},
  url     = {https://github.com/Thien-y1502/qmemnet}
}
```
