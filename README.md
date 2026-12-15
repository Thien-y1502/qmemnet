# QMemNet — Tri-Modal Quantum-Memory Machine Learning & Qiskit SDK for Ojanvu Planck 2

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI version](https://img.shields.io/pypi/v/qmemnet.svg)](https://pypi.org/project/qmemnet/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Qiskit BackendV2](https://img.shields.io/badge/Qiskit-BackendV2_%7C_Primitives_V2-6929C4.svg)](https://github.com/Thien-y1502/qmemnet/blob/main/docs/OJANVU_QISKIT_GUIDE.md)

**`QMemNet` (`qmemnet`)** is an open-source (`Apache-2.0`) **two-copy quantum-memory machine learning library** and **Qiskit-idiomatic Python SDK** purpose-built for **Ojanvu Quantum Labs' 336-mode `Planck 2` optical quantum processor** (`https://api.ojanvu.com`).

It unites two complementary layers in one lightweight package:
1. **`qmemnet.ojanvu` — Drop-In Qiskit `BackendV2` & Optical Solver SDK:** Run standard Qiskit workflows (`qiskit.transpile(qc, backend)`, `backend.run(qc)`, `OjanvuSamplerV2`, `OjanvuEstimatorV2`) and native optical solvers (`solve_qubo`, `solve_bqm_hybrid`, `solve_ising`, `solve_linear`, `solve_hamiltonian`) over persistent **HTTP/2 Keep-Alive**, with SHA-256 job receipts, `ShotBudgetGuard` quota protection, and a **zero-API-key `RecordedReplayBackend`** (`planck2_replay`).
2. **Tri-Modal Bounded-Memory Quantum Machine Learning:** Evaluate and train two-copy quantum-memory neurons
   $$f(\rho) = b + \operatorname{Tr}\!\left[H\,\big(\mathcal{E}_\theta(\rho) \otimes \rho\big)\right]$$
   by chaining **all three native optical engines of `Planck 2`** in a single workflow:
   - **`POST /v1/solve/qubo` (up to 512 dense binary variables):** Selects minimal-variance, low-redundancy two-copy Pauli/Bell observables from candidate dictionaries (`OpticalQUBOSelector`);
   - **`POST /v1/jobs` (gate-model MBQC & `k <= 5` hybrid circuit cutting):** Compiles two-copy SWAP and Pauli measurements via **1-cut ancilla-free Destructive-Bell Readout**, **`ZZ`-cut fusion** (`cx; rz(θ); cx -> 1 cut`), and **QWC circuit pooling** (`Planck2CutCompiler`);
   - **`POST /v1/solve/linear` (26×26 coherent optical linear solver):** Trains multi-head ridge readouts in closed form using **Mixed-Precision Optical Iterative Refinement** (`OpticalIterativeRefinementSolver`), overcoming the `%.4f` input serialization floor (`1.08e-3 -> 2.41e-6` live residual).

---

## Installation

```bash
# Core library (NumPy-only minimal install; includes stdlib urllib cloud transport)
pip install qmemnet

# Full Qiskit BackendV2 / Primitives V2 bridge + HTTP/2 Keep-Alive transport
pip install "qmemnet[qiskit]"
```

---

## 60-Second Quickstart

### A. Run Qiskit `QuantumCircuit` & `transpile()` on Ojanvu `Planck 2` (or Offline Replay)

```python
import os
from qiskit import QuantumCircuit, transpile
from qmemnet.ojanvu import OjanvuProvider

# Automatically uses live Planck 2 if OJANVU_API_KEY is exported, or zero-key offline replay otherwise
target_name = "planck2" if os.environ.get("OJANVU_API_KEY") else "planck2_replay"

provider = OjanvuProvider(max_session_shots=4500)
qk_backend = provider.get_qiskit_backend(target_name)

qc = QuantumCircuit(4)
qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)
qc.cx(2, 3)
qc.measure_all()

tqc = transpile(qc, qk_backend, optimization_level=1)
print(qk_backend.analyze_cuts(tqc))
# CutAnalysis(num_qubits=4, is_pure_clifford=True, effective_cuts=0, predicted_execution_mode='NATIVE_CLIFFORD_MBQC')

result = qk_backend.run(tqc, shots=128).result()
print("Counts:", result.get_counts())
print("Mode:", result.execution_mode())
print("SHA-256 Receipt:", result.receipt()["receipt_sha256"])
```

### B. 1-Cut Destructive-Bell Purity & Overlap (Avoiding `CSWAP` Cut Overflow)

```python
import qmemnet as qm

backend = qm.OjanvuProvider().get_backend("planck2_replay")  # switch to "planck2" for live QPU

# Prepare a mixed single-qubit state with exact purity Tr(rho^2) = 0.82 (uses 1 purifying ancilla)
spec = qm.purified_bloch_state_spec(theta=0.85, phi=0.40, purity=0.82)

model = qm.estimate_purity(num_qubits=1, shots=128, backend=backend)
est = model.predict_one(spec)
print(f"Estimated purity: {est.value:.4f} +/- {est.standard_error:.4f} (cuts={est.non_clifford_cuts}, mode={est.execution_mode})")
```

### C. Mixed-Precision Optical Iterative Refinement on `/v1/solve/linear`

```python
import numpy as np
from qmemnet.ojanvu import OjanvuProvider

backend = OjanvuProvider().get_backend("planck2_replay")  # or "planck2"

rng = np.random.default_rng(42)
Q_orth, _ = np.linalg.qr(rng.normal(size=(10, 10)))
A = Q_orth @ np.diag(np.geomspace(1.0, 220.0, 10)) @ Q_orth.T
b = A @ rng.uniform(-1.0, 1.0, size=10)

sol = backend.solve_linear(A, b, refine=True, max_rounds=3, iterations=12)
print(f"Round-1 raw residual:     {sol.raw_first_round_relative_residual:.3e}")
print(f"Round-3 refined residual: {sol.final_relative_residual:.3e}")
```

### D. End-to-End Tri-Modal `QMemNet` Learning (`/v1/solve/qubo` $\to$ `/v1/jobs` $\to$ `/v1/solve/linear`)

```python
import numpy as np
import qmemnet as qm

backend = qm.OjanvuProvider().get_backend("planck2_replay")  # or "planck2"
enc = qm.ZZFusedBrickworkEncoder(input_qubits=2, keep=(0,), n_layers=1, seed=4)
oracle = qm.QuantumMemoryNeuron(enc, qm.pauli_sum({"XXZ": 0.75, "XIZ": -0.45, "ZZI": 0.35}), bias=0.12)

rng = np.random.default_rng(7)
specs = [
    qm.StatePrepSpec(2, (("ry", 0, float(a)), ("ry", 1, float(b)), ("cx", 0, 1), ("rz", 1, float(g)), ("cx", 0, 1)))
    for a, b, g in rng.uniform(-1.2, 1.2, size=(8, 3))
]
targets = np.array([oracle.predict_exact(s) for s in specs])

model = qm.regress_state_property(
    input_qubits=2,
    encoder=enc,
    num_features=3,
    max_candidates=48,
    shots=64,
    backend=backend,
    selector="ojanvu_qubo",
    head_solver="ojanvu_linear_refined",
).fit(specs[:5], targets[:5])

print("Test metrics:", model.evaluate(specs[5:], targets[5:]))
print("Resource ledger:", model.resources())
```

---

## Live Hardware Validation on Ojanvu `Planck 2` (`qpu_254f9eac3455`, HYD-01)

All four benchmarks were validated live on `https://api.ojanvu.com` inside a **`4,088`-shot** total campaign budget (`<= 4,500` cap). Full per-job tables and `oj_job_...` IDs are documented in [`docs/BENCHMARKS_PLANCK2.md`](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md).

### 1. Cut-Optimal Destructive-Bell (`k <= 4`) vs Naive `CSWAP` (`k = 8` Fallback)
![Figure 1 — Bell vs CSWAP on Planck 2](https://raw.githubusercontent.com/Thien-y1502/qmemnet/main/assets/figures/fig1_planck2_bell_vs_cswap.png)
- **Live Result:** `QMemNet`'s 1-cut Destructive-Bell protocol keeps 1Q pure, 1Q purified-mixed (`P = 0.82, 0.58`), and 2Q entangled overlap circuits inside `NATIVE_CLIFFORD_MBQC` / `HYBRID_CIRCUIT_CUTTING` (`MAE = 0.0396`, `2Q overlap |err| = 0.00038`), whereas textbook Hadamard-`CSWAP` overflows to $k_{\mathrm{eff}} = 8$ (`NATIVE_BLOCH_FALLBACK`, `|err| = 0.2500` — **`5.33x` higher error** on the same state).

### 2. Shared Quantum Memory ($n=2 \to k=1$) vs Entanglement-Breaking & Classical Shadows
![Figure 2 — Coherent Memory vs Matched Controls](https://raw.githubusercontent.com/Thien-y1502/qmemnet/main/assets/figures/fig2_coherent_memory_and_controls.png)
- **Live Result:** Under an identical `256`-copy budget per state, a single $k=1$-qubit coherent memory register (`ZZFusedBrickworkEncoder`, $k_{\mathrm{eff}} = 3$) achieves **`Joint MSE = 0.00246`**, beating the best fixed-axis entanglement-breaking channel (`0.01168`, **`4.74x`**), separable product records (`0.04513`, **`18.3x`**), `EB-Z` (`0.11873`, **`48.2x`**), and paired local Pauli classical shadows (`0.41425`, **`168.3x`**), while respecting the analytical degree-2 Legendre ceiling ($\mathrm{MSE} \ge 4/175 \approx 0.02286$) on $f^*(\rho_z) = z^3$.

### 3. Mixed-Precision Optical Iterative Refinement on `/v1/solve/linear`
![Figure 3 — Optical Linear Iterative Refinement](https://raw.githubusercontent.com/Thien-y1502/qmemnet/main/assets/figures/fig3_optical_linear_refinement.png)
- **Live Result:** On ill-conditioned $10 \times 10$ dense systems ($\kappa_2 = 87.5$ and $255.8$), 3 rounds of residual-normalized optical defect correction reduce solution error from **`15.58% -> 0.45%` (`34.8x` gain)** and **`77.49% -> 9.80%` (`7.9x` gain)**, and reach **`2.41e-6` relative residual (`449x` gain)** on the ridge readout system in Benchmark 4.

### 4. End-to-End Tri-Modal Pipeline & Shot Budget Audit
![Figure 4 — Tri-Modal Pipeline & Shot Audit](https://raw.githubusercontent.com/Thien-y1502/qmemnet/main/assets/figures/fig4_trimodal_pipeline_and_budget.png)

---

## Documentation & Interactive Notebook

- **[Ojanvu Planck 2 & Qiskit V2 Guide](https://github.com/Thien-y1502/qmemnet/blob/main/docs/OJANVU_QISKIT_GUIDE.md)** — Setup, `BackendV2`, `SamplerV2`, `EstimatorV2`, cut regimes, and native optical solvers.
- **[Complete API Reference](https://github.com/Thien-y1502/qmemnet/blob/main/docs/API_REFERENCE.md)** — Full reference across `core`, `controls`, `circuits`, `solvers`, `tasks` (Families A, B, C), and `ojanvu`.
- **[Live Planck 2 Benchmark Ledger](https://github.com/Thien-y1502/qmemnet/blob/main/docs/BENCHMARKS_PLANCK2.md)** — Complete tables and `oj_job_...` hardware job IDs.
- **[Quickstart Colab / Jupyter Notebook](https://github.com/Thien-y1502/qmemnet/blob/main/examples/qmemnet_ojanvu_quickstart.ipynb)** — Interactive end-to-end tutorial.

---

## License & Citation

Released under the **Apache License 2.0** (`Apache-2.0`). Authored by **Bui Phi Hung**.

```bibtex
@software{bui2026qmemnet,
  author  = {Bui, Phi Hung},
  title   = {{QMemNet}: Tri-Modal Quantum-Memory Machine Learning and Qiskit SDK for Ojanvu Planck 2},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/Thien-y1502/qmemnet}
}
```
