# Ojanvu Planck 2 & Qiskit Runtime V2 Developer Guide

`qmemnet.ojanvu` provides a **1-line `qiskit-ibm-runtime` drop-in SDK**, native Qiskit `BackendV2` & Primitives V2 bridge, **336-qubit spatial multiplexer**, **Bell-Frame observable compressor**, and **coherent optical linear/QUBO/Ising solvers** for **Ojanvu Quantum Labs' 336-mode `Planck 2`** optical quantum processor (`https://api.ojanvu.com`).

All network operations run over persistent **HTTP/2 Keep-Alive**, produce **SHA-256 job receipts**, enforce session caps via **`ShotBudgetGuard`**, and support a **zero-API-key `RecordedReplayBackend`** (`planck2_replay` / `ojanvu.replay`) for offline development and CI.

---

## 1. Installation & Authentication

```bash
# Minimal core (NumPy + SciPy; includes stdlib urllib fallback for Ojanvu Cloud)
pip install qmemnet

# Recommended: HTTP/2 Keep-Alive transport + Qiskit BackendV2 & Runtime V2 drop-in
pip install "qmemnet[qiskit]"
```

Export your Ojanvu API key as an environment variable (`qmemnet` automatically redacts secrets from all `repr()`, logs, and error tracebacks):

```bash
# Linux / macOS
export OJANVU_API_KEY="your_ojanvu_key_here"

# Windows PowerShell
$env:OJANVU_API_KEY = "your_ojanvu_key_here"
```

> **Offline Replay Mode (`0` API Keys / `0` Cloud Shots):** Pass `"planck2_replay"` to `OjanvuRuntimeService().backend(...)` or `"ojanvu.replay"` to `qmn.device(...)` anywhere in `QMemNet`.

---

## 2. 1-Line `qiskit-ibm-runtime` Drop-In Migration

Existing Qiskit Runtime scripts migrate to Ojanvu `Planck 2` by swapping imports:

| `qiskit_ibm_runtime` Symbol | `qmemnet.ojanvu` Drop-In Equivalent | Planck 2 Enhancement |
|---|---|---|
| `QiskitRuntimeService` | **`OjanvuRuntimeService`** | `.backend("planck2" \| "planck2_replay")`, `.backends()`, `.least_busy()`, `.quota()`, `.usage()` |
| `Session` | **`Session`** | Persistent HTTP/2 iterative session with shared `ShotBudgetGuard` telemetry |
| `Batch` | **`Batch`** | Automatic **336-qubit spatial multiplexing** (`spatial_multiplex=True`, up to **`84×`** shot compression for 4Q Clifford batches!) |
| `generate_preset_pass_manager` | **`generate_planck2_pass_manager`** | Runs Qiskit transpilation + commutation-aware **`dag_zz_fuse`** + fail-closed $k_{\mathrm{eff}} \le 5$ cut guard |
| `EstimatorV2` | **`BellFrameEstimatorV2`** | Zero-magic-overhead **Bell-Frame diagonalization** collapsing paired `{XX, YY, ZZ}` terms from `3` QWC circuits to `1` (`3.0×` fewer circuits!) |
| `SamplerV2` | **`RuntimeSamplerV2`** | Accepts `mode=Session \| Batch \| Backend` with little-endian calibration |

### End-to-End Runtime Example

```python
import os
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qmemnet.ojanvu import (
    Batch,
    BellFrameEstimatorV2,
    OjanvuRuntimeService,
    RuntimeSamplerV2,
    Session,
    generate_planck2_pass_manager,
)

target = "planck2" if os.environ.get("OJANVU_API_KEY") else "planck2_replay"
service = OjanvuRuntimeService(max_session_shots=2000)
backend = service.backend(target)

# Build a 4-qubit circuit with interleaved ZZ blocks
qc = QuantumCircuit(4)
qc.ry(0.6, 0); qc.ry(-0.4, 2)
qc.cx(0, 1); qc.rz(0.7, 1); qc.cx(0, 1)
qc.cx(2, 3); qc.rz(-0.5, 3); qc.cx(2, 3)

# 1. Cut-optimal transpilation + DAG ZZ fusion (blocks k_eff > 5 fail-closed)
pm = generate_planck2_pass_manager(optimization_level=3, backend=backend)
isa_qc = pm.run(qc)
print("Post-fusion cut analysis:", pm.last_cut_analysis)

# 2. BellFrameEstimatorV2 inside a Session (1 measurement circuit instead of 3 QWC!)
heisenberg = SparsePauliOp.from_list([
    ("XXII", 0.5), ("YYII", 0.5), ("ZZII", 0.5),
    ("IIXX", 0.5), ("IIYY", 0.5), ("IIZZ", 0.5),
])
with Session(backend=backend, service=service) as session:
    estimator = BellFrameEstimatorV2(mode=session, default_shots=128)
    est_res = estimator.run([(isa_qc, heisenberg)]).result()[0]
    print("Expectation:", est_res.data.evs, "+/-", est_res.data.stds)
    print("Circuits submitted:", est_res.metadata["total_measurement_circuits"])

# 3. RuntimeSamplerV2 + Batch spatial multiplexing across 336Q
qc_meas = isa_qc.copy()
qc_meas.measure_all()
with Batch(backend=backend, spatial_multiplex=True) as batch:
    sampler = RuntimeSamplerV2(mode=batch, default_shots=64)
    samp_res = sampler.run([(qc_meas,)]).result()[0]
    print("Sampler counts:", samp_res.data.meas.get_counts())
```

---

## 3. Respecting Planck 2's Physical Compiler Regimes & Connected-4Q `k_eff <= 4` Finding

Ojanvu `Planck 2` executes gate-model circuits across three regimes:

| Execution Mode | Effective Non-Clifford Cuts ($k_{\mathrm{eff}}$) | Physical Behavior |
|---|---|---|
| `NATIVE_CLIFFORD_MBQC` | $k_{\mathrm{eff}} = 0$ | Exact stabilizer / photonic cluster-state MBQC up to **full `336` qubits** (`Bell ZZ/XX/YY`, `16×21` 2D Cluster all live-verified `>99.9%`!) |
| `HYBRID_CIRCUIT_CUTTING` | $1 \le k_{\mathrm{eff}} \le 4$ *(connected 4Q)* / $\le 5$ *(disjoint blocks)* | High-fidelity hybrid circuit cutting (fuses `cx u,v; rz(θ) v; cx u,v;` into **1 `ZZ` cut**) |
| `NATIVE_BLOCH_FALLBACK` | $k_{\mathrm{eff}} \ge 5$ *(connected 4Q)* / $\ge 6$ *(general)* | Approximate single-qubit Bloch-product fallback (entanglement loss — blocked fail-closed by default!) |

### Live Suite S7a Hardware Cut-Ceiling Discovery (Connected 4-Qubit Circuits: `k_eff <= 4`)
During `QMemNet v3.0` Suite S7a live validation on `Planck 2` (`qpu_254f9eac3455`), two 24-shot diagnostic jobs revealed a sharper live cutting boundary for **fully connected 4-qubit circuits** than the nominal 5-cut limit observed on disjoint 2Q+2Q pairs:
- **`oj_job_7b04508653f3421e`** (`s7a_qcnn_h010_unstripped_zero_zz`, `k_eff = 7` due to unstripped `cx; rz(0); cx` identity pairs): triggered **`NATIVE_BLOCH_FALLBACK`**.
- **`oj_job_d37ab17932e64470`** (`s7a_qcnn_h010_keff5_boundary_probe`, `k_eff = 5`, 7 two-qubit gates on connected 4Q): triggered **`NATIVE_BLOCH_FALLBACK`** (`3.054 s`).
- **Compiler Fix (`k_eff = 4`, 6 `CX` gates):** Stripping zero-angle `ZZ` gates, commuting `CX(0,2)/CX(1,3)` ahead of `CZ(0,1)`, and canceling adjacent `H(0), H(1)` to fuse Cluster-Ising ring state preparation into Stage-1 `NativeQCNN` `ZZ` interactions lowered the total cut count to **`k_eff = 4`** (`6` `CX` gates), achieving **`8/8` (`100%`) `HYBRID_CIRCUIT_CUTTING`** execution across `oj_job_faa2b64f182c44b1` ... `oj_job_31a9bfdda4e74c29` (plus `8/8` `HYBRID_CIRCUIT_CUTTING` on 4Q `QuantumZeroDayDetector` and `2/2` on 4Q `QuantumBornMachine` at `k_eff = 3`).

> **Developer Best Practice:** For connected 4-qubit non-Clifford circuits targeting live `Planck 2`, strip `|theta| < 1e-12` rotations, run `dag_zz_fuse`, and target **`k_eff <= 4`** via `LowShotWorkflowAudit(max_cuts=4)`.

### Three Compiler Guarantees Built Into `QMemNet v3.0`
1. **Fail-Closed Cut Protection:** `allow_bloch_fallback=False` raises `CutBudgetExceededError` before any cloud shots are billed if the cut budget is exceeded.
2. **Commutation-Aware `dag_zz_fuse`:** Rescued `20/20` interleaved QAOA, Trotterized Ising, brickwork QDL, and IQP circuits from $k_{\mathrm{raw}} \in [8, 16]$ down to $k_{\mathrm{fused}} \le 5$ (`0.0%` fallback rate, max unitary Frobenius error `9.848e-15`, reducing live Planck 2 TVD **`2.50×`** from `0.1631` to `0.0652`).
3. **1-Cut Destructive-Bell & Bell-Frame Grouping:** Replaces textbook `CSWAP` ($k_{\mathrm{eff}} \ge 8$) with `1` `CX` per qubit pair, and packs paired `{XX, YY, ZZ}` observables into a single Clifford Bell readout (`3.0×` circuit compression on 4Q Heisenberg, `1.5×` on 2Q Bravyi–Kitaev H$_2$, `1.25×` structural boundary on 4Q Jordan–Wigner H$_2$).

---

## 4. 336-Qubit Multi-Basis Execution & `84×` Spatial Multiplexing

With Planck 2's 336-qubit multi-basis stabilizer firmware (`HYB_STAB_MAX_QUBITS = 336`), pure-Clifford circuits execute natively across all 336 wires (`Bell ZZ = 1.0000`, `Bell XX = 0.999628`, `Bell YY = -0.999256`, `16×21` 2D Cluster = `1.0000`).

`Batch(backend=backend, spatial_multiplex=True)` and `qmemnet.transforms.spatial_multiplex(...)` pack independent subcircuits side-by-side onto disjoint wires of a single 336-qubit job:
- **Pure-Clifford batches ($k_{\mathrm{eff}} = 0$):** Packs up to **`84 × 4Q`** subcircuits into **1 single 336Q job** (**`84.0×` shot compression** — live-verified on `84 × 4Q GHZ` in `oj_job_3fff9f627c41424d` with mean stabilizer abs error `0.00682`, and on `336` UCI Digits test images in `4` live jobs totaling `128` shots vs `10,752` unbatched!).
- **Non-Clifford batches ($k_{\mathrm{eff}} > 0$):** First-Fit-Decreasing bin-packing packs circuits while strictly respecting both $\sum n_i \le 336$ and $\sum k_{\mathrm{eff}, i} \le 5$ (zero Bloch fallback).

```python
from qiskit import QuantumCircuit
from qmemnet.ojanvu import Batch, OjanvuRuntimeService

service = OjanvuRuntimeService()
backend = service.backend("planck2_replay")  # or "planck2"

# Pack 84 independent 4-qubit GHZ circuits into 1 single 336-qubit job!
ghz_batch = []
for _ in range(84):
    qc = QuantumCircuit(4)
    qc.h(0); qc.cx(0, 1); qc.cx(1, 2); qc.cx(2, 3)
    qc.measure_all()
    ghz_batch.append(qc)

with Batch(backend=backend, spatial_multiplex=True) as batch:
    res = batch.run(ghz_batch, shots=64).result()
    print("Packing summary:", batch.last_plan_summary)
    print("Subcircuit 0 counts:", res.get_counts(0))
```

---

## 5. Sub-Budget Mixed-Precision Optical Iterative Refinement (`/v1/solve/linear`)

Planck 2's coherent optical linear solver (`POST /v1/solve/linear`, `cv_inv`, billing `10` shots per optical iteration) serializes inputs at `%.4f` precision. Rather than spending a large single call (`270`–`360` shots) that stalls on the quantization floor, `OpticalIterativeRefinementSolver` splits a **small sub-budget across 3 equilibrated defect-correction rounds (`[3, 3, 3]` = `90` total shots)**:

- Live Planck 2 Suite S3 ($\kappa_2 = 90.76$): **`90`-shot `[3,3,3]` refinement** reaches **`rel_res = 2.32e-4`**, **`sol_err = 0.321%`** — outperforming a **`90`-shot raw call** (`9.93e-3`, `25.52%`) by **`42.8×` / `79.4×`**, and outperforming a **`270`-shot (`3×` budget) raw call** (`5.56e-3`, `17.72%`) by **`24.0×` residual / `55.1×` solution error**!

```python
import numpy as np
from qmemnet.ojanvu import OjanvuProvider

backend = OjanvuProvider().get_backend("planck2_replay")  # or "planck2"

rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
A = Q @ np.diag(np.geomspace(1.0, 90.0, 10)) @ Q.T
b = rng.normal(size=10)

# Sub-budget [3, 3, 3] = 90 shots beats single 270-shot raw call by 24x-55x!
sol = backend.solve_linear(A, b, refine=True, max_rounds=3, iterations=3)
print("Round-1 raw residual:", f"{sol.raw_first_round_relative_residual:.3e}")
print("Round-3 refined residual:", f"{sol.final_relative_residual:.3e}")
print("Billed shots:", sol.billed_shots, "| Job IDs:", sol.job_ids)
```

---

## 6. Live Hardware Stability Guide: `13×13` Optical Tiling for `D > 26`

During Suite S3 live benchmarking on `Planck 2` (`qpu_254f9eac3455`), we discovered an important hardware stability boundary in `/v1/solve/linear` (`cv_inv`):

- **At `26×26` (nominal API ceiling):** Dense `26×26` optical blocks exceed `cv_inv`'s live convergence envelope (`rel_res = 2.2859` even at `iters = 8`, `oj_job_c5edfb27ddb3409f`), causing `BlockOpticalLinearSolver(block_size=26)` to stall at `rel_res = 0.9694` (`D = 52`) and `0.9304` (`D = 104`).
- **At `13×13` (recommended live optical tile):** A `13×13` tile converges cleanly in 1 round at `iters = 3` (`rel_res = 1.27e-4`, `oj_job_fea0f9fc776d489f`), enabling `BlockOpticalLinearSolver` to reduce live residuals **`32.7×` to `2.97e-2`** (`D = 52`, `2` sweeps) and **`6.5×` to `1.43e-1`** (`D = 104`, `1` sweep)!

**Recommended live configuration for systems with $D > 26$:**

```python
import numpy as np
from qmemnet.ojanvu import OjanvuProvider
from qmemnet.solvers import BlockOpticalLinearSolver

backend = OjanvuProvider().get_backend("planck2")  # or "planck2_replay"

# Use block_size=13, iters_per_round=3 on live Planck 2 for guaranteed optical block stability!
solver = BlockOpticalLinearSolver(
    block_size=13,
    max_sweeps=3,
    max_inner_rounds=1,
    iters_per_round=3,
    tol=1e-4,
)
# res = solver.solve(A_52x52, b_52, backend=backend)
```

---

## 7. Direct Coherent Optical QUBO, Hybrid BQM & Ising Solvers (Plus Live `/v1/solve/ising` Sign Finding)

Planck 2's **`/v1/solve/qubo`** endpoint (`<= 512` dense binary variables, `~0.45 s`/job) demonstrated `100%` raw exact performance across Suite S7c–S7e (`9/9` RAW exact on `QUBOFactorizer 15..143`, `Hamming(7,4)`, and `3D SVP`; `1.000` precision/recall RAW on 12-node CFG motif; `623.548` RAW on `MaxCut-64` beating Greedy `+3.96%` & GW `+8.78%`; exact RAW cardinality `k = 5` on `Portfolio-20`).

### Live Suite S7e Hardware Finding: `/v1/solve/ising` Negated-Sign Convention
Side-by-side live probes in Suite S7e revealed that Planck 2's `/v1/solve/ising` endpoint minimizes the **negated** Ising energy
$$E_{\text{API}}(s) = -s^\top J s - h^\top s \quad\text{(maximizing } +s^\top J s + h^\top s\text{)},$$
rather than the standard textbook convention $+s^\top J s + h^\top s$:
- **`MaxCut-64` (`oj_job_1da0e3c11dc84c59`, `20` shots, `0.462 s`):** Passing positive antiferromagnetic $J_{ij} > 0$ directly returned an all-aligned spin vector (`raw_hw_cut = 0.0`), whereas `/v1/solve/qubo` (`oj_job_df32c8eb93984b56`) on the identical graph returned **`raw_hw_cut = 623.548`** immediately!
- **`Portfolio-20` (`oj_job_c9b92aec53954615`, `20` shots, `0.437 s`):** Passing un-negated $(J, h)$ selected all `20` assets raw (`raw_num_selected = 20`, violating $B=5$), whereas `/v1/solve/qubo` (`oj_job_4854dfb4e75c4181`) satisfied exact cardinality **`raw_num_selected = 5`** natively!

> **Developer Best Practice:** Prefer `/v1/solve/qubo` (`backend.solve_qubo(Q)`) for dense binary optimization up to `512` variables, or pass **`(-J, -h)`** when targeting `/v1/solve/ising` directly to minimize $+s^\top J s + h^\top s$!

```python
import numpy as np
from qmemnet.ojanvu import OjanvuProvider
from qmemnet.solvers import OpticalIsingSolver

backend = OjanvuProvider().get_backend("planck2_replay")  # or "planck2"

# Recommended: Dense QUBO (up to 512 binary variables): min x^T Q x
Q = np.array([[-2.0, 1.5, 0.5], [1.5, -3.0, 1.0], [0.5, 1.0, -1.5]])
qubo_res = backend.solve_qubo(Q, shots=20, annealing_steps=30)
print("QUBO:", qubo_res.bitstring, qubo_res.energy, qubo_res.job_id)

# Coherent Ising spin glass: negate (J, h) if targeting live /v1/solve/ising for min (+s^T J s + h^T s)
J = np.array([[0.0, 0.8], [0.8, 0.0]])
h = np.array([-0.5, 0.2])
ising_res = OpticalIsingSolver(shots=20).solve(-J, -h, backend=backend)
print("Ising:", ising_res.spins, ising_res.energy, ising_res.job_id)
```
