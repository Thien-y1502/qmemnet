# Ojanvu Planck 2 & Qiskit V2 Developer Guide

`qmemnet.ojanvu` provides a zero-friction, Qiskit-idiomatic Python SDK and `BackendV2` / Primitives V2 bridge for **Ojanvu Quantum Labs' `Planck 2`** optical quantum processor (`https://api.ojanvu.com`), complete with persistent **HTTP/2 Keep-Alive** connection pooling, **SHA-256 job receipts**, **`ShotBudgetGuard`** session quota protection, and a **zero-API-key `RecordedReplayBackend`** (`planck2_replay`) for offline testing and CI.

---

## 1. Installation & Authentication

```bash
# Minimal core (NumPy only; includes stdlib urllib fallback for Ojanvu Cloud)
pip install qmemnet

# Recommended: HTTP/2 Keep-Alive transport + Qiskit BackendV2 & Primitives V2 bridge
pip install "qmemnet[qiskit]"
```

Export your Ojanvu API key as an environment variable (never hardcode keys in source files; `qmemnet` automatically scrubs secrets from all `repr()`, logs, and error tracebacks):

```bash
# Linux / macOS
export OJANVU_API_KEY="your_ojanvu_key_here"

# Windows PowerShell
$env:OJANVU_API_KEY = "your_ojanvu_key_here"
```

> **No API Key Yet?** Use `provider.get_backend("planck2_replay")` or `provider.get_qiskit_backend("planck2_replay")` anywhere in `qmemnet` to replay recorded `Planck 2` hardware receipts and emulate `Planck 2`'s exact compiler and solver boundaries offline with `0` cloud shots.

---

## 2. Zero-Shot Cloud Discovery & Quota Inspection

All discovery endpoints (`health`, `quota`, `devices`, `queue_status`) consume **`0` shots**:

```python
from qmemnet.ojanvu import OjanvuProvider

provider = OjanvuProvider(max_session_shots=4500)

print("Health:", provider.health())          # GET /v1/health
print("Quota:", provider.quota())            # GET /v1/auth/me
print("Devices:", provider.devices())        # GET /v1/devices (336-qubit Planck 2)
print("Queue:", provider.queue_status())     # GET /v1/queue/status
```

---

## 3. Native Qiskit `BackendV2`, `transpile()`, `SamplerV2`, and `EstimatorV2`

### 3.1 Drop-In `BackendV2` + `qiskit.transpile`

`OjanvuQiskitBackendV2` registers Planck 2's 336-mode all-to-all optical gate manifold (`{id, x, y, z, h, s, sdg, t, tdg, rx, ry, rz, cx, cz, measure}`) via an $O(1)$ variadic Qiskit `Target`:

```python
from qiskit import QuantumCircuit, transpile
from qmemnet.ojanvu import OjanvuProvider

provider = OjanvuProvider()
qk_backend = provider.get_qiskit_backend("planck2")  # or "planck2_replay"

qc = QuantumCircuit(4)
qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)
qc.cx(2, 3)
qc.measure_all()

tqc = transpile(qc, qk_backend, optimization_level=1)

# Pre-flight cut inspection before spending any live shots
print(qk_backend.analyze_cuts(tqc))
# -> CutAnalysis(is_pure_clifford=True, effective_cuts=0, predicted_execution_mode='NATIVE_CLIFFORD_MBQC')

job = qk_backend.run(tqc, shots=256)
result = job.result()

print("Counts:", result.get_counts())
print("Execution mode:", result.execution_mode())
print("Auditable SHA-256 receipt:", result.receipt())
```

### 3.2 Qiskit Primitives V2 (`OjanvuSamplerV2` & `OjanvuEstimatorV2`)

`OjanvuEstimatorV2` automatically pools `SparsePauliOp` terms into **Qubit-Wise Commuting (QWC)** measurement bases and handles Qiskit's little-endian Pauli string convention (`q_{N-1}...q_0`) seamlessly:

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from qmemnet.ojanvu import OjanvuEstimatorV2, OjanvuProvider, OjanvuSamplerV2

provider = OjanvuProvider()
qk_backend = provider.get_qiskit_backend("planck2")

theta = Parameter("theta")
qc = QuantumCircuit(2)
qc.ry(theta, 0)
qc.cx(0, 1)

# EstimatorV2 PUB: (circuit, observables, parameter_values)
hamiltonian = SparsePauliOp.from_list([("ZZ", 0.7), ("XX", 0.5), ("II", -0.2)])
estimator = OjanvuEstimatorV2(qk_backend, default_shots=256)
est_res = estimator.run([(qc, hamiltonian, [np.pi / 3])]).result()
print("Expectation:", est_res[0].data.evs, "+/-", est_res[0].data.stds)

# SamplerV2 PUB: (measured_circuit, parameter_values, shots)
qc_meas = qc.copy()
qc_meas.measure_all()
sampler = OjanvuSamplerV2(qk_backend)
samp_res = sampler.run([(qc_meas, [np.pi / 3], 256)]).result()
print("Sampler counts:", samp_res[0].data.meas.get_counts())
```

---

## 4. Respecting Planck 2's Physical Compiler Regimes (`k <= 5` Cuts)

Ojanvu Planck 2 routes gate-model circuits across three execution regimes:

| Execution Mode | Effective Non-Clifford Cuts ($k_{\mathrm{eff}}$) | Physical Behavior |
|---|---|---|
| `NATIVE_CLIFFORD_MBQC` | $k_{\mathrm{eff}} = 0$ | Exact stabilizer / photonic cluster-state MBQC |
| `HYBRID_CIRCUIT_CUTTING` | $1 \le k_{\mathrm{eff}} \le 5$ | High-fidelity hybrid circuit cutting (fuses `cx u,v; rz(θ) v; cx u,v;` into **1 `ZZ` cut**) |
| `NATIVE_BLOCH_FALLBACK` | $k_{\mathrm{eff}} \ge 6$ | Approximate single-qubit Bloch-product fallback (entanglement loss) |

### Why `Planck2CutCompiler` Matters
1. **Fail-Closed Cut Protection:** By default, `allow_bloch_fallback=False` blocks silent degradation into `NATIVE_BLOCH_FALLBACK` by raising `CutBudgetExceededError` before any shots are billed.
2. **1-Cut Destructive-Bell Two-Copy Readout:** A textbook Hadamard-`CSWAP` swap test decomposes each `CSWAP` into `8 CX + 7 T/Tdg` gates ($k_{\mathrm{eff}} \ge 8$ even for 1-qubit states!). `Planck2CutCompiler` replaces `CSWAP` with **ancilla-free Destructive-Bell Readout** (`CX(q_M, q_I); H(q_M);`), consuming **1 `CX` gate per qubit pair** ($k_{\mathrm{eff}} = 1$ for 1-qubit states, $k_{\mathrm{eff}} = 3$ for purified mixed states!).
3. **`ZZ`-Fused Encoders:** `ZZFusedBrickworkEncoder` emits canonical `cx(u, v); rz(gamma, v); cx(u, v)` blocks so every two-qubit entangling interaction fuses into **1 single `ZZ` cut** on Planck 2.

---

## 5. Overcoming `/v1/solve/linear`'s `%.4f` Input Floor via Optical Iterative Refinement

Planck 2's coherent optical linear solver (`POST /v1/solve/linear`, $N \le 26$, `cv_inv`) serializes input matrices at 4-decimal precision (`%.4f`), capping single-call accuracy on ill-conditioned systems ($\kappa(A) \ge 100$) around `~10^{-2}`.

`backend.solve_linear(A, b, refine=True)` activates **`OpticalIterativeRefinementSolver`**:
- Computes exact float64 residuals $r_t = b - A x_t$ on the host;
- Equilibrates $A$ and normalizes $\hat{r}_t = (D_L r_t) / \|D_L r_t\|_\infty$ to unit peak amplitude `1.0000` before each optical call so `%.4f` truncation never underflows small residuals;
- Accumulates optical defect directions $d_t \approx A^{-1} r_t$ in a monotone subspace projection, driving relative residuals down to **`10^{-8}..10^{-11}`** in 2–3 optical calls:

```python
import numpy as np
from qmemnet.ojanvu import OjanvuProvider

provider = OjanvuProvider()
backend = provider.get_backend("planck2")

# Ill-conditioned 10x10 SPD linear system (cond ~ 250)
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
A = Q @ np.diag(np.geomspace(1.0, 250.0, 10)) @ Q.T
b = rng.normal(size=10)

sol = backend.solve_linear(A, b, refine=True, max_rounds=3, iterations=12)
print("Round-1 raw residual:", sol.raw_first_round_relative_residual)
print("Round-3 refined residual:", sol.final_relative_residual)
print("Planck 2 job IDs:", sol.job_ids)
```

---

## 6. Direct Native Coherent Optical Solvers (QUBO, Hybrid BQM, Ising, VQE)

```python
import numpy as np
from qmemnet.ojanvu import OjanvuProvider

backend = OjanvuProvider().get_backend("planck2")

# 1. Dense all-to-all QUBO (up to 512 binary variables): min x^T Q x
Q = np.array([[-2.0, 1.5, 0.5], [1.5, -3.0, 1.0], [0.5, 1.0, -1.5]])
qubo_res = backend.solve_qubo(Q, shots=20, annealing_steps=30)
print(qubo_res.bitstring, qubo_res.energy, qubo_res.job_id)

# 2. Large sparse Hybrid BQM (up to 1,000,000 variables via block decomposition)
bqm_res = backend.solve_bqm_hybrid(
    n_vars=600,
    linear=[-1.0] * 600,
    edges=[[i, i + 1, 0.8] for i in range(599)],
    shots_per_block=10,
)

# 3. Coherent Ising spin glass: min s^T J s + h^T s  (s_i in {-1, +1})
J = np.array([[0.0, 0.8], [0.8, 0.0]])
h = np.array([-0.5, 0.2])
ising_res = backend.solve_ising(J, h, shots=20)
```
