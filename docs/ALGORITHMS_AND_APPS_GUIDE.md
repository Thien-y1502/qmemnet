# Quantum Algorithms, 6-Domain Apps, Plugin Hub & Multi-Vendor Interop Guide

`QMemNet v3.0` expands beyond neural layers into a complete algorithmic and domain-application platform:
- **`qmemnet.algorithms`**: **17 foundational quantum algorithms** spanning variational eigensolvers, combinatorial optimization, imaginary-time evolution, linear systems, singular-value transformation (`QSP`/`QSVT`), phase/amplitude estimation (`QPE`/`IQAE`), search/walks, factoring, syndrome decoding, and lattice `SVP`.
- **`qmemnet.apps`**: **18 research-grade `DomainApplication` classes across 6 verticals** (`cyber`, `chemistry`, `physics`, `optimization`, `finance`, `bio_vision_nlp`), every one shipping with built-in classical baselines (`.benchmark_vs_classical()`), zero-shot preflight guards (`.preflight_audit()`), and resource ledgers (`.resources()`).
- **`qmemnet.hub`**: Extensible universal registries, **`LowShotWorkflowAudit`**, and tamper-evident SHA-256 **`BenchmarkHarness`**.
- **`qmemnet.backends.interop`**: Bidirectional **`OpenQASM 3.0`** compiler and zero-hard-dependency **PennyLane**, **Amazon Braket**, and **Azure Quantum** device adapters.

---

## 1. All 17 Foundational Quantum Algorithms (`qmemnet.algorithms`)

All 17 algorithms are auto-registered in `qmemnet.hub` (`qmn.list_algorithms()`) and expose uniform `.run()` / `.solve()` methods returning strongly typed dataclasses.

### A. Variational, Optimization & Linear Algebra Algorithms (6)

| Algorithm | Key Signature & Features | Primary Return Fields |
|---|---|---|
| **`VQE`** | `VQE(hamiltonian, n_qubits=None, ansatz="zz_brickwork"\|"hardware_efficient"\|"uccsd_2q", n_layers=2, optimizer="cobyla"\|"qng"\|"adam"\|"spsa", device=None, use_bell_frame=True)` | `VQEResult`: `energy`, `exact_ground_energy`, `energy_error`, `bell_frame_groups`, `num_qwc_groups`, `circuit_reduction_ratio`, `billed_shots` |
| **`ExcitedStateVQD`** | `ExcitedStateVQD(hamiltonian, n_qubits=None, n_states=2, beta=5.0, overlap_method="auto"\|"destructive_bell")` — Higgott et al. (*Quantum* 2019) Variational Quantum Deflation | `VQDResult`: `energies`, `exact_energies`, `energy_errors`, `overlaps`, `optimal_params` |
| **`QAOA`** | `QAOA(cost_qubo_or_hamiltonian, p_layers=2, device=None)` + helpers `maxcut_qubo`, `maxcut_hamiltonian`, `qubo_to_hamiltonian` | `QAOAResult`: `best_bitstring`, `best_solution`, `best_cost`, `exact_min_cost`, `approximation_ratio`, `correlations` |
| **`RecursiveQAOA`** (`RQAOA`) | `RecursiveQAOA(cost_matrix, p_layers=1, n_cutoff=4, device=None)` — Bravyi et al. (*PRL* 2020) correlation-driven variable elimination | `RQAOAResult`: `spins`, `bitstring`, `cost`, `eliminations`, `approximation_ratio`, `cut_value` |
| **`QITE`** | `QITE(hamiltonian, n_qubits=None, beta_total=1.5, n_steps=15, step_method="exact_normalized"\|"mclachlan")` — Motta et al. (*Nat. Phys.* 2020) Quantum Imaginary Time Evolution | `QITEResult`: `energy`, `energies`, `times`, `final_state`, `energy_error`, `monotonic` |
| **`VQLS`** | `VQLS(A, b, n_layers=2, device=None)` — Bravo-Prieto et al. (*Quantum* 2023) LCU Variational Quantum Linear Solver | `VQLSResult`: `solution_state`, `solution_vector`, `fidelity`, `relative_residual`, `lcu_terms` |

### B. Spectral, Signal Processing, Amplitude Estimation & Search (7)

| Algorithm | Key Signature & Features | Primary Return Fields |
|---|---|---|
| **`VariationalQuantumSVD`** (`VQSVD`) | `VariationalQuantumSVD(matrix, rank=None, n_layers=3, weights=None)` — Wang et al. (*QST* 2021) variational singular value decomposition | `VQSVDResult`: `singular_values`, `exact_singular_values`, `singular_value_error`, `left_vectors`, `right_vectors`, `reconstruction_error` |
| **`QuantumSignalProcessing`** (`QSP`) | `QuantumSignalProcessing(phases=None)` with `.fit_polynomial(target_fn, degree, parity)` — Gilyén et al. (2019) / Dong et al. (2021) | `QSPResult`: `phases`, `degree`, `parity`, `max_error`, `rms_error`, `qsp_values` |
| **`QSVT`** | `QSVT(qsp=None)` with `.block_encode(A)` and `.transform(A, target_fn, degree, parity)` — Quantum Singular Value Transformation (*STOC* 2019) | `QSVTResult`: `transformed_matrix`, `exact_target_matrix`, `matrix_error`, `singular_values_in`, `singular_values_out`, `block_encoding_unitary` |
| **`QuantumPhaseEstimation`** (`QPE`) | `QuantumPhaseEstimation(unitary, eigenstate, n_ancillas=5, device=None)` — exact $H \to \text{c-}U^{2^k} \to \text{QFT}^\dagger$ | `QPEResult`: `estimated_phase`, `peak_bitstring`, `peak_probability`, `phase_error`, `eigenstate_residual` |
| **`IterativeQAE`** (`IQAE`, `QuantumAmplitudeEstimation`) | `IterativeQAE(target_or_unitary, epsilon=0.01, alpha=0.05, confint_method="chernoff", shots_per_round=100)` — Grinko et al. (*npj QI* 2021) ancilla-free, QFT-free quadratic speedup | `IQAEResult`: `estimate`, `confidence_interval`, `epsilon_achieved`, `in_confidence_interval`, `num_oracle_queries`, `classical_mc_queries_equivalent` |
| **`GroverSearch`** | `GroverSearch(n_qubits, marked_states, iterations=None, device=None, shots=1024)` — optimal $\lfloor \frac{\pi}{4}\sqrt{2^n / M}\rfloor$ iterations | `GroverResult`: `marked_bitstrings`, `iterations`, `success_probability`, `counts`, `most_frequent_bitstring` |
| **`QuantumWalk`** | `QuantumWalk(adjacency_matrix, mode="continuous"\|"discrete", time=1.0, gamma=1.0, steps=None, coin="grover")` | `QuantumWalkResult`: `node_probabilities`, `shannon_entropy`, `tv_distance_uniform`, `return_probability`, `inverse_participation_ratio` |

### C. Factoring, Order Finding, Syndrome Decoding & Lattice SVP (4)

| Algorithm | Key Signature & Features | Primary Return Fields & Suite S7d Live Benchmark |
|---|---|---|
| **`QUBOFactorizer`** | `QUBOFactorizer(max_p_bits=None, max_q_bits=None)` with `.build_qubo(N)` and `.factor(N, backend=...)` — exact binary multiplication with column-carry minimization | `QUBOFactorizationResult`: `p`, `q`, `verified`, `n_qubo_vars`, `residual_energy`, `scaling_disclaimer`. **Suite S7d Live:** **`5/5` RAW exact** (`15, 21, 35, 77, 143` in `5..30` vars, `0.0` residual energy, `~0.45 s`/job). *(Honestly documented: does not yield Shor's asymptotic scaling.)* |
| **`QuantumOrderFinder`** | `QuantumOrderFinder(N, a=None, n_phase_qubits=None, device=None)` — gate-model Shor order-finding via `QPE` + continued fractions | `OrderFindingResult`: `period`, `factors`, `verified_order`, `verified_factors`, `continued_fraction_candidates` |
| **`QuantumSyndromeDecoder`** | `QuantumSyndromeDecoder(parity_check_matrix, penalty_weight=None)` — decodes $He = s \pmod 2$, $\min \|e\|_0$ via QUBO/Ising/QAOA | `SyndromeDecodingResult`: `error_vector`, `syndrome_verified`, `hamming_weight`, `matches_ml_weight`. **Suite S7d Live:** **`3/3` RAW ML-optimal** on `Hamming(7,4)` (`wt=1`). |
| **`QuantumLatticeSVPSolver`** | `QuantumLatticeSVPSolver(basis_matrix, bound_bits=2)` + exact **`lll_reduce(B)`** — solves Shortest Vector Problem on skewed lattices | `LatticeSVPResult`: `coefficients`, `shortest_vector`, `norm`, `lll_norm`, `beats_or_matches_lll`. **Suite S7d Live:** **RAW norm `1.0000`** (`oj_job_c85dd0aa32f44d20`), matching LLL from skewed basis norms `6.48..14.53`. |

---

## 2. All 6 Research-Grade Domain Verticals (`qmemnet.apps` — 18 `DomainApplication` Classes)

Every vertical inherits from **`qmemnet.hub.DomainApplication`** and implements the standardized 4-method scientific contract:
1. `.run(...)` — executes the quantum / optical algorithm (on simulator, replay, or live `Planck 2`);
2. `.benchmark_vs_classical(...)` — evaluates matched classical baselines and returns an honest comparative report (including `DequantizedClassicalSurrogate` parity checks where applicable);
3. `.preflight_audit()` — zero-shot-cost cut/wire/budget verification;
4. `.resources()` — returns a `ResourceLedger` detailing qubits, depth, two-qubit gates, and shot budgets.

| Domain | Hub Name | Class | Core Engine & Live/Verified Highlight |
|---|---|---|---|
| **1. Cybersecurity** (`cyber`) | `cyber_zero_day_detector` | `QuantumZeroDayDetector` | Unsupervised `PureQuantumStateAutoencoder` (`0` linear weights, `0` malware train labels) + `QuantumEntropySpectralEncoder`. **S7c Live:** `ROC-AUC = 1.0000`, `PR-AUC = 1.0000`, MAE `0.0429` (honest parity vs `IsolationForest`/`OneClassSVM`/surrogate). |
| | `cyber_graph_motif_selector` | `QuantumGraphMotifSelector` | Densest suspicious CFG/host subgraph QUBO (up to `512` nodes). **S7c Live:** `12`-node CFG `Precision = 1.000`, `Recall = 1.000` RAW (`oj_job_7521af7f8bcf483f`). |
| | `cyber_crypto_benchmark` | `CyberCryptoBenchmark` | Unified harness wrapping `QUBOFactorizer`, `QuantumSyndromeDecoder`, and `QuantumLatticeSVPSolver` vs exact/LLL baselines. |
| **2. Chemistry & Bio** (`chemistry`) | `chemistry_molecular_vqe` | `MolecularVQESolver` | Exact STO-3G `molecular_hamiltonian` (`H2`, `LiH`, `BeH2`, `H2O`), `JordanWignerMapper`, `BravyiKitaevMapper`, `VQE` + `ExcitedStateVQD`, `.dissociation_curve()`. **S7e Live:** `1.5×` Bell-Frame compression on 2Q BK `H2`. |
| | `chemistry_lattice_protein_folder` | `LatticeProteinFolderQUBO` | 2D Hydrophobic-Polar (HP) lattice folding mapped to exact QUBO with one-hot, self-avoidance, and bond constraints verified by `.decode_and_verify()`. |
| **3. Physics & Metrology** (`physics`) | `physics_quantum_phase_recognizer` | `QuantumPhaseRecognizer` | Coherent `NativeQCNN` (`0` linear params) across `SpinChainHamiltonian` (`cluster_ising`, `tfim`, `xxz`) critical point $h_c = 1.0$ vs Theorem-4 measure-and-reencode ablation (`95%` vs `50%` exact; `75%` live in S7a). |
| | `physics_quantum_pde_solver` | `QuantumPDESolver` | Physics-Informed Quantum Neural PDE solver (`helmholtz_1d`, `burgers_1d`, `heat_1d`) using `QuantumBilinearLayer` + exact 2nd-order `create_graph=True` `PhysicsInformedPDELoss`. |
| | `physics_quantum_metrology_probe` | `QuantumMetrologyProbe` | Exact Quantum Fisher Information (QFI) & Quantum Cramér–Rao Bound comparing entangled GHZ ($F_Q = n^2$ Heisenberg scaling) vs product probes ($F_Q = n$ SQL) and computing exact depolarizing crossover `.find_heisenberg_crossover()`. |
| **4. Optimization** (`optimization`) | `opt_maxcut_solver` | `MaxCutSolver` | Weighted Max-Cut over Planck 2 QUBO (`<= 512` nodes), `QAOA`, `RQAOA`, or SA vs Greedy & Spectral GW. **S7e Live (`64`-node):** RAW `623.548` (`oj_job_df32c8eb93984b56`), beating Greedy (`+3.96%`) & GW (`+8.78%`). |
| | `opt_tsp_solver` | `TSPSolver` | $n$-city Traveling Salesman Problem ($n^2$ binary QUBO) with exact tour decoding & Held–Karp / nearest-neighbor comparison. |
| | `opt_graph_coloring_solver` | `GraphColoringSolver` | Graph $k$-coloring ($nk$ QUBO) verifying `0` monochromatic edges against greedy DSATUR/Welsh–Powell baselines. |
| | `opt_job_shop_scheduler` | `JobShopScheduler` | Discrete-time Job-Shop Scheduling QUBO verifying `0` machine overlaps and strict operation precedence. |
| **5. Finance** (`finance`) | `finance_portfolio_qubo` | `PortfolioQUBOSolver` | Markowitz mean-variance selection with exact cardinality penalty. **S7e Live (`20`-asset, `B=5`):** RAW `k=5` (`oj_job_4854dfb4e75c4181`), polished exact global optimum `Sharpe = 1.65052` (`0.0` gap vs exhaustive). |
| | `finance_quantum_option_pricer` | `QuantumOptionPricer` | European Call/Put pricing via `IterativeQAE` over discretized log-normal payoffs benchmarked against exact `black_scholes_price(...)` and classical Monte Carlo query complexity. |
| | `finance_quantum_var_estimator` | `QuantumVaREstimator` | Portfolio Value-at-Risk ($\mathrm{VaR}_\alpha$) & Conditional VaR ($\mathrm{CVaR}_\alpha$) via `IterativeQAE` (optional `QuantumBornMachine` distribution loading). |
| **6. Bio, Vision & NLP** (`bio_vision_nlp`) | `bio_medical_image_qcnn` | `MedicalImageQCNN` | 2D medical/optical patch classification supporting pure-quantum `mode="native_qcnn"` (`0` linear params) or hybrid `QuantumConv2D`. |
| | `bio_molecular_graph_classifier` | `MolecularGraphClassifier` | Fuses continuous-time `QuantumWalk` spectral node descriptors with `QuantumGraphConv` message passing. |
| | `nlp_quantum_lora_finetuner` | `QuantumLoRAFineTuner` | Wraps any frozen `nn.Linear` layer with parameter-efficient `QuantumLoRA` adaptation benchmarked against matched classical LoRA and full fine-tuning. |

---

## 3. Plugin Hub, `LowShotWorkflowAudit` & `BenchmarkHarness` (`qmemnet.hub`)

```python
import qmemnet as qmn
from qmemnet.hub import BenchmarkHarness, LowShotWorkflowAudit

# 1. Inspect universal registries
print("Algorithms:", len(qmn.list_algorithms()), "| Native layers:", len(qmn.list_native_layers()), "| Apps:", len(qmn.list_apps()))

# 2. Zero-shot-cost preflight audit before touching cloud credits
app = qmn.apps.MolecularVQESolver("H2", bond_length=0.735, mapping="bravyi_kitaev")
audit = LowShotWorkflowAudit(default_shots=48, max_cuts=4).audit(app)
print("Preflight verdict:", audit["verdict"], "| Mode:", audit["predicted_planck2_mode"], "| Est. shots:", audit["estimated_shots_per_run"])

# 3. Run standardized SHA-256 tamper-evident benchmark report
harness = BenchmarkHarness(seed=2026)
report = harness.run(app)
assert BenchmarkHarness.verify_report_integrity(report)
print("Report SHA-256:", report["integrity"]["report_sha256"])
```

You can also register custom third-party algorithms, native layers, or vertical applications using `register_algorithm(name, cls)`, `register_native_layer(name, cls)`, and `register_app(name, cls)`.

---

## 4. Bidirectional `OpenQASM 3.0` & Multi-Vendor Adapters (`qmemnet.backends.interop`)

### Bidirectional `OpenQASM 3.0` Compiler
`tape_to_openqasm3(tape_or_ir, *, include_measurements=True)` emits standard `OPENQASM 3.0;` with `include "stdgates.inc";` and full 17-digit IEEE-754 angle precision; `openqasm3_to_tape(qasm3_str)` parses OpenQASM 3.0 (and 2.0) back into a `CircuitTape` using safe AST angle evaluation (`safe_eval_qasm3_angle`, zero `eval()`):

```python
import qmemnet as qmn

dev = qmn.device("default.statevector", wires=2)

@qmn.qnode(dev)
def bell_rz(theta):
    qmn.Hadamard(0)
    qmn.CNOT(wires=(0, 1))
    qmn.IsingZZ(theta, wires=(0, 1))
    return qmn.probs(wires=[0, 1])

tape = bell_rz.construct_tape(0.75)
qasm3 = qmn.tape_to_openqasm3(tape, include_measurements=True)
print(qasm3)
roundtrip_tape = qmn.openqasm3_to_tape(qasm3)
print("Round-trip ops:", len(roundtrip_tape.operations))
```

### Zero-Hard-Dependency Multi-Vendor Cloud Adapters
All three adapters are registered in `qmn.device(...)`, include built-in **`ShotBudgetGuard`** enforcement, support Bell-Frame measurement grouping (`use_bell_frame=True`), and accept either real vendor SDK devices OR lightweight duck-typed mocks for offline testing:

- **PennyLane (`"pennylane.device"` / `PennyLaneDeviceAdapter`):** Translates `CircuitTape` directly to PennyLane `QuantumScript` ops/measurements (or backend-neutral `TranslatedPennyLaneCircuit`).
  ```python
  dev_pl = qmn.device("pennylane.device", wires=4, device_name="default.qubit", shots=256)  # requires `pip install pennylane`
  ```
- **Amazon Braket (`"braket.device"` / `BraketDeviceAdapter`):** Compiles tapes to OpenQASM 3.0 `braket.ir.openqasm.Program` and executes on `LocalSimulator` or any `AwsDevice(device_arn=...)` with `ShotBudgetGuard` telemetry.
  ```python
  dev_braket = qmn.device("braket.device", wires=4, backend_name="braket_sv", shots=256)  # requires `pip install amazon-braket-sdk`
  ```
- **Azure Quantum (`"azure.device"` / `AzureQuantumDeviceAdapter`):** Emits OpenQASM 3.0 (`emit_format="openqasm3"`) or Qiskit circuits (`emit_format="qiskit"`) to any Azure Quantum `target` / `workspace` while normalizing Azure histogram & tuple bitstring payloads automatically.
  ```python
  dev_az = qmn.device("azure.device", wires=4, target=my_azure_target, shots=256)  # requires `pip install azure-quantum`
  ```
