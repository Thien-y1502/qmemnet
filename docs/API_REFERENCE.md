# QMemNet v1.0 Complete API Reference

All public symbols listed below are importable directly from `qmemnet` (or their modular subpackages `qmemnet.core`, `qmemnet.controls`, `qmemnet.circuits`, `qmemnet.solvers`, `qmemnet.tasks`, and `qmemnet.ojanvu`).

---

## 1. Mathematical Core (`qmemnet.core`)

### State Construction & Validation
- **`validate_density(rho, *, tol=1e-8) -> np.ndarray`**
  Validates Hermiticity, unit trace, and positive semidefiniteness without silent renormalization.
- **`pure_state(amplitudes) -> np.ndarray`**
  Constructs $\ket{\psi}\bra{\psi}$ from a statevector of power-of-two dimension.
- **`bloch_qubit(theta, phi, *, purity=1.0) -> np.ndarray`**
  Constructs a single-qubit state with spherical Bloch angles $(\theta, \phi)$ and purity $P \in [0.5, 1.0]$.
- **`purified_bloch_state_spec(theta, phi, *, purity=1.0, label=...) -> StatePrepSpec`**
  Builds a gate-level `StatePrepSpec` whose reduced density matrix equals `bloch_qubit(theta, phi, purity)` (using `1` wire for pure states and `2` wires with `1` `CX` gate for mixed states so two copies + Destructive-Bell execute within $k_{\mathrm{eff}} \le 3$ cuts on Planck 2).
- **`maximally_mixed(num_qubits) -> np.ndarray`**, **`random_density(num_qubits, *, rank=None, rng=None) -> np.ndarray`**, **`partial_trace(rho, keep) -> np.ndarray`**.
- **`StatePrepSpec(num_qubits, gates, label=..., purified_total_qubits=None)`**
  Pairs a gate-level circuit specification with `.to_density()` for seamless transition between exact simulation and physical gate-model QPUs.

### CPTP Quantum-Memory Encoders
- **`IdentityEncoder(input_qubits)`**: Retains the full first copy ($k = n$).
- **`KeepQubitsEncoder(input_qubits, keep)`**: Retains subsystem `keep` and traces out remaining wires ($k = |\text{keep}|$).
- **`ZZFusedBrickworkEncoder(input_qubits, keep, *, n_layers=1, params=None, seed=0)`**:
  Trainable CPTP encoder built from single-qubit $R_y, R_z$ layers and canonical `cx(u, v); rz(gamma, v); cx(u, v)` blocks (each fusing into **1 `ZZ` cut** on Planck 2). Exposes `.parameter_shift_gradients(scalar_loss_fn, order=2)` (exact 4-shift rule for quadratic losses and 2-shift rule for linear expectations).
- **`UnitaryMemoryEncoder(unitary, input_qubits, keep)`**: Dense unitary channel for simulator studies.
- **`DepolarizingMemoryEncoder(base, noise_prob)`**: Wraps any encoder with $k$-qubit memory depolarizing noise $p \in [0, 1]$.

### Bounded Observables & QWC Grouping
- **`Observable(matrix, bound=1.0, pauli_terms=None, is_destructive_bell_swap=False, bell_pairs=None, name=...)`**
  Enforces Hermiticity and spectral-norm bound $\|H\|_\infty \le B$.
- **`pauli_string(label) -> np.ndarray`**, **`pauli_sum(terms, *, bound=None, name=...) -> Observable`**.
- **`bell_swap_observable(pair_qubits) -> Observable`**, **`paired_bell_swap_observable(memory_qubits, input_qubits, input_pair_wires=None) -> Observable`**.
- **`group_qwc_pauli_terms(labels) -> list[tuple[str, list[str]]]`**: Partitions Pauli strings into simultaneous Qubit-Wise Commuting measurement bases.
- **`ObservableDictionary.build_two_copy_dictionary(memory_qubits, input_qubits, *, max_weight=3, max_candidates=256)`**: Generates candidate two-copy observables for QUBO dictionary selection.

### Neurons, Shared Networks & Resource Accounting
- **`QuantumMemoryNeuron(encoder, observable, *, bias=0.0, name=...)`**
  Evaluates $f(\rho) = b + \operatorname{Tr}[H(\mathcal{E}(\rho) \otimes \rho)]$ via `.predict_exact(rho)`, `.predict_shots(rho, shots)`, `.predict_backend(state_prep, backend, shots=256)`, or unified `.predict(rho, shots=..., backend=...)`.
- **`SharedQuantumMemoryNetwork(neurons: dict[str, QuantumMemoryNeuron])`**
  Shares one physical quantum memory register across multiple task heads, pooling Destructive-Bell and QWC Pauli circuits on hardware.
- **`ResourceLedger`** & **`ShotBudgetGuard(max_shots=4500)`** (`ShotBudgetExceededError`).

---

## 2. Scientific Controls (`qmemnet.controls`)

- **`EntanglementBreakingControl(encoder, observable, *, basis_axes=None, bias=0.0)`**: Projective Pauli measure-and-prepare channel across the temporal memory boundary ($0$ quantum memory qubits, $k$ classical bits).
- **`ClassicalShadowControl(encoder, observable, *, bias=0.0)`**: Matched-copy ($2 \times S$) paired single-copy local random-Pauli classical shadows (Huang–Kueng–Preskill 2020).
- **`ClassicalRecordProductControl(first, second, bias=0.0)`**: Separable product estimator $\operatorname{Tr}(A\rho)\operatorname{Tr}(B\rho) + b$.
- **`CubicDegreeNegativeControl.evaluate_grid(z_grid=None)`**: Verifies the analytical Legendre degree-2 floor $\mathrm{MSE} \ge 4/175 \approx 0.022857$ on $\rho_z = (I + zZ)/2 \mapsto z^3$.

---

## 3. Circuit IR, Cut Compiler & Optical Solvers (`qmemnet.circuits`, `qmemnet.solvers`)

- **`QuantumCircuitIR(num_qubits, gates, *, name=...)`**:
  Exact statevector/unitary/density simulator (`<= 16` qubits), `.to_openqasm2()`, `.from_openqasm()`, `.to_qiskit()`, `.from_qiskit()`.
- **`count_effective_zz_cuts(circuit) -> CutAnalysis`**:
  Static Planck 2 cut analyzer predicting `NATIVE_CLIFFORD_MBQC`, `HYBRID_CIRCUIT_CUTTING` ($1 \le k_{\mathrm{eff}} \le 5$), or `NATIVE_BLOCH_FALLBACK` ($k_{\mathrm{eff}} \ge 6$).
- **`Planck2CutCompiler(*, max_cuts=5, allow_bloch_fallback=False)`**:
  Compiles two-copy overlap, single neurons, and shared-memory networks into ancilla-free Destructive-Bell and QWC-pooled circuits (`CutBudgetExceededError` on overflow).
- **`OpticalQUBOSelector(n_select=6, ...)`**:
  Maps observable subset selection onto dense QUBO (`N <= 512` on `/v1/solve/qubo`) or hybrid BQM (`/v1/solve/qubo/hybrid`).
- **`OpticalIterativeRefinementSolver(*, max_rounds=3, tol=1e-8, iters_per_round=15)`**:
  Mixed-precision equilibrated defect-correction solver over `/v1/solve/linear`.

---

## 4. High-Level Task Families (`qmemnet.tasks`)

Every task factory returns a `BaseTaskModel` implementing **`.fit(X, y)`**, **`.predict(X)`**, **`.evaluate(X, y)`**, **`.resources()`**, and **`.capabilities()`**:

- **Family A (Direct Two-Copy State Estimation):**
  - `estimate_purity(num_qubits=1, *, shots=None, backend=None)`
  - `estimate_overlap(num_qubits=1, *, shots=None, backend=None)`
  - `estimate_subsystem_purity(input_qubits, keep, *, shots=None, backend=None)`
  - `estimate_renyi2_entropy(input_qubits=1, *, keep=None, shots=None, backend=None)`
  - `estimate_witness(witness, *, encoder=None, bias=0.0, shots=None, backend=None)`
  - `estimate_observable_family(observables, *, encoder=None, shots=None, backend=None)`
- **Family B (Tri-Modal Shared-Memory QML):**
  - `regress_state_property(...)`
  - `classify_states(...)`
  - `multitask_states(...)`
  *(Supports `selector="ojanvu_qubo"`, `backend=planck2`, and `head_solver="ojanvu_linear_refined"`.)*
- **Family C (Classical-to-Quantum Adapters with Explicit Encoding Ledger):**
  - `classify_classical(...)`
  - `regress_classical(...)`
  - `quantum_kernel(...)`

---

## 5. Ojanvu Planck 2 SDK & Qiskit V2 Bridge (`qmemnet.ojanvu`)

- **`OjanvuProvider(api_key=None, *, base_url="https://api.ojanvu.com", max_session_shots=4500)`**:
  `.health()`, `.quota()`, `.devices()`, `.queue_status()`, `.backends()`, `.get_backend("planck2" | "planck2_replay")`, `.get_qiskit_backend("planck2" | "planck2_replay")`.
- **`OjanvuBackend`** & **`RecordedReplayBackend`**:
  `.run(circuits, shots=256, allow_bloch_fallback=False)`, `.solve_qubo(...)`, `.solve_bqm_hybrid(...)`, `.solve_ising(...)`, `.solve_linear(..., refine=True)`, `.solve_hamiltonian(...)`.
- **`OjanvuQiskitBackendV2`**, **`OjanvuSamplerV2`**, **`OjanvuEstimatorV2`**.
