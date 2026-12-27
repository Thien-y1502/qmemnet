# QMemNet v3.1 Complete API Reference

`QMemNet v3.1.0` exposes **21 modular subpackages** plus **3 PennyLane-idiomatic top-level modules** (`ops`, `measurements`, `qnode`), exporting **253+ top-level symbols** (`import qmemnet as qmn`) and **11 registered devices**. Optional ecosystem subpackages (`qmemnet.torch`, `qmemnet.optim`, `qmemnet.ai`, `qmemnet.apps`) load automatically when their dependencies are installed and provide actionable installation hints otherwise.

---

## Top-Level PennyLane-Style Modules (`ops`, `measurements`, `qnode`)

### 1. Universal Operations & CPTP Channels (`qmemnet.ops`)
- **Base & Modifiers:** `Operation(name, wires, params=(), *, is_channel=False, is_clifford=False, record=True)`, `adjoint(op)` (`AdjointOperation`), `ctrl(op, control_wire, *, control_values=None)` (`ControlledOperation`), tape context helpers (`active_tape`, `push_tape`, `pop_tape`, `record_op`, `remove_op`, `pause_recording`).
- **Single-Qubit Gates:** `Identity` (`I`), `PauliX` (`X`), `PauliY` (`Y`), `PauliZ` (`Z`), `Hadamard` (`H`), `S`, `Sdg`, `T`, `Tdg`, `SX`, `SXdg`, `RX(theta, wires)`, `RY(theta, wires)`, `RZ(theta, wires)`, `PhaseShift(phi, wires)`, `Rot(phi, theta, omega, wires)`, `U3(theta, phi, lam, wires)`, `GlobalPhase(phi, wires=0)`.
- **Two- & Multi-Qubit Gates:** `CNOT` (`CX`), `CY`, `CZ`, `SWAP`, `ISWAP`, `ECR`, `CRX`, `CRY`, `CRZ`, `CPhase`, `IsingXX`, `IsingYY`, `IsingZZ`, `CSWAP`, `Toffoli` (`CCX`), `MultiControlledX`, `QubitUnitary(matrix, wires)`.
- **Quantum-Memory & Mid-Circuit Ops:** `TwoCopyPrepare(prep_ops, wires_a, wires_b)`, `DestructiveBellMap(wires_a, wires_b)`, `MemoryReset(wires)`, `MidCircuitMeasure(wires, *, reset=False)`.
- **CPTP Noise Channels:** `DepolarizingChannel(p, wires)`, `AmplitudeDamping(gamma, wires)`, `PhaseDamping(gamma, wires)`, `BitFlip(p, wires)`, `PhaseFlip(p, wires)`, `ThermalRelaxation(t1, t2, time, wires, *, excited_state_population=0.0)`.

### 2. Observables & Measurements (`qmemnet.measurements`)
- **Algebraic Objects:** `PauliWord(paulis, coeff=1.0)` (supports `@` tensor product, `*`, `+`, `-`), `Hamiltonian(coeffs, ops)` (`.bell_frame_groups(pair_wires=..., num_qubits=...)`, `.from_pauli_dict(...)`), `BellFrameGroup`, `MeasurementProcess`, `bell_eigenvalue_from_bits(bits, pauli_label, pair_wires)`.
- **Measurement Processes (10):** `expval(obs)`, `var(obs)`, `probs(wires=None)`, `counts(wires=None)`, `sample(obs=None, wires=None)`, `state()`, `density_matrix(wires=None)`, `bell_overlap(wires_a, wires_b)`, `purity(wires=None)`, `mutual_info(wires_a, wires_b, *, log_base=None)`.

### 3. Declarative QNode & Tape Engine (`qmemnet.qnode`)
- **`CircuitTape(ops=(), measurements=(), *, num_wires=None, name="qmemnet_tape")`**: Records gate operations and measurements, supports parameter broadcasting (`.batch_size`, `.unroll_batch()`), `.copy_with_params(...)`, and conversion to `QuantumCircuitIR`.
- **`QNode(func, device, *, interface="numpy", diff_method="auto", transforms=(), cache=True, max_cuts=5)`** & **`@qmn.qnode(device, ...)`**: Compiles Python quantum functions across `numpy` and `torch` interfaces with automatic differentiator selection and transform pipelines.
- **`register_diff_method(name, fn)`**: Registers custom Jacobian plugins `fn(tape, device, **kwargs) -> np.ndarray`.

---

## Subpackages 1–21

### 1. Backends, 64Q MPS, OpenQASM 3.0 & Multi-Vendor Interop (`qmemnet.backends`)
- **Registry API:** `device(name, *, wires=4, shots=None, **kwargs)`, `register_device(name, cls)`, `list_devices()`, `DeviceRegistry`, `QuantumDevice`.
- **Built-In & Interop Devices (11 registered names):**
  - `StatevectorDevice` (`"default.statevector"`, `"default.qubit"`): Exact complex128 statevector simulation + finite-shot multinomial sampling.
  - `MixedStateDevice` (`"default.mixed"`): Full density-matrix Kraus channel simulator with optional `noise_p`.
  - `MPSDevice` (`"default.mps"`) & `MPSState(num_qubits, *, chi_max=32, cutoff=1e-10)`: Mixed-canonical SVD Matrix Product State simulator scaling to **64+ non-Clifford qubits** (`0.303 s` / `0.537 MB` in Suite S7b) with exact transfer-matrix expectations, bipartite `entanglement_entropy()`, and vectorized Ferris–Vidal conditional sampling (`sample_bit_array`, `sample_bitstrings`).
  - `CliffordTableauDevice` (`"default.clifford"`) & `CliffordTableau(num_qubits)`: Exact Aaronson–Gottesman CHP stabilizer tableau scaling cleanly to **336+ qubits** in $O(n^2)$ memory/gate time.
  - `OjanvuDevice` (`"ojanvu.planck2"`) & `OjanvuReplayDevice` (`"ojanvu.replay"`): Cut-guarded, Bell-Frame and 336Q spatial-multiplexing hardware/replay devices.
  - `QiskitBackendDevice` (`"qiskit.backend"`): Wraps any Qiskit `BackendV2` or Aer simulator as a `QMemNet` device.
  - `PennyLaneDeviceAdapter` (`"pennylane.device"`), `BraketDeviceAdapter` (`"braket.device"`), `AzureQuantumDeviceAdapter` (`"azure.device"`): Zero-hard-dependency multi-vendor cloud adapters with `ShotBudgetGuard` and Bell-Frame measurement grouping (`TranslatedPennyLaneCircuit`).
- **Bidirectional OpenQASM 3.0 Compiler:** `tape_to_openqasm3(tape, *, include_measurements=True)`, `openqasm3_to_tape(qasm3_str, *, name="qasm3_tape")`, `safe_eval_qasm3_angle(expr)`.
- **Low-Level Kernels:** `apply_matrix_to_state`, `apply_op_to_state`, `apply_kraus_to_density`, `apply_observable_to_state`.

### 2. Circuit Templates & Embeddings (`qmemnet.templates`)
- **Data Embeddings (6):** `AngleEmbedding`, `AmplitudeEmbedding`, `IQPEmbedding`, `DataReuploadingEmbedding`, `DisplacementPhaseEmbedding`, `BasisEmbedding`.
- **Variational & Hardware-Aware Layers (8):** `BasicEntanglerLayers`, `StronglyEntanglingLayers`, `HardwareEfficientAnsatz`, `ZZBrickworkLayer` (Planck 2 1-cut fused `IsingZZ` brickwork), `StabilizerCortexLayer` (pure-Clifford `k_eff=0` 336Q feature layer), `SimplifiedTwoDesign`, `TreeTensorLayer`, `MPSLayer`.
- **Algorithmic Subroutines (5):** `QFT`, `InverseQFT`, `QAOALayer`, `TrotterizedEvolution`, `QuantumAutoencoderBlock`.

### 3. Circuit Transforms, Compilation & Error Mitigation (`qmemnet.transforms`)
- **Planck 2 Cut Optimization & Fusion:** `dag_zz_fuse(circuit, *, atol=1e-12)` (commutation-aware DAG fusion merging interleaved `cx; rz; cx` into canonical 1-cut `ZZ` blocks), `cancel_inverses`, `merge_rotations`.
- **Measurement Compression:** `bell_frame_diagonalize(tape_or_qnode, *, pair_wires=None)`, `count_bell_frame_groups(hamiltonian, ...)`, `commuting_pauli_group(hamiltonian_or_labels, *, general=False)`.
- **336Q Spatial Multiplexing & Cut Planning:** `Planck2ExecutionPlanner(max_wires=336, max_cuts=5, fuse_zz=True, allow_bloch_fallback=False)`, `spatial_multiplex(tapes, ...)`, `unpack_multiplexed_counts(...)`, `MultiplexBatch`, `MultiplexSlice`, `cut_circuit_decompose(tape_or_ir, ...)` (`CircuitCuttingReport`).
- **Quantum Error Mitigation:** `zero_noise_extrapolation` / `zne(tape_or_qnode, *, scale_factors=(1.0, 3.0, 5.0), extrapolator="richardson", poly_order=2)`, `fold_global`, `readout_mitigation(confusion_matrix, ..., project_simplex=True, reg=0.0)`, `project_probability_simplex`.

### 4. Quantum Differentiation Engines (`qmemnet.gradients`)
- **6 Differentiators:**
  - `adjoint_diff(tape, device)` — $O(P)$ reverse-mode statevector Jacobian (`op_param_derivative_matrices`).
  - `backprop_diff(tape, device)` + `torch_statevector_execute(tape, param_tensors)` — Pure-PyTorch complex128 differentiable engine supporting **`create_graph=True` 2nd-order PDE autograd** (`install_torch_backprop_hook`, batched gate primitives `torch_rx_mat`, `torch_ry_mat`, `torch_rz_mat`, `torch_rot_mat`, `torch_u3_mat`, `torch_phaseshift_mat`, `torch_ising_xx_mat`, `torch_ising_yy_mat`, `torch_ising_zz_mat`, `torch_init_batch_state`, `torch_apply_1q_batch`, `torch_apply_2q_batch`, `torch_expval_z_batch`).
  - `parameter_shift_diff(tape, device, *, order=1, shift=None, param_groups=None)` & `shift_rules_for_op`.
  - `cut_packed_parameter_shift(tape, device, *, max_wires=336, max_cuts=5, ...)` & `execute_tapes_cut_packed` — packs shifted circuits into Planck 2's cut/wire envelope.
  - `spsa_diff(tape, device, *, c=0.1, pack_cuts=True, num_samples=1)` — `2` evaluations per step regardless of parameter count $P$.
  - `qng_metric_tensor(tape, device, *, approx="block-diag", reg=1e-4)` — Fubini–Study Quantum Natural Gradient metric tensor.

### 5. Quantum Optimizers & Sim-to-QPU Training (`qmemnet.optim`)
- **Optimizers (5):** `QNGOptimizer(stepsize=0.05, *, lam=1e-3, approx="block-diag")`, `RotosolveOptimizer(max_sweeps=5, *, tol=1e-9)`, `ShotAdaptiveAdam(lr=0.02, *, min_shots=32, max_shots=512, ...)`, `BatchedSPSAOptimizer(lr=0.1, *, c=0.1, blocking=False, ...)`, `PyTorchOptimizerBridge(model_or_params, *, lr=0.01, weight_decay=1e-4, t_max=50, max_grad_norm=1.0)`.
- **Hybrid Sim-to-QPU Orchestration:** `SimToQPUTrainer(model, *, sim_device=None, qpu_device=None, loss_fn=None, lr=0.01, qpu_lr=0.05, ...)` returning `SimToQPUResult`; helpers `swap_model_device`, `collect_model_quantum_devices`, `count_device_shots`.

### 6. PyTorch Quantum Deep Learning Zoo (`qmemnet.torch`)
- **Generic QNode Bridge (1):** `TorchLayer(qnode, weight_shapes, *, init_method=None, input_arg="inputs")`.
- **Core & Hybrid Readout Layers (4):** `QuantumLinear`, `QuantumResidualBlock`, `QuantumBilinearLayer` (2nd-order PDE autograd), `OpticalLinearReadout` (`.fit_optical(H, Y, backend=...)`).
- **Vision & Representation (3):** `QuantumConv1D`, `QuantumConv2D`, `QuantumAutoencoder` (Romero trash-register compression).
- **Sequence & Coherent Memory (3):** `QuantumMemoryCell`, `QuantumLSTM`, `QuantumGRU`.
- **Attention & Transformers (2):** `QuantumAttention` (`mode="bell_overlap" | "fidelity"`), `QuantumTransformerBlock`.
- **Graph & PEFT Adapters (2):** `QuantumGraphConv`, `QuantumLoRA(base_linear, *, rank_qubits=4, alpha=1.0, freeze_base=True)`.
- **Specialized QDL Losses (5):** `FidelityLoss`, `SwapOverlapLoss`, `KernelAlignmentLoss`, `PhysicsInformedPDELoss`, `MemoryDisturbanceLoss`.

### 7. Quantum Kernels (`qmemnet.kernels`)
- `FidelityKernel(feature_map=None, n_qubits=4, device=None, shots=None, use_bell_overlap=True, seed=0)`
- `ProjectedQuantumKernel(n_qubits=4, gamma=1.0, n_layers=1, device=None, *, feature_map=None, seed=0)` (Huang et al. 1-RDM projected kernel)
- `StabilizerKernel(n_qubits=16, depth=2, gamma=0.5, seed=0, device=None)` (pure-Clifford `k_eff=0` scalable up to 336Q)
- `kernel_target_alignment(K, y, centered=True)` and `project_psd_gram(K, eps=1e-9)`.

### 8. Quantum Information & Trainability Diagnostics (`qmemnet.qinfo`)
- `state_fidelity(state_a, state_b)` (exact pure overlap and mixed Uhlmann fidelity), `trace_distance(rho, sigma)`, `von_neumann_entropy(rho, base=2.0)`, `purity(rho)`, `meyer_wallach_entanglement(state)`.
- `expressibility_kl(circuit_fn, n_qubits, n_params, n_samples=200, n_bins=30, seed=0)` (Sim et al. Haar KL divergence).
- `barren_plateau_variance(circuit_fn, n_qubits_list, param_shape_fn, n_samples=24, seed=0)` (exponential gradient decay audit).

### 9. High-Level Scikit-Learn Quantum AI Models (`qmemnet.ai`)
- `QuantumClassifier(n_qubits=4, memory_qubits=1, n_features=12, ridge_alpha=0.01, use_stabilizer_cortex=True, use_qubo_selection=True, use_optical_linear=True, backend=None, shots=64, random_state=0)`
- `QuantumRegressor(...)` (same Tri-Modal architecture for continuous targets)
- `QBoostClassifier(n_weak_learners=32, lam_reg=0.05, solver="qubo"|"ising", backend=None, shots=20, max_depth=2, random_state=0)`
- `QuantumKernelSVM(kernel="fidelity"|"projected"|"stabilizer", n_qubits=4, C=1.0, gamma=1.0, device=None, shots=None, random_state=0)`
- `QuantumSequenceModel(memory_qubits=1, input_qubits=1, hidden_features=8, ridge_alpha=0.01, use_entanglement_breaking=False, eb_axis="Z", noise_p=0.0, backend=None, shots=64, random_state=0)`

### 10. Circuit Visualization, Process Convergence & Resource Telemetry (`qmemnet.viz`)
- `draw(qnode_or_tape, *, show_params=True, decimals=2)` — crisp ASCII circuit renderer.
- `draw_mpl(qnode_or_tape, *, style="nature", figsize=None, save_path=None)` — publication-grade 100% pure-vector Matplotlib renderer (Type-42 fonts, zero raster images).
- `specs(qnode_or_tape)` — returns wire count, gate counts, depth, trainable parameter count, effective `ZZ` cuts, and predicted Planck 2 execution mode.
- **Process & Statistical Visualization (`qmemnet.viz.process_viz`, lazy `matplotlib` import):** `OKABE_ITO_PALETTE`, `apply_publication_style`, `plot_training_convergence`, `plot_process_convergence_2layer`, `plot_paired_ecdf`, `plot_ablation_paired_shifts`, `plot_pareto_frontier`.

### 11. Ojanvu Planck 2 SDK & Qiskit Runtime V2 Bridge (`qmemnet.ojanvu`)
- **Qiskit-IBM-Runtime Drop-In:** `OjanvuRuntimeService`, `Session`, `Batch` (with automatic 336Q spatial multiplexing), `Planck2PassManager`, `generate_planck2_pass_manager`, `BellFrameEstimatorV2`, `RuntimeSamplerV2`.
- **Qiskit `BackendV2` & Primitives V2:** `OjanvuProvider`, `OjanvuBackend`, `RecordedReplayBackend`, `OjanvuQiskitBackendV2`, `OjanvuSamplerV2`, `OjanvuEstimatorV2`, `OjanvuJob`, `OjanvuResult`, `OjanvuCircuitExperimentResult`, `OjanvuPrimitiveResult`, `OjanvuSamplerPubResult`, `OjanvuEstimatorPubResult`.
- **Optical Result & Transport Types:** `OjanvuQUBOResult`, `OjanvuIsingResult`, `OjanvuLinearRawResult`, `OjanvuHamiltonianResult`, `OjanvuHTTPTransport`, `OjanvuAPIError`, `DEFAULT_OJANVU_BASE_URL`, `canonical_sha256`, `redact_secret`.

### 12. Coherent Optical Solvers (`qmemnet.solvers`)
- `OpticalQUBOSelector(n_select=6, ...)` -> `QUBOSelectionResult`
- `OpticalIsingSolver(shots=20, annealing_steps=30, ...)` -> `OpticalIsingSolverResult`
- `OpticalIterativeRefinementSolver(max_rounds=3, tol=1e-8, iters_per_round=15, subspace_acceleration=True, equilibrate=True)` -> `OpticalIterativeRefinementResult` (alias `OpticalLinearRefinementResult`)
- `BlockOpticalLinearSolver(block_size=26, max_sweeps=8, max_inner_rounds=2, iters_per_round=5, tol=1e-6, symmetric_sweep=True, relaxation=1.0)` -> `BlockOpticalLinearResult` *(for live Planck 2 `D > 26`, set `block_size=13, iters_per_round=3`; see `OJANVU_QISKIT_GUIDE.md`)*.

### 13. Mathematical Quantum-Memory Core (`qmemnet.core`)
- **States:** `validate_density`, `pure_state`, `bloch_qubit`, `purified_bloch_state_spec`, `maximally_mixed`, `random_density`, `partial_trace`, `num_qubits_from_dim`, `StatePrepSpec`.
- **CPTP Memory Encoders:** `MemoryEncoder`, `IdentityEncoder`, `KeepQubitsEncoder`, `ZZFusedBrickworkEncoder`, `UnitaryMemoryEncoder`, `DepolarizingMemoryEncoder`.
- **Observables & QWC:** `Observable`, `ObservableDictionary`, `pauli_string`, `pauli_sum`, `swap_operator`, `swap_pauli_terms`, `bell_swap_observable`, `paired_bell_swap_observable`, `qwc_compatible`, `group_qwc_pauli_terms`.
- **Neurons & Shot Accounting:** `QuantumMemoryNeuron`, `SharedQuantumMemoryNetwork`, `ShotEstimate`, `ResourceLedger`, `ShotBudgetGuard`, `ShotBudgetExceededError`.

### 14. Scientific Falsification Controls (`qmemnet.controls`)
- `DequantizedClassicalSurrogate(model_or_feature_map, ridge_alpha=0.01, random_state=0)` — exact noiseless float64 classical surrogate with `.compare_against(quantum_model, X_test, y_test)` (95% paired bootstrap CI & explicit falsification verdict).
- `EntanglementBreakingControl`, `ClassicalShadowControl`, `ClassicalRecordProductControl`, `CubicDegreeNegativeControl` (`CubicDegreeAuditResult`).

### 15. Circuit IR & Static Cut Compiler (`qmemnet.circuits`)
- `QuantumCircuitIR(num_qubits, gates=(), *, name="qmemnet_circuit")` (OpenQASM 2.0 & Qiskit bidirectional conversion + exact simulator)
- `count_effective_zz_cuts(circuit)` -> `CutAnalysis`
- `Planck2CutCompiler(max_cuts=5, allow_bloch_fallback=False)` (`CutBudgetExceededError`)
- `safe_eval_angle(expr)`.

### 16. High-Level Quantum-Memory Task Factories (`qmemnet.tasks`)
- **Family A (Direct Two-Copy State Estimation):** `estimate_purity`, `estimate_overlap`, `estimate_subsystem_purity`, `estimate_renyi2_entropy`, `estimate_witness`, `estimate_observable_family`.
- **Family B (Tri-Modal Shared-Memory QML):** `regress_state_property`, `classify_states`, `multitask_states`.
- **Family C (Classical-to-Quantum Adapters):** `classify_classical`, `regress_classical`, `quantum_kernel`, `ClassicalAngleEmbedding`, plus `BaseTaskModel` and concrete task classes.

### 17. Native Quantum-to-Quantum Deep Learning (`qmemnet.native`, 0 `nn.Linear` Weights, Pure NumPy/SciPy)
- **State Passing & Containers:** `QuantumStateTensor`, `coerce_state_tensor`, `NativeQuantumLayer`, `QuantumCircuitSequential`, `QuantumChannelSequential`.
- **Pure-Quantum Architectures (14 layers/models):** `QuantumConvLayer`, `QuantumPoolLayer`, `NativeQCNN`, `DissipativeQNNLayer`, `DissipativeQNN`, `PureQuantumMemoryStack`, `PureQuantumSwapAttention`, `QuantumBornMachine`, `PureQuantumStateAutoencoder`, `QuantumBoltzmannMachine`, `QuantumDiffusionModel`, `QuantumEquivariantLayer` (`Z2`/`SU2`/`permutation`), `QuantumReservoirComputer`, `TensorNetworkNativeLayer` (`mps`/`ttn`/`mera`).
- **Native Losses (5):** `PureStateFidelityLoss`, `TraceDistanceLoss`, `BuresDistanceLoss`, `QuantumRelativeEntropyLoss`, `MMDLoss`.
- **Training & Preflight:** `NativeQuantumTrainer`, `preflight_low_shot_audit`, `LowShotPreflightReport`.

### 18. Foundational Quantum Algorithms Suite (`qmemnet.algorithms` — 17 Algorithms)
- **Variational & Linear Algebra (6):** `VQE` (`VQEResult`), `ExcitedStateVQD` (`VQDResult`), `QAOA` (`QAOAResult`), `RecursiveQAOA` / `RQAOA` (`RQAOAResult`), `QITE` (`QITEResult`), `VQLS` (`VQLSResult`), plus helpers `maxcut_qubo`, `maxcut_hamiltonian`, `qubo_to_hamiltonian`.
- **Spectral, Signal Processing, Amplitude Estimation & Search (7):** `VariationalQuantumSVD` / `VQSVD` (`VQSVDResult`), `QuantumSignalProcessing` / `QSP` (`QSPResult`), `QSVT` (`QSVTResult`), `QuantumPhaseEstimation` / `QPE` (`QPEResult`), `IterativeQAE` / `IQAE` / `QuantumAmplitudeEstimation` (`IQAEResult`), `GroverSearch` (`GroverResult`), `QuantumWalk` (`QuantumWalkResult`).
- **Factoring, Order Finding, Syndrome Decoding & Lattice SVP (4):** `QUBOFactorizer` (`QUBOFactorizationResult`), `QuantumOrderFinder` (`OrderFindingResult`), `QuantumSyndromeDecoder` (`SyndromeDecodingResult`), `QuantumLatticeSVPSolver` (`LatticeSVPResult`), plus exact `lll_reduce`.

### 19. Six Research-Grade Domain Application Verticals (`qmemnet.apps` — 18 `DomainApplication` Classes)
- **Cybersecurity (`cyber`):** `QuantumZeroDayDetector`, `QuantumGraphMotifSelector`, `CyberCryptoBenchmark`, plus `QuantumEntropySpectralEncoder`.
- **Chemistry & Bio (`chemistry`):** `MolecularVQESolver`, `LatticeProteinFolderQUBO`, plus `JordanWignerMapper`, `BravyiKitaevMapper`, `molecular_hamiltonian`, `fock_space_hamiltonian_matrix`.
- **Physics & Metrology (`physics`):** `QuantumPhaseRecognizer`, `QuantumPDESolver`, `QuantumMetrologyProbe`, plus `SpinChainHamiltonian`, `spin_chain_hamiltonian`.
- **Optimization (`optimization`):** `MaxCutSolver`, `TSPSolver`, `GraphColoringSolver`, `JobShopScheduler`.
- **Quantitative Finance (`finance`):** `PortfolioQUBOSolver`, `QuantumOptionPricer`, `QuantumVaREstimator`, plus `black_scholes_price`.
- **Bio, Vision & NLP (`bio_vision_nlp`):** `MedicalImageQCNN`, `MolecularGraphClassifier`, `QuantumLoRAFineTuner`.

### 20. Extensible Plugin Hub & Benchmark Harness (`qmemnet.hub`)
- **Base Contract & Auditing:** `DomainApplication`, `BenchmarkHarness` (tamper-evident SHA-256 JSON reports + `.verify_report_integrity()`), `LowShotWorkflowAudit`.
- **Universal Registries:** `register_app`, `get_app`, `list_apps`, `register_algorithm`, `get_algorithm`, `list_algorithms`, `register_native_layer`, `get_native_layer`, `list_native_layers`.
- **Re-exported Standardized Suite:** `StandardizedBenchmarkSuite`, `SplitLeakageGuard`, `SplitLeakageError`, `CostAccountant`, `SixTermCostRecord`, `BaselineEntry`, `STANDARD_BASELINE_ROLES`.

### 21. Standardized Scientific Benchmark Suite (`qmemnet.benchmark_suite`)
- **6-Baseline Harness & Leakage Guards:** `STANDARD_BASELINE_ROLES`, `BaselineEntry`, `SplitLeakageGuard` (`check_disjoint_ids`, `check_disjoint_arrays`), `SplitLeakageError`, `StandardizedBenchmarkSuite` (`evaluate`, `run_app_with_controls`, `verify_report_sha256`, `export_report`).
- **Statistical Engine:** `WilsonInterval`, `PairedComparisonResult`, `wilson_confidence_interval`, `paired_bootstrap_ci`, `paired_statistical_comparison`, `holm_bonferroni_adjust`, `cumulative_running_convergence`.
- **Six-Term Cost Accounting:** `SixTermCostRecord`, `compute_six_term_cost`, `CostAccountant` (`record`, `from_resource_ledger`, `summarize`, `compare`, `export_json`).
