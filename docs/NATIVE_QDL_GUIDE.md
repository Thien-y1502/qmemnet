# Native Quantum-to-Quantum Deep Learning & 64-Qubit MPS Guide (`qmemnet.native`, `default.mps`)

`QMemNet v3.0` introduces **`qmemnet.native`**, a **100% pure-quantum deep learning stack with zero classical `nn.Linear` weights** and **zero hard dependency on PyTorch** (runs directly on `numpy` + `scipy`, with optional PyTorch tensor conversion). Unlike classical-heavy hybrid models that collapse quantum states to classical feature vectors between every layer, `qmemnet.native` passes **coherent quantum states (`QuantumStateTensor`) directly from layer to layer** — either along one unbroken coherent `CircuitTape` (`QuantumCircuitSequential`) or through exact Stinespring CPTP quantum channels (`QuantumChannelSequential`).

Paired with **`default.mps`** (`MPSState`, `MPSDevice`), developers can design, verify, and pretrain non-Clifford quantum architectures up to **64 qubits on a single CPU in `0.303 s` and `0.537 MB`** before deploying low-shot evaluations to Ojanvu `Planck 2` (`HYBRID_CIRCUIT_CUTTING`).

---

## 1. Core State Representation & Coherent Containers

### `QuantumStateTensor` (`coerce_state_tensor`)
`QuantumStateTensor` is the canonical Hilbert-space state object flowing between native quantum layers. It carries a validated pure statevector $|\psi\rangle$, density matrix $\rho$, or symbolic `StatePrepSpec`, enforcing trace normalization, Hermiticity, and positive semi-definiteness (`validate_now=True`).

- **Factory constructors & coercion:** `QuantumStateTensor.from_statevector(psi)`, `QuantumStateTensor.from_density(rho)`, `QuantumStateTensor.from_prep_spec(spec)`, `QuantumStateTensor.zero_state(n_qubits)`, `coerce_state_tensor(obj)`.
- **Quantum operations & diagnostics:** `.evolve_unitary(U)`, `.apply_kraus(kraus_ops)`, `.partial_trace(keep_wires)`, `.tensor(other)`, `.expectation(obs)`, `.fidelity(other)`, `.probabilities()`, `.purity()`, `.von_neumann_entropy()`, `.statevector()`, `.density_matrix()`, `.to_torch_statevector()`, `.to_torch_density()`.

### `QuantumCircuitSequential` & `QuantumChannelSequential`
- **`QuantumCircuitSequential(layers, *, measurement=None, device=None, apply_dag_fuse=True)`**: Composes arbitrary `NativeQuantumLayer` instances onto **one single coherent `CircuitTape`** with **zero inter-layer measurement collapse**. Automatically applies commutation-aware `dag_zz_fuse` and exposes `.build_tape()`, `.forward()`, `.draw()`, and `.specs()`.
- **`QuantumChannelSequential(layers, *, readout=None)`**: Evolves mixed states directly layer-to-layer $\rho_0 \to \rho_1 \to \dots \to \rho_L$ through exact CPTP Kraus / Stinespring maps, exposing `.forward_state()`, `.forward_trajectory()`, and `.to_stinespring_tape()`.

```python
import qmemnet as qmn
from qmemnet.native import (
    QuantumCircuitSequential,
    QuantumConvLayer,
    QuantumPoolLayer,
    QuantumStateTensor,
)

# Compose coherent Conv -> Pool -> Conv on ONE unbroken CircuitTape (0 intermediate collapse)
net = QuantumCircuitSequential(
    layers=[
        QuantumConvLayer(wires=[0, 1, 2, 3], ansatz="zz_brickwork", share_weights=True),
        QuantumPoolLayer(wires=[0, 1, 2, 3], mode="coherent_controlled"),
    ],
    measurement=qmn.expval(qmn.PauliZ(0)),
    device="default.statevector",
)
params = net.init_params(seed=42)
psi_in = QuantumStateTensor.zero_state(4)
print("Coherent <Z_0>:", f"{float(net.forward(psi_in, params)):.6f}")
print("Tape specs:", net.specs(psi_in, params))
```

---

## 2. Pure-Quantum Deep Learning Architectures (`0` `nn.Linear` Weights)

Every architecture below is auto-registered in `qmemnet.hub` (`qmn.list_native_layers()`) and strictly enforces **`classical_linear_params == 0`**:

### A. Hierarchical Quantum Convolutional Networks (`NativeQCNN`)
- **`QuantumConvLayer(wires, *, ansatz="zz_brickwork", share_weights=True, include_odd=True)`**: Translationally invariant 2-qubit brickwork quantum convolution across even and odd wire pairs.
- **`QuantumPoolLayer(wires, *, mode="coherent_controlled", share_weights=True)`**: Compresses $2m \to m$ active wires via coherent controlled-unitary pooling without collapsing entanglement mid-network.
- **`NativeQCNN(n_qubits, *, conv_ansatz="zz_brickwork", pool_mode="coherent_controlled", share_weights=True, device=None, include_odd_conv=True, apply_dag_fuse=True)`**: Implements Cong–Choi–Lukin (*Nature Physics* 2019) hierarchical quantum phase recognition with built-in **`.measure_and_reencode_ablation(...)`** to test coherent pooling against destructive Theorem-4 classical bottlenecks!
  - **Suite S7a Verified Benchmark (`4Q -> 2Q -> 1Q`, `38` quantum params, `0` linear params):** Achieves **`95.00%`** exact accuracy on `N = 20` Cluster-Ising ground states vs **`50.00%`** for `MeasureAndReencode_Ablation` (paired 95% CI `[+0.20, +0.70]`, Cohen's $d_z = 0.744$, Holm $p = 0.0266$), and **`75.00%`** (`6/8`, MAE `0.1479`) live on Ojanvu `Planck 2` (`8/8` `HYBRID_CIRCUIT_CUTTING` at `24` shots/state, $k_{\mathrm{eff}} = 4$).

### B. Deep Dissipative Quantum Neural Networks (`DissipativeQNN`)
- **`DissipativeQNNLayer(in_qubits, out_qubits, *, ansatz="zz_brickwork", n_blocks=3)`** & **`DissipativeQNN(layer_widths, *, ansatz="zz_brickwork", n_blocks=3)`**: Implements Beer et al. (*Nature Communications* 2020) exact CPTP Stinespring layers $\rho_{\text{out}} = \operatorname{Tr}_{\text{in}}[U_\theta (\rho_{\text{in}} \otimes |0\rangle\langle 0|^{\otimes m_{\text{out}}}) U_\theta^\dagger]$ with exact adjoint-channel quantum backpropagation (`.fidelity_gradient()`, `.train_unitary_learning()`, `.to_stinespring_tape()`).
  - **Suite S7b Verified Benchmark (`[1, 2, 1]`, `42` quantum params):** Reaches `0.9179` training fidelity and `0.6571` unseen Haar-random unitary test fidelity (`N = 12`).

### C. Coherent Quantum Memory & Hilbert-Space Attention
- **`PureQuantumMemoryStack(input_qubits, memory_qubits, *, n_layers=1, encoder="zz_brickwork", entanglement_breaking_axis=None)`**: 100% quantum-to-quantum recurrent memory stack updating a persistent quantum memory register across time steps, with exact `.bell_overlap_and_gradient(...)` and optional `entanglement_breaking_axis="Z"|"X"|"Y"` for Theorem-4 ablations.
  - **Suite S7b Verified Benchmark (`N = 32` test sequences):** Coherent MSE **`0.043459`** outperforms best Entanglement-Breaking ablation `EB-Z` (`0.136407`) by **`3.14×`** (Cohen's $d_z = -1.299$, Wilcoxon $W = 0.0$, Holm $p = 2.79 \times 10^{-9}$), `EB-X` (`0.175720`), and `EB-Y` (`0.229967`).
- **`PureQuantumSwapAttention(n_qubits_per_token=1, n_tokens=3, *, temperature=0.5, ansatz="zz_brickwork")`**: Pure Hilbert-space attention computing query-key weights via two-copy Destructive-Bell state overlaps $|\langle\psi_i|\psi_j\rangle|^2$ and mixing value states coherently (zero classical $W_Q, W_K, W_V$ matrices).

### D. Pure-Quantum Generative & Representation Models
- **`QuantumBornMachine(n_qubits, *, n_layers=2, ansatz="zz_brickwork", device=None, apply_dag_fuse=True)`**: Generative Quantum Circuit Born Machine (QCBM) modeling discrete distributions $p_\theta(x) = |\langle x|\psi(\theta)\rangle|^2$ with exact `.mmd_gradient(...)` and `.sample(...)`.
  - **Suite S7a Verified Live Benchmark (`4Q` Bars-and-Stripes `2×2`, `15` quantum params, `40` shots, $k_{\mathrm{eff}} = 3$):** Live Planck 2 `MMDLoss` drops **`3.51×`** from `0.067032` (`oj_job_41110a3cc1f9419d`) to **`0.019121`** (`oj_job_fec690ea68aa427b`), raising live $1 - \mathrm{TVD}$ from `0.375` to **`0.525`** (`+0.150`).
- **`PureQuantumStateAutoencoder(in_qubits, latent_qubits, *, n_layers=2, ansatz="zz_brickwork", device=None, apply_dag_fuse=True)`**: Exact unitary Romero-style autoencoder compressing `in_qubits` into `latent_qubits` by disentangling trash qubits to $|0\rangle^{\otimes t}$, exposing `.encode()`, `.decode()`, `.reconstruct()`, `.trash_fidelity()`, `.anomaly_score()`, and `.loss_and_gradient()`. Powers `QuantumZeroDayDetector` (Suite S7c live Planck 2 `ROC-AUC = 1.0000`, `PR-AUC = 1.0000`, MAE `0.0429`).
- **`QuantumBoltzmannMachine(n_qubits, *, edges=None, transverse_field=True)`**: Exact thermal Gibbs state model $\rho_\theta = \exp(-H_\theta)/\operatorname{Tr}[\exp(-H_\theta)]$ with exact analytic `.relative_entropy_gradient()` and `.kl_gradient()`.
  - **Suite S7b Verified Benchmark (`3Q`, `9` params):** Relative entropy drops from `1.5952` to **`0.002287`** (`final_gibbs_fidelity = 0.998988` in `0.074 s`).
- **`QuantumDiffusionModel(n_qubits, *, n_steps=4, noise_schedule=None, n_layers=2)`**: Forward CPTP depolarizing diffusion and learned pure-quantum reverse denoising chain (`.forward_diffuse()`, `.denoise_step()`, `.reverse_denoise()`, `.generate()`, `.loss_and_gradient()`).
  - **Suite S7b Verified Benchmark (`2Q`, `38` params):** Recovers Bell-state fidelity from `0.4300` diffused noise to **`0.618031`** (`+0.1880` fidelity gain).

### E. Symmetry-Equivariant, Reservoir & Tensor-Network Native Layers
- **`QuantumEquivariantLayer(wires, *, symmetry="Z2", n_layers=1)`**: Exact symmetry-preserving unitaries for **`Z2`**, **`SU2`** (Heisenberg exchange), and **`permutation`** ($S_n$) groups, with built-in `.verify_equivariance(params)` computing $\max_g \|[U(\theta), S_g]\|_F$.
  - **Suite S7b Verified Benchmark (`4Q`):** Max commutator Frobenius errors **`0.0`** (`Z2`), **`1.82×10⁻¹⁵`** (`SU2`), and **`2.43×10⁻¹⁵`** (`permutation`) — all `< 10⁻¹²`!
- **`QuantumReservoirComputer(n_qubits, *, evolution_time=1.0, n_steps=4, seed=0, device=None)`**: Fujii–Nakajima (*Phys. Rev. Appl.* 2017) fixed disordered Hamiltonian reservoir requiring **zero quantum circuit backpropagation** (`.extract_features()`, `.fit_readout()`, `.predict()`).
- **`TensorNetworkNativeLayer(wires, *, architecture="mps", n_layers=1)`**: Hardware-ready circuit layers implementing stair-step **`mps`**, hierarchical **`ttn`** (Tree Tensor Network), and **`mera`** (Multi-scale Entanglement Renormalization Ansatz) topologies with `.topology_summary()`.

---

## 3. Five Quantum-Native Losses (`qmemnet.native`)

| Loss Class | Exact Mathematical Definition | Key Features |
|---|---|---|
| **`PureStateFidelityLoss(eps=1e-12)`** | $1 - F(\rho, \sigma)$ ($1 - |\langle\psi|\phi\rangle|^2$ for pure states, Uhlmann fidelity for mixed) | Bounded in $[0, 1]$, differentiable on pure & mixed `QuantumStateTensor`. |
| **`TraceDistanceLoss(eps=1e-12)`** | $D_{\text{tr}}(\rho, \sigma) = \frac{1}{2}\|\rho - \sigma\|_1$ | Exact operational state-distinguishability loss via Hermitian eigendecomposition. |
| **`BuresDistanceLoss(squared=False, eps=1e-12)`** | $D_B(\rho, \sigma) = \sqrt{2(1 - \sqrt{F(\rho, \sigma)})}$ | Riemannian metric inducing the quantum Fisher information metric. |
| **`QuantumRelativeEntropyLoss(base=e, eps=1e-12)`** | $S(\rho\|\sigma) = \operatorname{Tr}[\rho(\log\rho - \log\sigma)]$ | Exact Umegaki divergence for `QuantumBoltzmannMachine` & thermal learning. |
| **`MMDLoss(sigmas=(0.5, 1.0, 2.0, 4.0), metric="hamming")`** | $\mathbb{E}[k(x, x')] + \mathbb{E}[k(y, y')] - 2\mathbb{E}[k(x, y)]$ | Multi-scale Gaussian RBF kernel MMD with exact `.gradient_wrt_probs()` for `QuantumBornMachine`. |

---

## 4. Pure-NumPy `NativeQuantumTrainer` & Preflight Audit

`NativeQuantumTrainer` trains any `qmemnet.native` model using pure NumPy/SciPy (no PyTorch required), supporting `"adam_quantum"`, `"qng"`, `"rotosolve"`, and `"spsa"` optimizers with optional cosine learning-rate decay and gradient clipping:

```python
import numpy as np
from qmemnet.native import (
    MMDLoss,
    NativeQuantumTrainer,
    QuantumBornMachine,
    preflight_low_shot_audit,
)

# Train a 4Q QuantumBornMachine on the 2x2 Bars-and-Stripes distribution (0 nn.Linear params!)
qcbm = QuantumBornMachine(n_qubits=4, n_layers=1, ansatz="zz_brickwork")
bas_states = [0b0000, 0b0011, 0b1100, 0b1111, 0b0101, 0b1010]
target_probs = np.zeros(16, dtype=np.float64)
target_probs[bas_states] = 1.0 / len(bas_states)

# Zero-shot preflight check BEFORE spending any QPU budget
report = preflight_low_shot_audit(qcbm, shots_per_circuit=40)
print(f"Preflight: {report.predicted_planck2_mode} | cuts={report.effective_cuts} | linear_params={report.classical_linear_params}")

mmd = MMDLoss(sigmas=(0.5, 1.0, 2.0))
trainer = NativeQuantumTrainer(qcbm, optimizer="adam_quantum", lr=0.12, loss_fn=mmd, seed=7)
hist = trainer.fit(target_probs, steps=45)
print(f"MMD loss: {hist['loss_history'][0]:.4f} -> {hist['best_loss']:.4f}")
```

---

## 5. 64-Qubit Non-Clifford MPS Simulation & Low-Shot Local-to-QPU Workflow (`default.mps`)

`default.mps` (`MPSDevice` + `MPSState`) represents an $n$-qubit pure state as a chain of rank-3 `complex128` tensors $A^{[i]} \in \mathbb{C}^{\chi_{i-1} \times 2 \times \chi_i}$ maintained in **mixed-canonical form** with orthogonality center $c$:

- **Optimal SVD Truncation:** Adjacent 2-qubit gates bring the orthogonality center into $\{i, i+1\}$ before SVD, guaranteeing globally optimal truncation in Hilbert-space $\ell_2$ norm and tracking cumulative `total_truncation_error`.
- **Arbitrary-Range Routing:** Non-adjacent 2-qubit gates route automatically via adjacent SWAP chains, and 3-qubit gates (`Toffoli`/`CCX`, `CSWAP`) decompose cleanly.
- **Exact Transfer-Matrix Expectations & Bipartite Entropy:** `expval_pauli_word()` and `expval_hamiltonian()` contract strictly between $\min(w_{\min}, c)$ and $\max(w_{\max}, c)$ in $O(n\chi^3)$; `entanglement_entropy(cut_wire)` returns exact bipartite von Neumann entropy from a single site SVD.
- **Vectorized Ferris–Vidal Conditional Sampling:** `sample_bit_array(shots)` and `sample_bitstrings(shots)` right-canonicalize once to site `0` ($R_k = I$) and sample exact bitstrings left-to-right in $O(n\chi^3 + S n \chi^2)$ without ever materializing a $2^n$ statevector!

### Verified Suite S7b 64-Qubit Non-Clifford Scaling Benchmarks

| Circuit Family | Qubits | $\chi_{\max}$ | Gates | Wall Time | Max Bond $\chi$ | Truncation Error | MPS RAM | Dense SV RAM | Compression | 256-Shot Ferris–Vidal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ZZBrickwork_6L_NonClifford` | **64** | `16` | `1,146` | **`0.199 s`** | `16` | `1.872e-16` | **`0.427 MB`** | `2.95e+11 GB` | **`6.92×10¹⁴×`** | `0.032 s` |
| `ZZBrickwork_6L_NonClifford` | **64** | `32` | `1,146` | **`0.303 s`** | `22` | **`5.790e-19`** | **`0.537 MB`** | `2.95e+11 GB` | **`5.50×10¹⁴×`** | `0.043 s` |
| `NativeQCNN_Hierarchical` | **64** | `16` | `758` | **`0.276 s`** | `16` | `8.247e-04` | **`0.287 MB`** | `2.95e+11 GB` | **`1.03×10¹⁵×`** | `0.021 s` |
| `NativeQCNN_Hierarchical` | **64** | `32` | `758` | **`0.377 s`** | `32` | **`5.852e-06`** | **`0.578 MB`** | `2.95e+11 GB` | **`5.11×10¹⁴×`** | `0.021 s` |

### Recommended Low-Shot Local-to-QPU Workflow
1. **Stage 1 — Local Pretraining (`0` QPU Shots):** Develop and train on `default.statevector` ($n \le 14$), `default.mps` (non-Clifford area-law circuits up to `64+` qubits), or `default.clifford` (pure-Clifford up to `336+` qubits).
2. **Stage 2 — Zero-Shot Preflight Audit:** Run `preflight_low_shot_audit(model)` or `LowShotWorkflowAudit().audit(tape)` to verify `effective_cuts <= 4` on connected 4Q `Planck 2` circuits (or `<= 5` across disjoint blocks), confirm `0%` `NATIVE_BLOCH_FALLBACK` risk, and estimate exact shot spend.
3. **Stage 3 — Low-Shot Cloud Validation:** Hot-swap the device to `"ojanvu.replay"` (offline dry-run) and then `"ojanvu.planck2"` (`24`–`40` shots/circuit) to evaluate frozen optimal parameters directly on live optical hardware with SHA-256 receipts.
