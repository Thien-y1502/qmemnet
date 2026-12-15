# Quantum Deep Learning Guide (`qmemnet.torch`, `qmemnet.gradients`, `qmemnet.optim`)

`QMemNet v2.0` provides a complete PyTorch-native Quantum Deep Learning stack designed for **end-to-end differentiability**, **2nd-order physics-informed PDE autograd**, **Planck 2 cut-budget compliance ($k_{\mathrm{eff}} \le 5$)**, and **seamless Sim-to-QPU deployment**.

Install the PyTorch extra:

```bash
pip install "qmemnet[torch]"
```

---

## 1. The 15 PyTorch Quantum `nn.Module` Architectures (`qmemnet.torch`)

Every quantum module in `qmemnet.torch` inherits from `torch.nn.Module`, supports arbitrary leading batch dimensions, defaults to cut-aware `zz_brickwork` ansatzes (`<= 4` effective `ZZ` cuts on 4 qubits), runs vectorized pure-PyTorch `complex128` backpropagation on `default.statevector`, and implements **`.set_device(new_device)`** for one-line Sim-to-QPU hot-swapping.

### A. Generic QNode Bridge & Core Layers (5)

| Module | Input $\to$ Output Shape | Key Mechanism & Highlights |
|---|---|---|
| **`TorchLayer`** | `(B, D_in)` $\to$ `(B, D_out)` | Wraps any `@qmn.qnode(..., interface="torch")` with trainable `weight_shapes`, custom `init_method`, and PyTorch autograd. |
| **`QuantumLinear`** | `(..., in_features)` $\to$ `(..., out_features)` | Data-reuploading + entangling quantum dense layer (`zz_brickwork`, `strongly_entangling`, or `hardware_efficient`) with optional learned input/output projections. |
| **`QuantumResidualBlock`** | `(..., dim)` $\to$ `(..., dim)` | Pre-LayerNorm residual skip block $y = x + \alpha \odot \text{QuantumLinear}(\text{LN}(x))$ with small learnable gate $\alpha$ (`init_scale=0.1`) to stabilize deep stacks against barren plateaus. |
| **`QuantumBilinearLayer`** | `(..., in_features)` $\to$ `(..., out_features)` | Bilinear-Quantum interaction $y = W_{\text{out}}(\phi_Q(x) \odot (Vx + c)) + b$. Defaults to `diff_method="backprop"` so `torch.autograd.grad(..., create_graph=True)` yields exact $\partial u/\partial x$ and $\partial^2 u/\partial x^2$ for PI-QNN PDEs! |
| **`OpticalLinearReadout`** | `(..., in_features)` $\to$ `(..., out_features)` | Standard differentiable `nn.Linear` during SGD/AdamW **plus** closed-form `.fit_optical(H, Y, backend=...)` solving $(H^\top H + \alpha I)W = H^\top Y$ via Planck 2's optical linear solvers. |

### B. Vision & Representation Modules (3)

| Module | Input $\to$ Output Shape | Key Mechanism & Highlights |
|---|---|---|
| **`QuantumConv1D`** | `(B, C_in, L)` $\to$ `(B, C_out, L_out)` | Sliding-window 1D quanvolutional kernel for signals, audio, and time-series. |
| **`QuantumConv2D`** | `(B, C_in, H, W)` $\to$ `(B, C_out, H_out, W_out)` | Sliding-patch 2D quanvolutional layer (`kernel_size`, `stride`, `padding`) sharing a single cut-optimal quantum kernel across spatial patches. |
| **`QuantumAutoencoder`** | `(..., in_qubits)` $\to$ `(latent, trash_loss)` | Romero-style Quantum Autoencoder compressing `in_qubits` into `latent_qubits` and returning both latent Pauli-$Z$ features and exact trash-register infidelity $1 - \langle 0\cdots 0 | \rho_{\text{trash}} | 0\cdots 0\rangle$. |

### C. Sequence & Coherent Quantum Memory Modules (3)

| Module | Input $\to$ Output Shape | Key Mechanism & Highlights |
|---|---|---|
| **`QuantumMemoryCell`** | `(B, T, input_dim)` $\to$ `(B, T, ...)` | Recurrent two-copy coherent quantum-memory cell keeping `memory_qubits` coherent across time steps while feeding `input_qubits` at each step. |
| **`QuantumLSTM`** | `(B, T, input_dim)` $\to$ `(out, (h_n, c_n))` | Variational quantum-gated LSTM replacing classical gate transformations with parameterized quantum circuits. |
| **`QuantumGRU`** | `(B, T, input_dim)` $\to$ `(out, h_n)` | Parameter-efficient quantum-gated GRU for sequential forecasting and control. |

### D. Attention & Transformer Architectures (2)

| Module | Input $\to$ Output Shape | Key Mechanism & Highlights |
|---|---|---|
| **`QuantumAttention`** | `(B, L, embed_dim)` $\to$ `(B, L, embed_dim)` | Multi-head self- and cross-attention whose attention logits come from quantum state overlaps $|\langle \psi(q_i) | \psi(k_j)\rangle|^2$ via 1-cut Destructive-Bell (`mode="bell_overlap"`) or Loschmidt echo (`mode="fidelity"`). |
| **`QuantumTransformerBlock`** | `(B, L, embed_dim)` $\to$ `(B, L, embed_dim)` | Pre-LayerNorm `QuantumAttention` + residual FFN block ready to stack into Quantum Vision Transformers or sequence encoders. |

### E. Graph & Parameter-Efficient Fine-Tuning (PEFT) Modules (2)

| Module | Input $\to$ Output Shape | Key Mechanism & Highlights |
|---|---|---|
| **`QuantumGraphConv`** | `((N, F), (N, N))` or batched $\to$ `(..., N, out_features)` | Kipf–Welling symmetric normalized neighborhood aggregation $\tilde{D}^{-1/2}(A+I)\tilde{D}^{-1/2}H$ passed through a trainable quantum message-passing layer. |
| **`QuantumLoRA`** | `(..., in_features)` $\to$ `(..., out_features)` | Freezes a pretrained classical `nn.Linear` (`freeze_base=True`) and injects a tiny trainable quantum residual branch $y = W_{\text{base}}x + \frac{\alpha}{r} B(\text{QuantumLinear}(Ax))$. Verified on a `128×64` classifier adapting from `0% -> 100%` by training only **`4.5%`** (`389 / 8,645`) of parameters! |

---

## 2. Specialized Quantum Deep Learning Losses (`qmemnet.torch`)

1. **`FidelityLoss(reduction="mean", normalize=False)`**: Differentiable state infidelity $1 - |\langle\psi|\phi\rangle|^2$ for pure statevectors or exact Uhlmann infidelity $1 - (\operatorname{Tr}\sqrt{\sqrt{\rho}\sigma\sqrt{\rho}})^2$ for density matrices.
2. **`SwapOverlapLoss(target_overlap=1.0)`**: Direct loss on two-copy Destructive-Bell / SWAP overlaps.
3. **`KernelAlignmentLoss(centered=True)`**: Negative centered Kernel Target Alignment $-\operatorname{KTA}(K, y)$ for training quantum feature maps end-to-end.
4. **`PhysicsInformedPDELoss(pde_residual_fn=None, bc_weight=1.0, ic_weight=1.0)`**: Computes exact 1st- and 2nd-order spatial/temporal derivatives (`grad_1st`, `grad_2nd`) with `create_graph=True` and combines PDE interior residuals with boundary (`x_bc, u_bc`) and initial (`x_ic, u_ic`) conditions.
5. **`MemoryDisturbanceLoss(reduction="mean")`**: Penalizes undesired Hilbert–Schmidt / infidelity / trajectory drift on closed or distractor memory steps.

---

## 3. All 6 Quantum Differentiation Engines (`qmemnet.gradients`)

Pass `diff_method="..."` to `@qmn.qnode` or any `qmemnet.torch` layer (default `"auto"` selects the fastest exact engine supported by the active device):

| `diff_method` | Function | Complexity / Shots | Hardware Ready? | Best Use Case |
|---|---|---|---|---|
| **`"backprop"`** | `backprop_diff` / `torch_statevector_execute` | 1 forward + 1 backward pass | Sim (`default.statevector`) | Fastest training & **exact 2nd-order `create_graph=True` PDE autograd** (`QuantumBilinearLayer`, `PhysicsInformedPDELoss`). |
| **`"adjoint"`** | `adjoint_diff` | $O(P)$ gate ops, $O(1)$ memory | Sim (`default.statevector`) | Large-parameter exact statevector Jacobians without storing full autograd tape intermediates. |
| **`"parameter-shift"`** | `parameter_shift_diff` | $2P$ circuit evals (4-shift for order=2) | Sim & QPU | Unbiased hardware-exact gradients on small parameter counts. |
| **`"cut-packed-ps"`** | `cut_packed_parameter_shift` | Packs shifted circuits up to `336` wires & $\sum k_{\mathrm{eff}} \le 5$ | **Planck 2 QPU** & Replay | Unbiased hardware gradients with automatic multi-circuit spatial packing. |
| **`"spsa"`** | `spsa_diff` | **2 evals / step** (independent of $P$!) | **Planck 2 QPU** & Replay | Live QPU fine-tuning (`11.0×` verified shot reduction vs parameter-shift in Suite S4!). |
| **`"qng"`** | `qng_metric_tensor` | Block-diagonal Fubini–Study metric $G(\theta)$ | Sim & QPU | Natural-gradient VQE / QNN optimization via `QNGOptimizer`. |

---

## 4. Quantum Optimizers & Two-Stage `SimToQPUTrainer` (`qmemnet.optim`)

Training a multi-layer quantum neural network from scratch directly on a cloud QPU wastes hundreds of thousands of shots (e.g., `~991,232` parameter-shift shots on UCI Digits in Suite S4). `QMemNet v2.0` solves this with **5 optimizers** and **`SimToQPUTrainer`**:

- **`QNGOptimizer`**: Quantum Natural Gradient step $\theta_{t+1} = \theta_t - \eta (G(\theta_t) + \lambda I)^{-1} \nabla \mathcal{L}(\theta_t)$.
- **`RotosolveOptimizer`**: Closed-form coordinate-wise trigonometric minimization (zero learning-rate tuning for single-generator rotations).
- **`ShotAdaptiveAdam`**: Dynamically allocates QPU shot budgets per step (`min_shots` to `max_shots`) inversely proportional to gradient signal-to-noise ratio.
- **`BatchedSPSAOptimizer`**: Two-point Simultaneous Perturbation Stochastic Approximation with optional monotone blocking and gradient-norm clipping.
- **`PyTorchOptimizerBridge`**: Wraps `AdamW` + `CosineAnnealingLR` + gradient clipping + automatic quantum device shot logging.

### Two-Stage `SimToQPUTrainer` Workflow

```python
import torch
import torch.nn as nn
import qmemnet as qmn
from qmemnet.optim import SimToQPUTrainer

model = nn.Sequential(
    qmn.torch.QuantumLinear(4, 4, n_qubits=4, n_layers=1),
    qmn.torch.OpticalLinearReadout(4, 2, ridge_alpha=1e-2, max_rounds=3, iters_per_round=3),
)

sim_dev = qmn.device("default.statevector", wires=4)
qpu_dev = qmn.device("ojanvu.replay", wires=4, shots=64)  # switch to "ojanvu.planck2" for live QPU

trainer = SimToQPUTrainer(
    model,
    sim_device=sim_dev,
    qpu_device=qpu_dev,
    loss_fn=nn.CrossEntropyLoss(),
    lr=0.05,
    qpu_lr=0.03,
)

# Stage 1: Fast PyTorch AdamW pretraining on sim_device (0 QPU shots)
# Stage 2: Automatic .set_device(qpu_device) -> BatchedSPSA fine-tuning -> OpticalLinearReadout.fit_optical()
result = trainer.fit(
    X_train, y_train,
    X_val=X_val, y_val=y_val,
    sim_epochs=15,
    qpu_steps=3,
    refresh_optical_readout=True,
)
print("Best sim val loss:", result.best_sim_val_loss)
print("Final QPU loss:", result.final_qpu_loss, "| Total QPU shots:", result.total_qpu_shots)
print("Optical readout refreshed:", result.optical_refreshed)
```
