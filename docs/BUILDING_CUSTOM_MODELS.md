# Building Custom Quantum Models with QMemNet v2.0

This cookbook walks through **3 production-ready developer recipes** covering custom PyTorch vision transformers, declarative `@qmn.qnode` layers with compiler transforms & vector rendering, and parameter-efficient `QuantumLoRA` / 2nd-order PDE solving paired with built-in classical falsification.

---

## Recipe 1: Hybrid Quantum Vision Transformer + Optical Readout + `SimToQPUTrainer`

Combine `QuantumConv2D`, `QuantumResidualBlock`, `QuantumTransformerBlock` (`mode="bell_overlap"`), and `OpticalLinearReadout` into a single `nn.Module`, pretrain in fast `complex128` simulation, and fine-tune on `ojanvu.replay` or live `ojanvu.planck2`:

```python
import torch
import torch.nn as nn
import qmemnet as qmn
from qmemnet.optim import SimToQPUTrainer

class QuantumVisionTransformer(nn.Module):
    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.qconv = qmn.torch.QuantumConv2D(
            in_channels=1,
            out_channels=4,
            kernel_size=2,
            stride=2,
            n_qubits=4,
            n_layers=1,
            ansatz="zz_brickwork",
        )
        self.qres = qmn.torch.QuantumResidualBlock(dim=4, n_qubits=4, n_layers=1, init_scale=0.1)
        self.qtfm = qmn.torch.QuantumTransformerBlock(
            embed_dim=4,
            num_heads=2,
            n_qubits=2,
            mode="bell_overlap",
        )
        self.head = qmn.torch.OpticalLinearReadout(
            in_features=4,
            out_features=num_classes,
            ridge_alpha=1e-2,
            max_rounds=3,
            iters_per_round=3,  # sub-budget [3,3,3] = 90 shots/head on Planck 2
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: (B, 1, 4, 4) -> patches: (B, 4, 2, 2) -> tokens: (B, 4, 4)
        tokens = self.qconv(img).flatten(2).transpose(1, 2)
        tokens = self.qtfm(self.qres(tokens))
        pooled = tokens.mean(dim=1)  # (B, 4)
        return self.head(pooled)

torch.manual_seed(0)
model = QuantumVisionTransformer(num_classes=3)
X = torch.randn(18, 1, 4, 4)
y = torch.tensor([0, 1, 2] * 6, dtype=torch.long)

# Stage 1: Exact simulator AdamW -> Stage 2: Replay / Planck 2 BatchedSPSA + Optical Readout Refresh
trainer = SimToQPUTrainer(
    model,
    sim_device=qmn.device("default.statevector", wires=4),
    qpu_device=qmn.device("ojanvu.replay", wires=4, shots=64),
    loss_fn=nn.CrossEntropyLoss(),
    lr=0.04,
    qpu_lr=0.02,
)
res = trainer.fit(X[:12], y[:12], X_val=X[12:], y_val=y[12:], sim_epochs=8, qpu_steps=2)
print("Sim best val loss:", round(res.best_sim_val_loss, 4))
print("QPU final loss:", round(res.final_qpu_loss, 4), "| Optical refreshed:", res.optical_refreshed)
```

> **Tip for `D > 26` Readouts on Live Planck 2:** When `OpticalLinearReadout` or `BlockOpticalLinearSolver` solves dense systems larger than 26 dimensions on live `Planck 2`, use `BlockOpticalLinearSolver(block_size=13, iters_per_round=3)` (see [`docs/OJANVU_QISKIT_GUIDE.md`](OJANVU_QISKIT_GUIDE.md#6-live-hardware-stability-guide-1313-optical-tiling-for-d--26)).

---

## Recipe 2: Custom `@qmn.qnode` + `dag_zz_fuse` + `draw_mpl`/`specs` + `TorchLayer`

Build any domain-specific ansatz using PennyLane-style syntax, rescue redundant `cx; rz; cx` patterns automatically with `@qmn.transforms.dag_zz_fuse`, inspect Planck 2 cut telemetry via `qmn.specs()`, export a pure-vector publication diagram with `qmn.draw_mpl()`, and convert directly into a PyTorch `nn.Module` via `TorchLayer`:

```python
import torch
import qmemnet as qmn

dev = qmn.device("default.statevector", wires=4)

@qmn.transforms.dag_zz_fuse
@qmn.qnode(dev, interface="torch", diff_method="adjoint")
def custom_ansatz(inputs, weights):
    qmn.AngleEmbedding(inputs, wires=range(4))
    qmn.ZZBrickworkLayer(weights, wires=range(4))
    return [
        qmn.expval(qmn.PauliZ(0) @ qmn.PauliZ(1)),
        qmn.expval(qmn.PauliX(2)),
    ]

x = torch.tensor([0.2, -0.4, 0.7, 0.1], dtype=torch.float64)
w = torch.tensor([[0.3, -0.2, 0.5, 0.1, 0.4, -0.3, 0.25]], dtype=torch.float64)

# 1. Inspect ASCII diagram and Planck 2 cut budget before spending any QPU shots
print(qmn.draw(custom_ansatz)(x, w))
info = qmn.specs(custom_ansatz)(x, w)
print("Wires:", info["num_wires"], "| Effective ZZ cuts:", info["effective_cuts"], "| Mode:", info["predicted_execution_mode"])

# 2. Optional: Export 100% pure-vector Matplotlib PDF/PNG figure
# fig, ax = qmn.draw_mpl(custom_ansatz, style="nature", save_path="custom_ansatz.pdf")(x, w)

# 3. Wrap seamlessly into a PyTorch nn.Module
layer = qmn.torch.TorchLayer(custom_ansatz, weight_shapes={"weights": (1, 7)})
batch = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
out = layer(batch)
out.sum().backward()
print("TorchLayer output shape:", tuple(out.shape), "| Input grad norm:", float(batch.grad.norm()))
```

### Extending QMemNet with Custom Devices & Differentiators

```python
class CustomLabDevice(qmn.StatevectorDevice):
    name = "custom.my_lab"

qmn.register_device("custom.my_lab", CustomLabDevice)
my_dev = qmn.device("custom.my_lab", wires=4)
```

---

## Recipe 3: `QuantumLoRA`, Bilinear-Quantum 2nd-Order PDE Solver & `DequantizedClassicalSurrogate`

### 3A. Parameter-Efficient Fine-Tuning with `QuantumLoRA`

Adapt a frozen classical `nn.Linear(128, 64)` layer by training only a compact quantum low-rank branch (`4.5%` trainable parameters in Suite S5):

```python
import torch
import torch.nn as nn
import qmemnet as qmn

base_linear = nn.Linear(128, 64)
qlora = qmn.torch.QuantumLoRA(
    base_linear,
    rank_qubits=2,
    alpha=2.0,
    n_layers=1,
    freeze_base=True,
)

trainable = sum(p.numel() for p in qlora.parameters() if p.requires_grad)
total = sum(p.numel() for p in qlora.parameters())
print(f"QuantumLoRA trainable parameters: {trainable}/{total} ({100.0 * trainable / total:.2f}%)")
```

### 3B. Exact 2nd-Order PDE Autograd with `QuantumBilinearLayer` + `PhysicsInformedPDELoss`

Solve the 1D Helmholtz equation $u''(x) + k^2 u(x) = 0$ on $x \in [-1, 1]$ with boundary conditions $u(-1) = \sin(-k)$, $u(1) = \sin(k)$ using exact `create_graph=True` second derivatives through the pure-PyTorch complex128 statevector engine:

```python
import math
import torch
import qmemnet as qmn

torch.manual_seed(42)
k_wave = 2.0
pde_net = qmn.torch.QuantumBilinearLayer(1, 1, n_qubits=2, n_layers=2, diff_method="backprop").double()

def helmholtz_residual(x, u, du, d2u):
    return d2u + (k_wave ** 2) * u

pde_loss_fn = qmn.torch.PhysicsInformedPDELoss(helmholtz_residual, bc_weight=10.0)
x_colloc = torch.linspace(-1.0, 1.0, 25, dtype=torch.float64).unsqueeze(-1)
x_bc = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
u_bc = torch.sin(k_wave * x_bc)

opt = torch.optim.Adam(pde_net.parameters(), lr=0.05)
for step in range(40):
    opt.zero_grad()
    loss = pde_loss_fn(pde_net, x_colloc, x_bc=x_bc, u_bc=u_bc)
    loss.backward()
    opt.step()

with torch.no_grad():
    u_pred = pde_net(x_colloc)
    u_true = torch.sin(k_wave * x_colloc)
    rel_l2 = float(torch.linalg.norm(u_pred - u_true) / torch.linalg.norm(u_true))
print(f"Helmholtz PDE final loss: {loss.item():.5f} | Relative L2 error: {rel_l2:.5f}")
```

### 3C. Mandatory Scientific Falsification with `DequantizedClassicalSurrogate`

Always pair classical-data quantum benchmarks with `DequantizedClassicalSurrogate` to test whether any measured accuracy stems from quantum advantage vs an exact noiseless float64 classical surrogate (`0` QPU shots):

```python
import numpy as np
import qmemnet as qmn

rng = np.random.default_rng(7)
X = rng.normal(size=(60, 6))
y = (X[:, 0] ** 2 - X[:, 1] * X[:, 2] > 0.3).astype(int)

qclf = qmn.ai.QuantumClassifier(
    n_qubits=4,
    memory_qubits=1,
    n_features=6,
    use_stabilizer_cortex=True,
    use_optical_linear=False,
    random_state=7,
).fit(X[:40], y[:40])

surrogate = qmn.DequantizedClassicalSurrogate(qclf).fit(X[:40], y[:40])
audit = surrogate.compare_against(qclf, X[40:], y[40:])
print("Quantum acc:", round(audit["quantum_score"], 4))
print("Surrogate acc:", round(audit["surrogate_score"], 4), "(0 QPU shots)")
print("95% paired bootstrap CI:", audit["ci_95"], "| Verdict:", audit["verdict"])
```
