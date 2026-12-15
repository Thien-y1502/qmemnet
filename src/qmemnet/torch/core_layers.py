"""Core Quantum Deep Learning layers: QuantumLinear, QuantumResidualBlock, QuantumBilinearLayer, OpticalLinearReadout."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..backends.base import device as create_device
from ..backends.statevector import StatevectorDevice
from ..gradients.backprop import (
    torch_apply_1q_batch,
    torch_apply_2q_batch,
    torch_expval_z_batch,
    torch_init_batch_state,
    torch_ising_zz_mat,
    torch_rot_mat,
    torch_ry_mat,
    torch_rz_mat,
)
from ..measurements import expval
from ..ops import CNOT, CZ, IsingZZ, PauliZ, RY, RZ, Rot
from ..qnode import QNode
from ..solvers.optical_solvers import (
    BlockOpticalLinearSolver,
    OpticalIterativeRefinementSolver,
)
from .layer import _resolve_diff_method_for_device


_CNOT_4X4 = torch.tensor(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    dtype=torch.complex128,
)
_CZ_4X4 = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=torch.complex128))


def _zz_brickwork_edges(n_qubits: int, layer_idx: int, n_layers: int) -> list[tuple[int, int]]:
    """Planck 2 cut-aware ZZ brickwork bond schedule (<= 4 cuts on 4Q for L=1..2)."""
    if n_qubits < 2:
        return []
    even_pairs = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
    odd_pairs = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
    if n_layers == 1:
        return even_pairs + odd_pairs
    if layer_idx % 2 == 0:
        return even_pairs
    edges = list(odd_pairs)
    if n_qubits >= 4 and (n_qubits - 1, 0) not in edges:
        edges.append((n_qubits - 1, 0))
    return edges


def _run_quantum_ansatz_batch_torch(
    x_enc: torch.Tensor,
    weights: torch.Tensor,
    n_qubits: int,
    n_layers: int,
    ansatz: str,
) -> torch.Tensor:
    """Vectorized pure-PyTorch ``torch.complex128`` statevector execution with exact higher-order autograd."""
    bsz = int(x_enc.shape[0])
    t_dev = x_enc.device
    state = torch_init_batch_state(bsz, n_qubits, device=t_dev)
    cnot_m = _CNOT_4X4.to(device=t_dev)
    cz_m = _CZ_4X4.to(device=t_dev)

    if ansatz == "zz_brickwork":
        cursor = 0
        for l in range(n_layers):
            for q in range(n_qubits):
                state = torch_apply_1q_batch(state, torch_ry_mat(x_enc[:, q]), q, n_qubits)
                state = torch_apply_1q_batch(state, torch_ry_mat(weights[cursor]), q, n_qubits)
                state = torch_apply_1q_batch(state, torch_rz_mat(weights[cursor + 1]), q, n_qubits)
                cursor += 2
            for u, v in _zz_brickwork_edges(n_qubits, l, n_layers):
                state = torch_apply_2q_batch(state, torch_ising_zz_mat(weights[cursor]), (u, v), n_qubits)
                cursor += 1
    elif ansatz == "strongly_entangling":
        w3 = weights.reshape(n_layers, n_qubits, 3)
        for l in range(n_layers):
            for q in range(n_qubits):
                state = torch_apply_1q_batch(state, torch_ry_mat(x_enc[:, q]), q, n_qubits)
                rot_m = torch_rot_mat(w3[l, q, 0], w3[l, q, 1], w3[l, q, 2])
                state = torch_apply_1q_batch(state, rot_m, q, n_qubits)
            if n_qubits > 1:
                r = (l % (n_qubits - 1)) + 1
                for q in range(n_qubits):
                    state = torch_apply_2q_batch(state, cnot_m, (q, (q + r) % n_qubits), n_qubits)
    elif ansatz == "hardware_efficient":
        w2 = weights.reshape(n_layers, n_qubits, 2)
        for l in range(n_layers):
            for q in range(n_qubits):
                state = torch_apply_1q_batch(state, torch_ry_mat(x_enc[:, q]), q, n_qubits)
                state = torch_apply_1q_batch(state, torch_ry_mat(w2[l, q, 0]), q, n_qubits)
                state = torch_apply_1q_batch(state, torch_rz_mat(w2[l, q, 1]), q, n_qubits)
            for q in range(n_qubits - 1):
                state = torch_apply_2q_batch(state, cz_m, (q, q + 1), n_qubits)
    else:
        raise ValueError(f"Unknown ansatz {ansatz!r}")

    out = torch_expval_z_batch(state, n_qubits)
    return out.to(dtype=x_enc.dtype)


def _count_ansatz_params(n_qubits: int, n_layers: int, ansatz: str) -> int:
    if ansatz == "zz_brickwork":
        return sum(2 * n_qubits + len(_zz_brickwork_edges(n_qubits, l, n_layers)) for l in range(n_layers))
    if ansatz == "strongly_entangling":
        return n_layers * n_qubits * 3
    if ansatz == "hardware_efficient":
        return n_layers * n_qubits * 2
    raise ValueError(f"Unsupported ansatz {ansatz!r}; choose 'zz_brickwork', 'strongly_entangling', or 'hardware_efficient'")


def _build_ansatz_qnode(
    n_qubits: int,
    n_layers: int,
    ansatz: str,
    dev: Any,
    diff_method: str,
) -> QNode:
    def _circuit(x: Any, w: Any) -> list[Any]:
        if ansatz == "zz_brickwork":
            cursor = 0
            for l in range(n_layers):
                for q in range(n_qubits):
                    RY(x[q], q)
                    RY(w[cursor], q)
                    RZ(w[cursor + 1], q)
                    cursor += 2
                for u, v in _zz_brickwork_edges(n_qubits, l, n_layers):
                    IsingZZ(w[cursor], [u, v])
                    cursor += 1
        elif ansatz == "strongly_entangling":
            w3 = w.reshape(n_layers, n_qubits, 3)
            for l in range(n_layers):
                for q in range(n_qubits):
                    RY(x[q], q)
                    Rot(w3[l, q, 0], w3[l, q, 1], w3[l, q, 2], q)
                if n_qubits > 1:
                    r = (l % (n_qubits - 1)) + 1
                    for q in range(n_qubits):
                        CNOT([q, (q + r) % n_qubits])
        elif ansatz == "hardware_efficient":
            w2 = w.reshape(n_layers, n_qubits, 2)
            for l in range(n_layers):
                for q in range(n_qubits):
                    RY(x[q], q)
                    RY(w2[l, q, 0], q)
                    RZ(w2[l, q, 1], q)
                for q in range(n_qubits - 1):
                    CZ([q, q + 1])
        return [expval(PauliZ(q)) for q in range(n_qubits)]

    return QNode(
        _circuit,
        dev,
        interface="torch",
        diff_method=_resolve_diff_method_for_device(diff_method, dev),
    )


# ---------------------------------------------------------------------------
# 2. QuantumLinear
# ---------------------------------------------------------------------------


class QuantumLinear(nn.Module):
    """Data-reuploading + entangling quantum dense layer with automatic dimension projections.

    Supports ``ansatz in ('zz_brickwork', 'strongly_entangling', 'hardware_efficient')``,
    arbitrary batch dimensions ``(..., in_features) -> (..., out_features)``, exact PyTorch
    autograd (including higher-order derivatives under ``diff_method='backprop'``), and
    seamless ``.set_device(new_device)`` Sim-to-QPU swapping.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: str = "zz_brickwork",
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.ansatz: str = str(ansatz).strip().lower()
        self._orig_diff_method: str = str(diff_method).strip().lower()

        n_params = _count_ansatz_params(self.n_qubits, self.n_layers, self.ansatz)
        self.q_weights = nn.Parameter(torch.empty(n_params, dtype=torch.float32))
        nn.init.uniform_(self.q_weights, -0.7, 0.7)

        self.in_proj: nn.Linear | None = (
            nn.Linear(self.in_features, self.n_qubits) if self.in_features != self.n_qubits else None
        )
        self.out_proj: nn.Linear | None = (
            nn.Linear(self.n_qubits, self.out_features) if self.out_features != self.n_qubits else None
        )

        self.qdevice: Any = (
            create_device("default.statevector", wires=self.n_qubits) if device is None else device
        )
        self.qnode: QNode = _build_ansatz_qnode(
            self.n_qubits, self.n_layers, self.ansatz, self.qdevice, self._orig_diff_method
        )

    def set_device(self, new_device: Any) -> QuantumLinear:
        self.qdevice = new_device
        self.qnode = _build_ansatz_qnode(
            self.n_qubits, self.n_layers, self.ansatz, new_device, self._orig_diff_method
        )
        return self

    def _use_fast_torch_backprop(self) -> bool:
        return (
            isinstance(self.qdevice, StatevectorDevice)
            and getattr(self.qdevice, "shots", None) is None
            and self._orig_diff_method in ("auto", "backprop")
        )

    def _eval_quantum_batch(self, x_enc: torch.Tensor) -> torch.Tensor:
        if self._use_fast_torch_backprop():
            return _run_quantum_ansatz_batch_torch(
                x_enc,
                self.q_weights,
                self.n_qubits,
                self.n_layers,
                self.ansatz,
            )
        w = self.q_weights.to(dtype=x_enc.dtype, device=x_enc.device)
        rows = [self.qnode(x_enc[i], w) for i in range(x_enc.shape[0])]
        out = torch.stack(rows, dim=0)
        return out.to(dtype=x_enc.dtype, device=x_enc.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead_shape = tuple(x.shape[:-1])
        flat_x = x.reshape(-1, self.in_features)
        x_enc = self.in_proj(flat_x) if self.in_proj is not None else flat_x
        q_out = self._eval_quantum_batch(x_enc)
        y = self.out_proj(q_out) if self.out_proj is not None else q_out
        return y.reshape(lead_shape + (self.out_features,))


# ---------------------------------------------------------------------------
# 3. QuantumResidualBlock
# ---------------------------------------------------------------------------


class QuantumResidualBlock(nn.Module):
    """Pre-LayerNorm residual skip block ``y = x + alpha * QuantumLinear(LayerNorm(x))``.

    The learnable residual gate ``alpha`` is initialized small (``0.1``) to prevent barren
    plateaus in deep quantum stacks while maintaining non-zero gradient flow from step 0.
    """

    def __init__(
        self,
        dim: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 1,
        dropout: float = 0.0,
        ansatz: str = "zz_brickwork",
        init_scale: float = 0.1,
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.dim: int = int(dim)
        self.norm = nn.LayerNorm(self.dim)
        self.q_linear = QuantumLinear(
            self.dim,
            self.dim,
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
            device=device,
            diff_method=diff_method,
        )
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.alpha = nn.Parameter(torch.full((self.dim,), float(init_scale), dtype=torch.float32))
        self.qdevice: Any = self.q_linear.qdevice

    def set_device(self, new_device: Any) -> QuantumResidualBlock:
        self.qdevice = new_device
        self.q_linear.set_device(new_device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.q_linear(self.norm(x))
        h = self.dropout(h)
        return x + self.alpha * h


# ---------------------------------------------------------------------------
# 4. QuantumBilinearLayer (Supports create_graph=True 2nd-Order PDE Autograd!)
# ---------------------------------------------------------------------------


class QuantumBilinearLayer(nn.Module):
    """Bilinear-Quantum interaction layer ``y = W_out(phi_Q(x) * (V x + c)) + b``.

    Defaults to ``diff_method='backprop'`` using the Pure-PyTorch Differentiable Statevector
    Engine so ``torch.autograd.grad(..., create_graph=True)`` computes exact 1st-order and
    2nd-order derivatives (``d^2 u / dx^2``, ``du / dt``) for Physics-Informed Quantum Neural
    Networks (PI-QNN / Bilinear-Quantum PDE solvers).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz: str = "zz_brickwork",
        device: Any = None,
        diff_method: str = "backprop",
    ) -> None:
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.ansatz: str = str(ansatz).strip().lower()
        self._orig_diff_method: str = str(diff_method).strip().lower()

        self.in_proj = nn.Linear(self.in_features, self.n_qubits)
        self.v_proj = nn.Linear(self.in_features, self.n_qubits)
        self.out_proj = nn.Linear(self.n_qubits, self.out_features)

        n_params = _count_ansatz_params(self.n_qubits, self.n_layers, self.ansatz)
        self.q_weights = nn.Parameter(torch.empty(n_params, dtype=torch.float32))
        nn.init.uniform_(self.q_weights, -0.7, 0.7)

        self.qdevice: Any = (
            create_device("default.statevector", wires=self.n_qubits) if device is None else device
        )
        self.qnode: QNode = _build_ansatz_qnode(
            self.n_qubits, self.n_layers, self.ansatz, self.qdevice, self._orig_diff_method
        )

    def set_device(self, new_device: Any) -> QuantumBilinearLayer:
        self.qdevice = new_device
        self.qnode = _build_ansatz_qnode(
            self.n_qubits, self.n_layers, self.ansatz, new_device, self._orig_diff_method
        )
        return self

    def _eval_phi_q(self, x_enc: torch.Tensor) -> torch.Tensor:
        if (
            isinstance(self.qdevice, StatevectorDevice)
            and getattr(self.qdevice, "shots", None) is None
            and self._orig_diff_method in ("auto", "backprop")
        ):
            return _run_quantum_ansatz_batch_torch(
                x_enc,
                self.q_weights,
                self.n_qubits,
                self.n_layers,
                self.ansatz,
            )
        w = self.q_weights.to(dtype=x_enc.dtype, device=x_enc.device)
        rows = [self.qnode(x_enc[i], w) for i in range(x_enc.shape[0])]
        return torch.stack(rows, dim=0).to(dtype=x_enc.dtype, device=x_enc.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead_shape = tuple(x.shape[:-1])
        flat_x = x.reshape(-1, self.in_features)
        x_enc = self.in_proj(flat_x)
        phi_q = self._eval_phi_q(x_enc)
        bilinear_branch = self.v_proj(flat_x)
        y = self.out_proj(phi_q * bilinear_branch)
        return y.reshape(lead_shape + (self.out_features,))


# ---------------------------------------------------------------------------
# 5. OpticalLinearReadout (Hybrid nn.Linear + Planck 2 Optical Ridge Solver)
# ---------------------------------------------------------------------------


class OpticalLinearReadout(nn.Module):
    """Hybrid PyTorch linear readout with closed-form Planck 2 optical ridge regression.

    Runs exact ``nn.Linear`` forward/backward during SGD/AdamW AND provides
    ``.fit_optical(H, Y, backend=...)`` solving the ridge normal equations
    ``(H^T H + alpha I) W = H^T Y`` via ``OpticalIterativeRefinementSolver`` (``D <= 26``)
    or ``BlockOpticalLinearSolver`` (``D > 26``).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        ridge_alpha: float = 1e-2,
        backend: Any = None,
        max_rounds: int = 3,
        iters_per_round: int = 5,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.ridge_alpha: float = float(ridge_alpha)
        self.backend: Any = backend
        self.max_rounds: int = int(max_rounds)
        self.iters_per_round: int = int(iters_per_round)
        self.linear = nn.Linear(self.in_features, self.out_features, bias=bias)
        self.last_fit_info: dict[str, Any] = {}

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.linear.bias

    def set_device(self, new_device: Any) -> OpticalLinearReadout:
        """Bind an optical linear solver backend (or unwrap ``OjanvuDevice.backend``)."""
        if hasattr(new_device, "solve_linear_raw"):
            self.backend = new_device
        elif hasattr(new_device, "backend") and hasattr(new_device.backend, "solve_linear_raw"):
            self.backend = new_device.backend
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def fit_optical(
        self,
        H: np.ndarray | torch.Tensor,
        Y: np.ndarray | torch.Tensor,
        *,
        backend: Any = None,
        ridge_alpha: float | None = None,
        fit_intercept: bool | None = None,
    ) -> dict[str, Any]:
        """Solve ridge normal equations ``(H^T H + alpha I) W = H^T Y`` using Planck 2 optical solvers.

        Routes automatically:
        - ``D <= 26`` with optical backend -> ``OpticalIterativeRefinementSolver``
        - ``D > 26`` -> ``BlockOpticalLinearSolver`` (Block-GS Preconditioned FGMRES over <=26x26 blocks)
        """
        h_mat = H.detach().cpu().numpy().astype(np.float64) if isinstance(H, torch.Tensor) else np.asarray(H, dtype=np.float64)
        y_mat = Y.detach().cpu().numpy().astype(np.float64) if isinstance(Y, torch.Tensor) else np.asarray(Y, dtype=np.float64)
        if h_mat.ndim != 2 or h_mat.shape[1] != self.in_features:
            raise ValueError(f"H must have shape (N, {self.in_features}), got {h_mat.shape}")
        if y_mat.ndim == 1:
            y_mat = y_mat.reshape(-1, 1)
        if y_mat.shape[0] != h_mat.shape[0] or y_mat.shape[1] != self.out_features:
            raise ValueError(
                f"Y shape {y_mat.shape} incompatible with H shape {h_mat.shape} and out_features={self.out_features}"
            )

        use_intercept = (self.linear.bias is not None) if fit_intercept is None else bool(fit_intercept)
        alpha = self.ridge_alpha if ridge_alpha is None else float(ridge_alpha)

        if use_intercept:
            h_mean = np.mean(h_mat, axis=0)
            y_mean = np.mean(y_mat, axis=0)
            h_c = h_mat - h_mean[None, :]
            y_c = y_mat - y_mean[None, :]
        else:
            h_mean = np.zeros(self.in_features, dtype=np.float64)
            y_mean = np.zeros(self.out_features, dtype=np.float64)
            h_c = h_mat
            y_c = y_mat

        d = self.in_features
        a_mat = (h_c.T @ h_c) + alpha * np.eye(d, dtype=np.float64)
        rhs = h_c.T @ y_c  # shape (D, K)

        raw_backend = backend if backend is not None else self.backend
        if raw_backend is not None and not hasattr(raw_backend, "solve_linear_raw") and hasattr(raw_backend, "backend"):
            raw_backend = raw_backend.backend

        w_cols = np.zeros((d, self.out_features), dtype=np.float64)
        residuals: list[float] = []
        job_ids: list[str] = []
        total_shots = 0

        if d <= 26 and raw_backend is not None and hasattr(raw_backend, "solve_linear_raw"):
            solver_name = "OpticalIterativeRefinementSolver"
            solver = OpticalIterativeRefinementSolver(
                max_rounds=self.max_rounds,
                iters_per_round=self.iters_per_round,
            )
            for k in range(self.out_features):
                res = solver.solve(raw_backend, a_mat, rhs[:, k], name=f"optical_readout_col{k}")
                w_cols[:, k] = res.x
                residuals.append(float(res.final_relative_residual))
                job_ids.extend(res.job_ids)
                total_shots += int(res.billed_shots)
        elif d > 26:
            solver_name = "BlockOpticalLinearSolver"
            block_solver = BlockOpticalLinearSolver(
                block_size=26,
                max_sweeps=max(8, self.max_rounds * 3),
                max_inner_rounds=self.max_rounds,
                iters_per_round=self.iters_per_round,
            )
            for k in range(self.out_features):
                res = block_solver.solve(
                    a_mat,
                    rhs[:, k],
                    backend=raw_backend,
                    name=f"block_optical_readout_col{k}",
                )
                w_cols[:, k] = res.x
                residuals.append(float(res.final_relative_residual))
                job_ids.extend(res.job_ids)
                total_shots += int(res.billed_shots)
        else:
            solver_name = "ClassicalCholeskyFallback"
            for k in range(self.out_features):
                x_sol = np.linalg.solve(a_mat, rhs[:, k])
                w_cols[:, k] = x_sol
                b_norm = max(1e-30, float(np.linalg.norm(rhs[:, k])))
                residuals.append(float(np.linalg.norm(rhs[:, k] - a_mat @ x_sol) / b_norm))

        b_vec = y_mean - (w_cols.T @ h_mean) if use_intercept else np.zeros(self.out_features, dtype=np.float64)

        with torch.no_grad():
            self.linear.weight.copy_(
                torch.as_tensor(w_cols.T, dtype=self.linear.weight.dtype, device=self.linear.weight.device)
            )
            if self.linear.bias is not None:
                self.linear.bias.copy_(
                    torch.as_tensor(b_vec, dtype=self.linear.bias.dtype, device=self.linear.bias.device)
                )

        self.last_fit_info = {
            "solver_used": solver_name,
            "dimension": d,
            "out_features": self.out_features,
            "relative_residuals": residuals,
            "max_relative_residual": max(residuals) if residuals else 0.0,
            "total_billed_shots": total_shots,
            "job_ids": job_ids,
        }
        return dict(self.last_fit_info)


__all__ = [
    "OpticalLinearReadout",
    "QuantumBilinearLayer",
    "QuantumLinear",
    "QuantumResidualBlock",
]
