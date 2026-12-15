"""Quantum Graph Neural Networks & Low-Rank Adapters: QuantumGraphConv and QuantumLoRA."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .core_layers import QuantumLinear


# ---------------------------------------------------------------------------
# 14. QuantumGraphConv (QGNN Message-Passing Layer)
# ---------------------------------------------------------------------------


class QuantumGraphConv(nn.Module):
    """Quantum Graph Neural Network (QGNN) message-passing layer.

    Combines Kipf-Welling symmetric normalized neighborhood aggregation
    ``H_agg = D^{-1/2} (A + I) D^{-1/2} H`` with a trainable quantum feature map
    ``QuantumLinear(H_agg)`` and optional residual self-projection.

    Supports both unbatched ``((N, F), (N, N))`` and batched ``((B, N, F), (N, N) or (B, N, N))``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 1,
        add_self_loops: bool = True,
        ansatz: str = "zz_brickwork",
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.add_self_loops: bool = bool(add_self_loops)

        self.q_message = QuantumLinear(
            self.in_features,
            self.out_features,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            ansatz=ansatz,
            device=device,
            diff_method=diff_method,
        )
        self.qdevice: Any = self.q_message.qdevice

    def set_device(self, new_device: Any) -> QuantumGraphConv:
        self.qdevice = new_device
        self.q_message.set_device(new_device)
        return self

    def _normalize_adj(self, adj: torch.Tensor) -> torch.Tensor:
        a = adj.to(dtype=torch.float32 if not adj.is_floating_point() else adj.dtype)
        n = int(a.shape[-1])
        if self.add_self_loops:
            eye = torch.eye(n, dtype=a.dtype, device=a.device)
            a = a + (eye if a.ndim == 2 else eye.unsqueeze(0))
        deg = torch.sum(a, dim=-1)
        deg_inv_sqrt = torch.where(deg > 1e-12, torch.pow(torch.clamp(deg, min=1e-12), -0.5), torch.zeros_like(deg))
        if a.ndim == 2:
            return deg_inv_sqrt.unsqueeze(1) * a * deg_inv_sqrt.unsqueeze(0)
        return deg_inv_sqrt.unsqueeze(-1) * a * deg_inv_sqrt.unsqueeze(-2)

    def forward(self, node_features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        if node_features.ndim not in (2, 3):
            raise ValueError(
                f"QuantumGraphConv expects node_features (N, F) or (B, N, F), got {tuple(node_features.shape)}"
            )
        a_norm = self._normalize_adj(adj.to(dtype=node_features.dtype, device=node_features.device))
        if node_features.ndim == 2:
            if a_norm.ndim != 2:
                raise ValueError(f"Expected 2D adj for 2D node_features, got {tuple(adj.shape)}")
            agg = torch.matmul(a_norm, node_features)
        else:
            if a_norm.ndim == 2:
                agg = torch.matmul(a_norm.unsqueeze(0), node_features)
            else:
                agg = torch.matmul(a_norm, node_features)
        return self.q_message(agg)


# ---------------------------------------------------------------------------
# 15. QuantumLoRA (Quantum Low-Rank Adaptation Wrapper)
# ---------------------------------------------------------------------------


class QuantumLoRA(nn.Module):
    """Quantum Low-Rank Adaptation (QLoRA) wrapper for a classical ``nn.Linear`` layer.

    Freezes ``base_linear`` (when ``freeze_base=True``) and injects a compact trainable
    quantum residual adapter:
        ``y = base_linear(x) + (alpha / rank_qubits) * B(QuantumCircuit(A(x)))``
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        rank_qubits: int = 4,
        alpha: float = 1.0,
        n_layers: int = 1,
        freeze_base: bool = True,
        ansatz: str = "zz_brickwork",
        init_b_std: float = 1e-2,
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"QuantumLoRA expects base_linear to be nn.Linear, got {type(base_linear).__name__}")
        rq = int(rank_qubits)
        if rq < 1:
            raise ValueError(f"rank_qubits must be >= 1, got {rank_qubits}")

        self.base_linear: nn.Linear = base_linear
        self.in_features: int = int(base_linear.in_features)
        self.out_features: int = int(base_linear.out_features)
        self.rank_qubits: int = rq
        self.alpha: float = float(alpha)
        self.scaling: float = self.alpha / float(rq)
        self.freeze_base: bool = bool(freeze_base)

        if self.freeze_base:
            for p in self.base_linear.parameters():
                p.requires_grad = False

        self.lora_A = nn.Linear(self.in_features, rq, bias=False)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.1)

        self.lora_q = QuantumLinear(
            rq,
            rq,
            n_qubits=rq,
            n_layers=n_layers,
            ansatz=ansatz,
            device=device,
            diff_method=diff_method,
        )

        self.lora_B = nn.Linear(rq, self.out_features, bias=False)
        # Small non-zero init preserves near-identity base behavior while yielding non-zero step-0 gradients
        nn.init.normal_(self.lora_B.weight, mean=0.0, std=float(init_b_std))

        self.qdevice: Any = self.lora_q.qdevice

    def set_device(self, new_device: Any) -> QuantumLoRA:
        self.qdevice = new_device
        self.lora_q.set_device(new_device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        q_delta = self.lora_B(self.lora_q(self.lora_A(x)))
        return base_out + self.scaling * q_delta


__all__ = [
    "QuantumGraphConv",
    "QuantumLoRA",
]
