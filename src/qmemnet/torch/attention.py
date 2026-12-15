"""Quantum Attention & Transformer Architectures: QuantumAttention and QuantumTransformerBlock."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from ..backends.base import device as create_device
from ..backends.statevector import StatevectorDevice
from ..gradients.backprop import (
    torch_apply_1q_batch,
    torch_apply_2q_batch,
    torch_init_batch_state,
    torch_ising_zz_mat,
    torch_ry_mat,
    torch_rz_mat,
)
from ..measurements import bell_overlap, probs
from ..ops import IsingZZ, RY, RZ, adjoint
from ..qnode import QNode
from .core_layers import QuantumLinear
from .layer import _resolve_diff_method_for_device


# ---------------------------------------------------------------------------
# 12. QuantumAttention (Multi-Head Bell-Overlap / Fidelity Self & Cross Attention)
# ---------------------------------------------------------------------------


class QuantumAttention(nn.Module):
    """Multi-Head Quantum Self-Attention & Cross-Attention using 1-cut Bell-overlap quantum embeddings.

    Computes attention logits from exact quantum state overlaps ``|<psi(q_i) | psi(k_j)>|^2``
    (``mode='bell_overlap'``) or root fidelity ``|<psi(q_i) | psi(k_j)>|`` (``mode='fidelity'``),
    followed by masked softmax and value aggregation.
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int = 2,
        n_qubits: int = 4,
        mode: str = "bell_overlap",
        dropout: float = 0.0,
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        ed = int(embed_dim)
        nh = int(num_heads)
        nq = int(n_qubits)
        if ed % nh != 0:
            raise ValueError(f"embed_dim ({ed}) must be divisible by num_heads ({nh})")
        if nq < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        m = str(mode).strip().lower()
        if m not in ("bell_overlap", "fidelity"):
            raise ValueError(f"mode must be 'bell_overlap' or 'fidelity', got {mode!r}")

        self.embed_dim: int = ed
        self.num_heads: int = nh
        self.head_dim: int = ed // nh
        self.n_qubits: int = nq
        self.mode: str = m
        self._orig_diff_method: str = str(diff_method).strip().lower()

        self.q_proj = nn.Linear(ed, nh * nq)
        self.k_proj = nn.Linear(ed, nh * nq)
        self.v_proj = nn.Linear(ed, ed)
        self.out_proj = nn.Linear(ed, ed)
        self.attn_dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        # 1-cut quantum feature map per head: 2*n_qubits single-qubit rotations + 1 IsingZZ cut (when nq >= 2)
        n_qparams = 2 * nq + (1 if nq >= 2 else 0)
        self.q_qweights = nn.Parameter(torch.empty((nh, n_qparams), dtype=torch.float32))
        self.k_qweights = nn.Parameter(torch.empty((nh, n_qparams), dtype=torch.float32))
        nn.init.uniform_(self.q_qweights, -0.7, 0.7)
        nn.init.uniform_(self.k_qweights, -0.7, 0.7)

        self.logit_scale = nn.Parameter(torch.full((nh,), math.sqrt(float(nq)), dtype=torch.float32))

        req_wires = 2 * nq if m == "bell_overlap" else nq
        self.qdevice: Any = (
            create_device("default.statevector", wires=req_wires) if device is None else device
        )
        self.qnode: QNode = self._build_qnode(self.qdevice)
        self.last_attn_weights: torch.Tensor | None = None

    def _build_qnode(self, dev: Any) -> QNode:
        nq = self.n_qubits
        mode = self.mode

        def _apply_embed(angles: Any, w: Any, wire_offset: int) -> None:
            for q in range(nq):
                RY(angles[q], wire_offset + q)
            if nq >= 2:
                IsingZZ(w[2 * nq], [wire_offset, wire_offset + 1])
            for q in range(nq):
                RY(w[q], wire_offset + q)
                RZ(w[nq + q], wire_offset + q)

        if mode == "bell_overlap":
            def _bell_circuit(q_ang: Any, k_ang: Any, qw: Any, kw: Any) -> Any:
                _apply_embed(q_ang, qw, 0)
                _apply_embed(k_ang, kw, nq)
                return bell_overlap(list(range(nq)), list(range(nq, 2 * nq)))

            return QNode(
                _bell_circuit,
                dev,
                interface="torch",
                diff_method=_resolve_diff_method_for_device(self._orig_diff_method, dev),
            )

        def _fidelity_circuit(q_ang: Any, k_ang: Any, qw: Any, kw: Any) -> Any:
            # Loschmidt echo |<0| U_k^dag U_q |0>|^2 on n_qubits wires
            _apply_embed(q_ang, qw, 0)
            for q in range(nq - 1, -1, -1):
                adjoint(RZ(kw[nq + q], q))
                adjoint(RY(kw[q], q))
            if nq >= 2:
                adjoint(IsingZZ(kw[2 * nq], [0, 1]))
            for q in range(nq - 1, -1, -1):
                adjoint(RY(k_ang[q], q))
            return probs(list(range(nq)))

        return QNode(
            _fidelity_circuit,
            dev,
            interface="torch",
            diff_method=_resolve_diff_method_for_device(self._orig_diff_method, dev),
        )

    def set_device(self, new_device: Any) -> QuantumAttention:
        self.qdevice = new_device
        self.qnode = self._build_qnode(new_device)
        return self

    def _encode_states_torch(self, angles: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, H, L, n_qubits)`` angles into exact statevectors ``(B, H, L, 2^n_qubits)``."""
        bsz, nh, seq_len, nq = angles.shape
        head_states: list[torch.Tensor] = []
        for h in range(nh):
            x_h = angles[:, h, :, :].reshape(bsz * seq_len, nq)
            w_h = weights[h]
            st = torch_init_batch_state(bsz * seq_len, nq, device=angles.device)
            for q in range(nq):
                st = torch_apply_1q_batch(st, torch_ry_mat(x_h[:, q]), q, nq)
            if nq >= 2:
                st = torch_apply_2q_batch(st, torch_ising_zz_mat(w_h[2 * nq]), (0, 1), nq)
            for q in range(nq):
                st = torch_apply_1q_batch(st, torch_ry_mat(w_h[q]), q, nq)
                st = torch_apply_1q_batch(st, torch_rz_mat(w_h[nq + q]), q, nq)
            head_states.append(st.reshape(bsz, seq_len, 1 << nq))
        return torch.stack(head_states, dim=1)  # (B, H, L, 2^nq)

    def _use_fast_torch(self) -> bool:
        return (
            isinstance(self.qdevice, StatevectorDevice)
            and getattr(self.qdevice, "shots", None) is None
            and self._orig_diff_method in ("auto", "backprop")
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if key is None:
            key = query
        if value is None:
            value = key
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("QuantumAttention expects 3D tensors (B, L, embed_dim)")

        bsz, l_q, _ = query.shape
        l_k = int(key.shape[1])

        q_ang = self.q_proj(query).reshape(bsz, l_q, self.num_heads, self.n_qubits).transpose(1, 2)
        k_ang = self.k_proj(key).reshape(bsz, l_k, self.num_heads, self.n_qubits).transpose(1, 2)
        v_mat = self.v_proj(value).reshape(bsz, l_k, self.num_heads, self.head_dim).transpose(1, 2)

        if self._use_fast_torch():
            psi_q = self._encode_states_torch(q_ang, self.q_qweights)  # (B, H, L_q, 2^nq)
            psi_k = self._encode_states_torch(k_ang, self.k_qweights)  # (B, H, L_k, 2^nq)
            inner = torch.einsum("bhid,bhjd->bhij", psi_q.conj(), psi_k)
            overlaps = (inner.real * inner.real + inner.imag * inner.imag).to(dtype=query.dtype)
        else:
            qw = self.q_qweights.to(dtype=query.dtype, device=query.device)
            kw = self.k_qweights.to(dtype=query.dtype, device=query.device)
            b_list: list[torch.Tensor] = []
            for b in range(bsz):
                h_list: list[torch.Tensor] = []
                for h in range(self.num_heads):
                    rows: list[torch.Tensor] = []
                    for i in range(l_q):
                        cols: list[torch.Tensor] = []
                        for j in range(l_k):
                            raw = self.qnode(q_ang[b, h, i], k_ang[b, h, j], qw[h], kw[h])
                            val = raw[0] if self.mode == "fidelity" else raw
                            cols.append(val.to(dtype=query.dtype, device=query.device))
                        rows.append(torch.stack(cols, dim=0))
                    h_list.append(torch.stack(rows, dim=0))
                b_list.append(torch.stack(h_list, dim=0))
            overlaps = torch.stack(b_list, dim=0)

        scale = self.logit_scale.to(dtype=query.dtype, device=query.device).view(1, self.num_heads, 1, 1)
        if self.mode == "fidelity":
            logits = torch.sqrt(torch.clamp(overlaps, min=0.0) + 1e-8) * scale
        else:
            logits = overlaps * scale

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                logits = logits.masked_fill(~attn_mask, float("-inf"))
            else:
                logits = logits + attn_mask.to(dtype=logits.dtype, device=logits.device)

        attn_weights = torch.softmax(logits, dim=-1)
        self.last_attn_weights = attn_weights
        attn_weights_drop = self.attn_dropout(attn_weights)

        ctx = torch.matmul(attn_weights_drop, v_mat)  # (B, H, L_q, head_dim)
        ctx = ctx.transpose(1, 2).contiguous().reshape(bsz, l_q, self.embed_dim)
        out = self.out_proj(ctx)
        if return_attn:
            return out, attn_weights
        return out


# ---------------------------------------------------------------------------
# 13. QuantumTransformerBlock (Pre-LN Quantum Self-Attention + Quantum FFN)
# ---------------------------------------------------------------------------


class QuantumTransformerBlock(nn.Module):
    """Complete Pre-LayerNorm Quantum Transformer Encoder Block.

    ``x -> x + QuantumAttention(LN(x)) -> x + QuantumFFN(LN(x))``
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int = 2,
        n_qubits: int = 4,
        mlp_ratio: float = 2.0,
        mode: str = "bell_overlap",
        dropout: float = 0.0,
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        ed = int(embed_dim)
        ffn_hidden = max(int(n_qubits), int(round(ed * float(mlp_ratio))))

        self.embed_dim: int = ed
        self.norm1 = nn.LayerNorm(ed)
        self.attn = QuantumAttention(
            ed,
            num_heads=num_heads,
            n_qubits=n_qubits,
            mode=mode,
            dropout=dropout,
            device=device,
            diff_method=diff_method,
        )
        self.drop1 = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(ed)
        self.ffn_q = QuantumLinear(
            ed,
            ffn_hidden,
            n_qubits=n_qubits,
            n_layers=1,
            device=device,
            diff_method=diff_method,
        )
        self.act = nn.GELU()
        self.drop_ffn = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.ffn_out = nn.Linear(ffn_hidden, ed)
        self.drop2 = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.qdevice: Any = self.attn.qdevice

    def set_device(self, new_device: Any) -> QuantumTransformerBlock:
        self.qdevice = new_device
        self.attn.set_device(new_device)
        self.ffn_q.set_device(new_device)
        return self

    def forward(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), attn_mask=attn_mask))
        h = self.ffn_out(self.drop_ffn(self.act(self.ffn_q(self.norm2(x)))))
        x = x + self.drop2(h)
        return x


__all__ = [
    "QuantumAttention",
    "QuantumTransformerBlock",
]
