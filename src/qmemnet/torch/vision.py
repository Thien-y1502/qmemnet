"""Quantum Vision & Representation Modules: QuantumConv1D, QuantumConv2D, QuantumAutoencoder."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..backends.base import device as create_device
from ..backends.statevector import StatevectorDevice
from ..gradients.backprop import (
    torch_apply_1q_batch,
    torch_apply_2q_batch,
    torch_expval_z_batch,
    torch_init_batch_state,
    torch_ising_zz_mat,
    torch_ry_mat,
    torch_rz_mat,
)
from ..measurements import probs
from ..ops import IsingZZ, RY, RZ
from ..qnode import QNode
from .core_layers import QuantumLinear, _zz_brickwork_edges
from .layer import _resolve_diff_method_for_device


def _as_pair(val: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(val, tuple):
        return (int(val[0]), int(val[1]))
    iv = int(val)
    return (iv, iv)


# ---------------------------------------------------------------------------
# 6. QuantumConv1D
# ---------------------------------------------------------------------------


class QuantumConv1D(nn.Module):
    """Sliding-window 1D quanvolutional layer for ``(B, C_in, L)`` signals and time-series."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 2,
        stride: int = 1,
        padding: int = 0,
        n_qubits: int = 4,
        n_layers: int = 1,
        ansatz: str = "zz_brickwork",
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.in_channels: int = int(in_channels)
        self.out_channels: int = int(out_channels)
        self.kernel_size: int = int(kernel_size)
        self.stride: int = int(stride)
        self.padding: int = int(padding)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)

        patch_dim = self.in_channels * self.kernel_size
        self.patch_kernel = QuantumLinear(
            patch_dim,
            self.out_channels,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            ansatz=ansatz,
            device=device,
            diff_method=diff_method,
        )
        self.qdevice: Any = self.patch_kernel.qdevice

    def set_device(self, new_device: Any) -> QuantumConv1D:
        self.qdevice = new_device
        self.patch_kernel.set_device(new_device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unbatched = x.ndim == 2
        if unbatched:
            x = x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError(f"QuantumConv1D expects (B, C, L) or (C, L), got shape {tuple(x.shape)}")
        if self.padding > 0:
            x = F.pad(x, (self.padding, self.padding))
        # x: (B, C_in, L) -> unfold along L -> (B, C_in, L_out, K)
        patches = x.unfold(dimension=2, size=self.kernel_size, step=self.stride)
        bsz, _c, l_out, _k = patches.shape
        # (B, L_out, C_in * K)
        patches_flat = patches.permute(0, 2, 1, 3).reshape(bsz, l_out, self.in_channels * self.kernel_size)
        out = self.patch_kernel(patches_flat)  # (B, L_out, out_channels)
        out = out.transpose(1, 2).contiguous()  # (B, out_channels, L_out)
        return out.squeeze(0) if unbatched else out


# ---------------------------------------------------------------------------
# 7. QuantumConv2D
# ---------------------------------------------------------------------------


class QuantumConv2D(nn.Module):
    """Sliding-patch 2D quanvolutional layer mapping ``(B, C_in, H, W) -> (B, C_out, H_out, W_out)``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int | tuple[int, int] = 2,
        stride: int | tuple[int, int] = 2,
        padding: int | tuple[int, int] = 0,
        n_qubits: int = 4,
        n_layers: int = 1,
        ansatz: str = "zz_brickwork",
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.in_channels: int = int(in_channels)
        self.out_channels: int = int(out_channels)
        self.kernel_size: tuple[int, int] = _as_pair(kernel_size)
        self.stride: tuple[int, int] = _as_pair(stride)
        self.padding: tuple[int, int] = _as_pair(padding)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)

        patch_dim = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.patch_kernel = QuantumLinear(
            patch_dim,
            self.out_channels,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            ansatz=ansatz,
            device=device,
            diff_method=diff_method,
        )
        self.qdevice: Any = self.patch_kernel.qdevice

    def set_device(self, new_device: Any) -> QuantumConv2D:
        self.qdevice = new_device
        self.patch_kernel.set_device(new_device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unbatched = x.ndim == 3
        if unbatched:
            x = x.unsqueeze(0)
        if x.ndim != 4:
            raise ValueError(f"QuantumConv2D expects (B, C, H, W) or (C, H, W), got shape {tuple(x.shape)}")
        bsz, _c, h_in, w_in = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        h_out = (h_in + 2 * ph - kh) // sh + 1
        w_out = (w_in + 2 * pw - kw) // sw + 1
        if h_out < 1 or w_out < 1:
            raise ValueError(f"Invalid output spatial dims ({h_out}, {w_out}) for input {(h_in, w_in)}")

        # (B, C_in * kh * kw, h_out * w_out)
        cols = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        patches = cols.transpose(1, 2)  # (B, h_out * w_out, patch_dim)
        out = self.patch_kernel(patches)  # (B, h_out * w_out, out_channels)
        out = out.transpose(1, 2).reshape(bsz, self.out_channels, h_out, w_out)
        return out.squeeze(0) if unbatched else out


# ---------------------------------------------------------------------------
# 8. QuantumAutoencoder (Romero et al. Trash-Register Compression QAE)
# ---------------------------------------------------------------------------


class QuantumAutoencoder(nn.Module):
    """Trainable Quantum Autoencoder compressing ``in_qubits`` into ``latent_qubits``.

    Returns ``(latent_features, trash_fidelity_loss)`` where:
    - ``latent_features`` has shape ``(..., latent_qubits)`` (Pauli-Z expectations on latent register),
    - ``trash_fidelity_loss = mean(1 - <0...0| rho_trash |0...0>)`` measures exact Romero trash-register
      compression error (0 iff the trash register decouples cleanly into ``|0...0>``).
    """

    def __init__(
        self,
        in_qubits: int = 4,
        latent_qubits: int = 2,
        *,
        n_layers: int = 2,
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        iq = int(in_qubits)
        lq = int(latent_qubits)
        if not (1 <= lq < iq):
            raise ValueError(f"Require 1 <= latent_qubits < in_qubits, got latent={lq}, in={iq}")
        self.in_qubits: int = iq
        self.latent_qubits: int = lq
        self.trash_qubits: int = iq - lq
        self.n_layers: int = int(n_layers)
        self._orig_diff_method: str = str(diff_method).strip().lower()

        n_params = sum(2 * iq + len(_zz_brickwork_edges(iq, l, self.n_layers)) for l in range(self.n_layers))
        self.encoder_weights = nn.Parameter(torch.empty(n_params, dtype=torch.float32))
        nn.init.uniform_(self.encoder_weights, -0.7, 0.7)

        self.qdevice: Any = (
            create_device("default.statevector", wires=self.in_qubits) if device is None else device
        )
        self.qnode: QNode = self._build_qnode(self.qdevice)

    def _build_qnode(self, dev: Any) -> QNode:
        iq = self.in_qubits
        nl = self.n_layers

        def _qae_circuit(x: Any, w: Any) -> Any:
            for q in range(iq):
                RY(x[q], q)
            cursor = 0
            for l in range(nl):
                for q in range(iq):
                    RY(w[cursor], q)
                    RZ(w[cursor + 1], q)
                    cursor += 2
                for u, v in _zz_brickwork_edges(iq, l, nl):
                    IsingZZ(w[cursor], [u, v])
                    cursor += 1
            return probs(list(range(iq)))

        return QNode(
            _qae_circuit,
            dev,
            interface="torch",
            diff_method=_resolve_diff_method_for_device(self._orig_diff_method, dev),
        )

    def set_device(self, new_device: Any) -> QuantumAutoencoder:
        self.qdevice = new_device
        self.qnode = self._build_qnode(new_device)
        return self

    def _extract_from_full_probs(self, full_probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(latent_z, trash_zero_fidelity)`` from full computational-basis probs ``(B, 2^n)``."""
        bsz = full_probs.shape[0]
        p_nd = full_probs.reshape((bsz,) + (2,) * self.in_qubits)
        all_axes = tuple(range(1, self.in_qubits + 1))

        lat_z: list[torch.Tensor] = []
        for q in range(self.latent_qubits):
            sum_axes = tuple(ax for ax in all_axes if ax != q + 1)
            marg = torch.sum(p_nd, dim=sum_axes) if sum_axes else p_nd
            lat_z.append(marg[:, 0] - marg[:, 1])
        latent_features = torch.stack(lat_z, dim=-1)

        # Trash zero probability: index 0 on every trash wire latent_qubits..in_qubits-1, summed over latent wires
        idx: list[Any] = [slice(None)] * (self.in_qubits + 1)
        for tq in range(self.latent_qubits, self.in_qubits):
            idx[tq + 1] = 0
        trash_zero_slice = p_nd[tuple(idx)]  # shape (B, 2, ..., 2) over latent_qubits
        trash_zero_prob = torch.sum(trash_zero_slice, dim=tuple(range(1, self.latent_qubits + 1)))
        return latent_features, trash_zero_prob

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead_shape = tuple(x.shape[:-1])
        if int(x.shape[-1]) != self.in_qubits:
            raise ValueError(f"QuantumAutoencoder expects last dim {self.in_qubits}, got {x.shape[-1]}")
        flat_x = x.reshape(-1, self.in_qubits)
        bsz = int(flat_x.shape[0])

        if (
            isinstance(self.qdevice, StatevectorDevice)
            and getattr(self.qdevice, "shots", None) is None
            and self._orig_diff_method in ("auto", "backprop")
        ):
            state = torch_init_batch_state(bsz, self.in_qubits, device=flat_x.device)
            for q in range(self.in_qubits):
                state = torch_apply_1q_batch(state, torch_ry_mat(flat_x[:, q]), q, self.in_qubits)
            cursor = 0
            for l in range(self.n_layers):
                for q in range(self.in_qubits):
                    state = torch_apply_1q_batch(state, torch_ry_mat(self.encoder_weights[cursor]), q, self.in_qubits)
                    state = torch_apply_1q_batch(
                        state, torch_rz_mat(self.encoder_weights[cursor + 1]), q, self.in_qubits
                    )
                    cursor += 2
                for u, v in _zz_brickwork_edges(self.in_qubits, l, self.n_layers):
                    state = torch_apply_2q_batch(
                        state, torch_ising_zz_mat(self.encoder_weights[cursor]), (u, v), self.in_qubits
                    )
                    cursor += 1
            full_probs = (state.real * state.real + state.imag * state.imag).reshape(bsz, -1)
        else:
            w = self.encoder_weights.to(dtype=flat_x.dtype, device=flat_x.device)
            rows = [self.qnode(flat_x[i], w) for i in range(bsz)]
            full_probs = torch.stack(rows, dim=0)

        latent_flat, trash_fid = self._extract_from_full_probs(full_probs)
        latent_out = latent_flat.to(dtype=x.dtype).reshape(lead_shape + (self.latent_qubits,))
        trash_loss = torch.mean(1.0 - trash_fid).to(dtype=x.dtype)
        return latent_out, trash_loss


__all__ = [
    "QuantumAutoencoder",
    "QuantumConv1D",
    "QuantumConv2D",
]
