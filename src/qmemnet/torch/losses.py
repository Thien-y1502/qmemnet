"""Specialized Quantum Deep Learning Losses: Fidelity, SwapOverlap, KernelAlignment, PhysicsInformedPDE & MemoryDisturbance."""

from __future__ import annotations

import inspect
from typing import Any, Callable

import torch
import torch.nn as nn


def _apply_reduction(val: torch.Tensor, reduction: str) -> torch.Tensor:
    red = str(reduction).strip().lower()
    if red == "mean":
        return torch.mean(val)
    if red == "sum":
        return torch.sum(val)
    if red == "none":
        return val
    raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}")


# ---------------------------------------------------------------------------
# 1. FidelityLoss
# ---------------------------------------------------------------------------


class FidelityLoss(nn.Module):
    """Quantum state infidelity loss ``1 - F(rho, sigma)`` or ``1 - |<psi | phi>|^2``.

    Automatically handles:
    - Pure statevectors ``(..., D)`` (complex or real): ``1 - |<psi | phi>|^2``
    - Density matrices ``(..., D, D)``: exact differentiable Uhlmann fidelity
      ``F(rho, sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2``
    - Precomputed fidelity values ``(B,)`` when ``target is None``: ``1 - fidelity``.
    """

    def __init__(
        self,
        *,
        reduction: str = "mean",
        normalize: bool = False,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.reduction: str = str(reduction)
        self.normalize: bool = bool(normalize)
        self.eps: float = float(eps)

    def _uhlmann_fidelity(self, rho: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        rho_h = 0.5 * (rho + rho.conj().transpose(-1, -2))
        sig_h = 0.5 * (sigma + sigma.conj().transpose(-1, -2))
        eigvals, eigvecs = torch.linalg.eigh(rho_h)
        sqrt_eigs = torch.sqrt(torch.clamp(eigvals.real, min=self.eps))
        sqrt_rho = torch.matmul(eigvecs * sqrt_eigs.unsqueeze(-2), eigvecs.conj().transpose(-1, -2))
        m_mat = torch.matmul(torch.matmul(sqrt_rho, sig_h), sqrt_rho)
        m_h = 0.5 * (m_mat + m_mat.conj().transpose(-1, -2))
        m_eigs = torch.linalg.eigvalsh(m_h)
        tr_sqrt = torch.sum(torch.sqrt(torch.clamp(m_eigs.real, min=self.eps)), dim=-1)
        return torch.clamp(tr_sqrt * tr_sqrt, min=0.0, max=1.0)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if target is None:
            loss = 1.0 - pred.real if pred.is_complex() else 1.0 - pred
            return _apply_reduction(loss, self.reduction)

        if pred.ndim >= 2 and pred.shape[-1] == pred.shape[-2] and target.shape == pred.shape:
            # Density matrix Uhlmann fidelity
            fid = self._uhlmann_fidelity(pred, target)
            return _apply_reduction(1.0 - fid, self.reduction)

        # Pure statevector fidelity |<psi | phi>|^2
        inner = torch.sum(pred.conj() * target, dim=-1)
        fid = inner.real * inner.real + inner.imag * inner.imag if inner.is_complex() else inner * inner
        if self.normalize:
            n_p = torch.sum(pred.real * pred.real + pred.imag * pred.imag, dim=-1) if pred.is_complex() else torch.sum(pred * pred, dim=-1)
            n_t = torch.sum(target.real * target.real + target.imag * target.imag, dim=-1) if target.is_complex() else torch.sum(target * target, dim=-1)
            fid = fid / torch.clamp(n_p * n_t, min=self.eps)
        return _apply_reduction(1.0 - fid, self.reduction)


# ---------------------------------------------------------------------------
# 2. SwapOverlapLoss
# ---------------------------------------------------------------------------


class SwapOverlapLoss(nn.Module):
    """Two-copy SWAP / Bell overlap loss.

    - ``forward(overlap)`` (``target=None``): minimizes ``target_overlap - overlap`` (default ``1 - overlap``).
    - ``forward(overlap, target)``: minimizes squared error ``(overlap - target)^2`` when ``target`` is scalar/1D
      target overlaps, or ``1 - |<psi | phi>|^2`` when both inputs are complex statevectors.
    """

    def __init__(self, *, target_overlap: float = 1.0, reduction: str = "mean") -> None:
        super().__init__()
        self.target_overlap: float = float(target_overlap)
        self.reduction: str = str(reduction)

    def forward(
        self,
        overlap_or_psi: torch.Tensor,
        target_or_phi: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if target_or_phi is None:
            val = torch.abs(self.target_overlap - overlap_or_psi) if self.target_overlap != 1.0 else (1.0 - overlap_or_psi)
            return _apply_reduction(val, self.reduction)

        if overlap_or_psi.is_complex() or target_or_phi.is_complex():
            inner = torch.sum(overlap_or_psi.conj() * target_or_phi, dim=-1)
            ov = inner.real * inner.real + inner.imag * inner.imag
            return _apply_reduction(1.0 - ov, self.reduction)

        diff = overlap_or_psi - target_or_phi.to(dtype=overlap_or_psi.dtype, device=overlap_or_psi.device)
        return _apply_reduction(diff * diff, self.reduction)


# ---------------------------------------------------------------------------
# 3. KernelAlignmentLoss (Negative Centered Kernel Target Alignment -KTA)
# ---------------------------------------------------------------------------


class KernelAlignmentLoss(nn.Module):
    """Negative Centered Kernel Target Alignment ``-KTA(K, y)`` for trainable quantum kernels."""

    def __init__(self, *, centered: bool = True, eps: float = 1e-12) -> None:
        super().__init__()
        self.centered: bool = bool(centered)
        self.eps: float = float(eps)

    @staticmethod
    def _target_gram(y: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if y.ndim == 2 and y.shape[0] == y.shape[1]:
            return y.to(dtype=dtype, device=device)
        y_flat = y.reshape(-1).to(device=device)
        # Check if y is already {-1, +1} continuous/signed labels
        unique_vals = torch.unique(y_flat)
        if y_flat.is_floating_point() and unique_vals.numel() == 2 and torch.allclose(
            torch.sort(unique_vals).values, torch.tensor([-1.0, 1.0], dtype=y_flat.dtype, device=device)
        ):
            yf = y_flat.to(dtype=dtype)
            return torch.outer(yf, yf)
        # General class labels (binary {0,1} or multi-class): +1 if y_i == y_j else -1
        eq = (y_flat.unsqueeze(1) == y_flat.unsqueeze(0)).to(dtype=dtype)
        return 2.0 * eq - 1.0

    def forward(self, kernel_matrix: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if kernel_matrix.ndim != 2 or kernel_matrix.shape[0] != kernel_matrix.shape[1]:
            raise ValueError(f"kernel_matrix must be square (N, N), got {tuple(kernel_matrix.shape)}")
        n = int(kernel_matrix.shape[0])
        k_y = self._target_gram(targets, kernel_matrix.dtype, kernel_matrix.device)

        if self.centered:
            eye = torch.eye(n, dtype=kernel_matrix.dtype, device=kernel_matrix.device)
            h_mat = eye - torch.full((n, n), 1.0 / float(n), dtype=kernel_matrix.dtype, device=kernel_matrix.device)
            k_c = torch.matmul(torch.matmul(h_mat, kernel_matrix), h_mat)
            ky_c = torch.matmul(torch.matmul(h_mat, k_y), h_mat)
        else:
            k_c = kernel_matrix
            ky_c = k_y

        num = torch.sum(k_c * ky_c)
        denom = torch.sqrt(torch.sum(k_c * k_c) * torch.sum(ky_c * ky_c) + self.eps)
        kta = num / denom
        return -kta


# ---------------------------------------------------------------------------
# 4. PhysicsInformedPDELoss (Exact 1st & 2nd Order Autograd PDE Residual Loss)
# ---------------------------------------------------------------------------


class PhysicsInformedPDELoss(nn.Module):
    """Physics-Informed Quantum Neural Network (PI-QNN) PDE residual loss.

    Computes exact 1st-order (``du / dx``) and 2nd-order (``d^2 u / dx^2``) derivatives using
    ``torch.autograd.grad(..., create_graph=True)`` so ``loss.backward()`` backpropagates
    analytically through the differential operator into all quantum and classical weights!
    """

    def __init__(
        self,
        pde_residual_fn: Callable[..., torch.Tensor] | None = None,
        *,
        bc_weight: float = 1.0,
        ic_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.pde_residual_fn = pde_residual_fn
        self.bc_weight: float = float(bc_weight)
        self.ic_weight: float = float(ic_weight)

    @staticmethod
    def grad_1st(u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Compute exact 1st-order derivative ``du / dx`` retaining computation graph."""
        u_sum = u.sum()
        g = torch.autograd.grad(
            u_sum,
            x,
            create_graph=True,
            retain_graph=True,
        )[0]
        return g

    @staticmethod
    def grad_2nd(u: torch.Tensor, x: torch.Tensor, du: torch.Tensor | None = None) -> torch.Tensor:
        """Compute exact diagonal 2nd-order derivatives ``d^2 u / dx_j^2`` retaining graph."""
        first = PhysicsInformedPDELoss.grad_1st(u, x) if du is None else du
        if x.ndim == 1:
            return torch.autograd.grad(first.sum(), x, create_graph=True, retain_graph=True)[0]
        d = int(x.shape[-1])
        cols: list[torch.Tensor] = []
        for j in range(d):
            g2_j = torch.autograd.grad(
                first[..., j].sum(),
                x,
                create_graph=True,
                retain_graph=True,
            )[0][..., j]
            cols.append(g2_j)
        return torch.stack(cols, dim=-1)

    def forward(
        self,
        model_or_u: nn.Module | Callable[[torch.Tensor], torch.Tensor] | torch.Tensor,
        x_colloc: torch.Tensor,
        *,
        pde_residual_fn: Callable[..., torch.Tensor] | None = None,
        x_bc: torch.Tensor | None = None,
        u_bc: torch.Tensor | None = None,
        x_ic: torch.Tensor | None = None,
        u_ic: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if callable(model_or_u):
            x_req = x_colloc if x_colloc.requires_grad else x_colloc.detach().clone().requires_grad_(True)
            u = model_or_u(x_req)
        else:
            if not x_colloc.requires_grad:
                raise ValueError("x_colloc must have requires_grad=True when passing precomputed tensor u")
            x_req = x_colloc
            u = model_or_u

        du = self.grad_1st(u, x_req)
        d2u = self.grad_2nd(u, x_req, du=du)

        res_fn = pde_residual_fn if pde_residual_fn is not None else self.pde_residual_fn
        if res_fn is None:
            # Default: Laplace residual sum_j d^2 u / dx_j^2 = 0
            residual = d2u.sum(dim=-1, keepdim=True) if d2u.ndim >= 2 else d2u
        else:
            n_args = len(inspect.signature(res_fn).parameters)
            if n_args >= 4:
                residual = res_fn(x_req, u, du, d2u)
            elif n_args == 3:
                residual = res_fn(u, du, d2u)
            else:
                residual = res_fn(u, x_req)

        loss = torch.mean(residual * residual)

        if callable(model_or_u) and x_bc is not None and u_bc is not None:
            pred_bc = model_or_u(x_bc)
            loss = loss + self.bc_weight * torch.mean((pred_bc - u_bc.to(dtype=pred_bc.dtype, device=pred_bc.device)) ** 2)

        if callable(model_or_u) and x_ic is not None and u_ic is not None:
            pred_ic = model_or_u(x_ic)
            loss = loss + self.ic_weight * torch.mean((pred_ic - u_ic.to(dtype=pred_ic.dtype, device=pred_ic.device)) ** 2)

        return loss


# ---------------------------------------------------------------------------
# 5. MemoryDisturbanceLoss (Penalizes Memory Drift on Closed/Distractor Steps)
# ---------------------------------------------------------------------------


class MemoryDisturbanceLoss(nn.Module):
    """Penalizes undesired quantum memory drift on closed / distractor sequence steps.

    Supports:
    - Density matrices ``(..., D, D)`` via Hilbert-Schmidt disturbance
      ``0.5 * ||rho_t - rho_{t-1}||_F^2 = 0.5 * (Tr(rho_t^2) + Tr(rho_{t-1}^2) - 2 Re Tr(rho_t rho_{t-1}))``
    - Pure complex statevectors ``(..., D)`` via infidelity ``1 - |<psi_t | psi_{t-1}>|^2``
    - Real memory trajectory features ``(B, T, F)`` or ``(B, F)`` via squared drift ``mean((h_t - h_{t-1})^2)``.
    """

    def __init__(self, *, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction: str = str(reduction)

    def forward(
        self,
        states_curr: torch.Tensor,
        states_prev: torch.Tensor | None = None,
        closed_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if states_prev is None:
            # Single sequence tensor (B, T, ...) -> compare adjacent steps t vs t-1
            if states_curr.ndim < 3:
                raise ValueError(
                    "When states_prev is None, states_curr must have shape (B, T, ...) with T >= 2"
                )
            curr = states_curr[:, 1:]
            prev = states_curr[:, :-1]
        else:
            curr = states_curr
            prev = states_prev

        if curr.is_complex() and curr.ndim >= 2 and curr.shape[-1] == curr.shape[-2]:
            # Exact Hilbert-Schmidt / two-copy overlap disturbance 0.5 * ||rho_t - rho_{t-1}||_F^2
            diff = curr - prev
            dist = 0.5 * torch.sum(diff.real * diff.real + diff.imag * diff.imag, dim=(-2, -1))
        elif curr.is_complex():
            inner = torch.sum(curr.conj() * prev, dim=-1)
            dist = 1.0 - (inner.real * inner.real + inner.imag * inner.imag)
        else:
            diff = curr - prev
            dist = torch.mean(diff * diff, dim=-1)

        if closed_mask is not None:
            mask = closed_mask.to(dtype=dist.dtype, device=dist.device)
            if mask.shape != dist.shape:
                mask = mask.reshape(dist.shape)
            denom = torch.clamp(torch.sum(mask), min=1.0)
            if self.reduction == "sum":
                return torch.sum(dist * mask)
            if self.reduction == "none":
                return dist * mask
            return torch.sum(dist * mask) / denom

        return _apply_reduction(dist, self.reduction)


__all__ = [
    "FidelityLoss",
    "KernelAlignmentLoss",
    "MemoryDisturbanceLoss",
    "PhysicsInformedPDELoss",
    "SwapOverlapLoss",
]
