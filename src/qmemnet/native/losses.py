"""Quantum-native loss functions working in pure NumPy/SciPy AND optional PyTorch complex128 autograd."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..qinfo.metrics import state_fidelity as _qinfo_state_fidelity
from ..qinfo.metrics import trace_distance as _qinfo_trace_distance
from .state_tensor import QuantumStateTensor, coerce_state_tensor


def _is_torch_tensor(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.startswith("torch") and cls.__name__ in ("Tensor", "Parameter")


def _torch_to_density(x: Any) -> Any:
    import torch

    t = x.to(dtype=torch.complex128)
    if t.ndim == 1:
        norm = torch.linalg.vector_norm(t)
        t = t / torch.clamp(norm, min=1e-15)
        return torch.outer(t, t.conj())
    if t.ndim == 2:
        return 0.5 * (t + t.conj().T)
    raise ValueError(f"Expected 1D statevector or 2D density matrix tensor, got shape {tuple(t.shape)}")


def _torch_uhlmann_fidelity(a: Any, b: Any, eps: float = 1e-12) -> Any:
    import torch

    at = a.to(dtype=torch.complex128)
    bt = b.to(dtype=torch.complex128)
    if at.ndim == 1 and bt.ndim == 1:
        na = at / torch.clamp(torch.linalg.vector_norm(at), min=1e-15)
        nb = bt / torch.clamp(torch.linalg.vector_norm(bt), min=1e-15)
        overlap = torch.vdot(na, nb)
        return torch.clamp((overlap.real * overlap.real + overlap.imag * overlap.imag), 0.0, 1.0)
    if at.ndim == 1 and bt.ndim == 2:
        na = at / torch.clamp(torch.linalg.vector_norm(at), min=1e-15)
        val = torch.vdot(na, bt @ na).real
        return torch.clamp(val, 0.0, 1.0)
    if at.ndim == 2 and bt.ndim == 1:
        nb = bt / torch.clamp(torch.linalg.vector_norm(bt), min=1e-15)
        val = torch.vdot(nb, at @ nb).real
        return torch.clamp(val, 0.0, 1.0)

    rho = 0.5 * (at + at.conj().T)
    sig = 0.5 * (bt + bt.conj().T)
    # Fast exact path with zero sqrt(eps) bias whenever either density matrix is pure (Tr(rho^2) ~ 1)
    purity_r = torch.real(torch.sum(rho * rho.conj()))
    purity_s = torch.real(torch.sum(sig * sig.conj()))
    if float(purity_r.detach().item()) >= 1.0 - 1e-9 or float(purity_s.detach().item()) >= 1.0 - 1e-9:
        return torch.clamp(torch.real(torch.sum(rho.conj() * sig)), 0.0, 1.0)

    eig_r, vec_r = torch.linalg.eigh(rho)
    er_real = eig_r.real
    sqrt_er = torch.where(er_real > 1e-15, torch.sqrt(torch.clamp(er_real, min=1e-15)), torch.zeros_like(er_real))
    sqrt_r = (vec_r * sqrt_er.to(torch.complex128).unsqueeze(0)) @ vec_r.conj().T
    inner = sqrt_r @ sig @ sqrt_r
    inner = 0.5 * (inner + inner.conj().T)
    eig_in = torch.linalg.eigvalsh(inner).real
    sqrt_in = torch.where(eig_in > 1e-15, torch.sqrt(torch.clamp(eig_in, min=1e-15)), torch.zeros_like(eig_in))
    fid = torch.sum(sqrt_in) ** 2
    return torch.clamp(fid, 0.0, 1.0)


def _numpy_state_pair(a: Any, b: Any) -> tuple[QuantumStateTensor, QuantumStateTensor]:
    sa = coerce_state_tensor(a)
    sb = coerce_state_tensor(b)
    if sa.num_qubits != sb.num_qubits:
        raise ValueError(f"State qubit mismatch: {sa.num_qubits} vs {sb.num_qubits}")
    return sa, sb


class PureStateFidelityLoss:
    """Infidelity loss ``L(rho, sigma) = 1 - F(rho, sigma)`` in ``[0, 1]``."""

    def __init__(self, *, eps: float = 1e-12) -> None:
        self.eps: float = float(eps)

    def __call__(self, predicted: Any, target: Any) -> Any:
        if _is_torch_tensor(predicted) or _is_torch_tensor(target):
            import torch

            p = predicted if _is_torch_tensor(predicted) else torch.tensor(
                coerce_state_tensor(predicted).density_matrix(), dtype=torch.complex128
            )
            t = target if _is_torch_tensor(target) else torch.tensor(
                coerce_state_tensor(target).density_matrix(), dtype=torch.complex128
            )
            return 1.0 - _torch_uhlmann_fidelity(p, t, eps=self.eps)

        sa, sb = _numpy_state_pair(predicted, target)
        return float(np.clip(1.0 - sa.fidelity(sb), 0.0, 1.0))


class BuresDistanceLoss:
    """Exact Bures distance ``D_B(rho, sigma) = sqrt(2 * (1 - sqrt(F(rho, sigma))))``."""

    def __init__(self, *, squared: bool = False, eps: float = 1e-12) -> None:
        self.squared: bool = bool(squared)
        self.eps: float = float(eps)

    def __call__(self, predicted: Any, target: Any) -> Any:
        if _is_torch_tensor(predicted) or _is_torch_tensor(target):
            import torch

            p = predicted if _is_torch_tensor(predicted) else torch.tensor(
                coerce_state_tensor(predicted).density_matrix(), dtype=torch.complex128
            )
            t = target if _is_torch_tensor(target) else torch.tensor(
                coerce_state_tensor(target).density_matrix(), dtype=torch.complex128
            )
            fid = _torch_uhlmann_fidelity(p, t, eps=self.eps)
            d_sq = torch.clamp(2.0 * (1.0 - torch.sqrt(torch.clamp(fid, min=self.eps))), min=0.0)
            if self.squared:
                return d_sq
            return torch.sqrt(d_sq + self.eps)

        sa, sb = _numpy_state_pair(predicted, target)
        fid = float(np.clip(sa.fidelity(sb), 0.0, 1.0))
        d_sq = max(0.0, 2.0 * (1.0 - math.sqrt(fid)))
        return float(d_sq if self.squared else math.sqrt(d_sq))


class TraceDistanceLoss:
    """Exact trace distance ``D_tr(rho, sigma) = 0.5 * ||rho - sigma||_1`` in ``[0, 1]``."""

    def __init__(self, *, eps: float = 1e-12) -> None:
        self.eps: float = float(eps)

    def __call__(self, predicted: Any, target: Any) -> Any:
        if _is_torch_tensor(predicted) or _is_torch_tensor(target):
            import torch

            p = predicted if _is_torch_tensor(predicted) else torch.tensor(
                coerce_state_tensor(predicted).density_matrix(), dtype=torch.complex128
            )
            t = target if _is_torch_tensor(target) else torch.tensor(
                coerce_state_tensor(target).density_matrix(), dtype=torch.complex128
            )
            if p.ndim == 1 and t.ndim == 1:
                fid = _torch_uhlmann_fidelity(p, t, eps=self.eps)
                return torch.sqrt(torch.clamp(1.0 - fid, min=0.0) + self.eps)
            diff = _torch_to_density(p) - _torch_to_density(t)
            diff = 0.5 * (diff + diff.conj().T)
            eigs = torch.linalg.eigvalsh(diff).real
            return torch.clamp(0.5 * torch.sum(torch.abs(eigs)), 0.0, 1.0)

        sa, sb = _numpy_state_pair(predicted, target)
        a = sa.statevector() if sa.is_pure and sb.is_pure else sa.density_matrix()
        b = sb.statevector() if sa.is_pure and sb.is_pure else sb.density_matrix()
        return float(_qinfo_trace_distance(a, b))


class QuantumRelativeEntropyLoss:
    """Exact Umegaki quantum relative entropy ``S(rho || sigma) = Tr[rho (log rho - log sigma)]``."""

    def __init__(self, *, base: float = math.e, eps: float = 1e-12) -> None:
        b = float(base)
        if not math.isfinite(b) or b <= 0.0 or math.isclose(b, 1.0, abs_tol=1e-12):
            raise ValueError(f"Logarithm base must be finite, > 0, and != 1, got {base}")
        self.base: float = b
        self.eps: float = float(eps)

    def __call__(self, rho: Any, sigma: Any) -> Any:
        scale = 1.0 / math.log(self.base)
        if _is_torch_tensor(rho) or _is_torch_tensor(sigma):
            import torch

            r = _torch_to_density(
                rho
                if _is_torch_tensor(rho)
                else torch.tensor(coerce_state_tensor(rho).density_matrix(), dtype=torch.complex128)
            )
            s = _torch_to_density(
                sigma
                if _is_torch_tensor(sigma)
                else torch.tensor(coerce_state_tensor(sigma).density_matrix(), dtype=torch.complex128)
            )
            er, vr = torch.linalg.eigh(r)
            es, vs = torch.linalg.eigh(s)
            er_pos = torch.clamp(er.real, min=self.eps)
            es_pos = torch.clamp(es.real, min=self.eps)
            log_r = (vr * torch.log(er_pos).to(torch.complex128).unsqueeze(0)) @ vr.conj().T
            log_s = (vs * torch.log(es_pos).to(torch.complex128).unsqueeze(0)) @ vs.conj().T
            val = torch.real(torch.trace(r @ (log_r - log_s))) * scale
            return torch.clamp(val, min=0.0)

        sa, sb = _numpy_state_pair(rho, sigma)
        r_mat = sa.density_matrix()
        s_mat = sb.density_matrix()
        er, vr = np.linalg.eigh(0.5 * (r_mat + r_mat.conj().T))
        es, vs = np.linalg.eigh(0.5 * (s_mat + s_mat.conj().T))
        er_clean = np.clip(np.real(er), 0.0, None)
        es_clean = np.clip(np.real(es), self.eps, None)
        # -S(rho) = sum_{e > 0} e log e
        nz = er_clean > 1e-15
        term_r = float(np.sum(er_clean[nz] * np.log(er_clean[nz])))
        # -Tr[rho log sigma]
        log_s = (vs * np.log(es_clean)[None, :]) @ vs.conj().T
        term_s = float(np.real(np.trace(r_mat @ log_s)))
        return max(0.0, (term_r - term_s) * scale)


class MMDLoss:
    """Multi-scale Gaussian RBF Maximum Mean Discrepancy squared loss for Born machines (Liu & Wang 2018).

    ``L_MMD(p, q) = (p - q)^T K (p - q) = E_{p,p}[K] - 2 E_{p,q}[K] + E_{q,q}[K]``
    where ``K(x, y) = (1 / |sigmas|) sum_{sigma} exp(-d(x, y) / (2 sigma^2))``.
    """

    def __init__(
        self,
        sigmas: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
        *,
        metric: str = "hamming",
    ) -> None:
        s_vals = tuple(float(s) for s in sigmas)
        if not s_vals or any((not math.isfinite(s)) or s <= 0.0 for s in s_vals):
            raise ValueError(f"sigmas must be positive finite floats, got {sigmas}")
        m = str(metric).strip().lower()
        if m not in ("hamming", "integer"):
            raise ValueError(f"metric must be 'hamming' or 'integer', got {metric!r}")
        self.sigmas: tuple[float, ...] = s_vals
        self.metric: str = m
        self._kernel_cache: dict[int, np.ndarray] = {}

    def kernel_matrix(self, dim: int) -> np.ndarray:
        """Build (and cache) the exact symmetric positive-definite ``(dim, dim)`` kernel matrix ``K``."""
        d = int(dim)
        if d < 2:
            raise ValueError(f"Distribution dimension must be >= 2, got {dim}")
        if d in self._kernel_cache:
            return self._kernel_cache[d]

        if self.metric == "hamming":
            n_bits = max(1, (d - 1).bit_length())
            idx = np.arange(d, dtype=np.int64)
            bits = np.stack([(idx >> (n_bits - 1 - b)) & 1 for b in range(n_bits)], axis=1).astype(np.float64)
            # Squared Euclidean distance on {0,1}^n equals Hamming distance d_H(x, y)
            diff = bits[:, None, :] - bits[None, :, :]
            sq_dist = np.sum(diff * diff, axis=-1)
        else:
            x = np.arange(d, dtype=np.float64)
            sq_dist = (x[:, None] - x[None, :]) ** 2

        k_mat = np.zeros((d, d), dtype=np.float64)
        for sigma in self.sigmas:
            k_mat += np.exp(-sq_dist / (2.0 * sigma * sigma))
        k_mat /= float(len(self.sigmas))
        self._kernel_cache[d] = k_mat
        return k_mat

    def gradient_wrt_probs(self, p: np.ndarray | Sequence[float], q: np.ndarray | Sequence[float]) -> np.ndarray:
        """Return exact ``d L_MMD / dp = 2 * K @ (p - q)``."""
        pv = np.asarray(p, dtype=np.float64).reshape(-1)
        qv = np.asarray(q, dtype=np.float64).reshape(-1)
        if pv.shape != qv.shape:
            raise ValueError(f"Probability shape mismatch: {pv.shape} vs {qv.shape}")
        k_mat = self.kernel_matrix(pv.size)
        return 2.0 * (k_mat @ (pv - qv))

    def __call__(self, p: Any, q: Any) -> Any:
        if _is_torch_tensor(p) or _is_torch_tensor(q):
            import torch

            pt = (p if _is_torch_tensor(p) else torch.as_tensor(p, dtype=torch.float64)).reshape(-1).to(torch.float64)
            qt = (q if _is_torch_tensor(q) else torch.as_tensor(q, dtype=torch.float64)).reshape(-1).to(torch.float64)
            if pt.shape != qt.shape:
                raise ValueError(f"Probability shape mismatch: {tuple(pt.shape)} vs {tuple(qt.shape)}")
            k_t = torch.as_tensor(self.kernel_matrix(int(pt.numel())), dtype=torch.float64, device=pt.device)
            diff = pt - qt
            return torch.clamp(diff @ (k_t @ diff), min=0.0)

        pv = np.asarray(p, dtype=np.float64).reshape(-1)
        qv = np.asarray(q, dtype=np.float64).reshape(-1)
        if pv.shape != qv.shape:
            raise ValueError(f"Probability shape mismatch: {pv.shape} vs {qv.shape}")
        k_mat = self.kernel_matrix(pv.size)
        diff = pv - qv
        return max(0.0, float(diff @ (k_mat @ diff)))


__all__ = [
    "BuresDistanceLoss",
    "MMDLoss",
    "PureStateFidelityLoss",
    "QuantumRelativeEntropyLoss",
    "TraceDistanceLoss",
]
