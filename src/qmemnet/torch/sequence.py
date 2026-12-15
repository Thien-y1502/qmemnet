"""Quantum Sequence & Memory Modules: QuantumMemoryCell, QuantumLSTM, QuantumGRU."""

from __future__ import annotations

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
from ..measurements import bell_overlap, expval
from ..ops import IsingZZ, PauliZ, RY, RZ
from ..qnode import QNode
from .core_layers import QuantumLinear, _zz_brickwork_edges
from .layer import _resolve_diff_method_for_device


# ---------------------------------------------------------------------------
# 9. QuantumMemoryCell (Coherent Stinespring Density Propagation + Two-Copy Bell Readout)
# ---------------------------------------------------------------------------


class QuantumMemoryCell(nn.Module):
    """Recurrent Quantum Memory Cell propagating a persistent coherent quantum memory state across ``t = 1..T``.

    On analytic statevector devices, implements the exact trace-preserving Stinespring memory channel:
      1. ``rho_joint = rho_{mem, t-1} (x) |phi(x_t)><phi(x_t)|``
      2. ``rho'_joint = U_mem(theta) rho_joint U_mem(theta)^dag``
      3. ``rho_{mem, t} = Tr_{input}(rho'_joint)``
      4. Two-copy Bell-overlap readouts: ``Tr(rho_{mem, t} rho_ref(phi))`` (probe overlap),
         ``Tr(rho_{mem, t}^2)`` (exact 2-copy memory purity), and local Pauli-Z expectations
         ``[<Z_0>, ..., <Z_{m-1}>]``.

    On hardware/replay QPUs (via ``.set_device(qpu_dev)``), executes an explicit two-copy
    ``bell_overlap`` + Pauli-Z QNode circuit encoding the recurrent memory representation.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        memory_qubits: int = 2,
        input_qubits: int = 2,
        n_layers: int = 1,
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.input_dim: int = int(input_dim)
        self.memory_qubits: int = int(memory_qubits)
        self.input_qubits: int = int(input_qubits)
        self.total_qubits: int = self.memory_qubits + self.input_qubits
        self.n_layers: int = int(n_layers)
        self.out_dim: int = self.memory_qubits + 2  # [<Z_0..Z_{m-1}>, bell_probe_overlap, purity]
        self._orig_diff_method: str = str(diff_method).strip().lower()

        self.in_proj = nn.Linear(self.input_dim, self.input_qubits)

        n_write_params = sum(
            2 * self.total_qubits + len(_zz_brickwork_edges(self.total_qubits, l, self.n_layers))
            for l in range(self.n_layers)
        )
        self.mem_weights = nn.Parameter(torch.empty(n_write_params, dtype=torch.float32))
        nn.init.uniform_(self.mem_weights, -0.7, 0.7)

        # Trainable reference probe unitary parameters preparing |psi_ref> on memory_qubits
        self.probe_weights = nn.Parameter(torch.empty(2 * self.memory_qubits, dtype=torch.float32))
        nn.init.uniform_(self.probe_weights, -0.7, 0.7)

        self.qdevice: Any = (
            create_device("default.statevector", wires=max(self.total_qubits, 2 * self.memory_qubits))
            if device is None
            else device
        )
        self.qnode_step: QNode = self._build_qpu_step_qnode(self.qdevice)
        self.qnode_bell: QNode = self._build_qpu_bell_qnode(self.qdevice)
        self.last_memory_states: list[torch.Tensor] = []

    def _build_qpu_step_qnode(self, dev: Any) -> QNode:
        m = self.memory_qubits
        k = self.input_qubits
        tot = self.total_qubits
        nl = self.n_layers

        def _step_circ(mem_ang: Any, x_ang: Any, w: Any) -> list[Any]:
            for q in range(m):
                RY(mem_ang[q], q)
            for j in range(k):
                RY(x_ang[j], m + j)
            cursor = 0
            for l in range(nl):
                for q in range(tot):
                    RY(w[cursor], q)
                    RZ(w[cursor + 1], q)
                    cursor += 2
                for u, v in _zz_brickwork_edges(tot, l, nl):
                    IsingZZ(w[cursor], [u, v])
                    cursor += 1
            return [expval(PauliZ(q)) for q in range(m)]

        return QNode(
            _step_circ,
            dev,
            interface="torch",
            diff_method=_resolve_diff_method_for_device(self._orig_diff_method, dev),
        )

    def _build_qpu_bell_qnode(self, dev: Any) -> QNode:
        m = self.memory_qubits

        def _bell_circ(mem_ang: Any, probe_w: Any) -> Any:
            for q in range(m):
                RY(mem_ang[q], q)
                RY(probe_w[2 * q], m + q)
                RZ(probe_w[2 * q + 1], m + q)
            return bell_overlap(list(range(m)), list(range(m, 2 * m)))

        return QNode(
            _bell_circ,
            dev,
            interface="torch",
            diff_method=_resolve_diff_method_for_device(self._orig_diff_method, dev),
        )

    def set_device(self, new_device: Any) -> QuantumMemoryCell:
        self.qdevice = new_device
        self.qnode_step = self._build_qpu_step_qnode(new_device)
        self.qnode_bell = self._build_qpu_bell_qnode(new_device)
        return self

    def _build_write_unitary_torch(self, device: torch.device | None) -> torch.Tensor:
        """Build exact ``2^{m+k} x 2^{m+k}`` unitary ``U_mem(theta)`` in ``torch.complex128``."""
        tot = self.total_qubits
        dim = 1 << tot
        # Evolve computational basis states as a batch of size `dim` -> columns of U_mem!
        basis = torch.eye(dim, dtype=torch.complex128, device=device).reshape((dim,) + (2,) * tot)
        cursor = 0
        for l in range(self.n_layers):
            for q in range(tot):
                basis = torch_apply_1q_batch(basis, torch_ry_mat(self.mem_weights[cursor]), q, tot)
                basis = torch_apply_1q_batch(basis, torch_rz_mat(self.mem_weights[cursor + 1]), q, tot)
                cursor += 2
            for u, v in _zz_brickwork_edges(tot, l, self.n_layers):
                basis = torch_apply_2q_batch(basis, torch_ising_zz_mat(self.mem_weights[cursor]), (u, v), tot)
                cursor += 1
        # basis[j] = U |j>, so U[:, j] = basis[j] -> transpose(0, 1)
        return basis.reshape(dim, dim).transpose(0, 1)

    def _build_probe_density_torch(self, device: torch.device | None) -> torch.Tensor:
        m = self.memory_qubits
        psi = torch_init_batch_state(1, m, device=device)
        for q in range(m):
            psi = torch_apply_1q_batch(psi, torch_ry_mat(self.probe_weights[2 * q]), q, m)
            psi = torch_apply_1q_batch(psi, torch_rz_mat(self.probe_weights[2 * q + 1]), q, m)
        vec = psi.reshape(-1)
        return torch.outer(vec, vec.conj())  # (2^m, 2^m)

    def _encode_input_state_torch(self, x_ang: torch.Tensor) -> torch.Tensor:
        bsz = int(x_ang.shape[0])
        k = self.input_qubits
        psi = torch_init_batch_state(bsz, k, device=x_ang.device)
        for j in range(k):
            psi = torch_apply_1q_batch(psi, torch_ry_mat(x_ang[:, j]), j, k)
            psi = torch_apply_1q_batch(psi, torch_rz_mat(0.5 * x_ang[:, j]), j, k)
        return psi.reshape(bsz, 1 << k)

    def _step_analytic_torch(
        self,
        x_ang: torch.Tensor,
        rho_prev: torch.Tensor,
        u_write: torch.Tensor,
        rho_probe: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact batched Stinespring step ``(B, D_m, D_m) -> (out (B, m+2), rho_next (B, D_m, D_m))``."""
        bsz = int(x_ang.shape[0])
        dm = 1 << self.memory_qubits
        dk = 1 << self.input_qubits
        dtot = dm * dk

        psi_in = self._encode_input_state_torch(x_ang)  # (B, dk)
        rho_in = torch.einsum("bi,bj->bij", psi_in, psi_in.conj())  # (B, dk, dk)

        # Product state rho_joint = rho_prev (x) rho_in -> shape (B, dm, dk, dm, dk) -> (B, dtot, dtot)
        rho_joint = torch.einsum("bij,bkl->bikjl", rho_prev, rho_in).reshape(bsz, dtot, dtot)
        # Unitary evolution: U rho U^dag
        u_dag = u_write.conj().transpose(0, 1)
        rho_evolved = torch.matmul(torch.matmul(u_write.unsqueeze(0), rho_joint), u_dag.unsqueeze(0))

        # Exact partial trace over input register (size dk) -> rho_next (B, dm, dm)
        rho_next = torch.einsum("bikjk->bij", rho_evolved.reshape(bsz, dm, dk, dm, dk))

        # Local Pauli-Z expectations on memory qubits from diag(rho_next)
        diag_probs = torch.real(torch.diagonal(rho_next, dim1=-2, dim2=-1)).reshape((bsz,) + (2,) * self.memory_qubits)
        all_axes = tuple(range(1, self.memory_qubits + 1))
        z_vals: list[torch.Tensor] = []
        for q in range(self.memory_qubits):
            sum_axes = tuple(ax for ax in all_axes if ax != q + 1)
            marg = torch.sum(diag_probs, dim=sum_axes) if sum_axes else diag_probs
            z_vals.append(marg[:, 0] - marg[:, 1])

        # Exact two-copy Bell overlap with probe: Tr(rho_next rho_probe)
        bell_probe = torch.real(torch.einsum("bij,ji->b", rho_next, rho_probe))
        # Exact two-copy self-overlap (memory purity): Tr(rho_next^2)
        purity = torch.real(torch.einsum("bij,bji->b", rho_next, rho_next))

        feats = torch.stack(z_vals + [bell_probe, purity], dim=-1).to(dtype=x_ang.dtype)
        return feats, rho_next

    def init_state(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Initialize memory register state (``|0><0|`` density matrix on statevector, zero angles on QPU)."""
        if self._use_analytic_stinespring():
            dm = 1 << self.memory_qubits
            rho0 = torch.zeros((batch_size, dm, dm), dtype=torch.complex128, device=device)
            rho0[:, 0, 0] = 1.0 + 0.0j
            return rho0
        return torch.zeros((batch_size, self.memory_qubits), dtype=dtype, device=device)

    def _use_analytic_stinespring(self) -> bool:
        return (
            isinstance(self.qdevice, StatevectorDevice)
            and getattr(self.qdevice, "shots", None) is None
            and self._orig_diff_method in ("auto", "backprop")
        )

    def _step_qpu(
        self,
        x_ang: torch.Tensor,
        mem_angles: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = int(x_ang.shape[0])
        w = self.mem_weights.to(dtype=x_ang.dtype, device=x_ang.device)
        pw = self.probe_weights.to(dtype=x_ang.dtype, device=x_ang.device)
        z_rows = [self.qnode_step(mem_angles[i], x_ang[i], w) for i in range(bsz)]
        z_mat = torch.stack(z_rows, dim=0).to(dtype=x_ang.dtype, device=x_ang.device)
        next_angles = torch.acos(torch.clamp(z_mat, -0.999999, 0.999999))
        bell_rows = [self.qnode_bell(next_angles[i], pw) for i in range(bsz)]
        bell_vec = torch.stack(bell_rows, dim=0).to(dtype=x_ang.dtype, device=x_ang.device)
        purity_est = torch.mean(0.5 * (1.0 + z_mat * z_mat), dim=-1)
        out = torch.cat([z_mat, bell_vec.unsqueeze(-1), purity_est.unsqueeze(-1)], dim=-1)
        return out, next_angles

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 1 step for ``(B, D)`` or full sequence for ``(B, T, D)`` -> ``(outputs, final_state)``."""
        if x.ndim == 2:
            bsz = int(x.shape[0])
            cur_state = self.init_state(bsz, dtype=x.dtype, device=x.device) if state is None else state
            x_ang = self.in_proj(x)
            if self._use_analytic_stinespring():
                u_write = self._build_write_unitary_torch(x.device)
                rho_probe = self._build_probe_density_torch(x.device)
                out, next_state = self._step_analytic_torch(x_ang, cur_state, u_write, rho_probe)
                self.last_memory_states = [cur_state, next_state]
                return out, next_state
            out, next_state = self._step_qpu(x_ang, cur_state)
            self.last_memory_states = [cur_state, next_state]
            return out, next_state

        if x.ndim == 3:
            bsz, seq_len, _ = x.shape
            cur_state = self.init_state(bsz, dtype=x.dtype, device=x.device) if state is None else state
            outputs: list[torch.Tensor] = []
            self.last_memory_states = []
            if self._use_analytic_stinespring():
                u_write = self._build_write_unitary_torch(x.device)
                rho_probe = self._build_probe_density_torch(x.device)
                for t in range(seq_len):
                    x_ang = self.in_proj(x[:, t, :])
                    out_t, cur_state = self._step_analytic_torch(x_ang, cur_state, u_write, rho_probe)
                    outputs.append(out_t)
                    self.last_memory_states.append(cur_state)
            else:
                for t in range(seq_len):
                    x_ang = self.in_proj(x[:, t, :])
                    out_t, cur_state = self._step_qpu(x_ang, cur_state)
                    outputs.append(out_t)
                    self.last_memory_states.append(cur_state)
            return torch.stack(outputs, dim=1), cur_state

        raise ValueError(f"QuantumMemoryCell expects (B, D) or (B, T, D), got shape {tuple(x.shape)}")


# ---------------------------------------------------------------------------
# 10. QuantumLSTM (4 Quantum-Circuit-Driven Gates: f_t, i_t, g_t, o_t)
# ---------------------------------------------------------------------------


class QuantumLSTM(nn.Module):
    """Full gated Quantum LSTM (Chen et al. 2022) mapping ``(B, T, D) -> (outputs, (h_n, c_n))``."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 1,
        ansatz: str = "zz_brickwork",
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.input_dim: int = int(input_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)

        cat_dim = self.input_dim + self.hidden_dim
        self.vqc_forget = QuantumLinear(
            cat_dim, self.hidden_dim, n_qubits=n_qubits, n_layers=n_layers, ansatz=ansatz, device=device, diff_method=diff_method
        )
        self.vqc_input = QuantumLinear(
            cat_dim, self.hidden_dim, n_qubits=n_qubits, n_layers=n_layers, ansatz=ansatz, device=device, diff_method=diff_method
        )
        self.vqc_update = QuantumLinear(
            cat_dim, self.hidden_dim, n_qubits=n_qubits, n_layers=n_layers, ansatz=ansatz, device=device, diff_method=diff_method
        )
        self.vqc_output = QuantumLinear(
            cat_dim, self.hidden_dim, n_qubits=n_qubits, n_layers=n_layers, ansatz=ansatz, device=device, diff_method=diff_method
        )
        self.qdevice: Any = self.vqc_forget.qdevice

    def set_device(self, new_device: Any) -> QuantumLSTM:
        self.qdevice = new_device
        for vqc in (self.vqc_forget, self.vqc_input, self.vqc_update, self.vqc_output):
            vqc.set_device(new_device)
        return self

    def forward(
        self,
        x: torch.Tensor,
        hx: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if x.ndim != 3:
            raise ValueError(f"QuantumLSTM expects (B, T, D), got shape {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape
        if hx is None:
            h_t = torch.zeros((bsz, self.hidden_dim), dtype=x.dtype, device=x.device)
            c_t = torch.zeros((bsz, self.hidden_dim), dtype=x.dtype, device=x.device)
        else:
            h_t, c_t = hx

        outputs: list[torch.Tensor] = []
        for t in range(seq_len):
            v_t = torch.cat([x[:, t, :], h_t], dim=-1)
            f_t = torch.sigmoid(self.vqc_forget(v_t))
            i_t = torch.sigmoid(self.vqc_input(v_t))
            g_t = torch.tanh(self.vqc_update(v_t))
            o_t = torch.sigmoid(self.vqc_output(v_t))
            c_t = f_t * c_t + i_t * g_t
            h_t = o_t * torch.tanh(c_t)
            outputs.append(h_t)

        return torch.stack(outputs, dim=1), (h_t, c_t)


# ---------------------------------------------------------------------------
# 11. QuantumGRU (3 Quantum-Circuit-Driven Gates: z_t, r_t, h_tilde)
# ---------------------------------------------------------------------------


class QuantumGRU(nn.Module):
    """Full gated Quantum GRU mapping ``(B, T, D) -> (outputs (B, T, H), h_n (B, H))``."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        n_qubits: int = 4,
        n_layers: int = 1,
        ansatz: str = "zz_brickwork",
        device: Any = None,
        diff_method: str = "auto",
    ) -> None:
        super().__init__()
        self.input_dim: int = int(input_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)

        cat_dim = self.input_dim + self.hidden_dim
        self.vqc_update = QuantumLinear(
            cat_dim, self.hidden_dim, n_qubits=n_qubits, n_layers=n_layers, ansatz=ansatz, device=device, diff_method=diff_method
        )
        self.vqc_reset = QuantumLinear(
            cat_dim, self.hidden_dim, n_qubits=n_qubits, n_layers=n_layers, ansatz=ansatz, device=device, diff_method=diff_method
        )
        self.vqc_candidate = QuantumLinear(
            cat_dim, self.hidden_dim, n_qubits=n_qubits, n_layers=n_layers, ansatz=ansatz, device=device, diff_method=diff_method
        )
        self.qdevice: Any = self.vqc_update.qdevice

    def set_device(self, new_device: Any) -> QuantumGRU:
        self.qdevice = new_device
        for vqc in (self.vqc_update, self.vqc_reset, self.vqc_candidate):
            vqc.set_device(new_device)
        return self

    def forward(
        self,
        x: torch.Tensor,
        h_0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"QuantumGRU expects (B, T, D), got shape {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape
        h_t = torch.zeros((bsz, self.hidden_dim), dtype=x.dtype, device=x.device) if h_0 is None else h_0

        outputs: list[torch.Tensor] = []
        for t in range(seq_len):
            x_t = x[:, t, :]
            v_t = torch.cat([x_t, h_t], dim=-1)
            z_t = torch.sigmoid(self.vqc_update(v_t))
            r_t = torch.sigmoid(self.vqc_reset(v_t))
            v_cand = torch.cat([x_t, r_t * h_t], dim=-1)
            h_tilde = torch.tanh(self.vqc_candidate(v_cand))
            h_t = (1.0 - z_t) * h_t + z_t * h_tilde
            outputs.append(h_t)

        return torch.stack(outputs, dim=1), h_t


__all__ = [
    "QuantumGRU",
    "QuantumLSTM",
    "QuantumMemoryCell",
]
