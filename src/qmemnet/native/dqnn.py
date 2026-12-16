"""Dissipative Quantum Neural Networks (Beer et al. Nat. Commun. 2020) with exact CPTP channels & adjoint backprop."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..backends.mixed import _apply_left_matrix_to_density, apply_kraus_to_density
from ..ops import CNOT, IsingZZ, Operation, RY, RZ, _normalize_wires, pause_recording
from ..qnode import CircuitTape
from .containers import NativeQuantumLayer, QuantumChannelSequential
from .state_tensor import QuantumStateTensor, coerce_state_tensor


# ---------------------------------------------------------------------------
# 1. DissipativeQNNLayer — Exact CPTP Stinespring Perceptron Layer
# ---------------------------------------------------------------------------


class DissipativeQNNLayer(NativeQuantumLayer):
    """Exact CPTP Stinespring layer ``rho_out = Tr_in[ U_theta (rho_in (x) |0><0|^{out}) U_theta^dag ]``.

    Implements Beer et al. (Nat. Commun. 2020) quantum perceptrons with:
    - Strict CPTP validation (``Tr=1``, Hermitian, PSD ``< 1e-12``),
    - Exact Hilbert-Schmidt adjoint channel ``E_theta^dag(sigma_out)`` for quantum backpropagation,
    - Exact analytical parameter gradients in ``O(G)`` backward sweeps (no finite-diff needed),
    - Direct Stinespring circuit dilation via ``stinespring_ops()``.
    """

    uses_stinespring_ancillas: bool = True

    def __init__(
        self,
        in_qubits: int,
        out_qubits: int,
        *,
        ansatz: str = "zz_brickwork",
        n_blocks: int = 3,
    ) -> None:
        nin = int(in_qubits)
        nout = int(out_qubits)
        if nin < 1 or nout < 1:
            raise ValueError(f"in_qubits and out_qubits must be >= 1, got ({in_qubits}, {out_qubits})")
        mode = str(ansatz).strip().lower()
        if mode not in ("zz_brickwork", "hardware_efficient"):
            raise ValueError(f"ansatz must be 'zz_brickwork' or 'hardware_efficient', got {ansatz!r}")
        nb = int(n_blocks)
        if nb < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")

        self._in_qubits: int = nin
        self._out_qubits: int = nout
        self.total_qubits: int = nin + nout
        self.ansatz: str = mode
        self.n_blocks: int = nb

        # Entangling pair topology over local indices (0..nin-1 = in, nin..nin+nout-1 = out)
        cross_pairs = [(i, nin + o) for i in range(nin) for o in range(nout)]
        in_pairs = [(i, i + 1) for i in range(nin - 1)]
        out_pairs = [(nin + o, nin + o + 1) for o in range(nout - 1)]
        self._zz_pairs: tuple[tuple[int, int], ...] = tuple(in_pairs + cross_pairs + out_pairs)
        self._cx_pairs: tuple[tuple[int, int], ...] = tuple(cross_pairs + out_pairs)

        if self.ansatz == "zz_brickwork":
            per_block = 2 * self.total_qubits + len(self._zz_pairs)
        else:
            per_block = 2 * self.total_qubits
        self._num_params: int = self.n_blocks * per_block + 2 * self._out_qubits

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return self._in_qubits

    @property
    def out_qubits(self) -> int:
        return self._out_qubits

    def _emit_unitary_ops(
        self,
        all_wires: Sequence[int],
        theta: np.ndarray,
    ) -> None:
        w = tuple(int(q) for q in all_wires)
        if len(w) != self.total_qubits:
            raise ValueError(f"Expected {self.total_qubits} total Stinespring wires, got {len(w)}")
        idx = 0
        for _ in range(self.n_blocks):
            for q in w:
                RY(float(theta[idx]), q)
                RZ(float(theta[idx + 1]), q)
                idx += 2
            if self.ansatz == "zz_brickwork":
                for a, b in self._zz_pairs:
                    IsingZZ(float(theta[idx]), [w[a], w[b]])
                    idx += 1
            else:
                for a, b in self._cx_pairs:
                    CNOT([w[a], w[b]])
        # Final local basis rotations on output register
        for o in range(self._out_qubits):
            q = w[self._in_qubits + o]
            RY(float(theta[idx]), q)
            RZ(float(theta[idx + 1]), q)
            idx += 2

    def _build_stinespring_tape(self, params: np.ndarray) -> CircuitTape:
        tape = CircuitTape(num_wires=self.total_qubits, name=f"dqnn_{self._in_qubits}to{self._out_qubits}")
        with tape:
            self._emit_unitary_ops(tuple(range(self.total_qubits)), params)
        return tape

    def stinespring_ops(
        self,
        in_wires: Sequence[int],
        ancilla_wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        """Emit exact unitary Stinespring dilation on ``in_wires + ancilla_wires`` and return ``ancilla_wires``."""
        w_in = _normalize_wires(in_wires, expected=self._in_qubits)
        w_anc = _normalize_wires(ancilla_wires, expected=self._out_qubits)
        if set(w_in) & set(w_anc):
            raise ValueError(f"in_wires {w_in} and ancilla_wires {w_anc} must be disjoint")
        theta = self._validate_params(params)
        self._emit_unitary_ops(w_in + w_anc, theta)
        return w_anc

    def apply_to_tape(
        self,
        wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        """Apply dilated unitary when called with ``in_qubits + out_qubits`` wires, returning output wires."""
        w = _normalize_wires(wires, expected=self.total_qubits)
        return self.stinespring_ops(w[: self._in_qubits], w[self._in_qubits :], params)

    def _evolve_joint_density(self, rho_in: np.ndarray, tape: CircuitTape) -> np.ndarray:
        d_out = 1 << self._out_qubits
        zero_out = np.zeros((d_out, d_out), dtype=np.complex128)
        zero_out[0, 0] = 1.0 + 0.0j
        joint = np.kron(rho_in, zero_out)
        m = self.total_qubits
        for op in tape.operations:
            joint = apply_kraus_to_density(joint, [op.matrix()], op.wires, m)
        return 0.5 * (joint + joint.conj().T)

    def apply_to_state(
        self,
        state_tensor: QuantumStateTensor,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        """Apply exact CPTP channel ``rho_out = Tr_in[U (rho_in (x) |0><0|) U^dag]``."""
        st = coerce_state_tensor(state_tensor, num_qubits=self._in_qubits)
        theta = self._validate_params(params)
        tape = self._build_stinespring_tape(theta)
        joint = self._evolve_joint_density(st.density_matrix(), tape)
        d_in = 1 << self._in_qubits
        d_out = 1 << self._out_qubits
        rho_out = np.einsum("aiaj->ij", joint.reshape(d_in, d_out, d_in, d_out))
        rho_out = 0.5 * (rho_out + rho_out.conj().T)
        return QuantumStateTensor.from_density(rho_out, tol=1e-10)

    def adjoint_channel(
        self,
        sigma_out: np.ndarray | QuantumStateTensor,
        params: Sequence[Any] | np.ndarray,
    ) -> np.ndarray:
        """Exact Hilbert-Schmidt adjoint channel ``E_theta^dag(sigma_out) = <0_out| U^dag (I_in (x) sigma_out) U |0_out>``.

        Satisfies ``Tr[sigma_out E_theta(rho_in)] = Tr[E_theta^dag(sigma_out) rho_in]`` identically.
        """
        if isinstance(sigma_out, QuantumStateTensor):
            sig = sigma_out.density_matrix()
        else:
            sig = np.asarray(sigma_out, dtype=np.complex128)
        d_out = 1 << self._out_qubits
        if sig.shape != (d_out, d_out):
            raise ValueError(f"sigma_out shape {sig.shape} != {(d_out, d_out)}")

        theta = self._validate_params(params)
        tape = self._build_stinespring_tape(theta)
        d_in = 1 << self._in_qubits
        m_op = np.kron(np.eye(d_in, dtype=np.complex128), sig)
        m_wires = self.total_qubits

        for op in reversed(tape.operations):
            inv_mat = op.matrix().conj().T
            m_op = apply_kraus_to_density(m_op, [inv_mat], op.wires, m_wires)

        adj = m_op.reshape(d_in, d_out, d_in, d_out)[:, 0, :, 0].copy()
        return adj

    def backward_and_adjoint(
        self,
        rho_in: np.ndarray,
        sigma_out: np.ndarray,
        params: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact ``(grad_theta Tr[sigma_out E_theta(rho_in)], E_theta^dag(sigma_out))`` in ONE reverse sweep.

        Assumes Hermitian ``sigma_out`` (e.g. target state or weighted sum of Hermitian observables).
        """
        theta = self._validate_params(params)
        tape = self._build_stinespring_tape(theta)
        m_wires = self.total_qubits
        d_in = 1 << self._in_qubits
        d_out = 1 << self._out_qubits

        # Forward joint state R = U (rho_in (x) |0><0|) U^dag
        r_mat = self._evolve_joint_density(rho_in, tape)
        # Backward co-operator M = I_in (x) sigma_out
        m_mat = np.kron(np.eye(d_in, dtype=np.complex128), sigma_out)

        t_params = tape.trainable_params
        op_to_pidx: dict[int, int] = {op_idx: col for col, (op_idx, _) in enumerate(t_params)}
        grad = np.zeros(self.num_params, dtype=np.float64)

        for op_idx in range(len(tape.operations) - 1, -1, -1):
            op = tape.operations[op_idx]
            if op_idx in op_to_pidx:
                col = op_to_pidx[op_idx]
                gen = op.generator()
                assert gen is not None
                g_mat, s = gen
                g_r = _apply_left_matrix_to_density(r_mat, g_mat, op.wires, m_wires)
                # d/dtheta Tr[M U_k R_prev U_k^dag] = 2 * s * Im(Tr[M G_k R_after])
                tr_val = np.sum(m_mat.conj() * g_r)
                grad[col] = 2.0 * float(s) * float(np.imag(tr_val))

            inv_mat = op.matrix().conj().T
            r_mat = apply_kraus_to_density(r_mat, [inv_mat], op.wires, m_wires)
            m_mat = apply_kraus_to_density(m_mat, [inv_mat], op.wires, m_wires)

        adj_sigma = m_mat.reshape(d_in, d_out, d_in, d_out)[:, 0, :, 0].copy()
        adj_sigma = 0.5 * (adj_sigma + adj_sigma.conj().T)
        return grad, adj_sigma


# ---------------------------------------------------------------------------
# 2. DissipativeQNN — Deep Multi-Layer Quantum Perceptron Network
# ---------------------------------------------------------------------------


class DissipativeQNN:
    """Deep Dissipative Quantum Neural Network (Beer et al. Nat. Commun. 2020) over ``QuantumChannelSequential``.

    Stacks ``DissipativeQNNLayer(w[l], w[l+1])`` layers passing ``QuantumStateTensor`` directly
    layer-to-layer with exact analytical adjoint-channel backpropagation, central finite-difference,
    or optional PyTorch ``complex128`` autograd.
    """

    def __init__(
        self,
        layer_widths: Sequence[int],
        *,
        ansatz: str = "zz_brickwork",
        n_blocks: int = 3,
    ) -> None:
        widths = tuple(int(w) for w in layer_widths)
        if len(widths) < 2:
            raise ValueError(f"layer_widths must contain at least [in, out], got {widths}")
        if any(w < 1 for w in widths):
            raise ValueError(f"All layer widths must be >= 1, got {widths}")

        self.layer_widths: tuple[int, ...] = widths
        self.ansatz: str = str(ansatz).strip().lower()
        self.n_blocks: int = int(n_blocks)
        self.layers: tuple[DissipativeQNNLayer, ...] = tuple(
            DissipativeQNNLayer(widths[i], widths[i + 1], ansatz=self.ansatz, n_blocks=self.n_blocks)
            for i in range(len(widths) - 1)
        )
        self.network: QuantumChannelSequential = QuantumChannelSequential(
            self.layers,
            name="dissipative_qnn_" + "_".join(str(w) for w in widths),
        )

    @property
    def num_params(self) -> int:
        return self.network.num_params

    @property
    def in_qubits(self) -> int:
        return self.layer_widths[0]

    @property
    def out_qubits(self) -> int:
        return self.layer_widths[-1]

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        return self.network.init_params(seed=seed, scale=scale)

    def forward_trajectory(
        self,
        rho_in: QuantumStateTensor | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> list[QuantumStateTensor]:
        return self.network.forward_trajectory(rho_in, params)

    def forward_state(
        self,
        rho_in: QuantumStateTensor | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        return self.network.forward_state(rho_in, params)

    def to_stinespring_tape(
        self,
        params: Sequence[Any] | np.ndarray,
        *,
        input_prep: Any = None,
    ) -> CircuitTape:
        return self.network.to_stinespring_tape(params, input_prep=input_prep)

    def _normalize_pairs(
        self,
        pairs: Sequence[tuple[Any, Any]],
    ) -> list[tuple[QuantumStateTensor, QuantumStateTensor]]:
        if not pairs:
            raise ValueError("Training pairs must be non-empty")
        return [
            (
                coerce_state_tensor(src, num_qubits=self.in_qubits),
                coerce_state_tensor(tgt, num_qubits=self.out_qubits),
            )
            for src, tgt in pairs
        ]

    def fidelity_loss(
        self,
        pairs: Sequence[tuple[Any, Any]],
        params: Sequence[Any] | np.ndarray,
    ) -> float:
        """Mean infidelity ``1 - (1/N) sum_i F(E_theta(rho_i), sigma_i)``."""
        norm_pairs = self._normalize_pairs(pairs)
        theta = self.network._check_params(params)
        fids = [self.forward_state(src, theta).fidelity(tgt) for src, tgt in norm_pairs]
        return float(np.clip(1.0 - float(np.mean(fids)), 0.0, 1.0))

    def _torch_fidelity_gradient(
        self,
        norm_pairs: list[tuple[QuantumStateTensor, QuantumStateTensor]],
        theta_np: np.ndarray,
    ) -> np.ndarray:
        """Optional PyTorch complex128 autograd path (torch imported lazily only when requested)."""
        import torch

        theta_t = torch.tensor(theta_np, dtype=torch.float64, requires_grad=True)
        eye2 = torch.eye(2, dtype=torch.complex128)
        z2 = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128)
        y2 = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128)
        cx4 = torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=torch.complex128,
        )
        zz4 = torch.kron(z2, z2)
        eye4 = torch.eye(4, dtype=torch.complex128)

        def _apply_unitary_rho(rho: Any, u_local: Any, wires: tuple[int, ...], n_w: int) -> Any:
            k = len(wires)
            dim = 1 << n_w
            rho_t = rho.reshape((2,) * (2 * n_w))
            ut = u_local.reshape((2,) * (2 * k))
            in_ax = list(range(k, 2 * k))
            out_ax = list(range(k))
            left = torch.tensordot(ut, rho_t, dims=(in_ax, list(wires)))
            left = torch.movedim(left, out_ax, list(wires))
            bra_wires = [n_w + w for w in wires]
            both = torch.tensordot(ut.conj(), left, dims=(in_ax, bra_wires))
            both = torch.movedim(both, out_ax, bra_wires)
            return both.reshape(dim, dim)

        total_fid = torch.tensor(0.0, dtype=torch.float64)
        for src, tgt in norm_pairs:
            rho = torch.tensor(src.density_matrix(), dtype=torch.complex128)
            for layer, sl in zip(self.layers, self.network.param_slices):
                p_slice = theta_t[sl]
                d_in = 1 << layer.in_qubits
                d_out = 1 << layer.out_qubits
                zero_out = torch.zeros((d_out, d_out), dtype=torch.complex128)
                zero_out[0, 0] = 1.0 + 0.0j
                joint = torch.kron(rho, zero_out)
                m = layer.total_qubits
                idx = 0
                for _ in range(layer.n_blocks):
                    for q in range(m):
                        c_y = torch.cos(0.5 * p_slice[idx]).to(torch.complex128)
                        s_y = torch.sin(0.5 * p_slice[idx]).to(torch.complex128)
                        ry = c_y * eye2 - 1.0j * s_y * y2
                        joint = _apply_unitary_rho(joint, ry, (q,), m)
                        c_z = torch.cos(0.5 * p_slice[idx + 1]).to(torch.complex128)
                        s_z = torch.sin(0.5 * p_slice[idx + 1]).to(torch.complex128)
                        rz = c_z * eye2 - 1.0j * s_z * z2
                        joint = _apply_unitary_rho(joint, rz, (q,), m)
                        idx += 2
                    if layer.ansatz == "zz_brickwork":
                        for a, b in layer._zz_pairs:
                            c_zz = torch.cos(0.5 * p_slice[idx]).to(torch.complex128)
                            s_zz = torch.sin(0.5 * p_slice[idx]).to(torch.complex128)
                            rzz = c_zz * eye4 - 1.0j * s_zz * zz4
                            joint = _apply_unitary_rho(joint, rzz, (a, b), m)
                            idx += 1
                    else:
                        for a, b in layer._cx_pairs:
                            joint = _apply_unitary_rho(joint, cx4, (a, b), m)
                for o in range(layer.out_qubits):
                    q = layer.in_qubits + o
                    c_y = torch.cos(0.5 * p_slice[idx]).to(torch.complex128)
                    s_y = torch.sin(0.5 * p_slice[idx]).to(torch.complex128)
                    ry = c_y * eye2 - 1.0j * s_y * y2
                    joint = _apply_unitary_rho(joint, ry, (q,), m)
                    c_z = torch.cos(0.5 * p_slice[idx + 1]).to(torch.complex128)
                    s_z = torch.sin(0.5 * p_slice[idx + 1]).to(torch.complex128)
                    rz = c_z * eye2 - 1.0j * s_z * z2
                    joint = _apply_unitary_rho(joint, rz, (q,), m)
                    idx += 2
                rho = torch.einsum("aiaj->ij", joint.reshape(d_in, d_out, d_in, d_out))

            tgt_dm = torch.tensor(tgt.density_matrix(), dtype=torch.complex128)
            total_fid = total_fid + torch.real(torch.sum(tgt_dm.conj() * rho))

        loss = 1.0 - total_fid / float(len(norm_pairs))
        loss.backward()
        assert theta_t.grad is not None
        return theta_t.grad.detach().cpu().numpy().astype(np.float64)

    def fidelity_gradient(
        self,
        pairs: Sequence[tuple[Any, Any]],
        params: Sequence[Any] | np.ndarray,
        *,
        method: str = "adjoint",
    ) -> np.ndarray:
        """Compute exact gradient of mean fidelity loss ``1 - mean F(rho_L, sigma)``.

        Supports ``method='adjoint'`` (exact analytical quantum channel backpropagation),
        ``method='finite_diff'`` (central difference), and ``method='torch'`` (optional PyTorch ``complex128``).
        """
        norm_pairs = self._normalize_pairs(pairs)
        theta = self.network._check_params(params)
        dm = str(method).strip().lower()
        if dm not in ("adjoint", "finite_diff", "torch"):
            raise ValueError(f"method must be 'adjoint', 'finite_diff', or 'torch', got {method!r}")

        if dm == "torch":
            return self._torch_fidelity_gradient(norm_pairs, theta)

        # Analytic adjoint-channel quantum backprop when all targets are pure (F(rho, |phi><phi|) = Tr[|phi><phi| rho])
        all_pure_targets = all(tgt.is_pure for _, tgt in norm_pairs)
        if dm == "adjoint" and all_pure_targets:
            grad_total = np.zeros(self.num_params, dtype=np.float64)
            inv_n = 1.0 / float(len(norm_pairs))
            for src, tgt in norm_pairs:
                traj = self.forward_trajectory(src, theta)
                # Derivative of L = 1 - (1/N) Tr[sigma rho_L] w.r.t. rho_L is M_L = -(1/N) sigma
                co_op = -inv_n * tgt.density_matrix()
                for l_idx in range(len(self.layers) - 1, -1, -1):
                    layer = self.layers[l_idx]
                    sl = self.network.param_slices[l_idx]
                    g_layer, co_op = layer.backward_and_adjoint(
                        traj[l_idx].density_matrix(),
                        co_op,
                        theta[sl],
                    )
                    grad_total[sl] += g_layer
            return grad_total

        # Exact central finite difference (general mixed-target Uhlmann fidelity fallback)
        eps = 1e-6
        grad = np.zeros(self.num_params, dtype=np.float64)
        for k in range(self.num_params):
            tp = theta.copy()
            tm = theta.copy()
            tp[k] += eps
            tm[k] -= eps
            grad[k] = (self.fidelity_loss(norm_pairs, tp) - self.fidelity_loss(norm_pairs, tm)) / (2.0 * eps)
        return grad

    def train_unitary_learning(
        self,
        pairs: Sequence[tuple[Any, Any]],
        *,
        params: Sequence[Any] | np.ndarray | None = None,
        steps: int = 80,
        lr: float = 0.08,
        seed: int = 0,
        method: str = "adjoint",
    ) -> dict[str, Any]:
        """Train the DissipativeQNN purely in NumPy/SciPy to learn a target unitary/channel from state pairs."""
        norm_pairs = self._normalize_pairs(pairs)
        theta = self.init_params(seed=seed) if params is None else self.network._check_params(params).copy()

        m_vec = np.zeros_like(theta)
        v_vec = np.zeros_like(theta)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        loss_history: list[float] = []
        fidelity_history: list[float] = []
        best_theta = theta.copy()
        best_loss = float("inf")

        for step in range(1, int(steps) + 1):
            loss = self.fidelity_loss(norm_pairs, theta)
            fid = 1.0 - loss
            loss_history.append(loss)
            fidelity_history.append(fid)
            if loss < best_loss:
                best_loss = loss
                best_theta = theta.copy()

            grad = self.fidelity_gradient(norm_pairs, theta, method=method)
            m_vec = beta1 * m_vec + (1.0 - beta1) * grad
            v_vec = beta2 * v_vec + (1.0 - beta2) * (grad * grad)
            m_hat = m_vec / (1.0 - beta1**step)
            v_hat = v_vec / (1.0 - beta2**step)
            # Cosine annealing schedule for crisp convergence
            cur_lr = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, int(steps)))))
            theta = theta - cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        final_loss = self.fidelity_loss(norm_pairs, theta)
        if final_loss < best_loss:
            best_loss = final_loss
            best_theta = theta.copy()

        return {
            "params": best_theta,
            "final_loss": float(best_loss),
            "final_fidelity": float(1.0 - best_loss),
            "loss_history": loss_history,
            "fidelity_history": fidelity_history,
        }


__all__ = [
    "DissipativeQNN",
    "DissipativeQNNLayer",
]
