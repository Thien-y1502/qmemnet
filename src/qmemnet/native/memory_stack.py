"""Pure Quantum-to-Quantum Recurrent Memory Stack and Hilbert-Space SWAP Attention (0 nn.Linear weights)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..backends.mixed import _apply_left_matrix_to_density, apply_kraus_to_density
from ..ops import CNOT, DestructiveBellMap, IsingXX, IsingYY, IsingZZ, RY, RZ
from ..qnode import CircuitTape
from .containers import tape_unitary_matrix
from .state_tensor import QuantumStateTensor, coerce_state_tensor


def _apply_entanglement_breaking_axis(rho: np.ndarray, num_qubits: int, axis: str | None) -> np.ndarray:
    """Apply exact CPTP measure-and-prepare (entanglement-breaking) channel along Pauli ``axis`` in {X, Y, Z}."""
    if axis is None:
        return rho
    ax = str(axis).strip().upper()
    if ax == "Z":
        out = np.diag(np.real(np.diag(rho))).astype(np.complex128)
        return out
    s2 = 1.0 / math.sqrt(2.0)
    if ax == "X":
        u1 = np.array([[s2, s2], [s2, -s2]], dtype=np.complex128)
    elif ax == "Y":
        # Maps Y-eigenbasis to Z-basis: H @ Sdg
        u1 = np.array([[s2, -1.0j * s2], [s2, 1.0j * s2]], dtype=np.complex128)
    else:
        raise ValueError(f"entanglement_breaking_axis must be None, 'X', 'Y', or 'Z', got {axis!r}")

    rot = rho.copy()
    for q in range(num_qubits):
        rot = apply_kraus_to_density(rot, [u1], (q,), num_qubits)
    proj = np.diag(np.real(np.diag(rot))).astype(np.complex128)
    u1_dag = u1.conj().T
    for q in range(num_qubits):
        proj = apply_kraus_to_density(proj, [u1_dag], (q,), num_qubits)
    return 0.5 * (proj + proj.conj().T)


class _MemoryRecurrentCell:
    """Internal pure-quantum CPTP recurrent memory cell ``tau_t = Tr_in[U_theta (tau_{t-1} (x) rho_t) U_theta^dag]``."""

    def __init__(
        self,
        memory_qubits: int,
        input_qubits: int,
        *,
        encoder: str = "zz_brickwork",
        n_blocks: int | None = None,
    ) -> None:
        self.memory_qubits: int = int(memory_qubits)
        self.input_qubits: int = int(input_qubits)
        self.total_qubits: int = self.memory_qubits + self.input_qubits
        self.encoder: str = str(encoder).strip().lower()
        if self.encoder not in ("zz_brickwork", "hardware_efficient", "swap_phase"):
            raise ValueError(
                f"encoder must be 'zz_brickwork', 'hardware_efficient', or 'swap_phase', got {encoder!r}"
            )
        # 3 blocks on 2Q covers full SU(4) including exact coherent SWAP + phase storage
        self.n_blocks: int = (3 if self.total_qubits == 2 else 2) if n_blocks is None else int(n_blocks)

        m = self.memory_qubits
        cross = [(i, m + j) for i in range(m) for j in range(self.input_qubits)]
        mem_pairs = [(i, i + 1) for i in range(m - 1)]
        in_pairs = [(m + j, m + j + 1) for j in range(self.input_qubits - 1)]
        self._pairs: tuple[tuple[int, int], ...] = tuple(cross + mem_pairs + in_pairs)

        if self.encoder == "zz_brickwork":
            per_block = 2 * self.total_qubits + len(self._pairs)
        elif self.encoder == "swap_phase":
            per_block = 2 * self.total_qubits + 3 * len(self._pairs)
        else:
            per_block = 2 * self.total_qubits
        self.num_params: int = self.n_blocks * per_block + 2 * self.memory_qubits

    def build_tape(self, params: np.ndarray) -> CircuitTape:
        tape = CircuitTape(num_wires=self.total_qubits, name="qmem_cell")
        idx = 0
        with tape:
            for _ in range(self.n_blocks):
                for q in range(self.total_qubits):
                    RY(float(params[idx]), q)
                    RZ(float(params[idx + 1]), q)
                    idx += 2
                if self.encoder == "zz_brickwork":
                    for a, b in self._pairs:
                        IsingZZ(float(params[idx]), [a, b])
                        idx += 1
                elif self.encoder == "swap_phase":
                    for a, b in self._pairs:
                        IsingXX(float(params[idx]), [a, b])
                        IsingYY(float(params[idx + 1]), [a, b])
                        IsingZZ(float(params[idx + 2]), [a, b])
                        idx += 3
                else:
                    for a, b in self._pairs:
                        CNOT([a, b])
            for q in range(self.memory_qubits):
                RY(float(params[idx]), q)
                RZ(float(params[idx + 1]), q)
                idx += 2
        return tape

    def step_forward(
        self,
        tau_prev: np.ndarray,
        rho_in: np.ndarray,
        params: np.ndarray,
        *,
        eb_axis: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, CircuitTape]:
        tape = self.build_tape(params)
        joint = np.kron(tau_prev, rho_in)
        for op in tape.operations:
            joint = apply_kraus_to_density(joint, [op.matrix()], op.wires, self.total_qubits)
        joint = 0.5 * (joint + joint.conj().T)
        d_mem = 1 << self.memory_qubits
        d_in = 1 << self.input_qubits
        tau_next = np.einsum("iaja->ij", joint.reshape(d_mem, d_in, d_mem, d_in))
        tau_next = 0.5 * (tau_next + tau_next.conj().T)
        if eb_axis is not None:
            tau_next = _apply_entanglement_breaking_axis(tau_next, self.memory_qubits, eb_axis)
        return tau_next, joint, tape

    def step_backward(
        self,
        tau_prev: np.ndarray,
        rho_in: np.ndarray,
        joint_after: np.ndarray,
        tape: CircuitTape,
        co_tau_next: np.ndarray,
        *,
        eb_axis: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact adjoint-channel backward pass returning ``(grad_params, co_tau_prev, co_rho_in)``."""
        d_mem = 1 << self.memory_qubits
        d_in = 1 << self.input_qubits
        co_eff = _apply_entanglement_breaking_axis(co_tau_next, self.memory_qubits, eb_axis)
        m_mat = np.kron(co_eff, np.eye(d_in, dtype=np.complex128))
        r_mat = joint_after.copy()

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
                g_r = _apply_left_matrix_to_density(r_mat, g_mat, op.wires, self.total_qubits)
                grad[col] = 2.0 * float(s) * float(np.imag(np.sum(m_mat.conj() * g_r)))

            inv_mat = op.matrix().conj().T
            r_mat = apply_kraus_to_density(r_mat, [inv_mat], op.wires, self.total_qubits)
            m_mat = apply_kraus_to_density(m_mat, [inv_mat], op.wires, self.total_qubits)

        a_4d = m_mat.reshape(d_mem, d_in, d_mem, d_in)
        co_tau_prev = np.einsum("iajb,ba->ij", a_4d, rho_in)
        co_tau_prev = 0.5 * (co_tau_prev + co_tau_prev.conj().T)
        co_rho_in = np.einsum("iajb,ji->ab", a_4d, tau_prev)
        co_rho_in = 0.5 * (co_rho_in + co_rho_in.conj().T)
        return grad, co_tau_prev, co_rho_in


# ---------------------------------------------------------------------------
# 1. PureQuantumMemoryStack — 100% Quantum-to-Quantum Recurrent Memory
# ---------------------------------------------------------------------------


class PureQuantumMemoryStack:
    """100% Quantum-to-Quantum Recurrent Memory Stack (0 ``nn.Linear`` parameters).

    Processes a sequence of quantum states ``[rho_1, ..., rho_T]`` by evolving persistent
    quantum memory register(s) ``tau_0 = |0><0|^{k}`` via coherent CPTP maps:
        ``tau_t = Tr_I[ U_theta (tau_{t-1} (x) rho_t) U_theta^dag ]``
    and supports either final ``QuantumStateTensor`` output ``tau_T`` OR 2-copy Bell-overlap
    readout ``Tr[tau_T rho_probe]``, plus an explicit ``entanglement_breaking_axis`` ablation mode.
    """

    def __init__(
        self,
        input_qubits: int,
        memory_qubits: int,
        *,
        n_layers: int = 1,
        encoder: str = "zz_brickwork",
        entanglement_breaking_axis: str | None = None,
    ) -> None:
        nin = int(input_qubits)
        nmem = int(memory_qubits)
        nl = int(n_layers)
        if nin < 1 or nmem < 1 or nl < 1:
            raise ValueError(
                f"input_qubits, memory_qubits, and n_layers must all be >= 1, got ({nin}, {nmem}, {nl})"
            )
        if entanglement_breaking_axis is not None:
            ax = str(entanglement_breaking_axis).strip().upper()
            if ax not in ("X", "Y", "Z"):
                raise ValueError(
                    f"entanglement_breaking_axis must be None, 'X', 'Y', or 'Z', got {entanglement_breaking_axis!r}"
                )
            self.entanglement_breaking_axis: str | None = ax
        else:
            self.entanglement_breaking_axis = None

        self.input_qubits: int = nin
        self.memory_qubits: int = nmem
        self.n_layers: int = nl
        self.encoder: str = str(encoder).strip().lower()

        cells: list[_MemoryRecurrentCell] = []
        slices: list[slice] = []
        cursor = 0
        for l_idx in range(nl):
            cell_in = nin if l_idx == 0 else nmem
            cell = _MemoryRecurrentCell(nmem, cell_in, encoder=self.encoder)
            cells.append(cell)
            slices.append(slice(cursor, cursor + cell.num_params))
            cursor += cell.num_params

        self._cells: tuple[_MemoryRecurrentCell, ...] = tuple(cells)
        self.param_slices: tuple[slice, ...] = tuple(slices)
        self._num_params: int = cursor

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return self.input_qubits

    @property
    def out_qubits(self) -> int:
        return self.memory_qubits

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def _normalize_sequence(self, state_sequence: Sequence[Any]) -> list[np.ndarray]:
        if not state_sequence:
            raise ValueError("state_sequence must contain at least one quantum state")
        return [coerce_state_tensor(s, num_qubits=self.input_qubits).density_matrix() for s in state_sequence]

    def _forward_cache(
        self,
        seq_dms: list[np.ndarray],
        theta: np.ndarray,
        initial_memory: QuantumStateTensor | np.ndarray | None = None,
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], list[list[CircuitTape]]]:
        t_len = len(seq_dms)
        d_mem = 1 << self.memory_qubits
        if initial_memory is None:
            tau0 = np.zeros((d_mem, d_mem), dtype=np.complex128)
            tau0[0, 0] = 1.0 + 0.0j
        else:
            tau0 = coerce_state_tensor(initial_memory, num_qubits=self.memory_qubits).density_matrix()

        taus: list[list[np.ndarray]] = [[tau0.copy()] for _ in range(self.n_layers)]
        joints: list[list[np.ndarray]] = [[] for _ in range(self.n_layers)]
        tapes: list[list[CircuitTape]] = [[] for _ in range(self.n_layers)]

        for t in range(t_len):
            cur_in = seq_dms[t]
            for l_idx in range(self.n_layers):
                cell = self._cells[l_idx]
                p_slice = theta[self.param_slices[l_idx]]
                tau_next, joint, tape = cell.step_forward(
                    taus[l_idx][-1],
                    cur_in,
                    p_slice,
                    eb_axis=self.entanglement_breaking_axis,
                )
                taus[l_idx].append(tau_next)
                joints[l_idx].append(joint)
                tapes[l_idx].append(tape)
                cur_in = tau_next
        return taus, joints, tapes

    def forward_trajectory(
        self,
        state_sequence: Sequence[Any],
        params: Sequence[Any] | np.ndarray,
        *,
        initial_memory: QuantumStateTensor | np.ndarray | None = None,
    ) -> list[QuantumStateTensor]:
        """Return top-layer persistent memory trajectory ``[tau_0, tau_1, ..., tau_T]`` (all validated CPTP)."""
        theta = self._check_params(params)
        seq_dms = self._normalize_sequence(state_sequence)
        taus, _, _ = self._forward_cache(seq_dms, theta, initial_memory=initial_memory)
        return [QuantumStateTensor.from_density(dm, tol=1e-10) for dm in taus[-1]]

    def forward_sequence(
        self,
        state_sequence: Sequence[Any],
        params: Sequence[Any] | np.ndarray,
        *,
        initial_memory: QuantumStateTensor | np.ndarray | None = None,
    ) -> QuantumStateTensor:
        """Evolve memory across ``state_sequence`` and return final top-layer ``QuantumStateTensor`` ``tau_T``."""
        return self.forward_trajectory(state_sequence, params, initial_memory=initial_memory)[-1]

    def bell_overlap_readout(
        self,
        state_sequence: Sequence[Any],
        probe_state: Any,
        params: Sequence[Any] | np.ndarray,
        *,
        initial_memory: QuantumStateTensor | np.ndarray | None = None,
    ) -> float:
        """Exact 2-copy Bell-overlap readout ``Tr[tau_T rho_probe]`` in ``[0, 1]``."""
        tau_t = self.forward_sequence(state_sequence, params, initial_memory=initial_memory).density_matrix()
        probe_dm = coerce_state_tensor(probe_state, num_qubits=self.memory_qubits).density_matrix()
        val = float(np.real(np.sum(probe_dm.conj() * tau_t)))
        return float(np.clip(val, 0.0, 1.0))

    def forward(
        self,
        state_sequence: Sequence[Any],
        params: Sequence[Any] | np.ndarray,
        *,
        probe_state: Any = None,
        initial_memory: QuantumStateTensor | np.ndarray | None = None,
    ) -> QuantumStateTensor | float:
        """Return final ``QuantumStateTensor`` ``tau_T``, or Bell overlap ``Tr[tau_T rho_probe]`` if ``probe_state`` given."""
        if probe_state is not None:
            return self.bell_overlap_readout(
                state_sequence,
                probe_state,
                params,
                initial_memory=initial_memory,
            )
        return self.forward_sequence(state_sequence, params, initial_memory=initial_memory)

    def bell_overlap_and_gradient(
        self,
        state_sequence: Sequence[Any],
        probe_state: Any,
        params: Sequence[Any] | np.ndarray,
        *,
        initial_memory: QuantumStateTensor | np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Exact forward ``Tr[tau_T rho_probe]`` and exact multi-layer Quantum BPTT gradient ``d/dtheta``."""
        theta = self._check_params(params)
        seq_dms = self._normalize_sequence(state_sequence)
        probe_dm = coerce_state_tensor(probe_state, num_qubits=self.memory_qubits).density_matrix()

        taus, joints, tapes = self._forward_cache(seq_dms, theta, initial_memory=initial_memory)
        t_len = len(seq_dms)
        overlap = float(np.clip(np.real(np.sum(probe_dm.conj() * taus[-1][-1])), 0.0, 1.0))

        d_mem = 1 << self.memory_qubits
        co_grid: list[list[np.ndarray]] = [
            [np.zeros((d_mem, d_mem), dtype=np.complex128) for _ in range(t_len + 1)]
            for _ in range(self.n_layers)
        ]
        co_grid[-1][t_len] = probe_dm.copy()

        grad = np.zeros(self._num_params, dtype=np.float64)
        for l_idx in range(self.n_layers - 1, -1, -1):
            cell = self._cells[l_idx]
            sl = self.param_slices[l_idx]
            for t in range(t_len, 0, -1):
                co_t = co_grid[l_idx][t]
                if np.max(np.abs(co_t)) < 1e-18:
                    continue
                in_dm = seq_dms[t - 1] if l_idx == 0 else taus[l_idx - 1][t]
                g_step, co_prev, co_in = cell.step_backward(
                    taus[l_idx][t - 1],
                    in_dm,
                    joints[l_idx][t - 1],
                    tapes[l_idx][t - 1],
                    co_t,
                    eb_axis=self.entanglement_breaking_axis,
                )
                grad[sl] += g_step
                co_grid[l_idx][t - 1] += co_prev
                if l_idx > 0:
                    co_grid[l_idx - 1][t] += co_in

        return overlap, grad


# ---------------------------------------------------------------------------
# 2. PureQuantumSwapAttention — Hilbert-Space 2-Copy SWAP/Bell Attention
# ---------------------------------------------------------------------------


class PureQuantumSwapAttention:
    """Pure Hilbert-space quantum token attention (0 classical Q/K/V ``nn.Linear`` matrices).

    Computes exact coherent pair overlaps ``A_{ij} = Tr[rho_i rho_j]`` via 2-copy SWAP/Bell
    interference and returns normalized CPTP convex-mixed quantum token states:
        ``rho_tilde_i = sum_j w_{ij} U_theta rho_j U_theta^dag``,
    where ``w_{ij} = softmax_j(A_{ij} / tau)`` lies strictly on the probability simplex.
    """

    def __init__(
        self,
        n_qubits_per_token: int = 1,
        n_tokens: int = 3,
        *,
        temperature: float = 0.5,
        ansatz: str = "zz_brickwork",
    ) -> None:
        k = int(n_qubits_per_token)
        nt = int(n_tokens)
        if k < 1:
            raise ValueError(f"n_qubits_per_token must be >= 1, got {n_qubits_per_token}")
        if nt < 1:
            raise ValueError(f"n_tokens must be >= 1, got {n_tokens}")
        tau = float(temperature)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        mode = str(ansatz).strip().lower()
        if mode not in ("zz_brickwork", "hardware_efficient"):
            raise ValueError(f"ansatz must be 'zz_brickwork' or 'hardware_efficient', got {ansatz!r}")

        self.n_qubits_per_token: int = k
        self.n_tokens: int = nt
        self.temperature: float = tau
        self.ansatz: str = mode

        if k == 1:
            self._num_params: int = 3  # RZ, RY, RZ full SU(2) value unitary
        else:
            n_pairs = k - 1
            self._num_params = 2 * k + (n_pairs if mode == "zz_brickwork" else 0) + 2 * k

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return self.n_qubits_per_token

    @property
    def out_qubits(self) -> int:
        return self.n_qubits_per_token

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def value_unitary(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Build the exact ``2^k x 2^k`` quantum value unitary ``U_theta`` from gate angles ``params``."""
        theta = self._check_params(params)
        k = self.n_qubits_per_token
        tape = CircuitTape(num_wires=k, name="q_swap_attn_value")
        idx = 0
        with tape:
            if k == 1:
                RZ(float(theta[0]), 0)
                RY(float(theta[1]), 0)
                RZ(float(theta[2]), 0)
            else:
                for q in range(k):
                    RY(float(theta[idx]), q)
                    RZ(float(theta[idx + 1]), q)
                    idx += 2
                if self.ansatz == "zz_brickwork":
                    for q in range(k - 1):
                        IsingZZ(float(theta[idx]), [q, q + 1])
                        idx += 1
                else:
                    for q in range(k - 1):
                        CNOT([q, q + 1])
                for q in range(k):
                    RY(float(theta[idx]), q)
                    RZ(float(theta[idx + 1]), q)
                    idx += 2
        return tape_unitary_matrix(tape, num_wires=k)

    def two_copy_bell_overlap(self, rho_a: Any, rho_b: Any) -> float:
        """Compute exact 2-copy SWAP/Bell overlap ``Tr[F (rho_a (x) rho_b)] = Tr[rho_a rho_b]``."""
        sa = coerce_state_tensor(rho_a, num_qubits=self.n_qubits_per_token)
        sb = coerce_state_tensor(rho_b, num_qubits=self.n_qubits_per_token)
        k = self.n_qubits_per_token
        joint = np.kron(sa.density_matrix(), sb.density_matrix())
        wa = tuple(range(k))
        wb = tuple(range(k, 2 * k))
        bell_u = DestructiveBellMap(wa, wb, record=False).matrix()
        post = bell_u @ joint @ bell_u.conj().T
        probs = np.clip(np.real(np.diag(post)), 0.0, None)
        n2 = 2 * k
        indices = np.arange(1 << n2, dtype=np.int64)
        par = np.zeros_like(indices)
        for a, b in zip(wa, wb):
            par ^= ((indices >> (n2 - 1 - a)) & 1) & ((indices >> (n2 - 1 - b)) & 1)
        eigs = np.where(par == 0, 1.0, -1.0)
        return float(np.clip(np.dot(probs, eigs), 0.0, 1.0))

    def attention_matrix(self, tokens: Sequence[Any]) -> np.ndarray:
        """Compute exact coherent overlap matrix ``A_{ij} = Tr[rho_i rho_j]`` of shape ``(N, N)``."""
        if not tokens:
            raise ValueError("tokens must be non-empty")
        dms = [coerce_state_tensor(t, num_qubits=self.n_qubits_per_token).density_matrix() for t in tokens]
        n = len(dms)
        a_mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i, n):
                ov = float(np.clip(np.real(np.sum(dms[i].conj() * dms[j])), 0.0, 1.0))
                a_mat[i, j] = ov
                a_mat[j, i] = ov
        return a_mat

    def attention_weights(self, tokens: Sequence[Any]) -> np.ndarray:
        """Compute row-stochastic attention mixing weights ``w_{ij} = softmax_j(A_{ij} / tau)``."""
        a_mat = self.attention_matrix(tokens)
        scaled = a_mat / self.temperature
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exps = np.exp(scaled)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def forward_with_weights(
        self,
        tokens: Sequence[Any],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[list[QuantumStateTensor], np.ndarray, np.ndarray]:
        """Apply pure-quantum SWAP attention and return ``(output_states, attention_overlaps, attention_weights)``."""
        if not tokens:
            raise ValueError("tokens must be non-empty")
        dms = [coerce_state_tensor(t, num_qubits=self.n_qubits_per_token).density_matrix() for t in tokens]
        a_mat = self.attention_matrix(tokens)
        scaled = (a_mat / self.temperature) - np.max(a_mat / self.temperature, axis=1, keepdims=True)
        exps = np.exp(scaled)
        w_mat = exps / np.sum(exps, axis=1, keepdims=True)

        u_val = self.value_unitary(params)
        u_dag = u_val.conj().T
        transformed = [u_val @ dm @ u_dag for dm in dms]

        outputs: list[QuantumStateTensor] = []
        for i in range(len(dms)):
            rho_out = np.zeros_like(dms[0])
            for j, t_dm in enumerate(transformed):
                rho_out = rho_out + float(w_mat[i, j]) * t_dm
            rho_out = 0.5 * (rho_out + rho_out.conj().T)
            outputs.append(QuantumStateTensor.from_density(rho_out, tol=1e-10))
        return outputs, a_mat, w_mat

    def forward(
        self,
        tokens: Sequence[Any],
        params: Sequence[Any] | np.ndarray,
    ) -> list[QuantumStateTensor]:
        """Apply pure-quantum SWAP attention returning validated CPTP ``QuantumStateTensor`` outputs."""
        outputs, _, _ = self.forward_with_weights(tokens, params)
        return outputs


__all__ = [
    "PureQuantumMemoryStack",
    "PureQuantumSwapAttention",
]
