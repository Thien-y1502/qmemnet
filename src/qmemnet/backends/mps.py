"""Genuine Matrix Product State (MPS) tensor-network simulator ('default.mps', 64+ qubits)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..circuits.compiler import _decompose_ccx, _decompose_cswap, _gate_1q_matrix, _TWO_Q_MATS
from ..core.observables import Observable, group_qwc_pauli_terms
from ..measurements import Hamiltonian, MeasurementProcess, PauliWord
from ..ops import (
    DestructiveBellMap,
    GlobalPhase,
    MemoryReset,
    MidCircuitMeasure,
    Operation,
    _param_to_float,
)
from ..qnode import CircuitTape
from .base import QuantumDevice
from .clifford import _pauli_word_product
from .statevector import (
    _marginal_probs_from_state,
    _reduced_density_from_state,
    _subsystem_schmidt_probs,
    _von_neumann_entropy_from_eigs,
)


_SWAP_4X4 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.complex128,
)

_CX_4X4 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.complex128,
)

_H_2X2 = (1.0 / math.sqrt(2.0)) * np.array(
    [[1.0, 1.0], [1.0, -1.0]],
    dtype=np.complex128,
)

_SDG_2X2 = np.array(
    [[1.0, 0.0], [0.0, -1.0j]],
    dtype=np.complex128,
)

_MAX_DENSE_WIRES = 14


def _obs_to_hamiltonian_mps(obs: Any) -> Hamiltonian:
    if isinstance(obs, Hamiltonian):
        return obs
    if isinstance(obs, PauliWord):
        return Hamiltonian([obs.coeff], [PauliWord(obs.paulis, 1.0)])
    if isinstance(obs, Operation):
        pw = obs._as_pauli_word()
        return Hamiltonian([pw.coeff], [PauliWord(pw.paulis, 1.0)])
    if isinstance(obs, Observable):
        return Hamiltonian.from_pauli_dict(obs.decompose_pauli())
    if isinstance(obs, str):
        return Hamiltonian.from_pauli_dict({obs.strip().upper(): 1.0})
    raise TypeError(f"Unsupported observable type for MPSDevice: {type(obs).__name__}")


def _swap_2q_matrix_axes(mat_4x4: np.ndarray) -> np.ndarray:
    """Transform a 2-qubit operator on ``(u, v)`` into physical order ``(v, u)``."""
    return np.transpose(mat_4x4.reshape(2, 2, 2, 2), (1, 0, 3, 2)).reshape(4, 4)


class MPSState:
    r"""Matrix Product State representation of an ``n``-qubit pure quantum state.

    Each site ``i`` stores a rank-3 ``complex128`` NumPy tensor ``A[i]`` with shape
    ``(chi_L, 2, chi_R)``, initialized to ``|0>^{\otimes n}`` with ``chi_L = chi_R = 1``.
    Maintains an explicit mixed-canonical orthogonality center ``_center`` so that:
    - SVD truncations at bond ``(i, i + 1)`` are globally optimal in Hilbert-space norm;
    - Bipartite entanglement entropy across any cut is exact via a single site SVD;
    - Ferris-Vidal left-to-right conditional sampling executes in ``O(n * chi^3 + shots * n * chi^2)``
      without ever materializing a dense ``2^n`` statevector.
    """

    def __init__(
        self,
        num_qubits: int,
        *,
        chi_max: int = 32,
        cutoff: float = 1e-10,
    ) -> None:
        n = int(num_qubits)
        if n < 1:
            raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")
        cm = int(chi_max)
        if cm < 1:
            raise ValueError(f"chi_max must be >= 1, got {chi_max}")
        cut = float(cutoff)
        if cut < 0.0 or not math.isfinite(cut):
            raise ValueError(f"cutoff must be finite and >= 0, got {cutoff}")

        self.n: int = n
        self.chi_max: int = cm
        self.cutoff: float = cut
        self.tensors: list[np.ndarray] = []
        for _ in range(n):
            site = np.zeros((1, 2, 1), dtype=np.complex128)
            site[0, 0, 0] = 1.0 + 0.0j
            self.tensors.append(site)
        self._center: int = 0
        self._total_truncation_error: float = 0.0

    def copy(self) -> MPSState:
        """Return a deep copy of this MPS state and its truncation diagnostics."""
        out = MPSState.__new__(MPSState)
        out.n = self.n
        out.chi_max = self.chi_max
        out.cutoff = self.cutoff
        out.tensors = [t.copy() for t in self.tensors]
        out._center = self._center
        out._total_truncation_error = self._total_truncation_error
        return out

    @property
    def max_bond_dim(self) -> int:
        """Maximum active virtual bond dimension across all ``n - 1`` internal bonds."""
        if self.n <= 1:
            return 1
        return max(int(self.tensors[i].shape[2]) for i in range(self.n - 1))

    @property
    def bond_dims(self) -> list[int]:
        """List of all ``n - 1`` internal virtual bond dimensions."""
        return [int(self.tensors[i].shape[2]) for i in range(self.n - 1)]

    @property
    def total_truncation_error(self) -> float:
        """Cumulative discarded singular-value weight across all SVD truncations."""
        return float(self._total_truncation_error)

    # ------------------------------------------------------------------
    # Mixed-canonical gauge management (QR / RQ sweeps)
    # ------------------------------------------------------------------

    def _shift_center_right(self, i: int) -> None:
        a = self.tensors[i]
        chi_l, _, chi_r = a.shape
        q, r = np.linalg.qr(a.reshape(chi_l * 2, chi_r), mode="reduced")
        rank = q.shape[1]
        self.tensors[i] = q.reshape(chi_l, 2, rank)
        nxt = self.tensors[i + 1]
        self.tensors[i + 1] = np.tensordot(r, nxt, axes=([1], [0]))

    def _shift_center_left(self, i: int) -> None:
        a = self.tensors[i]
        chi_l, _, chi_r = a.shape
        # Exact RQ decomposition via QR of conjugate transpose: A = R^H Q^H with Q^H Q = I
        q, r = np.linalg.qr(a.reshape(chi_l, 2 * chi_r).conj().T, mode="reduced")
        rank = q.shape[1]
        q_right = q.conj().T  # (rank, 2 * chi_r), orthonormal rows
        l_mat = r.conj().T  # (chi_l, rank)
        self.tensors[i] = q_right.reshape(rank, 2, chi_r)
        prv = self.tensors[i - 1]
        self.tensors[i - 1] = np.tensordot(prv, l_mat, axes=([2], [0]))

    def move_center(self, target: int) -> None:
        """Shift the mixed-canonical orthogonality center to site ``target`` in O(|c - target| * chi^3)."""
        t = int(target)
        if not (0 <= t < self.n):
            raise ValueError(f"target site {target} out of bounds for {self.n} qubits")
        while self._center < t:
            self._shift_center_right(self._center)
            self._center += 1
        while self._center > t:
            self._shift_center_left(self._center)
            self._center -= 1

    # ------------------------------------------------------------------
    # Gate application (1Q, adjacent 2Q, routed non-adjacent 2Q, 3Q/ops)
    # ------------------------------------------------------------------

    def apply_1q(self, mat_2x2: np.ndarray, wire: int) -> None:
        """Apply a single-qubit unitary ``2x2`` matrix on ``wire`` in ``O(chi^2)``.

        Unitary 1-qubit gates preserve both left- and right-canonical orthogonality,
        so no canonical center sweep is required.
        """
        w = int(wire)
        if not (0 <= w < self.n):
            raise ValueError(f"Wire {wire} out of bounds for {self.n} qubits")
        mat = np.asarray(mat_2x2, dtype=np.complex128)
        if mat.shape != (2, 2):
            raise ValueError(f"Expected 2x2 matrix for apply_1q, got shape {mat.shape}")
        self.tensors[w] = np.einsum("ab,lbr->lar", mat, self.tensors[w])

    def apply_2q_adjacent(
        self,
        mat_4x4: np.ndarray,
        i: int,
        *,
        put_center: str = "right",
    ) -> None:
        """Apply a two-qubit unitary ``4x4`` matrix on adjacent wires ``(i, i + 1)`` via SVD."""
        idx = int(i)
        if not (0 <= idx < self.n - 1):
            raise ValueError(f"Adjacent bond index {i} out of bounds for {self.n} qubits")
        mat = np.asarray(mat_4x4, dtype=np.complex128)
        if mat.shape != (4, 4):
            raise ValueError(f"Expected 4x4 matrix for apply_2q_adjacent, got shape {mat.shape}")

        # Bring orthogonality center into {idx, idx + 1} so SVD truncation is globally optimal
        if self._center < idx:
            self.move_center(idx)
        elif self._center > idx + 1:
            self.move_center(idx + 1)

        a_l = self.tensors[idx]  # (chi_L, 2, chi_M)
        a_r = self.tensors[idx + 1]  # (chi_M, 2, chi_R)
        chi_l = a_l.shape[0]
        chi_r = a_r.shape[2]

        # Contract (chi_L, 2, chi_M) x (chi_M, 2, chi_R) -> (chi_L, 2, 2, chi_R)
        theta = np.tensordot(a_l, a_r, axes=([2], [0]))
        g4 = mat.reshape(2, 2, 2, 2)
        theta = np.einsum("cdab,labr->lcdr", g4, theta)

        u_mat, s_vals, vh_mat = np.linalg.svd(
            theta.reshape(chi_l * 2, 2 * chi_r),
            full_matrices=False,
        )

        norm_sq_total = float(np.sum(s_vals * s_vals))
        n_above = int(np.sum(s_vals > self.cutoff))
        k_keep = min(self.chi_max, s_vals.size, max(1, n_above))

        if k_keep < s_vals.size:
            discarded_sq = float(np.sum(s_vals[k_keep:] ** 2))
            if norm_sq_total > 1e-30:
                self._total_truncation_error += discarded_sq / norm_sq_total
            else:
                self._total_truncation_error += discarded_sq

        u_k = u_mat[:, :k_keep]
        s_k = s_vals[:k_keep]
        vh_k = vh_mat[:k_keep, :]

        kept_norm = float(np.linalg.norm(s_k))
        if kept_norm > 1e-30:
            s_k = s_k / kept_norm

        if put_center == "left":
            self.tensors[idx] = (u_k * s_k[None, :]).reshape(chi_l, 2, k_keep)
            self.tensors[idx + 1] = vh_k.reshape(k_keep, 2, chi_r)
            self._center = idx
        else:
            self.tensors[idx] = u_k.reshape(chi_l, 2, k_keep)
            self.tensors[idx + 1] = (s_k[:, None] * vh_k).reshape(k_keep, 2, chi_r)
            self._center = idx + 1

    def apply_2q(self, mat_4x4: np.ndarray, u: int, v: int) -> None:
        """Apply a two-qubit unitary ``4x4`` matrix on arbitrary distinct wires ``(u, v)``."""
        wu, wv = int(u), int(v)
        if wu == wv or not (0 <= wu < self.n and 0 <= wv < self.n):
            raise ValueError(f"Invalid two-qubit wires ({u}, {v}) for {self.n} qubits")
        mat = np.asarray(mat_4x4, dtype=np.complex128)
        if mat.shape != (4, 4):
            raise ValueError(f"Expected 4x4 matrix for apply_2q, got shape {mat.shape}")

        if wv == wu + 1:
            self.apply_2q_adjacent(mat, wu, put_center="right")
            return
        if wu == wv + 1:
            self.apply_2q_adjacent(_swap_2q_matrix_axes(mat), wv, put_center="left")
            return

        lo = min(wu, wv)
        hi = max(wu, wv)
        eff_mat = _swap_2q_matrix_axes(mat) if wu > wv else mat

        # Route qubit `lo` rightward via adjacent SWAP chain to position `hi - 1`
        for k in range(lo, hi - 1):
            self.apply_2q_adjacent(_SWAP_4X4, k, put_center="right")
        # Apply target gate at adjacent bond `(hi - 1, hi)`
        self.apply_2q_adjacent(eff_mat, hi - 1, put_center="left")
        # Restore qubit ordering by swapping back from `hi - 2` down to `lo`
        for k in range(hi - 2, lo - 1, -1):
            self.apply_2q_adjacent(_SWAP_4X4, k, put_center="left")

    def apply_ir_gate(self, gate: tuple[object, ...]) -> None:
        """Apply a lowered ``QuantumCircuitIR`` gate tuple (including 3Q ``ccx`` / ``cswap``)."""
        g = str(gate[0]).strip().lower()
        if g in ("id", "i", "barrier"):
            return
        if g == "ccx":
            for sub in _decompose_ccx(int(gate[1]), int(gate[2]), int(gate[3])):  # type: ignore[arg-type]
                self.apply_ir_gate(sub)
            return
        if g == "cswap":
            for sub in _decompose_cswap(int(gate[1]), int(gate[2]), int(gate[3])):  # type: ignore[arg-type]
                self.apply_ir_gate(sub)
            return
        if g in _TWO_Q_MATS:
            self.apply_2q(_TWO_Q_MATS[g], int(gate[1]), int(gate[2]))  # type: ignore[arg-type]
            return
        if g == "rzz":
            u, v, th = int(gate[1]), int(gate[2]), float(gate[3])  # type: ignore[arg-type]
            em, ep = np.exp(-0.5j * th), np.exp(0.5j * th)
            self.apply_2q(np.diag([em, ep, ep, em]).astype(np.complex128), u, v)
            return
        q = int(gate[1])  # type: ignore[arg-type]
        params = [float(x) for x in gate[2:]]  # type: ignore[arg-type]
        self.apply_1q(_gate_1q_matrix(g, params), q)

    def apply_op(
        self,
        op: Operation,
        *,
        rng: np.random.Generator | None = None,
        outcomes_log: list[tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    ) -> None:
        """Apply any QMemNet ``Operation`` (1Q, 2Q, 3Q+, composite, or projective reset/measure)."""
        if isinstance(op, GlobalPhase):
            phase = np.exp(-1.0j * _param_to_float(op.params[0]))
            self.tensors[self._center] = self.tensors[self._center] * phase
            return

        if isinstance(op, (MemoryReset, MidCircuitMeasure)):
            gen = np.random.default_rng() if rng is None else rng
            do_reset = isinstance(op, MemoryReset) or bool(getattr(op, "reset", False))
            measured_bits: list[int] = []
            for w in op.wires:
                self.move_center(w)
                a = self.tensors[w].copy()
                p0 = float(np.real(np.vdot(a[:, 0, :], a[:, 0, :])))
                p1 = float(np.real(np.vdot(a[:, 1, :], a[:, 1, :])))
                tot = p0 + p1
                prob0 = p0 / tot if tot > 1e-15 else 1.0
                outcome = 0 if gen.random() < prob0 else 1
                measured_bits.append(outcome)
                if outcome == 0:
                    a[:, 1, :] = 0.0
                    if p0 > 1e-15:
                        a[:, 0, :] /= math.sqrt(p0)
                else:
                    if p1 > 1e-15:
                        a[:, 1, :] /= math.sqrt(p1)
                    if do_reset:
                        a[:, 0, :] = a[:, 1, :].copy()
                        a[:, 1, :] = 0.0
                    else:
                        a[:, 0, :] = 0.0
                self.tensors[w] = a
            if outcomes_log is not None and isinstance(op, MidCircuitMeasure):
                outcomes_log.append((op.wires, tuple(measured_bits)))
            return

        if op.is_channel:
            raise ValueError(
                f"MPSDevice cannot execute noisy Kraus channel {op.name!r}; use device('default.mixed')"
            )

        if op.num_wires == 1:
            self.apply_1q(op.matrix(), op.wires[0])
            return
        if op.num_wires == 2:
            self.apply_2q(op.matrix(), op.wires[0], op.wires[1])
            return

        decomp = op.decomposition()
        if decomp is not None:
            for sub in decomp:
                self.apply_op(sub, rng=rng, outcomes_log=outcomes_log)
            return

        # 3+ qubit gates (Toffoli/CCX, CSWAP, MultiControlledX, ControlledOperation, ...)
        for ir_gate in op.to_ir_gates():
            self.apply_ir_gate(ir_gate)

    # ------------------------------------------------------------------
    # Exact tensor contractions: Pauli expectations, Hamiltonians, entropy
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_pauli_to_site(site: np.ndarray, sym: str) -> np.ndarray:
        if sym == "I":
            return site
        if sym == "Z":
            out = site.copy()
            out[:, 1, :] = -out[:, 1, :]
            return out
        if sym == "X":
            return site[:, [1, 0], :]
        if sym == "Y":
            out = np.empty_like(site)
            out[:, 0, :] = -1.0j * site[:, 1, :]
            out[:, 1, :] = 1.0j * site[:, 0, :]
            return out
        raise ValueError(f"Invalid Pauli symbol {sym!r}; expected one of I, X, Y, Z")

    def expval_pauli_word(self, paulis: Mapping[int, str] | PauliWord) -> float:
        """Compute exact ``<psi | P | psi>`` via ``O(n * chi^3)`` transfer-matrix contraction."""
        if isinstance(paulis, PauliWord):
            coeff = float(paulis.coeff)
            pmap = paulis.paulis
        else:
            coeff = 1.0
            pmap = {}
            for w, sym in paulis.items():
                wi = int(w)
                s = str(sym).strip().upper()
                if s not in ("I", "X", "Y", "Z"):
                    raise ValueError(f"Invalid Pauli symbol {sym!r}")
                if s != "I":
                    pmap[wi] = s

        for w in pmap:
            if not (0 <= w < self.n):
                raise ValueError(f"Pauli wire {w} out of bounds for {self.n} qubits")

        if not pmap:
            a_c = self.tensors[self._center]
            return coeff * float(np.real(np.vdot(a_c, a_c)))

        w_min = min(pmap.keys())
        w_max = max(pmap.keys())
        # Sites < min(w_min, center) are left-orthogonal -> left env is exact I
        # Sites > max(w_max, center) are right-orthogonal -> right env is exact I
        start = min(w_min, self._center)
        stop = max(w_max, self._center)

        chi_start = self.tensors[start].shape[0]
        env = np.eye(chi_start, dtype=np.complex128)
        for i in range(start, stop + 1):
            a = self.tensors[i]
            chi_l, _, chi_r = a.shape
            sym = pmap.get(i, "I")
            pa = self._apply_pauli_to_site(a, sym)
            # env_next[c, d] = sum_{a, b, s} env[a, b] * conj(A[a, s, c]) * (P*A)[b, s, d]
            ea = (env @ pa.reshape(chi_l, 2 * chi_r)).reshape(chi_l * 2, chi_r)
            env = a.reshape(chi_l * 2, chi_r).conj().T @ ea

        return coeff * float(np.real(np.trace(env)))

    def expval_hamiltonian(self, ham: Hamiltonian) -> float:
        """Compute exact ``<psi | H | psi> = sum_j c_j <psi | P_j | psi>``."""
        acc = 0.0
        for c, pw in zip(ham.coeffs, ham.ops):
            acc += float(c) * self.expval_pauli_word(pw.paulis)
        return float(acc)

    def entanglement_entropy(self, cut_wire: int, *, log_base: float = 2.0) -> float:
        """Compute exact bipartite von Neumann entropy ``-sum_j s_j^2 log_2(s_j^2)`` across ``(cut_wire, cut_wire + 1)``."""
        c = int(cut_wire)
        if not (0 <= c < self.n - 1):
            raise ValueError(f"cut_wire must lie in [0, {self.n - 2}], got {cut_wire}")
        self.move_center(c)
        a = self.tensors[c]
        chi_l, _, chi_r = a.shape
        svals = np.linalg.svd(a.reshape(chi_l * 2, chi_r), compute_uv=False)
        probs = svals * svals
        probs = np.clip(probs, 0.0, None)
        tot = float(probs.sum())
        if tot > 0.0:
            probs /= tot
        pos = probs[probs > 1e-15]
        if pos.size == 0:
            return 0.0
        ent = float(-np.sum(pos * np.log(pos))) / math.log(float(log_base))
        return max(0.0, ent)

    def right_environments(self) -> list[np.ndarray]:
        """Compute right-environment contractions ``R_k`` for all bonds ``k = 0 .. n - 1`` in ``O(n * chi^3)``."""
        envs: list[np.ndarray] = [np.ones((1, 1), dtype=np.complex128) for _ in range(self.n)]
        cur = np.ones((1, 1), dtype=np.complex128)
        for i in range(self.n - 1, -1, -1):
            envs[i] = cur
            if i > 0:
                a = self.tensors[i]
                chi_l, _, chi_r = a.shape
                # R_prev[a, b] = sum_{s, c, d} conj(A[a, s, c]) * A[b, s, d] * R[c, d]
                ar = np.tensordot(a, cur, axes=([2], [1]))  # (chi_L, 2, chi_R) -> wait: (b, s, c)
                cur = np.einsum("asc,bsc->ab", a.conj(), ar)
        return envs

    # ------------------------------------------------------------------
    # Exact Ferris-Vidal conditional sampling (works up to 64+ qubits!)
    # ------------------------------------------------------------------

    def sample_bit_array(
        self,
        shots: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Exact vectorized Ferris-Vidal left-to-right conditional sampling returning ``(shots, n)`` bits."""
        s = int(shots)
        if s < 1:
            raise ValueError(f"shots must be >= 1, got {shots}")
        gen = np.random.default_rng() if rng is None else rng

        # Right-canonicalize to center 0 in O(n * chi^3): every right environment R_k == I_{chi_{k+1}}!
        self.move_center(0)

        bits = np.zeros((s, self.n), dtype=np.int64)
        # Left conditional boundary state per shot: shape (shots, chi_k)
        left_vec = np.ones((s, 1), dtype=np.complex128)

        for k in range(self.n):
            site = self.tensors[k]  # (chi_L, 2, chi_R)
            w0 = left_vec @ site[:, 0, :]  # (shots, chi_R)
            w1 = left_vec @ site[:, 1, :]  # (shots, chi_R)

            p0 = np.sum(w0.real * w0.real + w0.imag * w0.imag, axis=1)
            p1 = np.sum(w1.real * w1.real + w1.imag * w1.imag, axis=1)
            tot = p0 + p1
            prob0 = np.where(tot > 1e-30, p0 / tot, 1.0)

            draws = gen.random(s)
            chosen_bit = (draws >= prob0).astype(np.int64)
            bits[:, k] = chosen_bit

            chosen_w = np.where(chosen_bit[:, None] == 0, w0, w1)
            chosen_p = np.where(chosen_bit == 0, p0, p1)
            inv_norm = 1.0 / np.sqrt(np.maximum(chosen_p, 1e-30))
            left_vec = chosen_w * inv_norm[:, None]

        return bits

    def sample_bitstrings(
        self,
        shots: int,
        rng: np.random.Generator | None = None,
        *,
        wires: Sequence[int] | None = None,
    ) -> dict[str, int]:
        """Sample computational-basis bitstring counts via exact Ferris-Vidal conditional sampling."""
        bits = self.sample_bit_array(shots, rng=rng)
        if wires is not None:
            w_idx = [int(w) for w in wires]
            bits = bits[:, w_idx]
        out: dict[str, int] = {}
        # Fast row aggregation
        for row in bits:
            key = "".join("1" if b else "0" for b in row)
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))

    def to_statevector(self) -> np.ndarray:
        """Contract MPS into a dense ``2^n`` statevector (strictly capped at ``n <= 14`` qubits)."""
        if self.n > _MAX_DENSE_WIRES:
            raise ValueError(
                f"Dense statevector contraction requires 2^{self.n} amplitudes (cap is {_MAX_DENSE_WIRES} qubits); "
                f"use expval_pauli_word(), expval_hamiltonian(), or sample_bitstrings() instead."
            )
        acc = self.tensors[0][0]  # (2, chi_1)
        for k in range(1, self.n):
            acc = np.tensordot(acc, self.tensors[k], axes=([-1], [0]))
        return np.asarray(acc[..., 0].reshape(-1), dtype=np.complex128)


class MPSDevice(QuantumDevice):
    """Scalable Matrix Product State simulator backend (``'default.mps'``, 64+ non-Clifford qubits)."""

    name: str = "default.mps"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = None,
        chi_max: int = 32,
        cutoff: float = 1e-10,
        seed: int | None = None,
    ) -> None:
        super().__init__(wires=wires, shots=shots, seed=seed)
        cm = int(chi_max)
        if cm < 1:
            raise ValueError(f"chi_max must be >= 1, got {chi_max}")
        cut = float(cutoff)
        if cut < 0.0 or not math.isfinite(cut):
            raise ValueError(f"cutoff must be finite and >= 0, got {cutoff}")
        self.chi_max: int = cm
        self.cutoff: float = cut
        self._rng = np.random.default_rng(seed)
        self.last_state: MPSState | None = None
        self.last_max_bond_dim: int = 1
        self.last_truncation_error: float = 0.0

    def mps_for_tape(self, tape: CircuitTape) -> MPSState:
        """Simulate ``tape`` and return the resulting ``MPSState``."""
        n = max(self.wires, tape.num_wires)
        mps = MPSState(n, chi_max=self.chi_max, cutoff=self.cutoff)
        tape.mid_circuit_outcomes.clear()
        for op in tape.operations:
            mps.apply_op(op, rng=self._rng, outcomes_log=tape.mid_circuit_outcomes)
        self.last_state = mps
        self.last_max_bond_dim = mps.max_bond_dim
        self.last_truncation_error = mps.total_truncation_error
        self.last_receipt = {
            "device": self.name,
            "num_wires": n,
            "chi_max": self.chi_max,
            "cutoff": self.cutoff,
            "max_bond_dim": mps.max_bond_dim,
            "total_truncation_error": mps.total_truncation_error,
            "shots": self.shots,
        }
        return mps

    def _sample_pauli_hamiltonian(
        self,
        mps: MPSState,
        ham: Hamiltonian,
        n_wires: int,
        shots: int,
    ) -> tuple[float, float, np.ndarray]:
        """Finite-shot QWC sampling via exact Ferris-Vidal conditional sampling."""
        pdict = ham.pauli_dict(n_wires)
        id_lbl = "I" * n_wires
        mean_acc = float(pdict.get(id_lbl, 0.0))
        non_id = [lbl for lbl in pdict if lbl != id_lbl]
        if not non_id:
            return mean_acc, 0.0, np.full(shots, mean_acc, dtype=np.float64)

        groups = group_qwc_pauli_terms(non_id)
        var_acc = 0.0
        last_draws = np.zeros(shots, dtype=np.float64)
        for basis_str, members in groups:
            rot = mps.copy()
            for w, ax in enumerate(basis_str):
                if ax == "X":
                    rot.apply_1q(_H_2X2, w)
                elif ax == "Y":
                    rot.apply_1q(_SDG_2X2, w)
                    rot.apply_1q(_H_2X2, w)
            bits = rot.sample_bit_array(shots, rng=self._rng)
            grp_vals = np.zeros(shots, dtype=np.float64)
            for lbl in members:
                coeff = pdict[lbl]
                active = [w for w, ch in enumerate(lbl) if ch != "I"]
                par = np.sum(bits[:, active], axis=1) & 1 if active else np.zeros(shots, dtype=np.int64)
                grp_vals += coeff * np.where(par == 0, 1.0, -1.0)
            mean_acc += float(np.mean(grp_vals))
            var_acc += float(np.var(grp_vals, ddof=1)) if shots > 1 else 0.0
            last_draws = grp_vals
        return mean_acc, var_acc, last_draws

    def _evaluate_measurement(self, mps: MPSState, m: MeasurementProcess, n_wires: int) -> Any:
        rt = m.return_type

        if rt == "state":
            return mps.to_statevector()

        if rt == "density_matrix":
            sv = mps.to_statevector()
            w = m.wires if m.wires else tuple(range(n_wires))
            return _reduced_density_from_state(sv, w, n_wires)

        if rt == "purity":
            w = m.wires if m.wires else tuple(range(n_wires))
            if len(w) == 0 or len(w) == n_wires:
                return 1.0
            # Fast exact contiguous prefix/suffix purity via bond Schmidt values at arbitrary n!
            w_sorted = sorted(w)
            if w_sorted == list(range(len(w))):
                c = len(w) - 1
                mps.move_center(c)
                a = mps.tensors[c]
                svals = np.linalg.svd(a.reshape(a.shape[0] * 2, a.shape[2]), compute_uv=False)
                eigs = (svals * svals)
                tot = float(eigs.sum())
                if tot > 0.0:
                    eigs /= tot
                return float(np.sum(eigs * eigs))
            sv = mps.to_statevector()
            eigs = _subsystem_schmidt_probs(sv, w, n_wires)
            return float(np.sum(eigs * eigs))

        if rt == "mutual_info":
            sv = mps.to_statevector()
            wa: tuple[int, ...] = m.extra["wires_a"]
            wb: tuple[int, ...] = m.extra["wires_b"]
            base = m.extra.get("log_base")
            sa = _von_neumann_entropy_from_eigs(_subsystem_schmidt_probs(sv, wa, n_wires), base)
            sb = _von_neumann_entropy_from_eigs(_subsystem_schmidt_probs(sv, wb, n_wires), base)
            sab = _von_neumann_entropy_from_eigs(_subsystem_schmidt_probs(sv, wa + wb, n_wires), base)
            return max(0.0, float(sa + sb - sab))

        if rt == "expval":
            ham = _obs_to_hamiltonian_mps(m.obs)
            if self.shots is None:
                return mps.expval_hamiltonian(ham)
            mean_val, _, _ = self._sample_pauli_hamiltonian(mps, ham, n_wires, self.shots)
            return mean_val

        if rt == "var":
            ham = _obs_to_hamiltonian_mps(m.obs)
            if self.shots is None:
                ev = mps.expval_hamiltonian(ham)
                ev2 = 0.0
                for c1, p1 in zip(ham.coeffs, ham.ops):
                    for c2, p2 in zip(ham.coeffs, ham.ops):
                        ph, prod_pw = _pauli_word_product(p1, p2)
                        val = mps.expval_pauli_word(prod_pw.paulis)
                        ev2 += float(np.real(c1 * c2 * ph)) * val
                return max(0.0, ev2 - ev * ev)
            _, var_val, _ = self._sample_pauli_hamiltonian(mps, ham, n_wires, self.shots)
            return max(0.0, var_val)

        if rt == "probs":
            w = m.wires if m.wires else tuple(range(n_wires))
            k = len(w)
            if k > _MAX_DENSE_WIRES:
                raise ValueError(
                    f"probs() vector of length 2^{k} exceeds MPS dense limit ({_MAX_DENSE_WIRES}); "
                    f"use counts(), sample(), or expval() instead."
                )
            if self.shots is not None:
                bits = mps.sample_bit_array(self.shots, rng=self._rng)[:, list(w)]
                powers = 1 << np.arange(k - 1, -1, -1, dtype=np.int64)
                indices = bits @ powers
                return np.bincount(indices, minlength=1 << k).astype(np.float64) / float(self.shots)
            if n_wires <= _MAX_DENSE_WIRES:
                sv = mps.to_statevector()
                return _marginal_probs_from_state(sv, w, n_wires)
            if k <= 8:
                # Exact marginal probabilities on <= 8 wires of a 64Q MPS via Walsh-Hadamard <Z_S>
                dim = 1 << k
                z_exps = np.zeros(dim, dtype=np.float64)
                for mask in range(dim):
                    pmap = {w[j]: "Z" for j in range(k) if (mask >> (k - 1 - j)) & 1}
                    z_exps[mask] = mps.expval_pauli_word(pmap)
                p = np.zeros(dim, dtype=np.float64)
                for x_idx in range(dim):
                    acc = 0.0
                    for mask in range(dim):
                        sign = -1.0 if (bin(x_idx & mask).count("1") & 1) else 1.0
                        acc += sign * z_exps[mask]
                    p[x_idx] = max(0.0, acc / float(dim))
                tot = float(p.sum())
                return p / tot if tot > 0.0 else p
            raise ValueError(
                f"Analytic probs() over {k} wires on a {n_wires}-qubit MPS exceeds dense limit ({_MAX_DENSE_WIRES}); "
                f"pass shots=... for exact Ferris-Vidal sampled probabilities."
            )

        if rt == "counts":
            w = m.wires if m.wires else tuple(range(n_wires))
            s = self.shots if self.shots is not None else 1024
            return mps.sample_bitstrings(s, rng=self._rng, wires=w)

        if rt == "sample":
            s = self.shots if self.shots is not None else 1024
            if m.obs is None:
                w = m.wires if m.wires else tuple(range(n_wires))
                return mps.sample_bit_array(s, rng=self._rng)[:, list(w)]
            ham = _obs_to_hamiltonian_mps(m.obs)
            _, _, draws = self._sample_pauli_hamiltonian(mps, ham, n_wires, s)
            return draws

        if rt == "bell_overlap":
            wa: tuple[int, ...] = m.extra["wires_a"]
            wb: tuple[int, ...] = m.extra["wires_b"]
            k = len(wa)
            if self.shots is None:
                if n_wires <= _MAX_DENSE_WIRES:
                    sv = mps.to_statevector().reshape((2,) * n_wires)
                    swapped = np.moveaxis(sv, list(wa) + list(wb), list(wb) + list(wa))
                    return float(np.real(np.vdot(sv, swapped)))
                if k <= 4:
                    acc = 0.0
                    for combo in itertools.product(("I", "X", "Y", "Z"), repeat=k):
                        pmap: dict[int, str] = {}
                        for j, sym in enumerate(combo):
                            if sym != "I":
                                pmap[wa[j]] = sym
                                pmap[wb[j]] = sym
                        acc += mps.expval_pauli_word(pmap)
                    return float(acc / float(1 << k))
            # Apply DestructiveBellMap(wa, wb) and estimate SWAP parity via Ferris-Vidal sampling
            s = self.shots if self.shots is not None else 1024
            bell_mps = mps.copy()
            bell_mps.apply_op(DestructiveBellMap(wa, wb, record=False))
            bits = bell_mps.sample_bit_array(s, rng=self._rng)
            par = np.zeros(s, dtype=np.int64)
            for a, b in zip(wa, wb):
                par ^= (bits[:, a] & bits[:, b])
            return float(np.mean(np.where(par == 0, 1.0, -1.0)))

        raise ValueError(f"Unsupported measurement return_type {rt!r} on 'default.mps'")

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        mps = self.mps_for_tape(tape)
        results = [self._evaluate_measurement(mps, m, n) for m in tape.measurements]
        return self._unwrap_results(tape, results)


__all__ = [
    "MPSDevice",
    "MPSState",
]
