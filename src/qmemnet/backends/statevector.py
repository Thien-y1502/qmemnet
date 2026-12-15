"""Fast exact NumPy statevector simulator backend ('default.statevector', <= 16 qubits)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..core.observables import Observable, group_qwc_pauli_terms
from ..measurements import Hamiltonian, MeasurementProcess, PauliWord
from ..ops import (
    DestructiveBellMap,
    GlobalPhase,
    Hadamard,
    MemoryReset,
    MidCircuitMeasure,
    Operation,
    PauliX,
    PauliY,
    PauliZ,
    Sdg,
    _param_to_float,
    pause_recording,
)
from ..qnode import CircuitTape
from .base import QuantumDevice


_PAULI_MATS = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def apply_matrix_to_state(
    state: np.ndarray,
    mat: np.ndarray,
    wires: Sequence[int],
    n_wires: int,
) -> np.ndarray:
    """Apply a ``2^k x 2^k`` operator matrix ``mat`` on ``wires`` of an ``n_wires`` statevector."""
    w = tuple(int(x) for x in wires)
    k = len(w)
    if k == 0:
        return state.copy()
    tensor = state.reshape((2,) * n_wires)
    op_t = np.asarray(mat, dtype=np.complex128).reshape((2,) * (2 * k))
    axes_in = list(range(k, 2 * k))
    contracted = np.tensordot(op_t, tensor, axes=(axes_in, list(w)))
    moved = np.moveaxis(contracted, list(range(k)), list(w))
    return moved.reshape(-1)


def apply_op_to_state(
    state: np.ndarray,
    op: Operation,
    n_wires: int,
    *,
    rng: np.random.Generator | None = None,
    outcomes_log: list[tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
) -> np.ndarray:
    """Apply any unitary operation, composite map, or projective reset/measure to a statevector."""
    if isinstance(op, GlobalPhase):
        return np.exp(-1.0j * _param_to_float(op.params[0])) * state

    if isinstance(op, (MemoryReset, MidCircuitMeasure)):
        gen = np.random.default_rng() if rng is None else rng
        cur = state.reshape((2,) * n_wires).copy()
        measured_bits: list[int] = []
        do_reset = isinstance(op, MemoryReset) or bool(getattr(op, "reset", False))
        for w in op.wires:
            # Probability of measuring 0 vs 1 on wire w
            sl0: list[Any] = [slice(None)] * n_wires
            sl1: list[Any] = [slice(None)] * n_wires
            sl0[w] = 0
            sl1[w] = 1
            b0 = cur[tuple(sl0)]
            b1 = cur[tuple(sl1)]
            p0 = float(np.real(np.vdot(b0, b0)))
            p1 = float(np.real(np.vdot(b1, b1)))
            tot = p0 + p1
            prob0 = p0 / tot if tot > 1e-15 else 1.0
            outcome = 0 if gen.random() < prob0 else 1
            measured_bits.append(outcome)
            if outcome == 0:
                cur[tuple(sl1)] = 0.0
                if p0 > 1e-15:
                    cur /= math.sqrt(p0)
            else:
                cur[tuple(sl0)] = 0.0
                if p1 > 1e-15:
                    cur /= math.sqrt(p1)
                if do_reset:
                    # Flip |1> back to |0> on wire w
                    cur[tuple(sl0)] = cur[tuple(sl1)].copy()
                    cur[tuple(sl1)] = 0.0
        if outcomes_log is not None and isinstance(op, MidCircuitMeasure):
            outcomes_log.append((op.wires, tuple(measured_bits)))
        return cur.reshape(-1)

    if op.is_channel:
        raise ValueError(
            f"StatevectorDevice cannot execute noisy Kraus channel {op.name!r}; use device('default.mixed')"
        )

    decomp = op.decomposition()
    if decomp is not None and op.num_wires > 3:
        cur = state
        for sub in decomp:
            cur = apply_op_to_state(cur, sub, n_wires, rng=rng, outcomes_log=outcomes_log)
        return cur

    return apply_matrix_to_state(state, op.matrix(), op.wires, n_wires)


def _apply_pauli_word_to_state(state: np.ndarray, pw: PauliWord, n_wires: int) -> np.ndarray:
    cur = state * pw.coeff
    for w, sym in pw.paulis.items():
        cur = apply_matrix_to_state(cur, _PAULI_MATS[sym], (w,), n_wires)
    return cur


def apply_observable_to_state(state: np.ndarray, obs: Any, n_wires: int) -> np.ndarray:
    """Compute ``O |psi>`` without building dense ``2^n x 2^n`` matrices for Pauli/Hamiltonian observables."""
    if isinstance(obs, PauliWord):
        return _apply_pauli_word_to_state(state, obs, n_wires)
    if isinstance(obs, Hamiltonian):
        acc = np.zeros_like(state)
        for c, pw in zip(obs.coeffs, obs.ops):
            acc = acc + c * _apply_pauli_word_to_state(state, pw, n_wires)
        return acc
    if isinstance(obs, Operation):
        return apply_matrix_to_state(state, obs.matrix(), obs.wires, n_wires)
    if isinstance(obs, Observable):
        if obs.pauli_terms is not None:
            ham = Hamiltonian.from_pauli_dict(obs.pauli_terms)
            return apply_observable_to_state(state, ham, n_wires)
        return obs.matrix @ state
    if isinstance(obs, str):
        s = obs.strip().upper()
        pw = PauliWord({i: ch for i, ch in enumerate(s) if ch != "I"}, 1.0)
        return _apply_pauli_word_to_state(state, pw, n_wires)
    raise TypeError(f"Unsupported observable type for statevector evaluation: {type(obs).__name__}")


def _subsystem_schmidt_probs(state: np.ndarray, wires: Sequence[int], n_wires: int) -> np.ndarray:
    """Compute non-zero eigenvalues of reduced density matrix ``rho_W`` via SVD of pure state."""
    w = tuple(int(x) for x in wires)
    if not w or len(w) == n_wires:
        return np.array([1.0], dtype=np.float64)
    comp = tuple(i for i in range(n_wires) if i not in w)
    tensor = state.reshape((2,) * n_wires)
    mat = np.transpose(tensor, w + comp).reshape(1 << len(w), 1 << len(comp))
    svals = np.linalg.svd(mat, compute_uv=False)
    eigs = svals * svals
    eigs = np.clip(eigs, 0.0, None)
    tot = float(eigs.sum())
    if tot > 0.0:
        eigs /= tot
    return eigs


def _von_neumann_entropy_from_eigs(eigs: np.ndarray, log_base: float | None = None) -> float:
    pos = eigs[eigs > 1e-15]
    if pos.size == 0:
        return 0.0
    ent = float(-np.sum(pos * np.log(pos)))
    if log_base is not None:
        ent /= math.log(float(log_base))
    return max(0.0, ent)


def _reduced_density_from_state(state: np.ndarray, wires: Sequence[int], n_wires: int) -> np.ndarray:
    w = tuple(int(x) for x in wires)
    comp = tuple(i for i in range(n_wires) if i not in w)
    tensor = state.reshape((2,) * n_wires)
    mat = np.transpose(tensor, w + comp).reshape(1 << len(w), 1 << len(comp))
    return mat @ mat.conj().T


def _marginal_probs_from_state(state: np.ndarray, wires: Sequence[int], n_wires: int) -> np.ndarray:
    w = tuple(int(x) for x in wires)
    probs_nd = np.abs(state.reshape((2,) * n_wires)) ** 2
    comp = tuple(i for i in range(n_wires) if i not in w)
    if comp:
        marg = np.sum(probs_nd, axis=comp)
    else:
        marg = probs_nd
    # Map remaining sorted axes to exact requested wire order
    kept_sorted = sorted(w)
    perm = [kept_sorted.index(wire) for wire in w]
    if perm != list(range(len(w))):
        marg = np.transpose(marg, perm)
    flat = np.clip(np.real(marg).reshape(-1), 0.0, None)
    s = float(flat.sum())
    if s > 0.0:
        flat /= s
    return flat


class StatevectorDevice(QuantumDevice):
    """Exact NumPy statevector simulator (``<= 16`` qubits) with optional finite-shot sampling."""

    name: str = "default.statevector"
    supports_channels: bool = False
    supports_adjoint: bool = True
    max_wires: int = 16

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(wires=wires, shots=shots, seed=seed)
        if self.wires > self.max_wires:
            raise ValueError(
                f"StatevectorDevice supports at most {self.max_wires} wires (got {self.wires}); "
                f"use 'default.clifford' for up to 336+ Clifford qubits."
            )
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def apply_matrix_to_state(
        state: np.ndarray,
        mat: np.ndarray,
        wires: Sequence[int],
        n_wires: int,
    ) -> np.ndarray:
        return apply_matrix_to_state(state, mat, wires, n_wires)

    @staticmethod
    def apply_op_to_state(
        state: np.ndarray,
        op: Operation,
        n_wires: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        return apply_op_to_state(state, op, n_wires, rng=rng)

    def statevector_and_tape(self, tape: CircuitTape) -> tuple[np.ndarray, CircuitTape]:
        """Simulate ``tape`` and return ``(statevector, expanded_tape)`` (used by adjoint diff)."""
        n = max(self.wires, tape.num_wires)
        if n > self.max_wires:
            raise ValueError(f"Tape requires {n} wires (> StatevectorDevice limit {self.max_wires})")
        sv = np.zeros(1 << n, dtype=np.complex128)
        sv[0] = 1.0 + 0.0j
        tape.mid_circuit_outcomes.clear()
        for op in tape.operations:
            sv = apply_op_to_state(sv, op, n, rng=self._rng, outcomes_log=tape.mid_circuit_outcomes)
        return sv, tape

    def _sample_basis_indices(self, probs: np.ndarray, shots: int) -> np.ndarray:
        return self._rng.choice(probs.size, size=int(shots), p=probs)

    def _sample_pauli_hamiltonian(
        self,
        state: np.ndarray,
        obs: Any,
        n_wires: int,
        shots: int,
    ) -> tuple[float, float, np.ndarray]:
        """Finite-shot QWC sampling returning ``(mean, var, single_term_samples_or_empty)``."""
        if isinstance(obs, PauliWord):
            ham = Hamiltonian([obs.coeff], [PauliWord(obs.paulis, 1.0)])
        elif isinstance(obs, Hamiltonian):
            ham = obs
        elif isinstance(obs, Operation):
            ham = Hamiltonian([1.0], [obs._as_pauli_word()])
        elif isinstance(obs, Observable):
            ham = Hamiltonian.from_pauli_dict(obs.decompose_pauli())
        elif isinstance(obs, str):
            ham = Hamiltonian.from_pauli_dict({obs.strip().upper(): 1.0})
        else:
            raise TypeError(f"Unsupported observable for finite-shot sampling: {type(obs).__name__}")

        pdict = ham.pauli_dict(n_wires)
        id_lbl = "I" * n_wires
        mean_acc = float(pdict.get(id_lbl, 0.0))
        non_id = [lbl for lbl in pdict if lbl != id_lbl]
        if not non_id:
            return mean_acc, 0.0, np.full(shots, mean_acc, dtype=np.float64)

        groups = group_qwc_pauli_terms(non_id)
        var_acc = 0.0
        last_draws = np.zeros(shots, dtype=np.float64)
        with pause_recording():
            for basis_str, members in groups:
                rot_state = state.copy()
                for w, ax in enumerate(basis_str):
                    if ax == "X":
                        rot_state = apply_op_to_state(rot_state, Hadamard(w, record=False), n_wires)
                    elif ax == "Y":
                        rot_state = apply_op_to_state(rot_state, Sdg(w, record=False), n_wires)
                        rot_state = apply_op_to_state(rot_state, Hadamard(w, record=False), n_wires)
                p_vec = np.clip(np.abs(rot_state) ** 2, 0.0, None)
                p_vec /= float(p_vec.sum())
                draws = self._sample_basis_indices(p_vec, shots)
                grp_vals = np.zeros(shots, dtype=np.float64)
                for lbl in members:
                    coeff = pdict[lbl]
                    par = np.zeros(shots, dtype=np.int64)
                    for w, ch in enumerate(lbl):
                        if ch != "I":
                            par ^= (draws >> (n_wires - 1 - w)) & 1
                    grp_vals += coeff * np.where(par == 0, 1.0, -1.0)
                mean_acc += float(np.mean(grp_vals))
                var_acc += float(np.var(grp_vals, ddof=1)) if shots > 1 else 0.0
                last_draws = grp_vals
        return mean_acc, var_acc, last_draws

    def _evaluate_measurement(self, state: np.ndarray, m: MeasurementProcess, n_wires: int) -> Any:
        rt = m.return_type
        if rt == "state":
            return state.copy()

        if rt == "density_matrix":
            w = m.wires if m.wires else tuple(range(n_wires))
            return _reduced_density_from_state(state, w, n_wires)

        if rt == "purity":
            w = m.wires if m.wires else tuple(range(n_wires))
            eigs = _subsystem_schmidt_probs(state, w, n_wires)
            return float(np.sum(eigs * eigs))

        if rt == "mutual_info":
            wa: tuple[int, ...] = m.extra["wires_a"]
            wb: tuple[int, ...] = m.extra["wires_b"]
            base = m.extra.get("log_base")
            sa = _von_neumann_entropy_from_eigs(_subsystem_schmidt_probs(state, wa, n_wires), base)
            sb = _von_neumann_entropy_from_eigs(_subsystem_schmidt_probs(state, wb, n_wires), base)
            sab = _von_neumann_entropy_from_eigs(_subsystem_schmidt_probs(state, wa + wb, n_wires), base)
            return max(0.0, float(sa + sb - sab))

        if rt == "probs":
            w = m.wires if m.wires else tuple(range(n_wires))
            exact_p = _marginal_probs_from_state(state, w, n_wires)
            if self.shots is None:
                return exact_p
            draws = self._sample_basis_indices(exact_p, self.shots)
            hist = np.bincount(draws, minlength=exact_p.size).astype(np.float64)
            return hist / float(self.shots)

        if rt == "counts":
            w = m.wires if m.wires else tuple(range(n_wires))
            s = self.shots if self.shots is not None else 1024
            exact_p = _marginal_probs_from_state(state, w, n_wires)
            draws = self._sample_basis_indices(exact_p, s)
            k = len(w)
            out: dict[str, int] = {}
            for idx in draws:
                key = format(int(idx), f"0{k}b")
                out[key] = out.get(key, 0) + 1
            return dict(sorted(out.items()))

        if rt == "sample":
            s = self.shots if self.shots is not None else 1024
            if m.obs is None:
                w = m.wires if m.wires else tuple(range(n_wires))
                exact_p = _marginal_probs_from_state(state, w, n_wires)
                draws = self._sample_basis_indices(exact_p, s)
                k = len(w)
                bits = np.zeros((s, k), dtype=np.int64)
                for j in range(k):
                    bits[:, j] = (draws >> (k - 1 - j)) & 1
                return bits
            _, _, draws_arr = self._sample_pauli_hamiltonian(state, m.obs, n_wires, s)
            return draws_arr

        if rt == "bell_overlap":
            wa = m.extra["wires_a"]
            wb = m.extra["wires_b"]
            if self.shots is None:
                tensor = state.reshape((2,) * n_wires)
                swapped = np.moveaxis(tensor, list(wa) + list(wb), list(wb) + list(wa))
                return float(np.real(np.vdot(tensor, swapped)))
            with pause_recording():
                bell_state = apply_op_to_state(state, DestructiveBellMap(wa, wb, record=False), n_wires)
            p_vec = np.clip(np.abs(bell_state) ** 2, 0.0, None)
            p_vec /= float(p_vec.sum())
            draws = self._sample_basis_indices(p_vec, self.shots)
            par = np.zeros(self.shots, dtype=np.int64)
            for a, b in zip(wa, wb):
                ba = (draws >> (n_wires - 1 - a)) & 1
                bb = (draws >> (n_wires - 1 - b)) & 1
                par ^= (ba & bb)
            vals = np.where(par == 0, 1.0, -1.0)
            return float(np.mean(vals))

        if rt == "expval":
            if self.shots is None:
                o_psi = apply_observable_to_state(state, m.obs, n_wires)
                return float(np.real(np.vdot(state, o_psi)))
            mean_val, _, _ = self._sample_pauli_hamiltonian(state, m.obs, n_wires, self.shots)
            return mean_val

        if rt == "var":
            if self.shots is None:
                o_psi = apply_observable_to_state(state, m.obs, n_wires)
                ev = float(np.real(np.vdot(state, o_psi)))
                ev2 = float(np.real(np.vdot(o_psi, o_psi)))
                return max(0.0, ev2 - ev * ev)
            _, var_val, _ = self._sample_pauli_hamiltonian(state, m.obs, n_wires, self.shots)
            return max(0.0, var_val)

        raise ValueError(f"Unsupported measurement return_type {rt!r}")

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        sv, _ = self.statevector_and_tape(tape)
        results = [self._evaluate_measurement(sv, m, n) for m in tape.measurements]
        return self._unwrap_results(tape, results)


__all__ = [
    "StatevectorDevice",
    "apply_matrix_to_state",
    "apply_observable_to_state",
    "apply_op_to_state",
]
