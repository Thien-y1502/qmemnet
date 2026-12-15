"""Exact density-matrix open-system simulator backend ('default.mixed', <= 10 qubits)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..core.observables import Observable, group_qwc_pauli_terms
from ..measurements import Hamiltonian, MeasurementProcess, PauliWord
from ..ops import (
    DepolarizingChannel,
    DestructiveBellMap,
    GlobalPhase,
    Hadamard,
    Operation,
    Sdg,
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


def apply_kraus_to_density(
    rho: np.ndarray,
    kraus_list: Sequence[np.ndarray],
    wires: Sequence[int],
    n_wires: int,
) -> np.ndarray:
    """Apply CPTP channel ``rho -> sum_k K_k rho K_k^dagger`` via direct tensor contraction."""
    w = tuple(int(x) for x in wires)
    k = len(w)
    if k == 0:
        return rho.copy()
    dim = 1 << n_wires
    rho_t = rho.reshape((2,) * (2 * n_wires))
    ket_axes = list(w)
    bra_axes = [n_wires + x for x in w]
    in_axes = list(range(k, 2 * k))
    out_axes = list(range(k))
    acc = np.zeros_like(rho_t)

    for k_mat in kraus_list:
        kt = np.asarray(k_mat, dtype=np.complex128).reshape((2,) * (2 * k))
        left = np.tensordot(kt, rho_t, axes=(in_axes, ket_axes))
        left = np.moveaxis(left, out_axes, ket_axes)
        both = np.tensordot(kt.conj(), left, axes=(in_axes, bra_axes))
        both = np.moveaxis(both, out_axes, bra_axes)
        acc += both

    return acc.reshape(dim, dim)


def _apply_left_matrix_to_density(
    rho: np.ndarray,
    mat: np.ndarray,
    wires: Sequence[int],
    n_wires: int,
) -> np.ndarray:
    w = tuple(int(x) for x in wires)
    k = len(w)
    if k == 0:
        return rho.copy()
    dim = 1 << n_wires
    rho_t = rho.reshape((2,) * (2 * n_wires))
    mt = np.asarray(mat, dtype=np.complex128).reshape((2,) * (2 * k))
    in_axes = list(range(k, 2 * k))
    out_axes = list(range(k))
    res = np.tensordot(mt, rho_t, axes=(in_axes, list(w)))
    res = np.moveaxis(res, out_axes, list(w))
    return res.reshape(dim, dim)


def _apply_pauli_word_left(rho: np.ndarray, pw: PauliWord, n_wires: int) -> np.ndarray:
    cur = rho * pw.coeff
    for w, sym in pw.paulis.items():
        cur = _apply_left_matrix_to_density(cur, _PAULI_MATS[sym], (w,), n_wires)
    return cur


def _apply_observable_left(rho: np.ndarray, obs: Any, n_wires: int) -> np.ndarray:
    if isinstance(obs, PauliWord):
        return _apply_pauli_word_left(rho, obs, n_wires)
    if isinstance(obs, Hamiltonian):
        acc = np.zeros_like(rho)
        for c, pw in zip(obs.coeffs, obs.ops):
            acc = acc + c * _apply_pauli_word_left(rho, pw, n_wires)
        return acc
    if isinstance(obs, Operation):
        return _apply_left_matrix_to_density(rho, obs.matrix(), obs.wires, n_wires)
    if isinstance(obs, Observable):
        if obs.pauli_terms is not None:
            return _apply_observable_left(rho, Hamiltonian.from_pauli_dict(obs.pauli_terms), n_wires)
        return obs.matrix @ rho
    if isinstance(obs, str):
        s = obs.strip().upper()
        pw = PauliWord({i: ch for i, ch in enumerate(s) if ch != "I"}, 1.0)
        return _apply_pauli_word_left(rho, pw, n_wires)
    raise TypeError(f"Unsupported observable type for MixedStateDevice: {type(obs).__name__}")


def _reduced_density_from_rho(rho: np.ndarray, wires: Sequence[int], n_wires: int) -> np.ndarray:
    w = tuple(int(x) for x in wires)
    if w == tuple(range(n_wires)):
        return rho.copy()
    tensor = rho.reshape((2,) * (2 * n_wires))
    traced = [q for q in range(n_wires) if q not in w]
    cur_n = n_wires
    for q in sorted(traced, reverse=True):
        tensor = np.trace(tensor, axis1=q, axis2=q + cur_n)
        cur_n -= 1
    kept_sorted = sorted(w)
    if list(w) != kept_sorted:
        k = len(w)
        perm_k = [kept_sorted.index(wire) for wire in w]
        perm = perm_k + [k + p for p in perm_k]
        tensor = np.transpose(tensor, perm)
    dim_w = 1 << len(w)
    return np.asarray(tensor, dtype=np.complex128).reshape(dim_w, dim_w)


def _von_neumann_entropy(rho_sub: np.ndarray, log_base: float | None = None) -> float:
    eigs = np.clip(np.real(np.linalg.eigvalsh(rho_sub)), 0.0, None)
    pos = eigs[eigs > 1e-15]
    if pos.size == 0:
        return 0.0
    ent = float(-np.sum(pos * np.log(pos)))
    if log_base is not None:
        ent /= math.log(float(log_base))
    return max(0.0, ent)


class MixedStateDevice(QuantumDevice):
    """Exact density-matrix simulator (``<= 10`` qubits) supporting Kraus noise channels & 2Q gate noise."""

    name: str = "default.mixed"
    supports_channels: bool = True
    supports_adjoint: bool = False
    max_wires: int = 10

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = None,
        noise_p: float = 0.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(wires=wires, shots=shots, seed=seed)
        if self.wires > self.max_wires:
            raise ValueError(
                f"MixedStateDevice supports at most {self.max_wires} wires (got {self.wires})"
            )
        np_val = float(noise_p)
        if not (0.0 <= np_val <= 1.0):
            raise ValueError(f"noise_p must lie in [0, 1], got {noise_p}")
        self.noise_p: float = np_val
        self._rng = np.random.default_rng(seed)

    def _apply_op(self, rho: np.ndarray, op: Operation, n_wires: int) -> np.ndarray:
        if isinstance(op, GlobalPhase):
            # Global phase cancels in U rho U^dagger
            return rho
        if op.is_channel:
            return apply_kraus_to_density(rho, op.kraus_ops(), op.wires, n_wires)

        decomp = op.decomposition()
        if decomp is not None and (op.num_wires > 2 or self.noise_p > 0.0):
            cur = rho
            for sub in decomp:
                cur = self._apply_op(cur, sub, n_wires)
            return cur

        out = apply_kraus_to_density(rho, [op.matrix()], op.wires, n_wires)
        if self.noise_p > 0.0 and op.num_wires >= 2:
            with pause_recording():
                for w in op.wires:
                    ch = DepolarizingChannel(self.noise_p, w, record=False)
                    out = apply_kraus_to_density(out, ch.kraus_ops(), (w,), n_wires)
        return out

    def density_matrix_for_tape(self, tape: CircuitTape) -> np.ndarray:
        n = max(self.wires, tape.num_wires)
        if n > self.max_wires:
            raise ValueError(f"Tape requires {n} wires (> MixedStateDevice limit {self.max_wires})")
        dim = 1 << n
        rho = np.zeros((dim, dim), dtype=np.complex128)
        rho[0, 0] = 1.0 + 0.0j
        for op in tape.operations:
            rho = self._apply_op(rho, op, n)
        # Symmetrize tiny floating-point Hermiticity drift
        rho = 0.5 * (rho + rho.conj().T)
        return rho

    def _diag_probs(self, rho: np.ndarray, wires: Sequence[int], n_wires: int) -> np.ndarray:
        sub = _reduced_density_from_rho(rho, wires, n_wires)
        p = np.clip(np.real(np.diag(sub)), 0.0, None)
        s = float(p.sum())
        if s > 0.0:
            p /= s
        return p

    def _sample_pauli_hamiltonian(
        self,
        rho: np.ndarray,
        obs: Any,
        n_wires: int,
        shots: int,
    ) -> tuple[float, float, np.ndarray]:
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
                rot_rho = rho.copy()
                for w, ax in enumerate(basis_str):
                    if ax == "X":
                        rot_rho = apply_kraus_to_density(rot_rho, [Hadamard(w, record=False).matrix()], (w,), n_wires)
                    elif ax == "Y":
                        rot_rho = apply_kraus_to_density(rot_rho, [Sdg(w, record=False).matrix()], (w,), n_wires)
                        rot_rho = apply_kraus_to_density(rot_rho, [Hadamard(w, record=False).matrix()], (w,), n_wires)
                p_vec = np.clip(np.real(np.diag(rot_rho)), 0.0, None)
                p_vec /= float(p_vec.sum())
                draws = self._rng.choice(p_vec.size, size=shots, p=p_vec)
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

    def _evaluate_measurement(self, rho: np.ndarray, m: MeasurementProcess, n_wires: int) -> Any:
        rt = m.return_type
        if rt == "state":
            raise ValueError("MixedStateDevice represents density matrices; use density_matrix() instead of state()")

        if rt == "density_matrix":
            w = m.wires if m.wires else tuple(range(n_wires))
            return _reduced_density_from_rho(rho, w, n_wires)

        if rt == "purity":
            w = m.wires if m.wires else tuple(range(n_wires))
            sub = _reduced_density_from_rho(rho, w, n_wires)
            return float(np.real(np.trace(sub @ sub)))

        if rt == "mutual_info":
            wa: tuple[int, ...] = m.extra["wires_a"]
            wb: tuple[int, ...] = m.extra["wires_b"]
            base = m.extra.get("log_base")
            sa = _von_neumann_entropy(_reduced_density_from_rho(rho, wa, n_wires), base)
            sb = _von_neumann_entropy(_reduced_density_from_rho(rho, wb, n_wires), base)
            sab = _von_neumann_entropy(_reduced_density_from_rho(rho, wa + wb, n_wires), base)
            return max(0.0, float(sa + sb - sab))

        if rt == "probs":
            w = m.wires if m.wires else tuple(range(n_wires))
            exact_p = self._diag_probs(rho, w, n_wires)
            if self.shots is None:
                return exact_p
            draws = self._rng.choice(exact_p.size, size=self.shots, p=exact_p)
            return np.bincount(draws, minlength=exact_p.size).astype(np.float64) / float(self.shots)

        if rt == "counts":
            w = m.wires if m.wires else tuple(range(n_wires))
            s = self.shots if self.shots is not None else 1024
            exact_p = self._diag_probs(rho, w, n_wires)
            draws = self._rng.choice(exact_p.size, size=s, p=exact_p)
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
                exact_p = self._diag_probs(rho, w, n_wires)
                draws = self._rng.choice(exact_p.size, size=s, p=exact_p)
                k = len(w)
                bits = np.zeros((s, k), dtype=np.int64)
                for j in range(k):
                    bits[:, j] = (draws >> (k - 1 - j)) & 1
                return bits
            _, _, arr = self._sample_pauli_hamiltonian(rho, m.obs, n_wires, s)
            return arr

        if rt == "bell_overlap":
            wa = m.extra["wires_a"]
            wb = m.extra["wires_b"]
            if self.shots is None:
                dim = 1 << n_wires
                tensor = rho.reshape((2,) * (2 * n_wires))
                swapped = np.moveaxis(tensor, list(wa) + list(wb), list(wb) + list(wa))
                return float(np.real(np.trace(swapped.reshape(dim, dim))))
            with pause_recording():
                b_rho = apply_kraus_to_density(rho, [DestructiveBellMap(wa, wb, record=False).matrix()], wa + wb, n_wires)
            p_vec = np.clip(np.real(np.diag(b_rho)), 0.0, None)
            p_vec /= float(p_vec.sum())
            draws = self._rng.choice(p_vec.size, size=self.shots, p=p_vec)
            par = np.zeros(self.shots, dtype=np.int64)
            for a, b in zip(wa, wb):
                ba = (draws >> (n_wires - 1 - a)) & 1
                bb = (draws >> (n_wires - 1 - b)) & 1
                par ^= (ba & bb)
            return float(np.mean(np.where(par == 0, 1.0, -1.0)))

        if rt == "expval":
            if self.shots is None:
                o_rho = _apply_observable_left(rho, m.obs, n_wires)
                return float(np.real(np.trace(o_rho)))
            mean_val, _, _ = self._sample_pauli_hamiltonian(rho, m.obs, n_wires, self.shots)
            return mean_val

        if rt == "var":
            if self.shots is None:
                o_rho = _apply_observable_left(rho, m.obs, n_wires)
                ev = float(np.real(np.trace(o_rho)))
                o2_rho = _apply_observable_left(o_rho, m.obs, n_wires)
                ev2 = float(np.real(np.trace(o2_rho)))
                return max(0.0, ev2 - ev * ev)
            _, var_val, _ = self._sample_pauli_hamiltonian(rho, m.obs, n_wires, self.shots)
            return max(0.0, var_val)

        raise ValueError(f"Unsupported measurement return_type {rt!r}")

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        rho = self.density_matrix_for_tape(tape)
        results = [self._evaluate_measurement(rho, m, n) for m in tape.measurements]
        return self._unwrap_results(tape, results)


__all__ = [
    "MixedStateDevice",
    "apply_kraus_to_density",
]
