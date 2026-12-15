"""Genuine Aaronson-Gottesman CHP Stabilizer Tableau Simulator ('default.clifford', 336+ qubits)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np

from ..core.observables import Observable
from ..measurements import Hamiltonian, MeasurementProcess, PauliWord
from ..ops import (
    AdjointOperation,
    DestructiveBellMap,
    GlobalPhase,
    MemoryReset,
    MidCircuitMeasure,
    Operation,
    _is_clifford_angle,
    _param_to_float,
)
from ..qnode import CircuitTape
from .base import QuantumDevice


def _pauli_product_phase_sum(
    x1: np.ndarray,
    z1: np.ndarray,
    x2: np.ndarray,
    z2: np.ndarray,
) -> int:
    """Return sum_j g(x1_j, z1_j, x2_j, z2_j) for exact Pauli multiplication phase i^g."""
    x1i = x1.astype(np.int32)
    z1i = z1.astype(np.int32)
    x2i = x2.astype(np.int32)
    z2i = z2.astype(np.int32)
    g = (
        (x1i * z1i) * (z2i - x2i)
        + (x1i * (1 - z1i)) * z2i * (2 * x2i - 1)
        + ((1 - x1i) * z1i) * x2i * (1 - 2 * z2i)
    )
    return int(np.sum(g))


class CliffordTableau:
    """Vectorized Aaronson-Gottesman CHP binary symplectic stabilizer tableau on ``n`` qubits.

    Maintains ``x, z`` of shape ``(2*n, n)`` (uint8) and phase vector ``r`` of shape ``(2*n,)``:
    - Rows ``0 .. n-1``: destabilizer generators ``D_0 .. D_{n-1}``
    - Rows ``n .. 2n-1``: stabilizer generators ``S_0 .. S_{n-1}``
    """

    def __init__(self, num_qubits: int) -> None:
        n = int(num_qubits)
        if n < 1:
            raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")
        self.n: int = n
        self.x: np.ndarray = np.zeros((2 * n, n), dtype=np.uint8)
        self.z: np.ndarray = np.zeros((2 * n, n), dtype=np.uint8)
        self.r: np.ndarray = np.zeros(2 * n, dtype=np.uint8)
        idx = np.arange(n)
        self.x[idx, idx] = 1
        self.z[n + idx, idx] = 1

    def copy(self) -> CliffordTableau:
        t = CliffordTableau.__new__(CliffordTableau)
        t.n = self.n
        t.x = self.x.copy()
        t.z = self.z.copy()
        t.r = self.r.copy()
        return t

    # --- Elementary vectorized O(n) Clifford gate updates ---

    def h(self, a: int) -> None:
        self.r ^= self.x[:, a] & self.z[:, a]
        tmp = self.x[:, a].copy()
        self.x[:, a] = self.z[:, a]
        self.z[:, a] = tmp

    def s(self, a: int) -> None:
        self.r ^= self.x[:, a] & self.z[:, a]
        self.z[:, a] ^= self.x[:, a]

    def sdg(self, a: int) -> None:
        self.r ^= self.x[:, a] & (1 ^ self.z[:, a])
        self.z[:, a] ^= self.x[:, a]

    def x_gate(self, a: int) -> None:
        self.r ^= self.z[:, a]

    def z_gate(self, a: int) -> None:
        self.r ^= self.x[:, a]

    def y_gate(self, a: int) -> None:
        self.r ^= self.x[:, a] ^ self.z[:, a]

    def sx(self, a: int) -> None:
        self.r ^= self.z[:, a] & (1 ^ self.x[:, a])
        self.x[:, a] ^= self.z[:, a]

    def sxdg(self, a: int) -> None:
        self.r ^= self.x[:, a] & self.z[:, a]
        self.x[:, a] ^= self.z[:, a]

    def cx(self, a: int, b: int) -> None:
        self.r ^= self.x[:, a] & self.z[:, b] & (self.x[:, b] ^ self.z[:, a] ^ 1)
        self.x[:, b] ^= self.x[:, a]
        self.z[:, a] ^= self.z[:, b]

    def cz(self, a: int, b: int) -> None:
        self.r ^= self.x[:, a] & self.x[:, b] & (self.z[:, a] ^ self.z[:, b])
        self.z[:, a] ^= self.x[:, b]
        self.z[:, b] ^= self.x[:, a]

    def cy(self, a: int, b: int) -> None:
        self.sdg(b)
        self.cx(a, b)
        self.s(b)

    def swap(self, a: int, b: int) -> None:
        tmp_x = self.x[:, a].copy()
        self.x[:, a] = self.x[:, b]
        self.x[:, b] = tmp_x
        tmp_z = self.z[:, a].copy()
        self.z[:, a] = self.z[:, b]
        self.z[:, b] = tmp_z

    def iswap(self, a: int, b: int) -> None:
        self.s(a)
        self.s(b)
        self.h(a)
        self.cx(a, b)
        self.cx(b, a)
        self.h(b)

    def ecr(self, a: int, b: int) -> None:
        self.cx(a, b)
        self.s(a)
        self.sx(b)
        self.x_gate(a)

    def _apply_rz_clifford(self, a: int, theta: float) -> None:
        if not _is_clifford_angle(theta):
            raise ValueError(f"Non-Clifford RZ angle {theta} cannot execute on CliffordTableau")
        k = int(round(theta / (0.5 * math.pi))) % 4
        if k == 1:
            self.s(a)
        elif k == 2:
            self.z_gate(a)
        elif k == 3:
            self.sdg(a)

    def _apply_rx_clifford(self, a: int, theta: float) -> None:
        if not _is_clifford_angle(theta):
            raise ValueError(f"Non-Clifford RX angle {theta} cannot execute on CliffordTableau")
        k = int(round(theta / (0.5 * math.pi))) % 4
        if k == 1:
            self.sx(a)
        elif k == 2:
            self.x_gate(a)
        elif k == 3:
            self.sxdg(a)

    def _apply_ry_clifford(self, a: int, theta: float) -> None:
        if not _is_clifford_angle(theta):
            raise ValueError(f"Non-Clifford RY angle {theta} cannot execute on CliffordTableau")
        k = int(round(theta / (0.5 * math.pi))) % 4
        if k == 1:
            self.z_gate(a)
            self.h(a)
        elif k == 2:
            self.y_gate(a)
        elif k == 3:
            self.h(a)
            self.z_gate(a)

    def apply_op(self, op: Operation, *, rng: np.random.Generator | None = None) -> None:
        """Apply a Clifford ``Operation`` (or Clifford-angle rotation / DestructiveBellMap / reset)."""
        if isinstance(op, GlobalPhase):
            return
        if isinstance(op, MemoryReset):
            gen = np.random.default_rng() if rng is None else rng
            for w in op.wires:
                if self.measure_z(w, rng=gen) == 1:
                    self.x_gate(w)
            return
        if isinstance(op, MidCircuitMeasure):
            gen = np.random.default_rng() if rng is None else rng
            for w in op.wires:
                bit = self.measure_z(w, rng=gen)
                if op.reset and bit == 1:
                    self.x_gate(w)
            return
        if op.is_channel:
            raise ValueError(f"CliffordTableau cannot execute noisy channel {op.name!r}")

        if isinstance(op, AdjointOperation):
            base = op.base
            if base.name == "ISWAP":
                u, v = base.wires
                self.h(v)
                self.cx(v, u)
                self.cx(u, v)
                self.h(u)
                self.sdg(v)
                self.sdg(u)
                return
            decomp = op.decomposition()
            if decomp is not None:
                for sub in decomp:
                    self.apply_op(sub, rng=rng)
                return

        decomp = op.decomposition()
        if decomp is not None:
            for sub in decomp:
                self.apply_op(sub, rng=rng)
            return

        name = op.name
        w = op.wires
        if name == "Identity":
            return
        if name == "PauliX":
            self.x_gate(w[0])
        elif name == "PauliY":
            self.y_gate(w[0])
        elif name == "PauliZ":
            self.z_gate(w[0])
        elif name == "Hadamard":
            self.h(w[0])
        elif name == "S":
            self.s(w[0])
        elif name == "Sdg":
            self.sdg(w[0])
        elif name == "SX":
            self.sx(w[0])
        elif name == "SXdg":
            self.sxdg(w[0])
        elif name == "CNOT":
            self.cx(w[0], w[1])
        elif name == "CZ":
            self.cz(w[0], w[1])
        elif name == "CY":
            self.cy(w[0], w[1])
        elif name == "SWAP":
            self.swap(w[0], w[1])
        elif name == "ISWAP":
            self.iswap(w[0], w[1])
        elif name == "ECR":
            self.ecr(w[0], w[1])
        elif name in ("RZ", "PhaseShift"):
            self._apply_rz_clifford(w[0], _param_to_float(op.params[0]))
        elif name == "RX":
            self._apply_rx_clifford(w[0], _param_to_float(op.params[0]))
        elif name == "RY":
            self._apply_ry_clifford(w[0], _param_to_float(op.params[0]))
        elif name == "IsingZZ":
            self.cx(w[0], w[1])
            self._apply_rz_clifford(w[1], _param_to_float(op.params[0]))
            self.cx(w[0], w[1])
        elif name == "IsingXX":
            self.h(w[0])
            self.h(w[1])
            self.cx(w[0], w[1])
            self._apply_rz_clifford(w[1], _param_to_float(op.params[0]))
            self.cx(w[0], w[1])
            self.h(w[0])
            self.h(w[1])
        elif name == "IsingYY":
            self.sdg(w[0])
            self.sdg(w[1])
            self.h(w[0])
            self.h(w[1])
            self.cx(w[0], w[1])
            self._apply_rz_clifford(w[1], _param_to_float(op.params[0]))
            self.cx(w[0], w[1])
            self.h(w[0])
            self.h(w[1])
            self.s(w[0])
            self.s(w[1])
        elif name == "CPhase":
            ph = _param_to_float(op.params[0])
            ratio = ph / math.pi
            if abs(ratio - round(ratio)) > 1e-8:
                raise ValueError(f"Non-Clifford CPhase angle {ph} cannot execute on CliffordTableau")
            if int(round(ratio)) % 2 == 1:
                self.cz(w[0], w[1])
        else:
            raise ValueError(
                f"Non-Clifford gate {name!r} cannot execute on 'default.clifford'; "
                f"use 'default.statevector' or 'default.mixed'"
            )

    def apply_ir_gate(self, gate: tuple[object, ...]) -> None:
        """Apply a single ``QuantumCircuitIR`` Clifford gate tuple directly."""
        g = str(gate[0]).lower()
        if g in ("id", "barrier"):
            return
        if g == "x":
            self.x_gate(int(gate[1]))  # type: ignore[arg-type]
        elif g == "y":
            self.y_gate(int(gate[1]))  # type: ignore[arg-type]
        elif g == "z":
            self.z_gate(int(gate[1]))  # type: ignore[arg-type]
        elif g == "h":
            self.h(int(gate[1]))  # type: ignore[arg-type]
        elif g == "s":
            self.s(int(gate[1]))  # type: ignore[arg-type]
        elif g == "sdg":
            self.sdg(int(gate[1]))  # type: ignore[arg-type]
        elif g == "sx":
            self.sx(int(gate[1]))  # type: ignore[arg-type]
        elif g == "cx":
            self.cx(int(gate[1]), int(gate[2]))  # type: ignore[arg-type]
        elif g == "cz":
            self.cz(int(gate[1]), int(gate[2]))  # type: ignore[arg-type]
        elif g == "cy":
            self.cy(int(gate[1]), int(gate[2]))  # type: ignore[arg-type]
        elif g == "swap":
            self.swap(int(gate[1]), int(gate[2]))  # type: ignore[arg-type]
        elif g in ("rz", "p", "u1"):
            self._apply_rz_clifford(int(gate[1]), float(gate[2]))  # type: ignore[arg-type]
        elif g == "rx":
            self._apply_rx_clifford(int(gate[1]), float(gate[2]))  # type: ignore[arg-type]
        elif g == "ry":
            self._apply_ry_clifford(int(gate[1]), float(gate[2]))  # type: ignore[arg-type]
        else:
            raise ValueError(f"Non-Clifford IR gate {gate!r} on CliffordTableau")

    # --- Exact O(n^2) Pauli Expectation Value via Destabilizer Symplectic Dual Basis ---

    def expectation_pauli_word(self, pw: PauliWord) -> float:
        """Compute EXACT ``<psi | pw | psi>`` in O(n^2) without modifying the tableau."""
        if not pw.paulis:
            return float(pw.coeff)
        n = self.n
        x_p = np.zeros(n, dtype=np.uint8)
        z_p = np.zeros(n, dtype=np.uint8)
        for w, sym in pw.paulis.items():
            if w >= n:
                raise ValueError(f"Observable wire {w} exceeds tableau width {n}")
            if sym in ("X", "Y"):
                x_p[w] = 1
            if sym in ("Z", "Y"):
                z_p[w] = 1

        # 1. Symplectic inner product with all stabilizers S_0..S_{n-1}
        # Note: int32 dot prevents uint8 overflow when n >= 256 (e.g. 336Q!)
        stab_anticomm = (
            self.x[n:].astype(np.int32) @ z_p.astype(np.int32)
            + self.z[n:].astype(np.int32) @ x_p.astype(np.int32)
        ) & 1
        if np.any(stab_anticomm):
            return 0.0

        # 2. Destabilizer dual basis directly selects exact stabilizer subset producing +-P
        destab_anticomm = (
            self.x[:n].astype(np.int32) @ z_p.astype(np.int32)
            + self.z[:n].astype(np.int32) @ x_p.astype(np.int32)
        ) & 1
        sel_indices = np.flatnonzero(destab_anticomm)

        x_acc = np.zeros(n, dtype=np.uint8)
        z_acc = np.zeros(n, dtype=np.uint8)
        r_acc = 0
        for k in sel_indices:
            row = n + int(k)
            g_sum = _pauli_product_phase_sum(self.x[row], self.z[row], x_acc, z_acc)
            total = (2 * r_acc + 2 * int(self.r[row]) + g_sum) & 3
            r_acc = total >> 1
            x_acc ^= self.x[row]
            z_acc ^= self.z[row]

        sign = -1.0 if r_acc else 1.0
        return float(pw.coeff) * sign

    # --- Exact Aaronson-Gottesman CHP Projective Z-Measurement ---

    def measure_z(self, a: int, *, rng: np.random.Generator | None = None) -> int:
        """Projectively measure qubit ``a`` in the computational Z basis (mutates tableau on random collapse)."""
        n = self.n
        stab_x = self.x[n:, a]
        pivots = np.flatnonzero(stab_x)
        if pivots.size > 0:
            # Random 50/50 outcome: p is first anticommuting stabilizer row
            p = n + int(pivots[0])
            destab_p = p - n
            all_hits = np.flatnonzero(self.x[:, a])
            targets = all_hits[(all_hits != p) & (all_hits != destab_p)]
            if targets.size > 0:
                x1 = self.x[p].astype(np.int32)
                z1 = self.z[p].astype(np.int32)
                x2 = self.x[targets].astype(np.int32)
                z2 = self.z[targets].astype(np.int32)
                g_sum = np.sum(
                    (x1 * z1) * (z2 - x2)
                    + (x1 * (1 - z1)) * z2 * (2 * x2 - 1)
                    + ((1 - x1) * z1) * x2 * (1 - 2 * z2),
                    axis=1,
                )
                total = (2 * self.r[targets].astype(np.int32) + 2 * int(self.r[p]) + g_sum) & 3
                self.r[targets] = (total >> 1).astype(np.uint8)
                self.x[targets] ^= self.x[p]
                self.z[targets] ^= self.z[p]

            self.x[destab_p] = self.x[p]
            self.z[destab_p] = self.z[p]
            self.r[destab_p] = self.r[p]
            self.x[p] = 0
            self.z[p] = 0
            self.z[p, a] = 1
            gen = np.random.default_rng() if rng is None else rng
            outcome = int(gen.integers(0, 2))
            self.r[p] = np.uint8(outcome)
            return outcome

        # Deterministic outcome: sum stabilizers whose paired destabilizer has x[k, a] == 1
        sel_indices = np.flatnonzero(self.x[:n, a])
        x_acc = np.zeros(n, dtype=np.uint8)
        z_acc = np.zeros(n, dtype=np.uint8)
        r_acc = 0
        for k in sel_indices:
            row = n + int(k)
            g_sum = _pauli_product_phase_sum(self.x[row], self.z[row], x_acc, z_acc)
            total = (2 * r_acc + 2 * int(self.r[row]) + g_sum) & 3
            r_acc = total >> 1
            x_acc ^= self.x[row]
            z_acc ^= self.z[row]
        return int(r_acc)

    def sample_bitstrings(
        self,
        wires: Sequence[int],
        shots: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample ``shots`` computational-basis bit rows of shape ``(shots, len(wires))``."""
        gen = np.random.default_rng() if rng is None else rng
        w_list = [int(w) for w in wires]
        s = int(shots)
        samples = np.zeros((s, len(w_list)), dtype=np.int64)
        for shot_i in range(s):
            clone = self.copy()
            for col_j, wire in enumerate(w_list):
                samples[shot_i, col_j] = clone.measure_z(wire, rng=gen)
        return samples


def _obs_to_hamiltonian_cliff(obs: Any) -> Hamiltonian:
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
    raise TypeError(f"Unsupported observable type for CliffordTableauDevice: {type(obs).__name__}")


def _pauli_word_product(pw1: PauliWord, pw2: PauliWord) -> tuple[complex, PauliWord]:
    """Exact product ``pw1 * pw2 = phase * PauliWord`` for variance computation ``<H^2>``."""
    phase = complex(pw1.coeff * pw2.coeff)
    out: dict[int, str] = {}
    all_w = set(pw1.paulis.keys()) | set(pw2.paulis.keys())
    mul_table = {
        ("X", "Y"): (1.0j, "Z"),
        ("Y", "Z"): (1.0j, "X"),
        ("Z", "X"): (1.0j, "Y"),
        ("Y", "X"): (-1.0j, "Z"),
        ("Z", "Y"): (-1.0j, "X"),
        ("X", "Z"): (-1.0j, "Y"),
    }
    for w in all_w:
        a = pw1.paulis.get(w, "I")
        b = pw2.paulis.get(w, "I")
        if a == "I":
            out[w] = b
        elif b == "I":
            out[w] = a
        elif a == b:
            continue
        else:
            ph, sym = mul_table[(a, b)]
            phase *= ph
            out[w] = sym
    return phase, PauliWord(out, 1.0)


class CliffordTableauDevice(QuantumDevice):
    """Scalable Aaronson-Gottesman CHP Stabilizer Simulator supporting ``336+`` qubits in milliseconds."""

    name: str = "default.clifford"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(wires=wires, shots=shots, seed=seed)
        self._rng = np.random.default_rng(seed)

    def tableau_for_tape(self, tape: CircuitTape) -> CliffordTableau:
        n = max(self.wires, tape.num_wires)
        tab = CliffordTableau(n)
        for op in tape.operations:
            tab.apply_op(op, rng=self._rng)
        return tab

    def _sample_pauli_expval(self, tab: CliffordTableau, ham: Hamiltonian, shots: int) -> tuple[float, float, np.ndarray]:
        mean_acc = 0.0
        var_acc = 0.0
        last_draws = np.zeros(shots, dtype=np.float64)
        for coeff, pw in zip(ham.coeffs, ham.ops):
            if pw.is_identity:
                mean_acc += coeff
                last_draws = np.full(shots, coeff, dtype=np.float64)
                continue
            rot = tab.copy()
            active_wires = list(pw.paulis.keys())
            for w, sym in pw.paulis.items():
                if sym == "X":
                    rot.h(w)
                elif sym == "Y":
                    rot.sdg(w)
                    rot.h(w)
            bits = rot.sample_bitstrings(active_wires, shots, rng=self._rng)
            par = np.sum(bits, axis=1) & 1
            draws = coeff * np.where(par == 0, 1.0, -1.0)
            mean_acc += float(np.mean(draws))
            var_acc += float(np.var(draws, ddof=1)) if shots > 1 else 0.0
            last_draws = draws
        return mean_acc, var_acc, last_draws

    def _evaluate_measurement(self, tab: CliffordTableau, m: MeasurementProcess, n_wires: int) -> Any:
        rt = m.return_type

        if rt == "expval":
            ham = _obs_to_hamiltonian_cliff(m.obs)
            if self.shots is None:
                return float(sum(c * tab.expectation_pauli_word(pw) for c, pw in zip(ham.coeffs, ham.ops)))
            mean_val, _, _ = self._sample_pauli_expval(tab, ham, self.shots)
            return mean_val

        if rt == "var":
            ham = _obs_to_hamiltonian_cliff(m.obs)
            if self.shots is None:
                ev = float(sum(c * tab.expectation_pauli_word(pw) for c, pw in zip(ham.coeffs, ham.ops)))
                ev2 = 0.0
                for c1, p1 in zip(ham.coeffs, ham.ops):
                    for c2, p2 in zip(ham.coeffs, ham.ops):
                        ph, prod_pw = _pauli_word_product(p1, p2)
                        val = tab.expectation_pauli_word(prod_pw)
                        ev2 += float(np.real(c1 * c2 * ph)) * val
                return max(0.0, ev2 - ev * ev)
            _, var_val, _ = self._sample_pauli_expval(tab, ham, self.shots)
            return max(0.0, var_val)

        if rt == "counts":
            w = m.wires if m.wires else tuple(range(n_wires))
            s = self.shots if self.shots is not None else 1024
            bits = tab.sample_bitstrings(w, s, rng=self._rng)
            out: dict[str, int] = {}
            for row in bits:
                key = "".join("1" if b else "0" for b in row)
                out[key] = out.get(key, 0) + 1
            return dict(sorted(out.items()))

        if rt == "probs":
            w = m.wires if m.wires else tuple(range(n_wires))
            if len(w) > 16:
                raise ValueError(f"probs() vector of length 2^{len(w)} exceeds memory limit; use expval() or counts()")
            if self.shots is None:
                # Exact probability via Walsh-Hadamard transform over Z-Pauli expectations on wires w
                k = len(w)
                dim = 1 << k
                z_exps = np.zeros(dim, dtype=np.float64)
                for mask in range(dim):
                    pmap = {w[j]: "Z" for j in range(k) if (mask >> (k - 1 - j)) & 1}
                    z_exps[mask] = tab.expectation_pauli_word(PauliWord(pmap, 1.0))
                # p(x) = 2^{-k} sum_mask (-1)^{popcount(x & mask)} <Z_mask>
                p = np.zeros(dim, dtype=np.float64)
                for x_idx in range(dim):
                    acc = 0.0
                    for mask in range(dim):
                        sign = -1.0 if (bin(x_idx & mask).count("1") & 1) else 1.0
                        acc += sign * z_exps[mask]
                    p[x_idx] = max(0.0, acc / float(dim))
                s_tot = float(p.sum())
                return p / s_tot if s_tot > 0.0 else p
            bits = tab.sample_bitstrings(w, self.shots, rng=self._rng)
            k = len(w)
            powers = (1 << np.arange(k - 1, -1, -1, dtype=np.int64))
            indices = bits @ powers
            return np.bincount(indices, minlength=1 << k).astype(np.float64) / float(self.shots)

        if rt == "sample":
            s = self.shots if self.shots is not None else 1024
            if m.obs is None:
                w = m.wires if m.wires else tuple(range(n_wires))
                return tab.sample_bitstrings(w, s, rng=self._rng)
            ham = _obs_to_hamiltonian_cliff(m.obs)
            _, _, draws = self._sample_pauli_expval(tab, ham, s)
            return draws

        if rt == "bell_overlap":
            wa: tuple[int, ...] = m.extra["wires_a"]
            wb: tuple[int, ...] = m.extra["wires_b"]
            k = len(wa)
            if self.shots is None and k <= 5:
                # Exact SWAP = 2^{-k} sum_{P in {I,X,Y,Z}^k} P_A (x) P_B
                acc = 0.0
                for combo in itertools.product(("I", "X", "Y", "Z"), repeat=k):
                    pmap: dict[int, str] = {}
                    for j, sym in enumerate(combo):
                        if sym != "I":
                            pmap[wa[j]] = sym
                            pmap[wb[j]] = sym
                    acc += tab.expectation_pauli_word(PauliWord(pmap, 1.0))
                return float(acc / float(1 << k))
            # Destructive Bell measurement sampling (works for arbitrary k up to 168 pairs = 336Q!)
            s = self.shots if self.shots is not None else 1024
            clone = tab.copy()
            for a, b in zip(wa, wb):
                clone.cx(a, b)
                clone.h(a)
            bits = clone.sample_bitstrings(wa + wb, s, rng=self._rng)
            par = np.zeros(s, dtype=np.int64)
            for j in range(k):
                par ^= (bits[:, j] & bits[:, k + j])
            return float(np.mean(np.where(par == 0, 1.0, -1.0)))

        raise ValueError(
            f"Measurement {rt!r} is not supported on 'default.clifford' (supports expval, var, probs, counts, sample, bell_overlap)"
        )

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        tab = self.tableau_for_tape(tape)
        results = [self._evaluate_measurement(tab, m, n) for m in tape.measurements]
        return self._unwrap_results(tape, results)


__all__ = [
    "CliffordTableau",
    "CliffordTableauDevice",
]
