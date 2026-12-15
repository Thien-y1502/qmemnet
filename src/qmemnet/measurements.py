"""Pauli words, Hamiltonians, Bell-frame & QWC grouping, and measurement process descriptors."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .core.observables import Observable, group_qwc_pauli_terms, pauli_string
from .ops import Operation, _normalize_wires, remove_op


_PAULI_2X2 = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


class PauliWord:
    """Weighted tensor product of single-qubit Pauli operators on arbitrary wire indices."""

    def __init__(self, paulis: Mapping[int, str], coeff: float = 1.0) -> None:
        clean: dict[int, str] = {}
        for w, sym in paulis.items():
            wi = int(w)
            if wi < 0:
                raise ValueError(f"Wire index must be non-negative, got {wi}")
            s = str(sym).strip().upper()
            if s not in ("I", "X", "Y", "Z"):
                raise ValueError(f"Invalid Pauli symbol {sym!r}; expected one of I, X, Y, Z")
            if s != "I":
                clean[wi] = s
        c = float(coeff)
        if not math.isfinite(c):
            raise ValueError(f"PauliWord coefficient must be finite, got {coeff!r}")
        self.paulis: dict[int, str] = dict(sorted(clean.items()))
        self.coeff: float = c

    @property
    def wires(self) -> tuple[int, ...]:
        return tuple(self.paulis.keys())

    @property
    def is_identity(self) -> bool:
        return len(self.paulis) == 0

    def to_label(self, num_qubits: int | None = None) -> str:
        """Return wire-0-first Pauli string (e.g. ``'ZXI'``)."""
        min_n = (max(self.paulis.keys()) + 1) if self.paulis else 1
        n = min_n if num_qubits is None else int(num_qubits)
        if n < min_n:
            raise ValueError(f"num_qubits={n} is smaller than max wire index {min_n - 1}")
        chars = ["I"] * n
        for w, sym in self.paulis.items():
            chars[w] = sym
        return "".join(chars)

    def pauli_dict(self, num_qubits: int | None = None) -> dict[str, float]:
        if abs(self.coeff) < 1e-15:
            return {}
        return {self.to_label(num_qubits): self.coeff}

    def matrix(self, wires: Sequence[int] | None = None) -> np.ndarray:
        """Build the exact dense Hermitian matrix over ``wires`` (default ``0..max_wire``)."""
        if wires is None:
            n = (max(self.paulis.keys()) + 1) if self.paulis else 1
            wire_order = tuple(range(n))
        else:
            wire_order = _normalize_wires(wires)
        if any(w not in wire_order for w in self.paulis):
            raise ValueError(f"PauliWord wires {self.wires} not contained in wire order {wire_order}")
        mat = np.array([[self.coeff + 0.0j]], dtype=np.complex128)
        for w in wire_order:
            sym = self.paulis.get(w, "I")
            mat = np.kron(mat, _PAULI_2X2[sym])
        return mat

    def __matmul__(self, other: Any) -> PauliWord | Hamiltonian:
        if isinstance(other, Operation):
            remove_op(other)
            other = other._as_pauli_word()
        if isinstance(other, PauliWord):
            overlap = set(self.paulis.keys()) & set(other.paulis.keys())
            if overlap:
                raise ValueError(
                    f"Tensor product '@' requires disjoint wires; overlapping wires: {sorted(overlap)}"
                )
            merged = dict(self.paulis)
            merged.update(other.paulis)
            return PauliWord(merged, coeff=self.coeff * other.coeff)
        if isinstance(other, Hamiltonian):
            return Hamiltonian([self.coeff], [PauliWord(self.paulis, 1.0)]) @ other
        return NotImplemented

    def __mul__(self, scalar: Any) -> PauliWord:
        if isinstance(scalar, (int, float, np.floating, np.integer)):
            return PauliWord(self.paulis, coeff=self.coeff * float(scalar))
        return NotImplemented

    def __rmul__(self, scalar: Any) -> PauliWord:
        return self.__mul__(scalar)

    def __neg__(self) -> PauliWord:
        return PauliWord(self.paulis, coeff=-self.coeff)

    def __pos__(self) -> PauliWord:
        return PauliWord(self.paulis, coeff=self.coeff)

    def __add__(self, other: Any) -> Hamiltonian:
        if isinstance(other, Operation):
            remove_op(other)
            other = other._as_pauli_word()
        if isinstance(other, PauliWord):
            return Hamiltonian(
                [self.coeff, other.coeff],
                [PauliWord(self.paulis, 1.0), PauliWord(other.paulis, 1.0)],
            )
        if isinstance(other, Hamiltonian):
            return Hamiltonian([self.coeff], [PauliWord(self.paulis, 1.0)]) + other
        return NotImplemented

    def __sub__(self, other: Any) -> Hamiltonian:
        if isinstance(other, Operation):
            remove_op(other)
            other = other._as_pauli_word()
        if isinstance(other, PauliWord):
            return Hamiltonian(
                [self.coeff, -other.coeff],
                [PauliWord(self.paulis, 1.0), PauliWord(other.paulis, 1.0)],
            )
        if isinstance(other, Hamiltonian):
            return Hamiltonian([self.coeff], [PauliWord(self.paulis, 1.0)]) - other
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PauliWord):
            return False
        return self.paulis == other.paulis and math.isclose(self.coeff, other.coeff, rel_tol=1e-12, abs_tol=1e-12)

    def __repr__(self) -> str:
        if not self.paulis:
            return f"{self.coeff:g} * I"
        body = " @ ".join(f"{sym}({w})" for w, sym in self.paulis.items())
        return f"{self.coeff:g} * ({body})" if not math.isclose(self.coeff, 1.0) else body


@dataclass(frozen=True)
class BellFrameGroup:
    """Measurement basis group produced by ``Hamiltonian.bell_frame_groups``."""

    kind: str  # "bell" or "qwc"
    pair_wires: tuple[tuple[int, int], ...]
    basis: str
    terms: dict[str, float]


def _coerce_pauli_term(op: Any) -> tuple[float, PauliWord]:
    if isinstance(op, PauliWord):
        return (op.coeff, PauliWord(op.paulis, 1.0))
    if isinstance(op, Operation):
        remove_op(op)
        pw = op._as_pauli_word()
        return (pw.coeff, PauliWord(pw.paulis, 1.0))
    if isinstance(op, str):
        s = op.strip().upper()
        return (1.0, PauliWord({i: ch for i, ch in enumerate(s) if ch != "I"}, 1.0))
    raise TypeError(f"Unsupported Hamiltonian term type: {type(op).__name__}")


def _auto_select_bell_pairs(
    labels: Sequence[str],
    num_qubits: int,
) -> tuple[tuple[int, int], ...]:
    """Greedily select disjoint wire pairs maximizing collapsed {XX, YY, ZZ} Bell-frame terms."""
    if num_qubits < 2:
        return ()
    pair_kinds: dict[tuple[int, int], set[str]] = {}
    pair_counts: dict[tuple[int, int], int] = {}
    for lbl in labels:
        for a in range(num_qubits):
            ca = lbl[a]
            if ca == "I":
                continue
            for b in range(a + 1, num_qubits):
                if lbl[b] == ca:
                    pair = (a, b)
                    pair_kinds.setdefault(pair, set()).add(ca)
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
    # Prioritize pairs that actually collapse >= 2 distinct axes among {XX, YY, ZZ}
    candidates = [
        (len(pair_kinds[p]), pair_counts[p], -p[0], -p[1], p)
        for p in pair_kinds
        if len(pair_kinds[p]) >= 2
    ]
    candidates.sort(reverse=True)
    chosen: list[tuple[int, int]] = []
    used: set[int] = set()
    for _, _, _, _, (a, b) in candidates:
        if a not in used and b not in used:
            chosen.append((a, b))
            used.add(a)
            used.add(b)
    return tuple(chosen)


class Hamiltonian:
    """Linear combination of Pauli observables ``H = sum_i c_i P_i`` with QWC & Bell-frame grouping."""

    def __init__(
        self,
        coeffs: Sequence[float],
        ops: Sequence[PauliWord | Operation | str],
    ) -> None:
        if len(coeffs) != len(ops):
            raise ValueError(f"coeffs ({len(coeffs)}) and ops ({len(ops)}) must have equal length")
        combined: dict[tuple[tuple[int, str], ...], float] = {}
        for c, op in zip(coeffs, ops):
            extra_c, unit_pw = _coerce_pauli_term(op)
            total_c = float(c) * float(extra_c)
            if not math.isfinite(total_c):
                raise ValueError(f"Hamiltonian coefficient must be finite, got {c!r}")
            key = tuple(unit_pw.paulis.items())
            combined[key] = combined.get(key, 0.0) + total_c

        clean_coeffs: list[float] = []
        clean_ops: list[PauliWord] = []
        for key, val in combined.items():
            if abs(val) > 1e-15:
                clean_coeffs.append(val)
                clean_ops.append(PauliWord(dict(key), 1.0))

        self.coeffs: tuple[float, ...] = tuple(clean_coeffs)
        self.ops: tuple[PauliWord, ...] = tuple(clean_ops)

    @classmethod
    def from_pauli_dict(cls, terms: Mapping[str, float]) -> Hamiltonian:
        coeffs: list[float] = []
        ops: list[PauliWord] = []
        for lbl, coeff in terms.items():
            s = str(lbl).strip().upper()
            coeffs.append(float(coeff))
            ops.append(PauliWord({i: ch for i, ch in enumerate(s) if ch != "I"}, 1.0))
        return cls(coeffs, ops)

    @property
    def wires(self) -> tuple[int, ...]:
        ws: set[int] = set()
        for op in self.ops:
            ws.update(op.wires)
        return tuple(sorted(ws))

    def __len__(self) -> int:
        return len(self.ops)

    def pauli_dict(self, num_qubits: int | None = None) -> dict[str, float]:
        min_n = (max(self.wires) + 1) if self.wires else 1
        n = min_n if num_qubits is None else int(num_qubits)
        if n < min_n:
            raise ValueError(f"num_qubits={n} < required {min_n}")
        out: dict[str, float] = {}
        for c, op in zip(self.coeffs, self.ops):
            lbl = op.to_label(n)
            out[lbl] = out.get(lbl, 0.0) + c
        return {k: v for k, v in out.items() if abs(v) > 1e-15}

    def matrix(self, wires: Sequence[int] | None = None) -> np.ndarray:
        if wires is None:
            n = (max(self.wires) + 1) if self.wires else 1
            wire_order = tuple(range(n))
        else:
            wire_order = _normalize_wires(wires)
        dim = 2 ** len(wire_order)
        acc = np.zeros((dim, dim), dtype=np.complex128)
        for c, op in zip(self.coeffs, self.ops):
            acc = acc + c * op.matrix(wire_order)
        return acc

    def to_observable(self, num_qubits: int | None = None, *, name: str = "hamiltonian") -> Observable:
        terms = self.pauli_dict(num_qubits)
        mat = self.matrix(range(len(next(iter(terms))) if terms else (num_qubits or 1)))
        bound = max(float(np.max(np.abs(np.linalg.eigvalsh(mat)))), 1e-12)
        return Observable(matrix=mat, bound=bound, pauli_terms=terms, name=name)

    def qwc_groups(self, num_qubits: int | None = None) -> list[tuple[str, list[str]]]:
        """Partition non-identity Pauli terms into Qubit-Wise Commuting (QWC) measurement groups."""
        pdict = self.pauli_dict(num_qubits)
        if not pdict:
            return []
        n = len(next(iter(pdict)))
        id_lbl = "I" * n
        non_id = [lbl for lbl in pdict if lbl != id_lbl]
        if not non_id:
            return []
        return group_qwc_pauli_terms(non_id)

    def bell_frame_groups(
        self,
        pair_wires: Sequence[tuple[int, int]] | None = None,
        *,
        num_qubits: int | None = None,
    ) -> list[BellFrameGroup]:
        """Partition Pauli terms into Bell-frame simultaneous groups (0 magic overhead) + QWC fallback.

        On each Bell pair ``(a, b)``, the Clifford ``DestructiveBellMap([a], [b])`` maps:
        ``X_a X_b -> +Z_a``, ``Z_a Z_b -> +Z_b``, ``Y_a Y_b -> -Z_a Z_b``, collapsing up to
        3 non-QWC groups into 1 single hardware measurement circuit.
        """
        pdict = self.pauli_dict(num_qubits)
        if not pdict:
            return []
        n = len(next(iter(pdict)))
        id_lbl = "I" * n
        non_id = {lbl: c for lbl, c in pdict.items() if lbl != id_lbl}
        if not non_id:
            return []

        if pair_wires is None:
            pairs = _auto_select_bell_pairs(list(non_id.keys()), n)
        else:
            pairs = tuple((int(a), int(b)) for a, b in pair_wires)
            flat = [w for pair in pairs for w in pair]
            if len(set(flat)) != len(flat) or any(w < 0 or w >= n for w in flat):
                raise ValueError(f"pair_wires {pairs} must contain disjoint valid wires in [0, {n - 1}]")

        paired_set = {w for pair in pairs for w in pair}
        unpaired_wires = [w for w in range(n) if w not in paired_set]

        bell_candidates: list[str] = []
        remainder: list[str] = []
        if pairs:
            for lbl in non_id:
                is_bell_diag = all(lbl[a] == lbl[b] for a, b in pairs)
                has_non_id_pair = any(lbl[a] != "I" for a, b in pairs)
                if is_bell_diag and has_non_id_pair:
                    bell_candidates.append(lbl)
                else:
                    remainder.append(lbl)
        else:
            remainder = list(non_id.keys())

        groups: list[BellFrameGroup] = []
        if bell_candidates:
            if not unpaired_wires:
                groups.append(
                    BellFrameGroup(
                        kind="bell",
                        pair_wires=pairs,
                        basis="Z" * n,
                        terms={lbl: non_id[lbl] for lbl in bell_candidates},
                    )
                )
            else:
                # Group Bell-compatible terms by QWC compatibility on unpaired wires
                unpaired_labels = ["".join(lbl[w] for w in unpaired_wires) for lbl in bell_candidates]
                # Map back to full labels
                by_unpaired: dict[str, list[str]] = {}
                for lbl, u_lbl in zip(bell_candidates, unpaired_labels):
                    by_unpaired.setdefault(u_lbl, []).append(lbl)
                for u_basis, u_members in group_qwc_pauli_terms(list(by_unpaired.keys())):
                    full_basis_chars = ["Z"] * n
                    for w, ax in zip(unpaired_wires, u_basis):
                        full_basis_chars[w] = ax
                    member_terms: dict[str, float] = {}
                    for u_m in u_members:
                        for full_lbl in by_unpaired[u_m]:
                            member_terms[full_lbl] = non_id[full_lbl]
                    groups.append(
                        BellFrameGroup(
                            kind="bell",
                            pair_wires=pairs,
                            basis="".join(full_basis_chars),
                            terms=member_terms,
                        )
                    )

        if remainder:
            for basis_str, members in group_qwc_pauli_terms(remainder):
                groups.append(
                    BellFrameGroup(
                        kind="qwc",
                        pair_wires=(),
                        basis=basis_str,
                        terms={m: non_id[m] for m in members},
                    )
                )
        return groups

    def __add__(self, other: Any) -> Hamiltonian:
        if isinstance(other, Operation):
            remove_op(other)
            other = other._as_pauli_word()
        if isinstance(other, PauliWord):
            return Hamiltonian(
                list(self.coeffs) + [other.coeff],
                list(self.ops) + [PauliWord(other.paulis, 1.0)],
            )
        if isinstance(other, Hamiltonian):
            return Hamiltonian(list(self.coeffs) + list(other.coeffs), list(self.ops) + list(other.ops))
        return NotImplemented

    def __sub__(self, other: Any) -> Hamiltonian:
        if isinstance(other, Operation):
            remove_op(other)
            other = other._as_pauli_word()
        if isinstance(other, PauliWord):
            return Hamiltonian(
                list(self.coeffs) + [-other.coeff],
                list(self.ops) + [PauliWord(other.paulis, 1.0)],
            )
        if isinstance(other, Hamiltonian):
            return Hamiltonian(
                list(self.coeffs) + [-c for c in other.coeffs],
                list(self.ops) + list(other.ops),
            )
        return NotImplemented

    def __mul__(self, scalar: Any) -> Hamiltonian:
        if isinstance(scalar, (int, float, np.floating, np.integer)):
            s = float(scalar)
            return Hamiltonian([c * s for c in self.coeffs], list(self.ops))
        return NotImplemented

    def __rmul__(self, scalar: Any) -> Hamiltonian:
        return self.__mul__(scalar)

    def __neg__(self) -> Hamiltonian:
        return self.__mul__(-1.0)

    def __matmul__(self, other: Any) -> Hamiltonian:
        if isinstance(other, Operation):
            remove_op(other)
            other = other._as_pauli_word()
        if isinstance(other, PauliWord):
            other = Hamiltonian([other.coeff], [PauliWord(other.paulis, 1.0)])
        if isinstance(other, Hamiltonian):
            new_coeffs: list[float] = []
            new_ops: list[PauliWord] = []
            for c1, o1 in zip(self.coeffs, self.ops):
                for c2, o2 in zip(other.coeffs, other.ops):
                    prod = o1 @ o2
                    assert isinstance(prod, PauliWord)
                    new_coeffs.append(c1 * c2 * prod.coeff)
                    new_ops.append(PauliWord(prod.paulis, 1.0))
            return Hamiltonian(new_coeffs, new_ops)
        return NotImplemented

    def __repr__(self) -> str:
        if not self.ops:
            return "Hamiltonian(0)"
        parts = [f"({c:g}) * {op}" for c, op in zip(self.coeffs, self.ops)]
        return "Hamiltonian(" + " + ".join(parts) + ")"


# ---------------------------------------------------------------------------
# MeasurementProcess & 10 User-Facing Measurement Constructors
# ---------------------------------------------------------------------------


_VALID_RETURN_TYPES = frozenset(
    {
        "expval",
        "var",
        "probs",
        "counts",
        "sample",
        "state",
        "density_matrix",
        "bell_overlap",
        "purity",
        "mutual_info",
    }
)


@dataclass(frozen=True)
class MeasurementProcess:
    """Declarative measurement specification returned by a ``@qnode`` function."""

    return_type: str
    obs: Any = None
    wires: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.return_type not in _VALID_RETURN_TYPES:
            raise ValueError(
                f"Unknown measurement return_type {self.return_type!r}; expected one of {sorted(_VALID_RETURN_TYPES)}"
            )


def _extract_obs_wires(obs: Any) -> tuple[int, ...]:
    if obs is None:
        return ()
    if isinstance(obs, Operation):
        remove_op(obs)
        return obs.wires
    if isinstance(obs, (PauliWord, Hamiltonian)):
        return obs.wires
    if isinstance(obs, Observable):
        return tuple(range(obs.qubits))
    if isinstance(obs, str):
        return tuple(range(len(obs.strip())))
    raise TypeError(f"Unsupported observable type: {type(obs).__name__}")


def expval(obs: Any) -> MeasurementProcess:
    """Expectation value ``<psi| O |psi>`` (or ``Tr(O rho)``) of an observable."""
    wires = _extract_obs_wires(obs)
    return MeasurementProcess("expval", obs=obs, wires=wires)


def var(obs: Any) -> MeasurementProcess:
    """Variance ``<O^2> - <O>^2`` of an observable."""
    wires = _extract_obs_wires(obs)
    return MeasurementProcess("var", obs=obs, wires=wires)


def probs(wires: int | Sequence[int] | None = None) -> MeasurementProcess:
    """Computational-basis probability vector over ``wires`` (or all wires if ``None``)."""
    w = () if wires is None else _normalize_wires(wires)
    return MeasurementProcess("probs", obs=None, wires=w)


def counts(wires: int | Sequence[int] | None = None) -> MeasurementProcess:
    """Computational-basis shot count dictionary over ``wires`` (or all wires if ``None``)."""
    w = () if wires is None else _normalize_wires(wires)
    return MeasurementProcess("counts", obs=None, wires=w)


def sample(obs: Any = None, wires: int | Sequence[int] | None = None) -> MeasurementProcess:
    """Shot samples of an observable's eigenvalues or computational-basis bitstrings."""
    if obs is not None:
        w = _extract_obs_wires(obs)
        return MeasurementProcess("sample", obs=obs, wires=w)
    w = () if wires is None else _normalize_wires(wires)
    return MeasurementProcess("sample", obs=None, wires=w)


def state() -> MeasurementProcess:
    """Return the exact output statevector ``|psi>`` (supported on statevector devices)."""
    return MeasurementProcess("state")


def density_matrix(wires: int | Sequence[int] | None = None) -> MeasurementProcess:
    """Return the exact (reduced) density matrix ``rho_W`` over ``wires`` (or all wires if ``None``)."""
    w = () if wires is None else _normalize_wires(wires)
    return MeasurementProcess("density_matrix", wires=w)


def bell_overlap(
    wires_a: int | Sequence[int],
    wires_b: int | Sequence[int],
) -> MeasurementProcess:
    """Destructive-Bell two-copy SWAP overlap ``Tr(F_{A,B} rho)`` (equals ``Tr(rho_A rho_B)`` on product copies)."""
    wa = _normalize_wires(wires_a)
    wb = _normalize_wires(wires_b)
    if len(wa) != len(wb):
        raise ValueError("wires_a and wires_b must have equal length")
    if set(wa) & set(wb):
        raise ValueError(f"wires_a={wa} and wires_b={wb} must be disjoint")
    return MeasurementProcess(
        "bell_overlap",
        obs=None,
        wires=wa + wb,
        extra={"wires_a": wa, "wires_b": wb},
    )


def purity(wires: int | Sequence[int] | None = None) -> MeasurementProcess:
    """Subsystem purity ``Tr(rho_W^2)`` over ``wires`` (or full state if ``None``)."""
    w = () if wires is None else _normalize_wires(wires)
    return MeasurementProcess("purity", wires=w)


def mutual_info(
    wires_a: int | Sequence[int],
    wires_b: int | Sequence[int],
    *,
    log_base: float | None = None,
) -> MeasurementProcess:
    """Quantum mutual information ``I(A:B) = S(rho_A) + S(rho_B) - S(rho_{AB})``."""
    wa = _normalize_wires(wires_a)
    wb = _normalize_wires(wires_b)
    if set(wa) & set(wb):
        raise ValueError(f"wires_a={wa} and wires_b={wb} must be disjoint")
    return MeasurementProcess(
        "mutual_info",
        wires=wa + wb,
        extra={"wires_a": wa, "wires_b": wb, "log_base": log_base},
    )


def bell_eigenvalue_from_bits(
    bits: Sequence[int],
    pauli_label: str,
    pair_wires: Sequence[tuple[int, int]],
) -> float:
    """Evaluate exact eigenvalue in {-1, +1} of a Bell-compatible Pauli term from post-Bell-map bits.

    Under ``DestructiveBellMap(wires_a, wires_b)`` (``CX(a,b); H(a)`` per pair):
    - ``XX`` on ``(a, b)`` has eigenvalue ``(-1)^{m_a}``
    - ``ZZ`` on ``(a, b)`` has eigenvalue ``(-1)^{m_b}``
    - ``YY`` on ``(a, b)`` has eigenvalue ``-(-1)^{m_a xor m_b}``
    - ``II`` on ``(a, b)`` has eigenvalue ``+1``
    - Unpaired wire ``w`` with ``X/Y/Z`` (rotated to Z) has eigenvalue ``(-1)^{m_w}``.
    """
    paired = set()
    sign = 1.0
    for a, b in pair_wires:
        paired.add(a)
        paired.add(b)
        ca, cb = pauli_label[a], pauli_label[b]
        if ca == "I" and cb == "I":
            continue
        if ca == "X" and cb == "X":
            if bits[a]:
                sign = -sign
        elif ca == "Z" and cb == "Z":
            if bits[b]:
                sign = -sign
        elif ca == "Y" and cb == "Y":
            # YY -> - Z_a Z_b
            sign = -sign
            if bits[a] ^ bits[b]:
                sign = -sign
        else:
            raise ValueError(f"Pauli term {pauli_label!r} is not Bell-diagonal on pair {(a, b)}")
    for w, ch in enumerate(pauli_label):
        if w not in paired and ch != "I":
            if bits[w]:
                sign = -sign
    return sign


__all__ = [
    "BellFrameGroup",
    "Hamiltonian",
    "MeasurementProcess",
    "PauliWord",
    "bell_eigenvalue_from_bits",
    "bell_overlap",
    "counts",
    "density_matrix",
    "expval",
    "mutual_info",
    "probs",
    "purity",
    "sample",
    "state",
    "var",
]
