"""Bounded Hermitian observables, Pauli dictionaries, and Qubit-Wise Commuting (QWC) grouping."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Sequence

import numpy as np

from .state import num_qubits_from_dim

_I = np.eye(2, dtype=np.complex128)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z = np.diag([1, -1]).astype(np.complex128)
_PAULI = {"I": _I, "X": _X, "Y": _Y, "Z": _Z}


def pauli_string(label: str) -> np.ndarray:
    """Build a dense Kronecker matrix for a Pauli string such as ``'ZXI'``."""
    clean = label.strip().upper()
    if not clean or any(symbol not in _PAULI for symbol in clean):
        raise ValueError("label must be a non-empty string over I, X, Y, and Z")
    result = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for symbol in clean:
        result = np.kron(result, _PAULI[symbol])
    return result


def swap_operator(dimension: int) -> np.ndarray:
    """Return the swap operator F on two ``dimension``-level Hilbert spaces."""
    dimension = int(dimension)
    if dimension < 2 or (dimension & (dimension - 1)) != 0:
        raise ValueError("dimension must be a power of two >= 2")
    matrix = np.zeros((dimension * dimension, dimension * dimension), dtype=np.complex128)
    for i in range(dimension):
        for j in range(dimension):
            matrix[j * dimension + i, i * dimension + j] = 1.0
    return matrix


def swap_pauli_terms(num_pair_qubits: int) -> dict[str, float]:
    """Return the exact Pauli decomposition of the multi-qubit SWAP operator on 2*m qubits.

    Uses F_{A,B} = bigotimes_{j=0}^{m-1} (I_j I_j + X_j X_j + Y_j Y_j + Z_j Z_j) / 2.
    """
    m = int(num_pair_qubits)
    if m < 1:
        raise ValueError("num_pair_qubits must be >= 1")
    weight = 1.0 / (2.0**m)
    terms: dict[str, float] = {}
    for combo in itertools.product(("I", "X", "Y", "Z"), repeat=m):
        half = "".join(combo)
        terms[half + half] = weight
    return terms


def qwc_compatible(p1: str, p2: str) -> bool:
    """Return True if two equal-length Pauli strings commute qubit-wise."""
    if len(p1) != len(p2):
        raise ValueError("Pauli strings must have equal length")
    for c1, c2 in zip(p1.upper(), p2.upper()):
        if c1 != "I" and c2 != "I" and c1 != c2:
            return False
    return True


def group_qwc_pauli_terms(labels: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Greedy Qubit-Wise Commuting (QWC) cover returning ``[(measurement_basis, [labels...]), ...]``.

    Every basis string uses ``'X'``, ``'Y'``, or ``'Z'`` on each wire so one hardware circuit
    evaluates all Pauli terms in the group simultaneously.
    """
    unique = [lbl.strip().upper() for lbl in labels if lbl.strip()]
    groups: list[tuple[list[str], list[str]]] = []
    for lbl in unique:
        placed = False
        for basis_chars, members in groups:
            if all(b == "I" or c == "I" or b == c for b, c in zip(basis_chars, lbl)):
                for i, c in enumerate(lbl):
                    if basis_chars[i] == "I" and c != "I":
                        basis_chars[i] = c
                members.append(lbl)
                placed = True
                break
        if not placed:
            groups.append([list(lbl), [lbl]])
    out: list[tuple[str, list[str]]] = []
    for basis_chars, members in groups:
        resolved = "".join("Z" if c == "I" else c for c in basis_chars)
        out.append((resolved, members))
    return out


@dataclass(frozen=True)
class Observable:
    """A finite-dimensional Hermitian observable with an explicit spectral-norm bound ||H||_infty <= B."""

    matrix: np.ndarray
    bound: float = 1.0
    pauli_terms: dict[str, float] | None = None
    is_destructive_bell_swap: bool = False
    bell_pairs: tuple[tuple[int, int], ...] | None = None
    name: str = "observable"

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=np.complex128)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("observable must be a square rank-2 matrix")
        num_qubits_from_dim(matrix.shape[0])
        if not np.allclose(matrix, matrix.conj().T, atol=1e-10, rtol=1e-10):
            raise ValueError("observable must be Hermitian")
        bound = float(self.bound)
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("bound must be a finite positive number")
        norm = float(np.max(np.abs(np.linalg.eigvalsh(matrix))))
        if norm > bound + 1e-8:
            raise ValueError(f"observable spectral norm {norm:.6g} exceeds declared bound {bound:.6g}")
        object.__setattr__(self, "matrix", matrix.copy())
        object.__setattr__(self, "bound", bound)
        if self.pauli_terms is not None:
            clean_terms = {k.strip().upper(): float(v) for k, v in self.pauli_terms.items() if abs(float(v)) > 1e-15}
            object.__setattr__(self, "pauli_terms", clean_terms)

    @property
    def qubits(self) -> int:
        return num_qubits_from_dim(self.matrix.shape[0])

    def decompose_pauli(self, *, tol: float = 1e-12) -> dict[str, float]:
        """Return exact Pauli expansion H = sum_P c_P P (cached if already supplied)."""
        if self.pauli_terms is not None:
            return dict(self.pauli_terms)
        nq = self.qubits
        scale = 1.0 / (2.0**nq)
        terms: dict[str, float] = {}
        for combo in itertools.product(("I", "X", "Y", "Z"), repeat=nq):
            lbl = "".join(combo)
            p_mat = pauli_string(lbl)
            coeff = float(np.real(np.trace(p_mat @ self.matrix)) * scale)
            if abs(coeff) > tol:
                terms[lbl] = coeff
        return terms


def pauli_sum(terms: dict[str, float], *, bound: float | None = None, name: str = "pauli_sum") -> Observable:
    """Construct a bounded Observable from a dictionary of real-weighted Pauli strings."""
    if not terms:
        raise ValueError("terms must not be empty")
    clean = {k.strip().upper(): float(v) for k, v in terms.items()}
    lengths = {len(k) for k in clean}
    if len(lengths) != 1:
        raise ValueError("all Pauli strings must have the same length")
    nq = next(iter(lengths))
    dim = 2**nq
    matrix = np.zeros((dim, dim), dtype=np.complex128)
    for label, coeff in clean.items():
        matrix = matrix + coeff * pauli_string(label)
    actual_bound = float(np.max(np.abs(np.linalg.eigvalsh(matrix))))
    eff_bound = max(actual_bound, 1e-12) if bound is None else float(bound)
    return Observable(matrix=matrix, bound=eff_bound, pauli_terms=clean, name=name)


def paired_bell_swap_observable(
    memory_qubits: int,
    input_qubits: int,
    input_pair_wires: Sequence[int] | None = None,
    *,
    name: str = "paired_bell_swap",
) -> Observable:
    """Create a SWAP observable pairing memory wires ``0..k-1`` with selected copy-2 wires.

    On the joint ``(k + n)``-qubit space ``M tensor I``, pairs memory wire ``j`` with
    input wire ``k + input_pair_wires[j]`` for ``j = 0..k-1`` and acts as identity on
    unpaired copy-2 wires, evaluating ``Tr(rho_A sigma_A)`` with ``k`` Destructive-Bell pairs.
    """
    k = int(memory_qubits)
    n = int(input_qubits)
    if k < 1 or n < k:
        raise ValueError("Require 1 <= memory_qubits <= input_qubits")
    target_in = tuple(range(k)) if input_pair_wires is None else tuple(int(w) for w in input_pair_wires)
    if len(target_in) != k or len(set(target_in)) != k or any(w < 0 or w >= n for w in target_in):
        raise ValueError("input_pair_wires must list k distinct copy-2 wire indices in 0..input_qubits-1")

    total = k + n
    pairs = tuple((j, k + target_in[j]) for j in range(k))
    weight = 1.0 / (2.0**k)
    terms: dict[str, float] = {}
    for combo in itertools.product(("I", "X", "Y", "Z"), repeat=k):
        chars = ["I"] * total
        for j, sym in enumerate(combo):
            a, b = pairs[j]
            chars[a] = sym
            chars[b] = sym
        terms["".join(chars)] = weight

    dim = 2**total
    matrix = np.zeros((dim, dim), dtype=np.complex128)
    for lbl, coeff in terms.items():
        matrix = matrix + coeff * pauli_string(lbl)

    return Observable(
        matrix=matrix,
        bound=1.0,
        pauli_terms=terms,
        is_destructive_bell_swap=True,
        bell_pairs=pairs,
        name=name,
    )


def bell_swap_observable(pair_qubits: int, *, name: str = "bell_swap") -> Observable:
    """Create a SWAP observable marked for 1-cut-per-pair Destructive Bell compilation."""
    m = int(pair_qubits)
    return paired_bell_swap_observable(m, m, tuple(range(m)), name=name)


@dataclass(frozen=True)
class ObservableDictionary:
    """Bounded candidate dictionary of two-copy Pauli/Bell observables (up to 512 candidates)."""

    total_qubits: int
    candidates: tuple[Observable, ...]
    labels: tuple[str, ...]

    @classmethod
    def build_two_copy_dictionary(
        cls,
        memory_qubits: int,
        input_qubits: int,
        *,
        max_weight: int = 3,
        max_candidates: int = 256,
        bound: float = 1.0,
    ) -> ObservableDictionary:
        total = int(memory_qubits) + int(input_qubits)
        if total < 2:
            raise ValueError("total_qubits must be >= 2")
        cands: list[Observable] = []
        lbls: list[str] = []
        for combo in itertools.product(("I", "X", "Y", "Z"), repeat=total):
            left = combo[:memory_qubits]
            right = combo[memory_qubits:]
            # Require genuine two-copy coupling (non-identity on both memory and second copy)
            if all(c == "I" for c in left) or all(c == "I" for c in right):
                continue
            weight = sum(1 for c in combo if c != "I")
            if weight > max_weight:
                continue
            p_str = "".join(combo)
            cands.append(
                Observable(
                    matrix=float(bound) * pauli_string(p_str),
                    bound=float(bound),
                    pauli_terms={p_str: float(bound)},
                    name=f"P_{p_str}",
                )
            )
            lbls.append(p_str)
            if len(cands) >= max_candidates:
                break
        return cls(total_qubits=total, candidates=tuple(cands), labels=tuple(lbls))
