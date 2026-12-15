"""Density-matrix validation, state-preparation specs, and small-system quantum state utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def num_qubits_from_dim(dim: int) -> int:
    """Return the number of qubits represented by a Hilbert-space dimension."""
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hilbert dimension must be a power of two >= 2, got {dim}")
    return int(np.log2(dim))


def validate_density(rho: np.ndarray, *, tol: float = 1e-8) -> np.ndarray:
    """Validate and return a complex128 density matrix without silent renormalization."""
    value = np.asarray(rho, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("rho must be a square rank-2 matrix")
    num_qubits_from_dim(value.shape[0])
    if not np.all(np.isfinite(value)):
        raise ValueError("rho contains non-finite entries")
    if not np.allclose(value, value.conj().T, atol=tol, rtol=tol):
        raise ValueError("rho must be Hermitian")
    if not np.isclose(np.trace(value), 1.0, atol=tol, rtol=tol):
        raise ValueError(f"rho must have unit trace (got {np.trace(value)})")
    smallest = float(np.linalg.eigvalsh(value).min())
    if smallest < -tol:
        raise ValueError(f"rho is not positive semidefinite; minimum eigenvalue={smallest}")
    return value


def pure_state(amplitudes: Sequence[complex] | np.ndarray) -> np.ndarray:
    """Create a validated pure-state density matrix |psi><psi| from statevector amplitudes."""
    vector = np.asarray(amplitudes, dtype=np.complex128).reshape(-1)
    num_qubits_from_dim(vector.size)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("amplitudes must have a finite nonzero norm")
    vector = vector / norm
    return np.outer(vector, vector.conj())


def bloch_qubit(theta: float, phi: float, *, purity: float = 1.0) -> np.ndarray:
    """Construct a single-qubit state with spherical angles (theta, phi) and Bloch radius r=sqrt(2*purity-1)."""
    if not (0.5 - 1e-12 <= purity <= 1.0 + 1e-12):
        raise ValueError(f"Single-qubit purity must lie in [0.5, 1.0], got {purity}")
    r = float(np.sqrt(max(0.0, 2.0 * min(1.0, purity) - 1.0)))
    rx = r * np.sin(theta) * np.cos(phi)
    ry = r * np.sin(theta) * np.sin(phi)
    rz = r * np.cos(theta)
    rho = 0.5 * np.array(
        [[1.0 + rz, rx - 1j * ry], [rx + 1j * ry, 1.0 - rz]],
        dtype=np.complex128,
    )
    return validate_density(rho)


def maximally_mixed(num_qubits: int) -> np.ndarray:
    """Return the maximally mixed state I / 2^n on ``num_qubits`` qubits."""
    if num_qubits < 1:
        raise ValueError("num_qubits must be positive")
    dim = 2 ** int(num_qubits)
    return np.eye(dim, dtype=np.complex128) / dim


def random_density(
    num_qubits: int,
    *,
    rank: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a random Ginibre-wishart density matrix of specified rank."""
    if num_qubits < 1:
        raise ValueError("num_qubits must be positive")
    generator = np.random.default_rng() if rng is None else rng
    dim = 2 ** int(num_qubits)
    effective_rank = dim if rank is None else int(rank)
    if not 1 <= effective_rank <= dim:
        raise ValueError("rank must lie in [1, 2**num_qubits]")
    real = generator.normal(size=(dim, effective_rank))
    imag = generator.normal(size=(dim, effective_rank))
    a = real + 1j * imag
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    return validate_density(rho)


def partial_trace(rho: np.ndarray, keep: tuple[int, ...] | list[int]) -> np.ndarray:
    """Trace out qubits not listed in ``keep`` (ascending big-endian Kronecker order)."""
    value = validate_density(rho)
    num_qubits = num_qubits_from_dim(value.shape[0])
    keep_tuple = tuple(int(q) for q in keep)
    if len(set(keep_tuple)) != len(keep_tuple):
        raise ValueError("keep must contain unique qubit indices")
    if any(q < 0 or q >= num_qubits for q in keep_tuple):
        raise ValueError("keep contains an out-of-range qubit")
    if tuple(sorted(keep_tuple)) != keep_tuple:
        raise ValueError("keep must be sorted in ascending order")
    if not keep_tuple:
        return np.asarray([[1.0 + 0.0j]])
    tensor = value.reshape((2,) * (2 * num_qubits))
    traced = [q for q in range(num_qubits) if q not in keep_tuple]
    current_qubits = num_qubits
    for q in sorted(traced, reverse=True):
        tensor = np.trace(tensor, axis1=q, axis2=q + current_qubits)
        current_qubits -= 1
    result = np.asarray(tensor, dtype=np.complex128).reshape(
        2 ** len(keep_tuple), 2 ** len(keep_tuple)
    )
    return validate_density(result)


@dataclass(frozen=True)
class StatePrepSpec:
    """Gate-level state-preparation recipe paired with its exact density matrix.

    Used whenever a two-copy protocol must execute physically on a gate-model QPU
    (preparing two independent copies of ``rho`` on disjoint wire registers).
    """

    num_qubits: int
    gates: tuple[tuple[object, ...], ...]
    label: str = "prepared_state"
    purified_total_qubits: int | None = None
    mixing_weights: tuple[float, ...] | None = None
    ensemble_branches: tuple[tuple[tuple[object, ...], ...], ...] | None = None

    @property
    def physical_wires_per_copy(self) -> int:
        """Total physical wires needed to prepare one copy (including purifying ancillas if any)."""
        return self.num_qubits if self.purified_total_qubits is None else int(self.purified_total_qubits)

    def to_density(self) -> np.ndarray:
        """Evaluate the exact density matrix prepared by this specification."""
        from ..circuits.compiler import QuantumCircuitIR

        total_wires = self.physical_wires_per_copy
        if total_wires < self.num_qubits:
            raise ValueError("purified_total_qubits must be >= num_qubits")

        if self.ensemble_branches is not None and self.mixing_weights is not None:
            if len(self.ensemble_branches) != len(self.mixing_weights):
                raise ValueError("ensemble_branches and mixing_weights length mismatch")
            weights = np.asarray(self.mixing_weights, dtype=np.float64)
            if np.any(weights < -1e-12) or not np.isclose(np.sum(weights), 1.0, atol=1e-8):
                raise ValueError("mixing_weights must form a valid probability simplex")
            acc = np.zeros((2**self.num_qubits, 2**self.num_qubits), dtype=np.complex128)
            for w, branch_ops in zip(weights, self.ensemble_branches):
                if w > 0.0:
                    ir = QuantumCircuitIR(total_wires, branch_ops)
                    dm = ir.density_matrix()
                    if total_wires > self.num_qubits:
                        dm = partial_trace(dm, tuple(range(self.num_qubits)))
                    acc = acc + float(w) * dm
            return validate_density(acc)

        ir = QuantumCircuitIR(total_wires, self.gates)
        dm = ir.density_matrix()
        if total_wires > self.num_qubits:
            return partial_trace(dm, tuple(range(self.num_qubits)))
        return dm


def purified_bloch_state_spec(
    theta: float,
    phi: float,
    *,
    purity: float = 1.0,
    label: str = "purified_bloch_qubit",
) -> StatePrepSpec:
    """Create a gate-level StatePrepSpec whose reduced state equals ``bloch_qubit(theta, phi, purity)``.

    Pure states (``purity >= 1 - 1e-12``) use 1 physical wire and 0 two-qubit gates; mixed states
    (``0.5 <= purity < 1``) use 1 purifying ancilla wire and 1 CX gate so two copies + Destructive
    Bell readout require only 4 wires and 3 CX gates (well inside Planck 2's ``k <= 5`` cut regime).
    """
    if not (0.5 - 1e-12 <= purity <= 1.0 + 1e-12):
        raise ValueError(f"Single-qubit purity must lie in [0.5, 1.0], got {purity}")
    p_clamped = min(1.0, max(0.5, float(purity)))
    if p_clamped >= 1.0 - 1e-12:
        ops: list[tuple[object, ...]] = []
        if abs(float(theta)) > 1e-14:
            ops.append(("ry", 0, float(theta)))
        if abs(float(phi)) > 1e-14:
            ops.append(("rz", 0, float(phi)))
        return StatePrepSpec(num_qubits=1, gates=tuple(ops), label=label)

    r = float(np.sqrt(max(0.0, 2.0 * p_clamped - 1.0)))
    alpha = float(np.arccos(min(1.0, max(0.0, r))))
    ops = [
        ("ry", 0, alpha),
        ("cx", 0, 1),
    ]
    if abs(float(theta)) > 1e-14:
        ops.append(("ry", 0, float(theta)))
    if abs(float(phi)) > 1e-14:
        ops.append(("rz", 0, float(phi)))
    return StatePrepSpec(
        num_qubits=1,
        purified_total_qubits=2,
        gates=tuple(ops),
        label=label,
    )
