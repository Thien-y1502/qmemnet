"""Matched-budget scientific controls testing whether coherent quantum memory is required."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.encoder import MemoryEncoder
from ..core.neuron import ShotEstimate
from ..core.observables import Observable, pauli_string
from ..core.resources import ResourceLedger
from ..core.state import StatePrepSpec, bloch_qubit, validate_density

_SINGLE_PAULIS = (
    np.array([[0, 1], [1, 0]], dtype=np.complex128),       # X
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),    # Y
    np.array([[1, 0], [0, -1]], dtype=np.complex128),      # Z
)

# Eigenstates |+>, |->; |+i>, |-i>; |0>, |1> for X, Y, Z
_PAULI_EIGENSTATES: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (
        0.5 * np.array([[1, 1], [1, 1]], dtype=np.complex128),
        0.5 * np.array([[1, -1], [-1, 1]], dtype=np.complex128),
    ),
    (
        0.5 * np.array([[1, -1j], [1j, 1]], dtype=np.complex128),
        0.5 * np.array([[1, 1j], [-1j, 1]], dtype=np.complex128),
    ),
    (
        np.array([[1, 0], [0, 0]], dtype=np.complex128),
        np.array([[0, 0], [0, 1]], dtype=np.complex128),
    ),
)


def _expectation(observable: Observable, rho: np.ndarray) -> float:
    if observable.qubits != int(np.log2(rho.shape[0])):
        raise ValueError("observable and rho have different qubit counts")
    return float(np.real_if_close(np.trace(observable.matrix @ rho)).real)


def _sample_observable(observable: Observable, rho: np.ndarray, rng: np.random.Generator) -> float:
    values, vectors = np.linalg.eigh(observable.matrix)
    probabilities = np.real(np.diag(vectors.conj().T @ rho @ vectors))
    probabilities = np.clip(probabilities, 0.0, None)
    probabilities /= float(probabilities.sum())
    return float(rng.choice(values, p=probabilities))


@dataclass(frozen=True)
class ClassicalRecordProductControl:
    """Separable two-copy control measuring A on copy 1 and B on copy 2: ``Tr(A rho) Tr(B rho) + b``."""

    first: Observable
    second: Observable
    bias: float = 0.0

    def __post_init__(self) -> None:
        if self.first.qubits != self.second.qubits:
            raise ValueError("first and second observables must act on the same qubit count")
        if not np.isfinite(self.bias):
            raise ValueError("bias must be finite")

    def predict_exact(self, rho: np.ndarray | StatePrepSpec) -> float:
        value = validate_density(rho.to_density() if isinstance(rho, StatePrepSpec) else rho)
        return _expectation(self.first, value) * _expectation(self.second, value) + float(self.bias)

    def predict_shots(
        self,
        rho: np.ndarray | StatePrepSpec,
        shots: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> ShotEstimate:
        """Evaluate paired two-copy product draws matching 2*shots total state copies."""
        shots = int(shots)
        if shots < 1:
            raise ValueError("shots must be positive")
        value = validate_density(rho.to_density() if isinstance(rho, StatePrepSpec) else rho)
        generator = np.random.default_rng() if rng is None else rng
        samples = np.array(
            [
                _sample_observable(self.first, value, generator) * _sample_observable(self.second, value, generator)
                for _ in range(shots)
            ],
            dtype=np.float64,
        )
        variance = float(np.var(samples, ddof=1)) if shots > 1 else 0.0
        return ShotEstimate(
            value=float(np.mean(samples) + self.bias),
            sample_variance=variance,
            standard_error=float(np.sqrt(variance / shots)),
            shots=shots,
            execution_mode="CLASSICAL_RECORD_PRODUCT_CONTROL",
            billed_shots=2 * shots,
        )

    def resources(self, *, shots: int | None = None) -> ResourceLedger:
        return ResourceLedger(
            access_model="CLASSICAL_RECORD_TWO_COPY",
            input_qubits=self.first.qubits,
            memory_qubits=0,
            copies_per_prediction=2,
            shots_per_prediction=shots,
            classical_record_bits=1,
            two_qubit_gates=0,
            circuit_depth=0,
            readout_bound=self.first.bound * self.second.bound,
        )


class EntanglementBreakingControl:
    """Measure-and-prepare entanglement-breaking (EB) memory channel paired with copy 2.

    Applies the physical encoder ``E(rho)`` up to the k-qubit bottleneck, then measures all k
    memory qubits projectively in a fixed Pauli basis ``basis_axes`` (e.g. ``'Z' * k`` or ``'X' * k``),
    transmits the k classical bits across the temporal boundary, re-prepares the computational/Pauli
    eigenstate ``|m><m|``, and evaluates ``b + Tr[H (E_EB(rho) tensor rho)]``.
    Because an EB channel destroys off-diagonal quantum coherence across bases, any coherent gain
    of ``QuantumMemoryNeuron`` must strictly beat the best ``EntanglementBreakingControl``.
    """

    def __init__(
        self,
        encoder: MemoryEncoder,
        observable: Observable,
        *,
        basis_axes: str | None = None,
        bias: float = 0.0,
    ) -> None:
        if observable.qubits != encoder.memory_qubits + encoder.input_qubits:
            raise ValueError("observable qubit count must equal memory_qubits + input_qubits")
        axes = ("Z" * encoder.memory_qubits) if basis_axes is None else basis_axes.strip().upper()
        if len(axes) != encoder.memory_qubits or any(c not in ("X", "Y", "Z") for c in axes):
            raise ValueError("basis_axes must have length memory_qubits over {'X', 'Y', 'Z'}")
        self.encoder = encoder
        self.observable = observable
        self.basis_axes = axes
        self.bias = float(bias)
        self._projectors = self._build_basis_projectors(axes)

    @staticmethod
    def _build_basis_projectors(axes: str) -> list[np.ndarray]:
        axis_map = {"X": 0, "Y": 1, "Z": 2}
        per_wire = [_PAULI_EIGENSTATES[axis_map[ch]] for ch in axes]
        projs: list[np.ndarray] = [np.array([[1.0 + 0.0j]])]
        for p0, p1 in per_wire:
            next_projs: list[np.ndarray] = []
            for acc in projs:
                next_projs.append(np.kron(acc, p0))
                next_projs.append(np.kron(acc, p1))
            projs = next_projs
        return projs

    def eb_memory_state(self, rho: np.ndarray) -> np.ndarray:
        mem = self.encoder.encode(rho)
        acc = np.zeros_like(mem)
        for proj in self._projectors:
            prob = float(np.real(np.trace(proj @ mem)))
            acc = acc + prob * proj
        return validate_density(acc)

    def predict_exact(self, rho: np.ndarray | StatePrepSpec) -> float:
        mat = validate_density(rho.to_density() if isinstance(rho, StatePrepSpec) else rho)
        eb_mem = self.eb_memory_state(mat)
        joint = np.kron(eb_mem, mat)
        return float(np.real_if_close(np.trace(self.observable.matrix @ joint)).real + self.bias)

    def predict_shots(
        self,
        rho: np.ndarray | StatePrepSpec,
        shots: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> ShotEstimate:
        shots = int(shots)
        if shots < 1:
            raise ValueError("shots must be positive")
        mat = validate_density(rho.to_density() if isinstance(rho, StatePrepSpec) else rho)
        generator = np.random.default_rng() if rng is None else rng
        eb_mem = self.eb_memory_state(mat)
        joint = np.kron(eb_mem, mat)
        eigenvalues, eigenvectors = np.linalg.eigh(self.observable.matrix)
        probs = np.clip(np.real(np.diag(eigenvectors.conj().T @ joint @ eigenvectors)), 0.0, None)
        probs /= float(probs.sum())
        draws = generator.choice(eigenvalues, size=shots, p=probs)
        variance = float(np.var(draws, ddof=1)) if shots > 1 else 0.0
        return ShotEstimate(
            value=float(np.mean(draws) + self.bias),
            sample_variance=variance,
            standard_error=float(np.sqrt(variance / shots)),
            shots=shots,
            execution_mode=f"ENTANGLEMENT_BREAKING_{self.basis_axes}",
            billed_shots=shots,
        )

    def resources(self, *, shots: int | None = None) -> ResourceLedger:
        meta = self.encoder.resources()
        return ResourceLedger(
            access_model="ENTANGLEMENT_BREAKING_TWO_COPY",
            input_qubits=self.encoder.input_qubits,
            memory_qubits=0,
            copies_per_prediction=2,
            shots_per_prediction=shots,
            classical_record_bits=self.encoder.memory_qubits,
            two_qubit_gates=meta.get("two_qubit_gates"),  # type: ignore[arg-type]
            circuit_depth=meta.get("depth"),  # type: ignore[arg-type]
            readout_bound=self.observable.bound,
        )


class ClassicalShadowControl:
    """Huang-Kueng-Preskill (2020) local Pauli classical-shadow control under matched copy budget.

    Given ``shots = S`` two-copy budget (= ``2 * S`` single copies of ``rho``), draws independent
    random local Pauli bases ``P_q in {X, Y, Z}`` on each copy, forms the unbiased single-copy
    snapshot ``rho_hat = bigotimes_q (3 |s_q><s_q| - I)``, and computes the paired two-copy
    estimator ``(1/S) sum_{t=1}^S Tr[H (E(rho_hat_{2t-1}) tensor rho_hat_{2t})] + bias`` so the
    total state-copy budget matches ``QuantumMemoryNeuron(..., shots=S)`` 1-to-1.
    """

    def __init__(
        self,
        encoder: MemoryEncoder,
        observable: Observable,
        *,
        bias: float = 0.0,
    ) -> None:
        if observable.qubits != encoder.memory_qubits + encoder.input_qubits:
            raise ValueError("observable qubit count must equal memory_qubits + input_qubits")
        self.encoder = encoder
        self.observable = observable
        self.bias = float(bias)

    @staticmethod
    def _single_copy_snapshot(rho: np.ndarray, num_qubits: int, rng: np.random.Generator) -> np.ndarray:
        """Simulate one local random-Pauli measurement on rho and return unbiased snapshot rho_hat."""
        axes = rng.integers(0, 3, size=num_qubits)
        projs_0 = [_PAULI_EIGENSTATES[ax][0] for ax in axes]
        projs_1 = [_PAULI_EIGENSTATES[ax][1] for ax in axes]

        # Build full 2^n probability distribution over 2^n basis outcomes for the chosen Pauli string
        basis_states: list[tuple[tuple[int, ...], np.ndarray]] = [((), np.array([[1.0 + 0.0j]]))]
        for q in range(num_qubits):
            nxt: list[tuple[tuple[int, ...], np.ndarray]] = []
            for bits, mat in basis_states:
                nxt.append((bits + (0,), np.kron(mat, projs_0[q])))
                nxt.append((bits + (1,), np.kron(mat, projs_1[q])))
            basis_states = nxt

        probs = np.array([max(0.0, float(np.real(np.trace(p_mat @ rho)))) for _, p_mat in basis_states], dtype=np.float64)
        probs /= float(probs.sum())
        chosen_idx = int(rng.choice(len(basis_states), p=probs))
        chosen_bits = basis_states[chosen_idx][0]

        ident2 = np.eye(2, dtype=np.complex128)
        snap = np.array([[1.0 + 0.0j]])
        for q, bit in enumerate(chosen_bits):
            ket_bra = projs_0[q] if bit == 0 else projs_1[q]
            local_inv = 3.0 * ket_bra - ident2
            snap = np.kron(snap, local_inv)
        return snap

    def _encode_linear(self, operator_matrix: np.ndarray) -> np.ndarray:
        """Extend the CPTP map E linearly to non-positive shadow snapshot matrices."""
        n = self.encoder.input_qubits
        if hasattr(self.encoder, "unitary_matrix"):
            u = self.encoder.unitary_matrix()  # type: ignore[attr-defined]
            evolved = u @ operator_matrix @ u.conj().T
        elif hasattr(self.encoder, "unitary"):
            u = self.encoder.unitary  # type: ignore[attr-defined]
            evolved = u @ operator_matrix @ u.conj().T
        else:
            evolved = operator_matrix

        keep = self.encoder.kept_wires()
        tensor = evolved.reshape((2,) * (2 * n))
        traced = [q for q in range(n) if q not in keep]
        curr = n
        for q in sorted(traced, reverse=True):
            tensor = np.trace(tensor, axis1=q, axis2=q + curr)
            curr -= 1
        return np.asarray(tensor, dtype=np.complex128).reshape(2 ** len(keep), 2 ** len(keep))

    def predict_shots(
        self,
        rho: np.ndarray | StatePrepSpec,
        shots: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> ShotEstimate:
        """Run matched-copy paired shadow estimation using exactly ``2 * shots`` single copies."""
        shots = int(shots)
        if shots < 1:
            raise ValueError("shots must be positive")
        mat = validate_density(rho.to_density() if isinstance(rho, StatePrepSpec) else rho)
        generator = np.random.default_rng() if rng is None else rng
        nq = self.encoder.input_qubits

        pair_estimates = np.zeros(shots, dtype=np.float64)
        for t in range(shots):
            snap1 = self._single_copy_snapshot(mat, nq, generator)
            snap2 = self._single_copy_snapshot(mat, nq, generator)
            enc1 = self._encode_linear(snap1)
            val = np.real(np.trace(self.observable.matrix @ np.kron(enc1, snap2)))
            pair_estimates[t] = float(val) + self.bias

        variance = float(np.var(pair_estimates, ddof=1)) if shots > 1 else 0.0
        return ShotEstimate(
            value=float(np.mean(pair_estimates)),
            sample_variance=variance,
            standard_error=float(np.sqrt(variance / shots)),
            shots=shots,
            execution_mode="CLASSICAL_SHADOW_PAIRED_CONTROL",
            billed_shots=2 * shots,
        )

    def resources(self, *, shots: int | None = None) -> ResourceLedger:
        return ResourceLedger(
            access_model="CLASSICAL_SHADOW_SINGLE_COPY",
            input_qubits=self.encoder.input_qubits,
            memory_qubits=0,
            copies_per_prediction=2,
            shots_per_prediction=shots,
            classical_record_bits=2 * self.encoder.input_qubits,
            two_qubit_gates=0,
            circuit_depth=1,
            readout_bound=self.observable.bound,
        )


@dataclass(frozen=True)
class CubicDegreeAuditResult:
    """Diagnostic summary confirming the degree-2 polynomial ceiling on rho_z = (I + z Z)/2 -> z^3."""

    best_degree2_mse: float
    theoretical_min_mse: float
    max_abs_residual: float
    fitted_poly_coeffs: tuple[float, float, float]
    degree_ceiling_confirmed: bool


class CubicDegreeNegativeControl:
    """Verify O2.2 negative control: any two-copy affine-output model on rho_z = (I + z Z)/2
    can only represent degree-<=2 polynomials in z and therefore cannot fit f*(rho_z) = z^3
    below the analytical L2 orthogonal-Legendre floor ||z^3 - (3/5)z||^2.
    """

    @staticmethod
    def evaluate_grid(z_grid: Sequence[float] | np.ndarray | None = None) -> CubicDegreeAuditResult:
        zs = np.linspace(-1.0, 1.0, 41) if z_grid is None else np.asarray(z_grid, dtype=np.float64)
        targets = zs**3

        # Every two-copy state rho_z^{tensor 2} = [(I + z Z)/2]^{tensor 2} lies in span{1, z, z^2}
        design = np.column_stack([np.ones_like(zs), zs, zs**2])
        coeffs, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)
        preds = design @ coeffs
        mse = float(np.mean((targets - preds) ** 2))

        # Analytical continuous Legendre P_3 residual on [-1, 1]: int_{-1}^1 (z^3 - 3/5 z)^2 dz / 2 = 4 / 175
        theo_floor = 4.0 / 175.0
        max_res = float(np.max(np.abs(targets - preds)))
        tol_grid = 5.0 / max(10, zs.size)
        return CubicDegreeAuditResult(
            best_degree2_mse=mse,
            theoretical_min_mse=theo_floor,
            max_abs_residual=max_res,
            fitted_poly_coeffs=(float(coeffs[0]), float(coeffs[1]), float(coeffs[2])),
            degree_ceiling_confirmed=bool(mse >= 0.02 and abs(mse - theo_floor) <= tol_grid),
        )

    @staticmethod
    def state_for_z(z: float) -> np.ndarray:
        if not (-1.0 <= z <= 1.0):
            raise ValueError("z must lie in [-1, 1]")
        theta = 0.0 if z >= 0 else np.pi
        purity = 0.5 * (1.0 + z * z)
        return bloch_qubit(theta, 0.0, purity=purity)

    @staticmethod
    def z_basis_two_copy_observable() -> Observable:
        return Observable(pauli_string("ZZ"), bound=1.0, pauli_terms={"ZZ": 1.0}, name="ZZ")
