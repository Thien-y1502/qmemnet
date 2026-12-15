"""Physical and trainable CPTP memory encoders for fresh quantum-state copies."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Callable, Sequence

import numpy as np

from .state import maximally_mixed, partial_trace, validate_density


class MemoryEncoder(ABC):
    """Abstract interface for a physical CPTP map E: D(H_n) -> D(H_k)."""

    input_qubits: int
    memory_qubits: int

    @abstractmethod
    def encode(self, rho: np.ndarray) -> np.ndarray:
        """Encode one fresh copy of ``rho`` into the k-qubit memory register."""

    @abstractmethod
    def resources(self) -> dict[str, object]:
        """Return implementation-level gate, cut, and memory resource metadata."""

    def gate_sequence(self) -> tuple[tuple[object, ...], ...] | None:
        """Optional gate-level circuit instructions acting on wires 0..input_qubits-1."""
        return None

    def kept_wires(self) -> tuple[int, ...]:
        """Subset of encoder wires retained as the k-qubit quantum memory."""
        return tuple(range(self.memory_qubits))


class KeepQubitsEncoder(MemoryEncoder):
    """Retain a selected subsystem ``keep`` and trace out the remaining input qubits."""

    def __init__(self, input_qubits: int, keep: tuple[int, ...] | list[int]) -> None:
        self.input_qubits = int(input_qubits)
        if self.input_qubits < 1:
            raise ValueError("input_qubits must be positive")
        self.keep = tuple(int(q) for q in keep)
        if not self.keep or tuple(sorted(self.keep)) != self.keep:
            raise ValueError("keep must be a non-empty sorted tuple")
        if len(set(self.keep)) != len(self.keep) or any(q < 0 or q >= self.input_qubits for q in self.keep):
            raise ValueError("keep contains an invalid qubit index")
        self.memory_qubits = len(self.keep)

    def kept_wires(self) -> tuple[int, ...]:
        return self.keep

    def gate_sequence(self) -> tuple[tuple[object, ...], ...]:
        return ()

    def encode(self, rho: np.ndarray) -> np.ndarray:
        value = validate_density(rho)
        if value.shape != (2**self.input_qubits, 2**self.input_qubits):
            raise ValueError("rho has a different number of qubits than this encoder")
        return partial_trace(value, self.keep)

    def resources(self) -> dict[str, object]:
        return {
            "encoder": self.__class__.__name__,
            "input_qubits": self.input_qubits,
            "memory_qubits": self.memory_qubits,
            "two_qubit_gates": 0,
            "non_clifford_cuts": 0,
            "depth": 0,
            "classical_record_bits": 0,
        }


class IdentityEncoder(KeepQubitsEncoder):
    """Retain the entire fresh input copy as quantum memory (k = n)."""

    def __init__(self, input_qubits: int) -> None:
        super().__init__(input_qubits, tuple(range(int(input_qubits))))


class UnitaryMemoryEncoder(MemoryEncoder):
    """Apply a fixed unitary U on n qubits and retain subsystem ``keep``."""

    def __init__(self, unitary: np.ndarray, input_qubits: int, keep: tuple[int, ...] | list[int]) -> None:
        self.input_qubits = int(input_qubits)
        if self.input_qubits < 1:
            raise ValueError("input_qubits must be positive")
        matrix = np.asarray(unitary, dtype=np.complex128)
        dimension = 2**self.input_qubits
        if matrix.shape != (dimension, dimension):
            raise ValueError("unitary has the wrong dimension")
        if not np.allclose(matrix.conj().T @ matrix, np.eye(dimension), atol=1e-8, rtol=1e-8):
            raise ValueError("unitary must satisfy U^dagger U = I")
        keep_tuple = tuple(int(q) for q in keep)
        if not keep_tuple or tuple(sorted(keep_tuple)) != keep_tuple:
            raise ValueError("keep must be a non-empty sorted tuple")
        if len(set(keep_tuple)) != len(keep_tuple) or any(q < 0 or q >= self.input_qubits for q in keep_tuple):
            raise ValueError("keep contains an invalid qubit index")
        self.unitary = matrix.copy()
        self.keep = keep_tuple
        self.memory_qubits = len(keep_tuple)

    def kept_wires(self) -> tuple[int, ...]:
        return self.keep

    def encode(self, rho: np.ndarray) -> np.ndarray:
        value = validate_density(rho)
        expected = (2**self.input_qubits, 2**self.input_qubits)
        if value.shape != expected:
            raise ValueError("rho has a different number of qubits than this encoder")
        evolved = self.unitary @ value @ self.unitary.conj().T
        return partial_trace(evolved, self.keep)

    def resources(self) -> dict[str, object]:
        return {
            "encoder": self.__class__.__name__,
            "input_qubits": self.input_qubits,
            "memory_qubits": self.memory_qubits,
            "two_qubit_gates": None,
            "non_clifford_cuts": None,
            "depth": None,
            "classical_record_bits": 0,
            "unitary_synthesis": "dense_matrix_only",
        }


class ZZFusedBrickworkEncoder(MemoryEncoder):
    """Trainable local CPTP memory encoder engineered for Ojanvu Planck 2 ZZ-cut fusion.

    Each entangling block uses the canonical ``cx(u, v); rz(gamma, v); cx(u, v)`` pattern,
    which implements ``exp(-i * gamma/2 * Z_u Z_v)`` and fuses automatically into **1 single
    ZZ cut** inside Planck 2's ``HYBRID_CIRCUIT_CUTTING`` compiler, while supporting exact
    analytic parameter-shift gradients ``0.5 * [f(theta + pi/2) - f(theta - pi/2)]``.
    """

    def __init__(
        self,
        input_qubits: int,
        keep: tuple[int, ...] | list[int],
        *,
        n_layers: int = 1,
        params: Sequence[float] | np.ndarray | None = None,
        seed: int = 0,
    ) -> None:
        self.input_qubits = int(input_qubits)
        if self.input_qubits < 1:
            raise ValueError("input_qubits must be >= 1")
        keep_tuple = tuple(int(q) for q in keep)
        if not keep_tuple or tuple(sorted(keep_tuple)) != keep_tuple:
            raise ValueError("keep must be a non-empty sorted tuple")
        if len(set(keep_tuple)) != len(keep_tuple) or any(q < 0 or q >= self.input_qubits for q in keep_tuple):
            raise ValueError("keep contains an invalid qubit index")
        if int(n_layers) < 1:
            raise ValueError("n_layers must be >= 1")

        self.keep = keep_tuple
        self.memory_qubits = len(keep_tuple)
        self.n_layers = int(n_layers)
        self._pairs_per_layer: list[tuple[int, int]] = [
            (q, q + 1) for q in range(0, self.input_qubits - 1, 2)
        ] + [(q, q + 1) for q in range(1, self.input_qubits - 1, 2)]

        # Parameters per layer: 2 single-qubit rotations (Ry, Rz) per wire + 1 ZZ angle per pair
        # Plus final single-qubit Ry layer on kept memory wires
        self._params_per_layer = 2 * self.input_qubits + len(self._pairs_per_layer)
        self.num_parameters = self.n_layers * self._params_per_layer + self.memory_qubits

        if params is None:
            rng = np.random.default_rng(seed)
            self.params = rng.uniform(-0.4 * math.pi, 0.4 * math.pi, size=self.num_parameters).astype(np.float64)
        else:
            arr = np.asarray(params, dtype=np.float64).reshape(-1)
            if arr.size != self.num_parameters:
                raise ValueError(f"Expected {self.num_parameters} parameters, got {arr.size}")
            if not np.all(np.isfinite(arr)):
                raise ValueError("Encoder parameters must be finite")
            self.params = arr.copy()

    def kept_wires(self) -> tuple[int, ...]:
        return self.keep

    def with_parameters(self, new_params: Sequence[float] | np.ndarray) -> ZZFusedBrickworkEncoder:
        """Return a new encoder instance with updated parameter vector."""
        return ZZFusedBrickworkEncoder(
            self.input_qubits,
            self.keep,
            n_layers=self.n_layers,
            params=new_params,
        )

    def gate_sequence(self) -> tuple[tuple[object, ...], ...]:
        ops: list[tuple[object, ...]] = []
        idx = 0
        for _ in range(self.n_layers):
            for q in range(self.input_qubits):
                ops.append(("ry", q, float(self.params[idx])))
                ops.append(("rz", q, float(self.params[idx + 1])))
                idx += 2
            for u, v in self._pairs_per_layer:
                gamma = float(self.params[idx])
                idx += 1
                ops.append(("cx", u, v))
                ops.append(("rz", v, gamma))
                ops.append(("cx", u, v))
        for q in self.keep:
            ops.append(("ry", q, float(self.params[idx])))
            idx += 1
        return tuple(ops)

    def unitary_matrix(self) -> np.ndarray:
        from ..circuits.compiler import QuantumCircuitIR

        return QuantumCircuitIR(self.input_qubits, self.gate_sequence()).unitary_matrix()

    def encode(self, rho: np.ndarray) -> np.ndarray:
        value = validate_density(rho)
        expected = (2**self.input_qubits, 2**self.input_qubits)
        if value.shape != expected:
            raise ValueError("rho has a different number of qubits than this encoder")
        u = self.unitary_matrix()
        evolved = u @ value @ u.conj().T
        return partial_trace(evolved, self.keep)

    def parameter_shift_gradients(
        self,
        scalar_loss_fn: Callable[[ZZFusedBrickworkEncoder], float],
        *,
        order: int = 2,
    ) -> np.ndarray:
        """Compute exact analytic parameter-shift gradients for all encoder angles.

        - ``order=1`` (2-shift rule): exact for linear expectations ``f(theta) = Tr[H(E_theta(rho) tensor rho)]``.
        - ``order=2`` (4-shift rule, default): exact for both linear expectations and quadratic losses
          such as ``(f(theta) - y)^2`` whose trigonometric spectrum in each angle contains ``{1, 2}``.
        """
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        s1 = 0.5 * math.pi
        s2 = 0.25 * math.pi
        c1 = 0.5 * (1.0 - math.sqrt(2.0))
        grads = np.zeros(self.num_parameters, dtype=np.float64)
        for i in range(self.num_parameters):
            p_plus = self.params.copy()
            p_minus = self.params.copy()
            p_plus[i] += s1
            p_minus[i] -= s1
            d1 = 0.5 * (scalar_loss_fn(self.with_parameters(p_plus)) - scalar_loss_fn(self.with_parameters(p_minus)))
            if order == 1:
                grads[i] = d1
            else:
                q_plus = self.params.copy()
                q_minus = self.params.copy()
                q_plus[i] += s2
                q_minus[i] -= s2
                d_half = scalar_loss_fn(self.with_parameters(q_plus)) - scalar_loss_fn(self.with_parameters(q_minus))
                grads[i] = (1.0 - math.sqrt(2.0)) * d1 + d_half
                _ = c1
        return grads

    def resources(self) -> dict[str, object]:
        n_zz_blocks = self.n_layers * len(self._pairs_per_layer)
        return {
            "encoder": self.__class__.__name__,
            "input_qubits": self.input_qubits,
            "memory_qubits": self.memory_qubits,
            "num_parameters": self.num_parameters,
            "two_qubit_gates": 2 * n_zz_blocks,
            "non_clifford_cuts": n_zz_blocks,
            "depth": self.n_layers * (2 + 3 * max(1, len(self._pairs_per_layer))) + 1,
            "classical_record_bits": 0,
            "unitary_synthesis": "zz_fused_brickwork",
        }


class DepolarizingMemoryEncoder(MemoryEncoder):
    """Wrap any MemoryEncoder with k-qubit memory depolarizing noise p in [0, 1]."""

    def __init__(self, base: MemoryEncoder, noise_prob: float) -> None:
        p = float(noise_prob)
        if not (0.0 <= p <= 1.0):
            raise ValueError("noise_prob must lie in [0, 1]")
        self.base = base
        self.noise_prob = p
        self.input_qubits = base.input_qubits
        self.memory_qubits = base.memory_qubits

    def kept_wires(self) -> tuple[int, ...]:
        return self.base.kept_wires()

    def encode(self, rho: np.ndarray) -> np.ndarray:
        clean_mem = self.base.encode(rho)
        if self.noise_prob == 0.0:
            return clean_mem
        mixed = maximally_mixed(self.memory_qubits)
        return validate_density((1.0 - self.noise_prob) * clean_mem + self.noise_prob * mixed)

    def resources(self) -> dict[str, object]:
        meta = dict(self.base.resources())
        meta["wrapper"] = self.__class__.__name__
        meta["depolarizing_prob"] = self.noise_prob
        return meta
