"""Two-copy quantum-memory neurons, shared-head networks, and hardware execution results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .encoder import MemoryEncoder
from .observables import Observable
from .resources import ResourceLedger
from .state import StatePrepSpec, validate_density


@dataclass(frozen=True)
class ShotEstimate:
    """Finite-shot estimate and standard error for one neuron prediction."""

    value: float
    sample_variance: float
    standard_error: float
    shots: int
    execution_mode: str = "FINITE_SHOT_SIMULATOR"
    non_clifford_cuts: int = 0
    billed_shots: int = 0
    provider_job_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "sample_variance": self.sample_variance,
            "standard_error": self.standard_error,
            "shots": self.shots,
            "execution_mode": self.execution_mode,
            "non_clifford_cuts": self.non_clifford_cuts,
            "billed_shots": self.billed_shots,
            "provider_job_ids": list(self.provider_job_ids),
        }


class QuantumMemoryNeuron:
    """Evaluate ``f(rho) = b + Tr[H (E(rho) tensor rho)]`` with explicit resource accounting.

    Exposes three strictly separated evaluation paths:
    1. ``predict_exact(rho)``: ideal density-matrix expectation.
    2. ``predict_shots(rho, shots)``: finite-shot eigenbasis sampling in simulator.
    3. ``predict_backend(state_prep, backend, shots)``: physical gate-level compilation and
       execution on an Ojanvu Planck 2 / Qiskit / Replay backend via ``Planck2CutCompiler``.
    """

    def __init__(
        self,
        encoder: MemoryEncoder,
        observable: Observable,
        *,
        bias: float = 0.0,
        name: str = "quantum_memory_neuron",
    ) -> None:
        if observable.qubits != encoder.memory_qubits + encoder.input_qubits:
            raise ValueError(
                f"observable qubit count ({observable.qubits}) must equal "
                f"memory_qubits + input_qubits ({encoder.memory_qubits + encoder.input_qubits})"
            )
        if not np.isfinite(float(bias)):
            raise ValueError("bias must be finite")
        self.encoder = encoder
        self.observable = observable
        self.bias = float(bias)
        self.name = str(name)
        self._last_hardware_estimate: ShotEstimate | None = None

    def _joint_state(self, rho: np.ndarray) -> np.ndarray:
        value = validate_density(rho)
        if value.shape != (2**self.encoder.input_qubits, 2**self.encoder.input_qubits):
            raise ValueError("rho has a different number of qubits than the encoder")
        memory = self.encoder.encode(value)
        return np.kron(memory, value)

    def predict_exact(self, rho: np.ndarray | StatePrepSpec) -> float:
        """Return the exact expectation value in the noiseless density-matrix simulator."""
        mat = rho.to_density() if isinstance(rho, StatePrepSpec) else rho
        joint = self._joint_state(mat)
        result = np.trace(self.observable.matrix @ joint)
        return float(np.real_if_close(result).real + self.bias)

    def predict_shots(
        self,
        rho: np.ndarray | StatePrepSpec,
        shots: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> ShotEstimate:
        """Sample the bounded observable in its eigenbasis with finite shots."""
        shots = int(shots)
        if shots < 1:
            raise ValueError("shots must be positive")
        mat = rho.to_density() if isinstance(rho, StatePrepSpec) else rho
        generator = np.random.default_rng() if rng is None else rng
        joint = self._joint_state(mat)
        eigenvalues, eigenvectors = np.linalg.eigh(self.observable.matrix)
        probabilities = np.real(np.diag(eigenvectors.conj().T @ joint @ eigenvectors))
        probabilities = np.clip(probabilities, 0.0, None)
        total = float(probabilities.sum())
        if not np.isclose(total, 1.0, atol=1e-8, rtol=1e-8):
            raise FloatingPointError(f"measurement probabilities do not sum to one: {total}")
        probabilities /= total
        draws = generator.choice(eigenvalues, size=shots, p=probabilities)
        mean = float(np.mean(draws) + self.bias)
        variance = float(np.var(draws, ddof=1)) if shots > 1 else 0.0
        meta = self.encoder.resources()
        return ShotEstimate(
            value=mean,
            sample_variance=variance,
            standard_error=float(np.sqrt(variance / shots)),
            shots=shots,
            execution_mode="FINITE_SHOT_SIMULATOR",
            non_clifford_cuts=int(meta.get("non_clifford_cuts") or 0),
            billed_shots=shots,
        )

    def predict_backend(
        self,
        state_prep: StatePrepSpec,
        backend: Any,
        *,
        shots: int = 256,
        allow_bloch_fallback: bool = False,
    ) -> ShotEstimate:
        """Compile and execute this two-copy neuron on an Ojanvu / Qiskit / Replay backend."""
        from ..circuits.compiler import Planck2CutCompiler

        compiler = Planck2CutCompiler(allow_bloch_fallback=allow_bloch_fallback)
        est = compiler.execute_neuron(
            self,
            state_prep=state_prep,
            backend=backend,
            shots=int(shots),
        )
        self._last_hardware_estimate = est
        return est

    def predict(
        self,
        rho: np.ndarray | StatePrepSpec,
        *,
        shots: int | None = None,
        backend: Any | None = None,
        rng: np.random.Generator | None = None,
        allow_bloch_fallback: bool = False,
    ) -> float | ShotEstimate:
        """Unified prediction entrypoint dispatching exact, finite-shot, or hardware execution."""
        if backend is not None:
            if not isinstance(rho, StatePrepSpec):
                raise TypeError(
                    "Hardware backend execution requires a gate-level StatePrepSpec rather than a raw density matrix"
                )
            eff_shots = 256 if shots is None else int(shots)
            return self.predict_backend(
                rho,
                backend,
                shots=eff_shots,
                allow_bloch_fallback=allow_bloch_fallback,
            )
        return self.predict_exact(rho) if shots is None else self.predict_shots(rho, shots, rng=rng)

    def resources(self, *, shots: int | None = None) -> ResourceLedger:
        metadata = self.encoder.resources()
        hw = self._last_hardware_estimate
        return ResourceLedger(
            access_model="STATE_TWO_COPY",
            input_qubits=self.encoder.input_qubits,
            memory_qubits=self.encoder.memory_qubits,
            copies_per_prediction=2,
            shots_per_prediction=shots if hw is None else hw.shots,
            classical_record_bits=int(metadata.get("classical_record_bits", 0)),
            two_qubit_gates=metadata.get("two_qubit_gates"),  # type: ignore[arg-type]
            non_clifford_cuts=int(metadata.get("non_clifford_cuts") or 0) if hw is None else hw.non_clifford_cuts,
            circuit_depth=metadata.get("depth"),  # type: ignore[arg-type]
            readout_bound=self.observable.bound,
            execution_mode="EXACT_SIMULATOR" if (shots is None and hw is None) else (hw.execution_mode if hw else "FINITE_SHOT_SIMULATOR"),
            billed_shots=0 if hw is None else hw.billed_shots,
            approximate_fallback=bool(hw and hw.execution_mode == "NATIVE_BLOCH_FALLBACK"),
            qpu_validated=bool(hw and hw.provider_job_ids and not str(hw.provider_job_ids[0]).startswith("oj_replay_")),
            provider_job_ids=() if hw is None else hw.provider_job_ids,
        )


class SharedQuantumMemoryNetwork:
    """One shared physical memory encoder serving multiple bounded task heads.

    When executed on a hardware backend, heads sharing Qubit-Wise Commuting (QWC) Pauli
    terms or Destructive-Bell measurements automatically pool their circuits so one hardware
    shot budget serves all compatible heads simultaneously.
    """

    def __init__(self, neurons: dict[str, QuantumMemoryNeuron]) -> None:
        if not neurons:
            raise ValueError("neurons must not be empty")
        self.neurons = dict(neurons)
        first = next(iter(self.neurons.values()))
        if any(neuron.encoder is not first.encoder for neuron in self.neurons.values()):
            raise ValueError("all heads must share the exact same encoder instance")

    @property
    def encoder(self) -> MemoryEncoder:
        return next(iter(self.neurons.values())).encoder

    def predict_exact(self, rho: np.ndarray | StatePrepSpec) -> dict[str, float]:
        mat = rho.to_density() if isinstance(rho, StatePrepSpec) else rho
        return {name: neuron.predict_exact(mat) for name, neuron in self.neurons.items()}

    def predict_shots(
        self,
        rho: np.ndarray | StatePrepSpec,
        shots: int,
        *,
        seed: int | None = None,
    ) -> dict[str, ShotEstimate]:
        mat = rho.to_density() if isinstance(rho, StatePrepSpec) else rho
        generator = np.random.default_rng(seed)
        return {
            name: neuron.predict_shots(mat, shots, rng=generator)
            for name, neuron in self.neurons.items()
        }

    def predict_backend(
        self,
        state_prep: StatePrepSpec,
        backend: Any,
        *,
        shots: int = 256,
        allow_bloch_fallback: bool = False,
    ) -> dict[str, ShotEstimate]:
        """Execute all task heads on hardware using pooled QWC / Bell measurement batching."""
        from ..circuits.compiler import Planck2CutCompiler

        compiler = Planck2CutCompiler(allow_bloch_fallback=allow_bloch_fallback)
        estimates = compiler.execute_shared_network(
            self,
            state_prep=state_prep,
            backend=backend,
            shots=int(shots),
        )
        for name, est in estimates.items():
            self.neurons[name]._last_hardware_estimate = est
        return estimates

    def resources(self, *, shots: int | None = None) -> dict[str, Any]:
        return {
            "network": self.__class__.__name__,
            "shared_encoder": self.encoder.resources(),
            "heads": {
                name: neuron.resources(shots=shots).as_dict()
                for name, neuron in self.neurons.items()
            },
        }
