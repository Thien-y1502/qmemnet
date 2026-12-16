"""Pure-quantum layer base class and coherent / CPTP sequential containers (0 nn.Linear parameters)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
import math
from typing import Any, Callable, Sequence

import numpy as np

from ..backends.base import QuantumDevice, device as make_device
from ..backends.mixed import apply_kraus_to_density
from ..backends.statevector import StatevectorDevice, apply_matrix_to_state, apply_op_to_state
from ..circuits.compiler import CutAnalysis, count_effective_zz_cuts
from ..core.state import StatePrepSpec
from ..measurements import MeasurementProcess, density_matrix, expval
from ..ops import (
    CCX,
    CNOT,
    CSWAP,
    CY,
    CZ,
    GlobalPhase,
    Hadamard,
    Identity,
    Operation,
    PauliX,
    PauliY,
    PauliZ,
    PhaseShift,
    RX,
    RY,
    RZ,
    S,
    SWAP,
    SX,
    Sdg,
    T,
    Tdg,
    U3,
    pause_recording,
)
from ..qnode import CircuitTape, _compute_circuit_depth
from ..templates.embeddings import AmplitudeEmbedding, AngleEmbedding
from ..transforms.dag_zz_fuser import dag_zz_fuse
from ..viz.circuit_viz import draw as draw_circuit
from .state_tensor import QuantumStateTensor, coerce_state_tensor


def resolve_native_device(dev: QuantumDevice | str | None, num_wires: int) -> QuantumDevice:
    """Resolve a device name or ``QuantumDevice`` instance (defaults to analytic ``default.statevector``)."""
    if dev is None:
        return StatevectorDevice(wires=max(1, int(num_wires)), shots=None)
    if isinstance(dev, str):
        return make_device(dev, wires=max(1, int(num_wires)))
    if hasattr(dev, "execute") and callable(dev.execute):
        return dev
    raise TypeError(f"Expected QuantumDevice, device name str, or None; got {type(dev).__name__}")


def queue_ir_gates_on_tape(
    gates: Sequence[tuple[object, ...]],
    wires: Sequence[int],
) -> None:
    """Record ``QuantumCircuitIR`` gate tuples onto the currently active ``CircuitTape`` mapped via ``wires``."""
    w = tuple(int(q) for q in wires)
    for op in gates:
        g = str(op[0]).strip().lower()
        if g == "barrier":
            continue
        if g in ("id", "i"):
            Identity(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "x":
            PauliX(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "y":
            PauliY(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "z":
            PauliZ(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "h":
            Hadamard(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "s":
            S(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "sdg":
            Sdg(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "t":
            T(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "tdg":
            Tdg(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "sx":
            SX(w[int(op[1])])  # type: ignore[arg-type]
        elif g == "rx":
            RX(float(op[2]), w[int(op[1])])  # type: ignore[arg-type]
        elif g == "ry":
            RY(float(op[2]), w[int(op[1])])  # type: ignore[arg-type]
        elif g == "rz":
            RZ(float(op[2]), w[int(op[1])])  # type: ignore[arg-type]
        elif g in ("p", "u1"):
            PhaseShift(float(op[2]), w[int(op[1])])  # type: ignore[arg-type]
        elif g in ("u", "u3"):
            U3(float(op[2]), float(op[3]), float(op[4]), w[int(op[1])])  # type: ignore[arg-type]
        elif g in ("cx", "cnot"):
            CNOT([w[int(op[1])], w[int(op[2])]])  # type: ignore[arg-type]
        elif g == "cz":
            CZ([w[int(op[1])], w[int(op[2])]])  # type: ignore[arg-type]
        elif g == "cy":
            CY([w[int(op[1])], w[int(op[2])]])  # type: ignore[arg-type]
        elif g == "swap":
            SWAP([w[int(op[1])], w[int(op[2])]])  # type: ignore[arg-type]
        elif g == "ccx":
            CCX([w[int(op[1])], w[int(op[2])], w[int(op[3])]])  # type: ignore[arg-type]
        elif g == "cswap":
            CSWAP([w[int(op[1])], w[int(op[2])], w[int(op[3])]])  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unsupported IR gate {op!r} while recording onto CircuitTape")


def queue_input_on_tape(
    input_obj: Any,
    wires: Sequence[int],
) -> None:
    """Queue pure quantum state preparation or angle/amplitude feature encoding onto the active tape."""
    if input_obj is None:
        return
    w = tuple(int(q) for q in wires)
    n = len(w)

    if isinstance(input_obj, StatePrepSpec):
        if input_obj.num_qubits != n:
            raise ValueError(f"StatePrepSpec has {input_obj.num_qubits} qubits, expected {n}")
        if input_obj.purified_total_qubits is not None or input_obj.ensemble_branches is not None:
            raise ValueError(
                "Mixed/purified StatePrepSpec requires density-matrix execution rather than single-register pure tape"
            )
        queue_ir_gates_on_tape(input_obj.gates, w)
        return

    if isinstance(input_obj, QuantumStateTensor):
        if input_obj.num_qubits != n:
            raise ValueError(f"QuantumStateTensor has {input_obj.num_qubits} qubits, expected {n}")
        spec = input_obj.prep_spec
        if spec is not None and spec.purified_total_qubits is None and spec.ensemble_branches is None:
            queue_ir_gates_on_tape(spec.gates, w)
            return
        if not input_obj.is_pure:
            raise ValueError("Cannot amplitude-encode a mixed QuantumStateTensor on a pure unitary tape")
        AmplitudeEmbedding(input_obj.statevector(), w, normalize=True)
        return

    if callable(input_obj):
        input_obj(w)
        return

    arr = np.asarray(input_obj)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D amplitude/feature vector, got shape {arr.shape}")
    if arr.size == (1 << n) and (np.iscomplexobj(arr) or arr.size > n):
        AmplitudeEmbedding(arr.astype(np.complex128), w, normalize=True)
        return
    if arr.size <= n:
        AngleEmbedding(arr.astype(np.float64), w[: arr.size], rotation="Y")
        return
    raise ValueError(
        f"Input vector length {arr.size} matches neither angle encoding (<= {n}) nor amplitude encoding (2^{n}={1 << n})"
    )


def tape_unitary_matrix(tape: CircuitTape, num_wires: int | None = None) -> np.ndarray:
    """Compute exact ``2^n x 2^n`` unitary matrix of a unitary ``CircuitTape`` (big-endian wire order)."""
    n = tape.num_wires if num_wires is None else max(int(num_wires), tape.num_wires)
    if n > 10:
        raise ValueError(f"Dense unitary construction capped at 10 qubits (got {n})")
    dim = 1 << n
    tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * (2 * n))
    for op in tape.operations:
        if op.is_channel:
            raise ValueError(f"Cannot build unitary matrix for non-unitary channel {op.name!r}")
        if isinstance(op, GlobalPhase):
            tensor = np.exp(-1.0j * float(op.float_params()[0])) * tensor
            continue
        decomp = op.decomposition()
        sub_ops = decomp if (decomp is not None and op.num_wires > 3) else [op]
        for sub in sub_ops:
            k = sub.num_wires
            mat = sub.matrix().reshape((2,) * (2 * k))
            axes_in = list(range(k, 2 * k))
            contracted = np.tensordot(mat, tensor, axes=(axes_in, list(sub.wires)))
            tensor = np.moveaxis(contracted, list(range(k)), list(sub.wires))
    return tensor.reshape(dim, dim)


def evolve_state_by_tape(
    state: QuantumStateTensor,
    tape: CircuitTape,
    *,
    keep_wires: Sequence[int] | None = None,
) -> QuantumStateTensor:
    """Evolve a ``QuantumStateTensor`` through all unitary/channel operations of ``tape``."""
    n = state.num_qubits
    if tape.num_wires > n:
        raise ValueError(f"Tape requires {tape.num_wires} wires, but input state has {n} qubits")
    has_channel = any(op.is_channel for op in tape.operations)

    if state.is_pure and not has_channel:
        sv = state.statevector()
        for op in tape.operations:
            sv = apply_op_to_state(sv, op, n)
        out = QuantumStateTensor.from_statevector(sv, normalize=False)
    else:
        rho = state.density_matrix()
        for op in tape.operations:
            if isinstance(op, GlobalPhase):
                continue
            if op.is_channel:
                rho = apply_kraus_to_density(rho, op.kraus_ops(), op.wires, n)
            else:
                decomp = op.decomposition()
                if decomp is not None and op.num_wires > 2:
                    for sub in decomp:
                        rho = apply_kraus_to_density(rho, [sub.matrix()], sub.wires, n)
                else:
                    rho = apply_kraus_to_density(rho, [op.matrix()], op.wires, n)
        rho = 0.5 * (rho + rho.conj().T)
        out = QuantumStateTensor.from_density(rho)

    if keep_wires is not None and tuple(keep_wires) != tuple(range(n)):
        return out.partial_trace(keep_wires)
    return out


# ---------------------------------------------------------------------------
# 1. NativeQuantumLayer ABC
# ---------------------------------------------------------------------------


class NativeQuantumLayer(ABC):
    """Abstract base class for pure-quantum deep learning layers (0 classical ``nn.Linear`` weights)."""

    @property
    @abstractmethod
    def num_params(self) -> int:
        """Number of trainable quantum gate angles / Hamiltonian parameters."""

    @property
    @abstractmethod
    def in_qubits(self) -> int:
        """Number of input qubits accepted by this layer."""

    @property
    @abstractmethod
    def out_qubits(self) -> int:
        """Number of output qubits emitted by this layer."""

    @property
    def classical_linear_params(self) -> int:
        """Strict architectural invariant: pure-quantum native layers carry 0 classical linear weights."""
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        """Initialize trainable quantum rotation angles uniformly in ``[-scale * pi, scale * pi]``."""
        if self.num_params == 0:
            return np.zeros(0, dtype=np.float64)
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self.num_params).astype(np.float64)

    def _validate_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self.num_params:
            raise ValueError(
                f"{self.__class__.__name__} expects {self.num_params} parameters, got {arr.size}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{self.__class__.__name__} parameters must be finite")
        return arr

    @abstractmethod
    def apply_to_tape(
        self,
        wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        """Record this layer's quantum operations onto the active ``CircuitTape`` and return active output wires."""

    def apply_to_state(
        self,
        state_tensor: QuantumStateTensor,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        """Evolve a ``QuantumStateTensor`` directly through this layer without measurement collapse."""
        st = coerce_state_tensor(state_tensor, num_qubits=self.in_qubits)
        wires = tuple(range(self.in_qubits))
        tape = CircuitTape(num_wires=self.in_qubits, name=self.__class__.__name__)
        with tape:
            out_wires = self.apply_to_tape(wires, params)
        keep = tuple(wires) if out_wires is None else tuple(int(w) for w in out_wires)
        return evolve_state_by_tape(st, tape, keep_wires=keep)

    def unitary_matrix(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Compute exact ``2^n x 2^n`` unitary matrix of this layer on ``0..in_qubits-1``."""
        wires = tuple(range(self.in_qubits))
        tape = CircuitTape(num_wires=self.in_qubits, name=self.__class__.__name__)
        with tape:
            self.apply_to_tape(wires, params)
        return tape_unitary_matrix(tape, num_wires=self.in_qubits)

    def stinespring_ops(
        self,
        in_wires: Sequence[int],
        ancilla_wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...] | None:
        """Optional hook for CPTP channel layers to emit their Stinespring dilation onto ``in_wires + ancilla_wires``."""
        _ = (in_wires, ancilla_wires, params)
        return None


# ---------------------------------------------------------------------------
# 2. QuantumCircuitSequential — Single Coherent CircuitTape Composition
# ---------------------------------------------------------------------------


class QuantumCircuitSequential:
    """Composes arbitrary ``NativeQuantumLayer`` blocks onto ONE coherent ``CircuitTape`` (0 inter-layer collapse)."""

    def __init__(
        self,
        layers: Sequence[NativeQuantumLayer],
        *,
        measurement: MeasurementProcess | Sequence[MeasurementProcess] | None = None,
        device: QuantumDevice | str | None = None,
        apply_dag_fuse: bool = True,
        name: str = "quantum_circuit_sequential",
    ) -> None:
        layer_list = list(layers)
        if not layer_list:
            raise ValueError("QuantumCircuitSequential requires at least one NativeQuantumLayer")
        for idx, layer in enumerate(layer_list):
            if not isinstance(layer, NativeQuantumLayer):
                raise TypeError(
                    f"Layer {idx} must be a NativeQuantumLayer, got {type(layer).__name__}"
                )
            if layer.classical_linear_params != 0:
                raise ValueError(f"Layer {idx} violates 0-classical-linear-params invariant")
            if idx > 0 and layer_list[idx - 1].out_qubits != layer.in_qubits:
                raise ValueError(
                    f"Qubit width mismatch between layer {idx - 1} (out={layer_list[idx - 1].out_qubits}) "
                    f"and layer {idx} (in={layer.in_qubits})"
                )

        self.layers: tuple[NativeQuantumLayer, ...] = tuple(layer_list)
        self.name: str = str(name)
        self.apply_dag_fuse: bool = bool(apply_dag_fuse)
        self.num_qubits: int = int(self.layers[0].in_qubits)
        self.in_qubits: int = int(self.layers[0].in_qubits)
        self.out_qubits: int = int(self.layers[-1].out_qubits)

        slices: list[slice] = []
        cursor = 0
        for layer in self.layers:
            n_p = int(layer.num_params)
            slices.append(slice(cursor, cursor + n_p))
            cursor += n_p
        self.param_slices: tuple[slice, ...] = tuple(slices)
        self._num_params: int = cursor

        # Dry-trace wire progression once (no recording side effects) to know final active output wires
        with pause_recording():
            probe_tape = CircuitTape(num_wires=self.num_qubits, name="_wire_probe")
            active = tuple(range(self.num_qubits))
            with probe_tape:
                for layer, sl in zip(self.layers, self.param_slices):
                    zeros = np.zeros(sl.stop - sl.start, dtype=np.float64)
                    nxt = layer.apply_to_tape(active, zeros)
                    if nxt is not None:
                        active = tuple(int(w) for w in nxt)
        self.active_out_wires: tuple[int, ...] = active

        if measurement is None:
            with pause_recording():
                self.measurement: MeasurementProcess | tuple[MeasurementProcess, ...] = expval(
                    PauliZ(self.active_out_wires[0], record=False)
                )
        elif isinstance(measurement, MeasurementProcess):
            self.measurement = measurement
        else:
            ms = tuple(measurement)
            if not ms or not all(isinstance(m, MeasurementProcess) for m in ms):
                raise TypeError("measurement must be a MeasurementProcess or sequence of MeasurementProcess")
            self.measurement = ms

        self.device: QuantumDevice = resolve_native_device(device, self.num_qubits)

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        if self._num_params == 0:
            return np.zeros(0, dtype=np.float64)
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray | None) -> np.ndarray:
        if params is None:
            return np.zeros(self._num_params, dtype=np.float64)
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def build_tape(
        self,
        input_state_or_features: Any = None,
        params: Sequence[Any] | np.ndarray | None = None,
        *,
        measurement: MeasurementProcess | Sequence[MeasurementProcess] | None = None,
        apply_dag_fuse: bool | None = None,
    ) -> CircuitTape:
        """Build ONE single coherent ``CircuitTape`` spanning input prep + all layers + final measurement."""
        theta = self._check_params(params)
        tape = CircuitTape(num_wires=self.num_qubits, name=self.name)
        active = tuple(range(self.num_qubits))
        with tape:
            queue_input_on_tape(input_state_or_features, active)
            for layer, sl in zip(self.layers, self.param_slices):
                nxt = layer.apply_to_tape(active, theta[sl])
                if nxt is not None:
                    active = tuple(int(w) for w in nxt)

        meas = self.measurement if measurement is None else measurement
        if isinstance(meas, MeasurementProcess):
            tape.measurements = [meas]
            is_single = True
        else:
            tape.measurements = list(meas)
            is_single = False
        tape._single_return = is_single  # type: ignore[attr-defined]

        do_fuse = self.apply_dag_fuse if apply_dag_fuse is None else bool(apply_dag_fuse)
        if do_fuse and not any(op.is_channel for op in tape.operations):
            tape = dag_zz_fuse(tape)
            tape._single_return = is_single  # type: ignore[attr-defined]
        return tape

    def forward(
        self,
        x_or_state: Any,
        params: Sequence[Any] | np.ndarray,
        *,
        device: QuantumDevice | str | None = None,
    ) -> Any:
        """Execute the coherent multi-layer circuit on ``self.device`` (or override ``device``)."""
        dev = self.device if device is None else resolve_native_device(device, self.num_qubits)
        # Mixed QuantumStateTensor path (exact density-matrix evolution without lossy pure approximation)
        if isinstance(x_or_state, QuantumStateTensor) and not x_or_state.is_pure:
            theta = self._check_params(params)
            layer_tape = self.build_tape(None, theta, apply_dag_fuse=False)
            out_state = evolve_state_by_tape(x_or_state, layer_tape)
            from ..backends.mixed import MixedStateDevice

            sim = MixedStateDevice(wires=self.num_qubits, shots=getattr(dev, "shots", None))
            rho = out_state.density_matrix()
            vals = [sim._evaluate_measurement(rho, m, self.num_qubits) for m in layer_tape.measurements]
            return dev._unwrap_results(layer_tape, vals)

        tape = self.build_tape(x_or_state, params)
        return dev.execute(tape)

    def __call__(self, x_or_state: Any, params: Sequence[Any] | np.ndarray) -> Any:
        return self.forward(x_or_state, params)

    def specs(
        self,
        input_state_or_features: Any = None,
        params: Sequence[Any] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Inspect circuit width, depth, parameter count, gate histogram, and Planck 2 cut analysis."""
        tape = self.build_tape(input_state_or_features, params)
        exp_tape = tape.expand()
        gate_counts = dict(Counter(op.name for op in exp_tape.operations))
        has_channels = any(op.is_channel for op in exp_tape.operations)
        cut_info: CutAnalysis | None = None
        if not has_channels:
            try:
                cut_info = count_effective_zz_cuts(exp_tape.to_circuit_ir())
            except Exception:
                cut_info = None
        return {
            "name": self.name,
            "num_wires": exp_tape.num_wires,
            "in_qubits": self.in_qubits,
            "out_qubits": self.out_qubits,
            "active_out_wires": self.active_out_wires,
            "num_layers": len(self.layers),
            "num_params": self.num_params,
            "classical_linear_params": 0,
            "inter_layer_collapses": 0,
            "num_operations": len(exp_tape.operations),
            "depth": _compute_circuit_depth(exp_tape.operations, exp_tape.num_wires),
            "gate_counts": gate_counts,
            "effective_cuts": None if cut_info is None else cut_info.effective_cuts,
            "fused_zz_blocks": None if cut_info is None else cut_info.fused_zz_blocks,
            "predicted_execution_mode": None if cut_info is None else cut_info.predicted_execution_mode,
            "device": getattr(self.device, "name", type(self.device).__name__),
        }

    def draw(
        self,
        input_state_or_features: Any = None,
        params: Sequence[Any] | np.ndarray | None = None,
        *,
        show_params: bool = True,
        decimals: int = 2,
    ) -> str:
        """Render the coherent multi-layer circuit as a clean Unicode/ASCII diagram."""
        tape = self.build_tape(input_state_or_features, params)
        rendered = draw_circuit(tape, show_params=show_params, decimals=decimals)
        assert isinstance(rendered, str)
        return rendered


# ---------------------------------------------------------------------------
# 3. QuantumChannelSequential — Layer-to-Layer CPTP State Propagation
# ---------------------------------------------------------------------------


class QuantumChannelSequential:
    """Passes ``QuantumStateTensor`` directly layer-to-layer ``rho_0 -> rho_1 -> ... -> rho_L`` via CPTP maps."""

    def __init__(
        self,
        layers: Sequence[NativeQuantumLayer],
        *,
        readout: Callable[[QuantumStateTensor], Any] | Any = None,
        name: str = "quantum_channel_sequential",
    ) -> None:
        layer_list = list(layers)
        if not layer_list:
            raise ValueError("QuantumChannelSequential requires at least one NativeQuantumLayer")
        for idx, layer in enumerate(layer_list):
            if not isinstance(layer, NativeQuantumLayer):
                raise TypeError(f"Layer {idx} must be a NativeQuantumLayer, got {type(layer).__name__}")
            if layer.classical_linear_params != 0:
                raise ValueError(f"Layer {idx} violates 0-classical-linear-params invariant")
            if idx > 0 and layer_list[idx - 1].out_qubits != layer.in_qubits:
                raise ValueError(
                    f"Qubit width mismatch between layer {idx - 1} (out={layer_list[idx - 1].out_qubits}) "
                    f"and layer {idx} (in={layer.in_qubits})"
                )

        self.layers: tuple[NativeQuantumLayer, ...] = tuple(layer_list)
        self.readout: Any = readout
        self.name: str = str(name)
        self.in_qubits: int = int(self.layers[0].in_qubits)
        self.out_qubits: int = int(self.layers[-1].out_qubits)

        slices: list[slice] = []
        cursor = 0
        for layer in self.layers:
            n_p = int(layer.num_params)
            slices.append(slice(cursor, cursor + n_p))
            cursor += n_p
        self.param_slices: tuple[slice, ...] = tuple(slices)
        self._num_params: int = cursor

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        if self._num_params == 0:
            return np.zeros(0, dtype=np.float64)
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def forward_trajectory(
        self,
        rho_in: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> list[QuantumStateTensor]:
        """Propagate ``rho_in`` through all CPTP layers and return ``[rho_0, rho_1, ..., rho_L]``."""
        theta = self._check_params(params)
        cur = coerce_state_tensor(rho_in, num_qubits=self.in_qubits).validate()
        trajectory: list[QuantumStateTensor] = [cur]
        for layer, sl in zip(self.layers, self.param_slices):
            cur = layer.apply_to_state(cur, theta[sl]).validate()
            trajectory.append(cur)
        return trajectory

    def forward_state(
        self,
        rho_in: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        """Propagate ``rho_in`` through all CPTP layers and return final ``QuantumStateTensor`` ``rho_L``."""
        return self.forward_trajectory(rho_in, params)[-1]

    def forward(
        self,
        rho_in: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> Any:
        """Propagate ``rho_in`` and apply optional ``readout`` (returns ``QuantumStateTensor`` if ``readout is None``)."""
        final_state = self.forward_state(rho_in, params)
        if self.readout is None:
            return final_state
        if callable(self.readout):
            return self.readout(final_state)
        return final_state.expectation(self.readout)

    def __call__(
        self,
        rho_in: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> Any:
        return self.forward(rho_in, params)

    def to_stinespring_tape(
        self,
        params: Sequence[Any] | np.ndarray,
        *,
        input_prep: QuantumStateTensor | StatePrepSpec | np.ndarray | None = None,
        apply_dag_fuse: bool = False,
    ) -> CircuitTape:
        """Build the exact unitary Stinespring dilation ``CircuitTape`` on parallel fresh ``|0>`` ancillas.

        Tracing out all non-output wires recovers the exact CPTP channel output ``rho_L`` to machine precision.
        """
        theta = self._check_params(params)
        active = tuple(range(self.in_qubits))
        next_wire = self.in_qubits

        # First determine total physical wires required across all dilated layers
        layer_ancillas: list[tuple[int, ...]] = []
        for layer in self.layers:
            # Check if layer uses Stinespring ancillas (e.g. DissipativeQNNLayer)
            needs_anc = getattr(layer, "uses_stinespring_ancillas", False)
            if needs_anc:
                anc = tuple(range(next_wire, next_wire + layer.out_qubits))
                next_wire += layer.out_qubits
                layer_ancillas.append(anc)
            else:
                layer_ancillas.append(())

        total_wires = max(1, next_wire)
        tape = CircuitTape(num_wires=total_wires, name=f"{self.name}_stinespring")
        with tape:
            if input_prep is not None:
                queue_input_on_tape(input_prep, active)
            for layer, sl, anc in zip(self.layers, self.param_slices, layer_ancillas):
                p_slice = theta[sl]
                if anc:
                    out_w = layer.stinespring_ops(active, anc, p_slice)
                    if out_w is None:
                        raise RuntimeError(
                            f"Layer {layer.__class__.__name__} declared uses_stinespring_ancillas=True "
                            f"but stinespring_ops() returned None"
                        )
                    active = tuple(int(w) for w in out_w)
                else:
                    nxt = layer.apply_to_tape(active, p_slice)
                    if nxt is not None:
                        active = tuple(int(w) for w in nxt)

        tape.measurements = [density_matrix(active)]
        tape._single_return = True  # type: ignore[attr-defined]
        if apply_dag_fuse and not any(op.is_channel for op in tape.operations):
            tape = dag_zz_fuse(tape)
            tape._single_return = True  # type: ignore[attr-defined]
        return tape


__all__ = [
    "NativeQuantumLayer",
    "QuantumChannelSequential",
    "QuantumCircuitSequential",
    "evolve_state_by_tape",
    "queue_input_on_tape",
    "queue_ir_gates_on_tape",
    "resolve_native_device",
    "tape_unitary_matrix",
]
