"""Quantum operations, Kraus noise channels, memory maps, modifiers, and tape recording context."""

from __future__ import annotations

from contextlib import contextmanager
import math
import threading
from typing import Any, Iterator, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Thread-local active tape recording context (PennyLane-style queuing)
# ---------------------------------------------------------------------------

_ACTIVE_TAPE = threading.local()


def _tape_stack() -> list[Any]:
    stack = getattr(_ACTIVE_TAPE, "stack", None)
    if stack is None:
        stack = []
        _ACTIVE_TAPE.stack = stack
    return stack


def _is_recording_paused() -> bool:
    return bool(getattr(_ACTIVE_TAPE, "paused", 0) > 0)


def active_tape() -> Any | None:
    """Return the innermost active ``CircuitTape`` on the current thread, or ``None``."""
    stack = _tape_stack()
    return stack[-1] if stack else None


def push_tape(tape: Any) -> None:
    """Push ``tape`` onto the thread-local active tape recording stack."""
    _tape_stack().append(tape)


def pop_tape() -> Any | None:
    """Pop and return the innermost active tape, or ``None`` if the stack is empty."""
    stack = _tape_stack()
    return stack.pop() if stack else None


@contextmanager
def pause_recording() -> Iterator[None]:
    """Temporarily suspend automatic operation queuing on the current thread."""
    _ACTIVE_TAPE.paused = getattr(_ACTIVE_TAPE, "paused", 0) + 1
    try:
        yield
    finally:
        _ACTIVE_TAPE.paused = max(0, getattr(_ACTIVE_TAPE, "paused", 1) - 1)


def record_op(op: Any) -> None:
    """Append ``op`` to the active tape if recording is active and not paused."""
    if _is_recording_paused():
        return
    tape = active_tape()
    if tape is not None and hasattr(tape, "append_op"):
        tape.append_op(op)


def remove_op(op: Any) -> bool:
    """Remove a specific operation instance (by identity) from the active tape if present."""
    tape = active_tape()
    if tape is not None and hasattr(tape, "remove_op"):
        return bool(tape.remove_op(op))
    return False


# ---------------------------------------------------------------------------
# Internal helpers for wire & numeric parameter handling
# ---------------------------------------------------------------------------

_SQRT2_INV = 1.0 / math.sqrt(2.0)
_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_PROJ1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_PROJ0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)


def _normalize_wires(wires: int | Sequence[int], expected: int | None = None) -> tuple[int, ...]:
    if isinstance(wires, (int, np.integer)) and not isinstance(wires, bool):
        out = (int(wires),)
    elif isinstance(wires, Sequence) and not isinstance(wires, (str, bytes)):
        out = tuple(int(w) for w in wires)
    else:
        raise TypeError(f"wires must be an int or sequence of ints, got {type(wires).__name__}")
    if any(w < 0 for w in out):
        raise ValueError(f"Wire indices must be non-negative, got {out}")
    if len(set(out)) != len(out):
        raise ValueError(f"Wire indices must be distinct, got {out}")
    if expected is not None and len(out) != expected:
        raise ValueError(f"Expected {expected} wire(s), got {len(out)}: {out}")
    return out


def _param_to_float(val: Any) -> float:
    """Extract a Python float from a float, NumPy scalar/0-d array, or PyTorch 0-d Tensor."""
    if isinstance(val, (int, float, np.floating, np.integer)):
        out = float(val)
    elif hasattr(val, "detach") and callable(val.detach):
        arr = val.detach().cpu().numpy()
        if arr.size != 1:
            raise ValueError(f"Expected scalar tensor parameter, got shape {tuple(arr.shape)}")
        out = float(arr.reshape(-1)[0])
    elif isinstance(val, np.ndarray):
        if val.size != 1:
            raise ValueError(f"Expected scalar array parameter, got shape {val.shape}")
        out = float(val.reshape(-1)[0])
    else:
        out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Gate parameter must be finite, got {val!r}")
    return out


def _is_batch_param(val: Any) -> bool:
    if hasattr(val, "detach") and callable(val.detach):
        return len(val.shape) >= 1 and int(val.numel()) > 1
    if isinstance(val, np.ndarray):
        return val.ndim >= 1 and val.size > 1
    if isinstance(val, (list, tuple)):
        return len(val) > 1
    return False


def _param_batch_size(val: Any) -> int | None:
    if hasattr(val, "detach") and callable(val.detach):
        if len(val.shape) == 1 and int(val.shape[0]) > 1:
            return int(val.shape[0])
        return None
    if isinstance(val, np.ndarray):
        if val.ndim == 1 and val.shape[0] > 1:
            return int(val.shape[0])
        return None
    if isinstance(val, (list, tuple)) and len(val) > 1:
        return len(val)
    return None


def _is_clifford_angle(theta: float, *, tol: float = 1e-8) -> bool:
    ratio = float(theta) / (0.5 * math.pi)
    return abs(ratio - round(ratio)) <= tol


def _parse_two_wire_args(
    wires: int | Sequence[int],
    wire_b: int | None = None,
) -> tuple[int, int]:
    if wire_b is not None:
        return _normalize_wires((int(wires), int(wire_b)), expected=2)  # type: ignore[arg-type]
    return _normalize_wires(wires, expected=2)


def _parse_three_wire_args(
    wires: int | Sequence[int],
    wire_b: int | None = None,
    wire_c: int | None = None,
) -> tuple[int, int, int]:
    if wire_b is not None and wire_c is not None:
        return _normalize_wires((int(wires), int(wire_b), int(wire_c)), expected=3)  # type: ignore[arg-type]
    return _normalize_wires(wires, expected=3)


def _zyz_decompose_1q(u: np.ndarray) -> tuple[float, float, float, float]:
    """Exact ZYZ Euler decomposition ``u = exp(i * alpha) * RZ(phi) @ RY(theta) @ RZ(lam)``."""
    u = np.asarray(u, dtype=np.complex128)
    det = np.linalg.det(u)
    alpha = 0.5 * float(np.angle(det))
    su2 = u * np.exp(-1.0j * alpha)
    c = float(np.clip(abs(su2[0, 0]), 0.0, 1.0))
    s = float(np.clip(abs(su2[1, 0]), 0.0, 1.0))
    theta = 2.0 * math.atan2(s, c)
    if s < 1e-12:
        phi_plus_lam = 2.0 * float(np.angle(su2[1, 1]))
        phi = phi_plus_lam
        lam = 0.0
    elif c < 1e-12:
        phi_minus_lam = 2.0 * float(np.angle(su2[1, 0]))
        phi = phi_minus_lam
        lam = 0.0
    else:
        a11 = float(np.angle(su2[1, 1]))
        a10 = float(np.angle(su2[1, 0]))
        phi = a11 + a10
        lam = a11 - a10
    return alpha, phi, theta, lam


# ---------------------------------------------------------------------------
# Base Operation class
# ---------------------------------------------------------------------------


class Operation:
    """Base class for all QMemNet v2.0 unitary gates, memory maps, and Kraus channels."""

    is_hermitian: bool = False

    def __init__(
        self,
        name: str,
        wires: int | Sequence[int],
        params: Sequence[Any] = (),
        *,
        is_channel: bool = False,
        is_clifford: bool = False,
        record: bool = True,
    ) -> None:
        self.name: str = str(name)
        self.wires: tuple[int, ...] = _normalize_wires(wires)
        self.params: tuple[Any, ...] = tuple(params)
        self.is_channel: bool = bool(is_channel)
        self.is_clifford: bool = bool(is_clifford)
        if record:
            record_op(self)

    @property
    def num_wires(self) -> int:
        return len(self.wires)

    @property
    def num_params(self) -> int:
        return len(self.params)

    @property
    def batch_size(self) -> int | None:
        sizes = [_param_batch_size(p) for p in self.params]
        active = [s for s in sizes if s is not None]
        if not active:
            return None
        if len(set(active)) != 1:
            raise ValueError(f"Inconsistent batch sizes in {self.name}: {active}")
        return active[0]

    def float_params(self) -> tuple[float, ...]:
        return tuple(_param_to_float(p) for p in self.params)

    def matrix(self) -> np.ndarray:
        raise NotImplementedError(f"{self.__class__.__name__} does not define a unitary matrix")

    def kraus_ops(self) -> list[np.ndarray]:
        if self.is_channel:
            raise NotImplementedError(f"{self.__class__.__name__} must implement kraus_ops()")
        return [self.matrix()]

    def adjoint(self) -> Operation:
        if self.is_channel:
            raise ValueError(f"Non-unitary channel {self.name!r} does not have a unitary adjoint")
        if self.is_hermitian:
            return self.copy_with_params(self.params, record=False)
        return AdjointOperation(self, record=False)

    def generator(self) -> tuple[np.ndarray, float] | None:
        """Return ``(G, s)`` with Hermitian ``G`` such that ``U(theta) = exp(-i * s * theta * G)``."""
        return None

    def decomposition(self) -> list[Operation] | None:
        """Optional primitive decomposition into simpler ``Operation`` objects (unrecorded)."""
        return None

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        """Lower this operation into ``QuantumCircuitIR`` gate tuples."""
        decomp = self.decomposition()
        if decomp is not None:
            out: list[tuple[object, ...]] = []
            for sub in decomp:
                out.extend(sub.to_ir_gates())
            return out
        raise NotImplementedError(f"{self.__class__.__name__} cannot be lowered to QuantumCircuitIR")

    def copy_with_params(self, new_params: Sequence[Any], *, record: bool = False) -> Operation:
        """Create an identical operation with updated parameters (used by tapes & differentiators)."""
        if len(new_params) != len(self.params):
            raise ValueError(
                f"{self.name} expects {len(self.params)} parameter(s), got {len(new_params)}"
            )
        return self._rebuild(tuple(new_params), self.wires, record=record)

    def map_wires(self, wire_map: dict[int, int], *, record: bool = False) -> Operation:
        mapped = tuple(wire_map[w] for w in self.wires)
        return self._rebuild(self.params, mapped, record=record)

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        cls = self.__class__
        if not params:
            return cls(wires=wires, record=record)  # type: ignore[call-arg]
        return cls(*params, wires=wires, record=record)  # type: ignore[call-arg]

    # Operator algebra helpers for Pauli/observable expressions
    def _as_pauli_word(self) -> Any:
        raise TypeError(
            f"Operator algebra requires Pauli operators (I, X, Y, Z) or PauliWord/Hamiltonian, got {self.name!r}"
        )

    def __matmul__(self, other: Any) -> Any:
        from .measurements import PauliWord

        remove_op(self)
        if isinstance(other, Operation):
            remove_op(other)
            return self._as_pauli_word() @ other._as_pauli_word()
        if isinstance(other, PauliWord):
            return self._as_pauli_word() @ other
        return NotImplemented

    def __mul__(self, scalar: Any) -> Any:
        if isinstance(scalar, (int, float, np.floating, np.integer)):
            remove_op(self)
            return self._as_pauli_word() * float(scalar)
        return NotImplemented

    def __rmul__(self, scalar: Any) -> Any:
        return self.__mul__(scalar)

    def __neg__(self) -> Any:
        return self.__mul__(-1.0)

    def __pos__(self) -> Any:
        return self.__mul__(1.0)

    def __add__(self, other: Any) -> Any:
        from .measurements import Hamiltonian, PauliWord

        remove_op(self)
        if isinstance(other, Operation):
            remove_op(other)
            other_pw = other._as_pauli_word()
            return Hamiltonian([1.0, 1.0], [self._as_pauli_word(), other_pw])
        if isinstance(other, PauliWord):
            return Hamiltonian([1.0, other.coeff], [self._as_pauli_word(), PauliWord(other.paulis, 1.0)])
        if isinstance(other, Hamiltonian):
            return Hamiltonian([1.0], [self._as_pauli_word()]) + other
        return NotImplemented

    def __sub__(self, other: Any) -> Any:
        from .measurements import Hamiltonian, PauliWord

        remove_op(self)
        if isinstance(other, Operation):
            remove_op(other)
            other_pw = other._as_pauli_word()
            return Hamiltonian([1.0, -1.0], [self._as_pauli_word(), other_pw])
        if isinstance(other, PauliWord):
            return Hamiltonian([1.0, -other.coeff], [self._as_pauli_word(), PauliWord(other.paulis, 1.0)])
        if isinstance(other, Hamiltonian):
            return Hamiltonian([1.0], [self._as_pauli_word()]) - other
        return NotImplemented

    def __repr__(self) -> str:
        if self.params:
            p_str = ", ".join(repr(p) for p in self.params)
            return f"{self.__class__.__name__}({p_str}, wires={list(self.wires)})"
        return f"{self.__class__.__name__}(wires={list(self.wires)})"


# ---------------------------------------------------------------------------
# 18 Single-Qubit Gates
# ---------------------------------------------------------------------------


class Identity(Operation):
    is_hermitian = True

    def __init__(self, wires: int | Sequence[int] = 0, *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("Identity", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return _I2.copy()

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("id", self.wires[0])]

    def _as_pauli_word(self) -> Any:
        from .measurements import PauliWord

        return PauliWord({}, 1.0)


class PauliX(Operation):
    is_hermitian = True

    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("PauliX", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return _X2.copy()

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("x", self.wires[0])]

    def _as_pauli_word(self) -> Any:
        from .measurements import PauliWord

        return PauliWord({self.wires[0]: "X"}, 1.0)


class PauliY(Operation):
    is_hermitian = True

    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("PauliY", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return _Y2.copy()

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("y", self.wires[0])]

    def _as_pauli_word(self) -> Any:
        from .measurements import PauliWord

        return PauliWord({self.wires[0]: "Y"}, 1.0)


class PauliZ(Operation):
    is_hermitian = True

    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("PauliZ", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return _Z2.copy()

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("z", self.wires[0])]

    def _as_pauli_word(self) -> Any:
        from .measurements import PauliWord

        return PauliWord({self.wires[0]: "Z"}, 1.0)


class Hadamard(Operation):
    is_hermitian = True

    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("Hadamard", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.array([[_SQRT2_INV, _SQRT2_INV], [_SQRT2_INV, -_SQRT2_INV]], dtype=np.complex128)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("h", self.wires[0])]


class S(Operation):
    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("S", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return Sdg(self.wires, record=False)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("s", self.wires[0])]


class Sdg(Operation):
    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("Sdg", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return S(self.wires, record=False)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("sdg", self.wires[0])]


class T(Operation):
    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("T", w, (), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        return np.array([[1.0, 0.0], [0.0, np.exp(0.25j * math.pi)]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return Tdg(self.wires, record=False)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("t", self.wires[0])]


class Tdg(Operation):
    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("Tdg", w, (), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        return np.array([[1.0, 0.0], [0.0, np.exp(-0.25j * math.pi)]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return T(self.wires, record=False)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("tdg", self.wires[0])]


class SX(Operation):
    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("SX", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return SXdg(self.wires, record=False)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        q = self.wires[0]
        return [("sdg", q), ("h", q), ("sdg", q)]


class SXdg(Operation):
    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("SXdg", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return 0.5 * np.array([[1.0 - 1.0j, 1.0 + 1.0j], [1.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return SX(self.wires, record=False)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        q = self.wires[0]
        return [("s", q), ("h", q), ("s", q)]


class RX(Operation):
    def __init__(self, theta: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        cliff = (not _is_batch_param(theta)) and _is_clifford_angle(_param_to_float(theta))
        super().__init__("RX", w, (theta,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        th = _param_to_float(self.params[0])
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return RX(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (_X2.copy(), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("rx", self.wires[0], _param_to_float(self.params[0]))]


class RY(Operation):
    def __init__(self, theta: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        cliff = (not _is_batch_param(theta)) and _is_clifford_angle(_param_to_float(theta))
        super().__init__("RY", w, (theta,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        th = _param_to_float(self.params[0])
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return RY(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (_Y2.copy(), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("ry", self.wires[0], _param_to_float(self.params[0]))]


class RZ(Operation):
    def __init__(self, theta: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        cliff = (not _is_batch_param(theta)) and _is_clifford_angle(_param_to_float(theta))
        super().__init__("RZ", w, (theta,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        th = _param_to_float(self.params[0])
        return np.array([[np.exp(-0.5j * th), 0.0], [0.0, np.exp(0.5j * th)]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return RZ(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (_Z2.copy(), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("rz", self.wires[0], _param_to_float(self.params[0]))]


class PhaseShift(Operation):
    def __init__(self, phi: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        cliff = (not _is_batch_param(phi)) and _is_clifford_angle(_param_to_float(phi))
        super().__init__("PhaseShift", w, (phi,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        ph = _param_to_float(self.params[0])
        return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * ph)]], dtype=np.complex128)

    def adjoint(self) -> Operation:
        return PhaseShift(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        # exp(-i * (-1.0) * phi * |1><1|) = diag(1, exp(i * phi))
        return (_PROJ1.copy(), -1.0)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("rz", self.wires[0], _param_to_float(self.params[0]))]


class Rot(Operation):
    """Euler ZYZ single-qubit rotation ``Rot(phi, theta, omega) = RZ(omega) @ RY(theta) @ RZ(phi)``."""

    def __init__(
        self,
        phi: Any,
        theta: Any,
        omega: Any,
        wires: int | Sequence[int],
        *,
        record: bool = True,
    ) -> None:
        w = _normalize_wires(wires, expected=1)
        cliff = all(
            (not _is_batch_param(p)) and _is_clifford_angle(_param_to_float(p))
            for p in (phi, theta, omega)
        )
        super().__init__("Rot", w, (phi, theta, omega), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        phi, theta, omega = self.float_params()
        rz1 = np.array([[np.exp(-0.5j * phi), 0.0], [0.0, np.exp(0.5j * phi)]], dtype=np.complex128)
        c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
        ry = np.array([[c, -s], [s, c]], dtype=np.complex128)
        rz2 = np.array([[np.exp(-0.5j * omega), 0.0], [0.0, np.exp(0.5j * omega)]], dtype=np.complex128)
        return rz2 @ ry @ rz1

    def adjoint(self) -> Operation:
        phi, theta, omega = self.params
        return Rot(-omega, -theta, -phi, self.wires, record=False)

    def decomposition(self) -> list[Operation]:
        phi, theta, omega = self.params
        return [
            RZ(phi, self.wires, record=False),
            RY(theta, self.wires, record=False),
            RZ(omega, self.wires, record=False),
        ]

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        phi, theta, omega = self.float_params()
        q = self.wires[0]
        gates: list[tuple[object, ...]] = []
        if abs(phi) > 1e-15:
            gates.append(("rz", q, phi))
        if abs(theta) > 1e-15:
            gates.append(("ry", q, theta))
        if abs(omega) > 1e-15:
            gates.append(("rz", q, omega))
        return gates


class U3(Operation):
    """Standard OpenQASM / Qiskit ``U3(theta, phi, lam)`` single-qubit unitary."""

    def __init__(
        self,
        theta: Any,
        phi: Any,
        lam: Any,
        wires: int | Sequence[int],
        *,
        record: bool = True,
    ) -> None:
        w = _normalize_wires(wires, expected=1)
        cliff = all(
            (not _is_batch_param(p)) and _is_clifford_angle(_param_to_float(p))
            for p in (theta, phi, lam)
        )
        super().__init__("U3", w, (theta, phi, lam), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        th, ph, lm = self.float_params()
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        return np.array(
            [
                [c, -np.exp(1.0j * lm) * s],
                [np.exp(1.0j * ph) * s, np.exp(1.0j * (ph + lm)) * c],
            ],
            dtype=np.complex128,
        )

    def adjoint(self) -> Operation:
        th, ph, lm = self.params
        return U3(-th, -lm, -ph, self.wires, record=False)

    def decomposition(self) -> list[Operation]:
        th, ph, lm = self.params
        return [
            RZ(lm, self.wires, record=False),
            RY(th, self.wires, record=False),
            RZ(ph, self.wires, record=False),
            GlobalPhase(-0.5 * (ph + lm), self.wires, record=False),
        ]

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        th, ph, lm = self.float_params()
        q = self.wires[0]
        gates: list[tuple[object, ...]] = []
        if abs(lm) > 1e-15:
            gates.append(("rz", q, lm))
        if abs(th) > 1e-15:
            gates.append(("ry", q, th))
        if abs(ph) > 1e-15:
            gates.append(("rz", q, ph))
        return gates


class GlobalPhase(Operation):
    """Global phase gate ``exp(-i * phi) * I``."""

    def __init__(self, phi: Any, wires: int | Sequence[int] = 0, *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        super().__init__("GlobalPhase", w, (phi,), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        ph = _param_to_float(self.params[0])
        return np.exp(-1.0j * ph) * _I2

    def adjoint(self) -> Operation:
        return GlobalPhase(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (_I2.copy(), 1.0)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return []


# Standard single-qubit aliases
I = Identity
X = PauliX
Y = PauliY
Z = PauliZ
H = Hadamard


# ---------------------------------------------------------------------------
# 17 Two- & Multi-Qubit Gates
# ---------------------------------------------------------------------------


class CNOT(Operation):
    is_hermitian = True

    def __init__(
        self,
        wires: int | Sequence[int],
        target: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_two_wire_args(wires, target)
        super().__init__("CNOT", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=np.complex128,
        )

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("cx", self.wires[0], self.wires[1])]


CX = CNOT


class CY(Operation):
    is_hermitian = True

    def __init__(
        self,
        wires: int | Sequence[int],
        target: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_two_wire_args(wires, target)
        super().__init__("CY", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]],
            dtype=np.complex128,
        )

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        return [("sdg", v), ("cx", u, v), ("s", v)]


class CZ(Operation):
    is_hermitian = True

    def __init__(
        self,
        wires: int | Sequence[int],
        target: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_two_wire_args(wires, target)
        super().__init__("CZ", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("cz", self.wires[0], self.wires[1])]


class SWAP(Operation):
    is_hermitian = True

    def __init__(
        self,
        wires: int | Sequence[int],
        target: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_two_wire_args(wires, target)
        super().__init__("SWAP", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=np.complex128,
        )

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("swap", self.wires[0], self.wires[1])]


class ISWAP(Operation):
    def __init__(
        self,
        wires: int | Sequence[int],
        target: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_two_wire_args(wires, target)
        super().__init__("ISWAP", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return np.array(
            [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]],
            dtype=np.complex128,
        )

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        return [("s", u), ("s", v), ("h", u), ("cx", u, v), ("cx", v, u), ("h", v)]


class ECR(Operation):
    """Echoed Cross-Resonance gate ``(X (x) I - Y (x) X) / sqrt(2)``."""

    is_hermitian = True

    def __init__(
        self,
        wires: int | Sequence[int],
        target: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_two_wire_args(wires, target)
        super().__init__("ECR", w, (), is_clifford=True, record=record)

    def matrix(self) -> np.ndarray:
        return _SQRT2_INV * (np.kron(_X2, _I2) - np.kron(_Y2, _X2))

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        # Exact zero-global-phase Clifford decomposition: (X_u)(S_u (x) RX(pi/2)_v) CX_{u,v}
        return [("cx", u, v), ("s", u), ("sdg", v), ("h", v), ("sdg", v), ("x", u)]


class CRX(Operation):
    def __init__(self, theta: Any, wires: Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=2)
        super().__init__("CRX", w, (theta,), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        th = _param_to_float(self.params[0])
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        rx = np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
        return np.kron(_PROJ0, _I2) + np.kron(_PROJ1, rx)

    def adjoint(self) -> Operation:
        return CRX(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (np.kron(_PROJ1, _X2), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        th = _param_to_float(self.params[0])
        return [("rx", v, 0.5 * th), ("cz", u, v), ("rx", v, -0.5 * th), ("cz", u, v)]


class CRY(Operation):
    def __init__(self, theta: Any, wires: Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=2)
        super().__init__("CRY", w, (theta,), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        th = _param_to_float(self.params[0])
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        ry = np.array([[c, -s], [s, c]], dtype=np.complex128)
        return np.kron(_PROJ0, _I2) + np.kron(_PROJ1, ry)

    def adjoint(self) -> Operation:
        return CRY(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (np.kron(_PROJ1, _Y2), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        th = _param_to_float(self.params[0])
        return [("ry", v, 0.5 * th), ("cx", u, v), ("ry", v, -0.5 * th), ("cx", u, v)]


class CRZ(Operation):
    def __init__(self, theta: Any, wires: Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=2)
        super().__init__("CRZ", w, (theta,), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        th = _param_to_float(self.params[0])
        rz = np.array([[np.exp(-0.5j * th), 0.0], [0.0, np.exp(0.5j * th)]], dtype=np.complex128)
        return np.kron(_PROJ0, _I2) + np.kron(_PROJ1, rz)

    def adjoint(self) -> Operation:
        return CRZ(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (np.kron(_PROJ1, _Z2), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        th = _param_to_float(self.params[0])
        return [("rz", v, 0.5 * th), ("cx", u, v), ("rz", v, -0.5 * th), ("cx", u, v)]


class CPhase(Operation):
    def __init__(self, phi: Any, wires: Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=2)
        cliff = (not _is_batch_param(phi)) and abs((_param_to_float(phi) / math.pi) - round(_param_to_float(phi) / math.pi)) <= 1e-8
        super().__init__("CPhase", w, (phi,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        ph = _param_to_float(self.params[0])
        return np.diag([1.0, 1.0, 1.0, np.exp(1.0j * ph)]).astype(np.complex128)

    def adjoint(self) -> Operation:
        return CPhase(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (np.kron(_PROJ1, _PROJ1), -1.0)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        ph = _param_to_float(self.params[0])
        return [
            ("rz", u, 0.5 * ph),
            ("rz", v, 0.5 * ph),
            ("cx", u, v),
            ("rz", v, -0.5 * ph),
            ("cx", u, v),
        ]


class IsingXX(Operation):
    def __init__(self, phi: Any, wires: Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=2)
        cliff = (not _is_batch_param(phi)) and _is_clifford_angle(_param_to_float(phi))
        super().__init__("IsingXX", w, (phi,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        ph = _param_to_float(self.params[0])
        c, s = math.cos(0.5 * ph), math.sin(0.5 * ph)
        return c * np.eye(4, dtype=np.complex128) - 1.0j * s * np.kron(_X2, _X2)

    def adjoint(self) -> Operation:
        return IsingXX(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (np.kron(_X2, _X2), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        ph = _param_to_float(self.params[0])
        return [
            ("h", u),
            ("h", v),
            ("cx", u, v),
            ("rz", v, ph),
            ("cx", u, v),
            ("h", u),
            ("h", v),
        ]


class IsingYY(Operation):
    def __init__(self, phi: Any, wires: Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=2)
        cliff = (not _is_batch_param(phi)) and _is_clifford_angle(_param_to_float(phi))
        super().__init__("IsingYY", w, (phi,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        ph = _param_to_float(self.params[0])
        c, s = math.cos(0.5 * ph), math.sin(0.5 * ph)
        return c * np.eye(4, dtype=np.complex128) - 1.0j * s * np.kron(_Y2, _Y2)

    def adjoint(self) -> Operation:
        return IsingYY(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (np.kron(_Y2, _Y2), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        ph = _param_to_float(self.params[0])
        return [
            ("sdg", u),
            ("sdg", v),
            ("h", u),
            ("h", v),
            ("cx", u, v),
            ("rz", v, ph),
            ("cx", u, v),
            ("h", u),
            ("h", v),
            ("s", u),
            ("s", v),
        ]


class IsingZZ(Operation):
    """Ising ZZ coupling ``exp(-i * phi / 2 * Z (x) Z)`` (1 fused ZZ cut on Planck 2)."""

    def __init__(self, phi: Any, wires: Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=2)
        cliff = (not _is_batch_param(phi)) and _is_clifford_angle(_param_to_float(phi))
        super().__init__("IsingZZ", w, (phi,), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        ph = _param_to_float(self.params[0])
        em = np.exp(-0.5j * ph)
        ep = np.exp(0.5j * ph)
        return np.diag([em, ep, ep, em]).astype(np.complex128)

    def adjoint(self) -> Operation:
        return IsingZZ(-self.params[0], self.wires, record=False)

    def generator(self) -> tuple[np.ndarray, float]:
        return (np.kron(_Z2, _Z2), 0.5)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        u, v = self.wires
        ph = _param_to_float(self.params[0])
        return [("cx", u, v), ("rz", v, ph), ("cx", u, v)]


class CSWAP(Operation):
    is_hermitian = True

    def __init__(
        self,
        wires: int | Sequence[int],
        u: int | None = None,
        v: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_three_wire_args(wires, u, v)
        super().__init__("CSWAP", w, (), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        m = np.eye(8, dtype=np.complex128)
        m[5, 5] = 0.0
        m[6, 6] = 0.0
        m[5, 6] = 1.0
        m[6, 5] = 1.0
        return m

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("cswap", self.wires[0], self.wires[1], self.wires[2])]


class Toffoli(Operation):
    is_hermitian = True

    def __init__(
        self,
        wires: int | Sequence[int],
        b: int | None = None,
        c: int | None = None,
        *,
        record: bool = True,
    ) -> None:
        w = _parse_three_wire_args(wires, b, c)
        super().__init__("Toffoli", w, (), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        m = np.eye(8, dtype=np.complex128)
        m[6, 6] = 0.0
        m[7, 7] = 0.0
        m[6, 7] = 1.0
        m[7, 6] = 1.0
        return m

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        return [("ccx", self.wires[0], self.wires[1], self.wires[2])]


CCX = Toffoli


class MultiControlledX(Operation):
    """Multi-controlled Pauli-X gate with arbitrary control wires and control values."""

    is_hermitian = True

    def __init__(
        self,
        control_wires: int | Sequence[int],
        target_wire: int,
        *,
        control_values: Sequence[int] | None = None,
        record: bool = True,
    ) -> None:
        ctrls = _normalize_wires(control_wires)
        tgt = int(target_wire)
        if tgt < 0 or tgt in ctrls:
            raise ValueError(f"target_wire {tgt} must be non-negative and distinct from controls {ctrls}")
        if control_values is None:
            cvals = (1,) * len(ctrls)
        else:
            cvals = tuple(int(v) for v in control_values)
            if len(cvals) != len(ctrls) or any(v not in (0, 1) for v in cvals):
                raise ValueError("control_values must match control_wires length with entries in {0, 1}")
        self.control_wires: tuple[int, ...] = ctrls
        self.target_wire: int = tgt
        self.control_values: tuple[int, ...] = cvals
        cliff = len(ctrls) <= 1
        super().__init__("MultiControlledX", ctrls + (tgt,), (), is_clifford=cliff, record=record)

    def matrix(self) -> np.ndarray:
        n = len(self.wires)
        dim = 2**n
        m = np.eye(dim, dtype=np.complex128)
        ctrl_pattern = 0
        for bit in self.control_values:
            ctrl_pattern = (ctrl_pattern << 1) | bit
        idx0 = ctrl_pattern << 1
        idx1 = idx0 | 1
        m[idx0, idx0] = 0.0
        m[idx1, idx1] = 0.0
        m[idx0, idx1] = 1.0
        m[idx1, idx0] = 1.0
        return m

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        _ = params
        return MultiControlledX(
            wires[:-1],
            wires[-1],
            control_values=self.control_values,
            record=record,
        )

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        prefix: list[tuple[object, ...]] = []
        suffix: list[tuple[object, ...]] = []
        for cw, cv in zip(self.control_wires, self.control_values):
            if cv == 0:
                prefix.append(("x", cw))
                suffix.append(("x", cw))
        k = len(self.control_wires)
        if k == 0:
            core: list[tuple[object, ...]] = [("x", self.target_wire)]
        elif k == 1:
            core = [("cx", self.control_wires[0], self.target_wire)]
        elif k == 2:
            core = [("ccx", self.control_wires[0], self.control_wires[1], self.target_wire)]
        else:
            # Exact Gray-code uniformly-controlled phase decomposition on H-conjugated target
            # Implements C^k(X) = H_t * diag(1, ..., 1, -1) * H_t with 0 ancillas!
            core = [("h", self.target_wire)]
            core.extend(_mc_phase_ir(self.control_wires, self.target_wire, math.pi))
            core.append(("h", self.target_wire))
        return prefix + core + suffix


def _mc_phase_ir(controls: tuple[int, ...], target: int, angle: float) -> list[tuple[object, ...]]:
    """Exact ancilla-free recursive decomposition of multi-controlled PhaseShift(angle)."""
    k = len(controls)
    if k == 0:
        return [("rz", target, angle)]
    if k == 1:
        c = controls[0]
        return [
            ("rz", c, 0.5 * angle),
            ("rz", target, 0.5 * angle),
            ("cx", c, target),
            ("rz", target, -0.5 * angle),
            ("cx", c, target),
        ]
    # Exact Sleator-Weinfurter / Barenco Lemma 7.5 recursive decomposition:
    # C^k(P(a)) = C^{k-1}(P(a/2)) [c_0..c_{k-2} -> t]
    #             CX(c_{k-1}, t) -> wait: use standard Barenco V = P(a/2):
    # C(V)(c_{k-1}, t), C^{k-1}(X)(c_0..c_{k-2}, c_{k-1}), C(V^dag)(c_{k-1}, t),
    # C^{k-1}(X)(c_0..c_{k-2}, c_{k-1}), C^{k-1}(V)(c_0..c_{k-2}, t)
    # Wait: even simpler! Controlled-Z(a) uses only Gray-code Walsh-Hadamard on k+1 wires!
    all_w = controls + (target,)
    n_tot = len(all_w)
    # Diagonal phase vector: only |1...1> gets phase `angle`, all others 0
    # In Z-basis: |1...1><1...1| = 2^{-n} sum_{S subseteq {0..n-1}} (-1)^{|S|} prod_{j in S} Z_j
    # So exp(i * angle * |1...1><1...1|) = exp(i * angle / 2^n) * prod_{S != empty} exp(-i * (-1)^{|S|-1} * angle / 2^n * Z_S)
    gates: list[tuple[object, ...]] = []
    scale = angle / (2.0**n_tot)
    for mask in range(1, 1 << n_tot):
        subset = [all_w[i] for i in range(n_tot) if (mask >> i) & 1]
        parity_sign = -1.0 if (len(subset) % 2 == 1) else 1.0
        # exp(-i * (theta / 2) * Z_S) with theta = 2 * parity_sign * (-scale)
        # Check: angle * (-1)^|S| / 2^n * Z_S in exp(i * ...):
        # We need exp(i * (-1)^|S| * scale * Z_S) = exp(-i * (-2 * (-1)^|S| * scale) / 2 * Z_S)
        # Note: (-1)^|S| = -1 when |S| odd, +1 when |S| even -> -2 * (-1)^|S| = +2 when |S| odd, -2 when |S| even!
        rz_angle = (-2.0 * parity_sign) * scale
        if len(subset) == 1:
            gates.append(("rz", subset[0], rz_angle))
        else:
            for j in range(len(subset) - 1):
                gates.append(("cx", subset[j], subset[j + 1]))
            gates.append(("rz", subset[-1], rz_angle))
            for j in range(len(subset) - 2, -1, -1):
                gates.append(("cx", subset[j], subset[j + 1]))
    return gates


class QubitUnitary(Operation):
    """Arbitrary validated ``2^k x 2^k`` unitary gate on ``k`` wires."""

    def __init__(
        self,
        matrix: np.ndarray | Sequence[Sequence[complex]],
        wires: int | Sequence[int],
        *,
        atol: float = 1e-8,
        record: bool = True,
    ) -> None:
        w = _normalize_wires(wires)
        mat = np.asarray(matrix, dtype=np.complex128)
        expected_dim = 2 ** len(w)
        if mat.ndim != 2 or mat.shape != (expected_dim, expected_dim):
            raise ValueError(
                f"QubitUnitary matrix shape {mat.shape} does not match {len(w)} wires (expected {(expected_dim, expected_dim)})"
            )
        if not np.all(np.isfinite(mat)):
            raise ValueError("QubitUnitary matrix must contain finite entries")
        if not np.allclose(mat.conj().T @ mat, np.eye(expected_dim), atol=atol, rtol=atol):
            raise ValueError("QubitUnitary matrix is not unitary (U^dagger U != I)")
        self._matrix = mat.copy()
        super().__init__("QubitUnitary", w, (), is_clifford=False, record=record)

    def matrix(self) -> np.ndarray:
        return self._matrix.copy()

    def adjoint(self) -> Operation:
        return QubitUnitary(self._matrix.conj().T, self.wires, record=False)

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        _ = params
        return QubitUnitary(self._matrix, wires, record=record)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        if self.num_wires == 1:
            _, phi, theta, lam = _zyz_decompose_1q(self._matrix)
            q = self.wires[0]
            gates: list[tuple[object, ...]] = []
            if abs(lam) > 1e-14:
                gates.append(("rz", q, lam))
            if abs(theta) > 1e-14:
                gates.append(("ry", q, theta))
            if abs(phi) > 1e-14:
                gates.append(("rz", q, phi))
            return gates
        raise NotImplementedError(
            f"Direct IR lowering of general {self.num_wires}-qubit QubitUnitary is not implemented; "
            f"synthesize into 1Q/2Q gates first."
        )


# ---------------------------------------------------------------------------
# 4 Quantum Memory & Two-Copy Operations
# ---------------------------------------------------------------------------


class TwoCopyPrepare(Operation):
    """Prepare two identical independent copies ``rho (x) rho`` on disjoint registers ``wires_a`` and ``wires_b``."""

    def __init__(
        self,
        prep_ops: Sequence[Operation],
        wires_a: int | Sequence[int],
        wires_b: int | Sequence[int],
        *,
        record: bool = True,
    ) -> None:
        wa = _normalize_wires(wires_a)
        wb = _normalize_wires(wires_b)
        if len(wa) != len(wb):
            raise ValueError("wires_a and wires_b must have equal length")
        if set(wa) & set(wb):
            raise ValueError(f"wires_a={wa} and wires_b={wb} must be disjoint")
        ops_list = list(prep_ops)
        for op in ops_list:
            remove_op(op)
        self.prep_ops: tuple[Operation, ...] = tuple(ops_list)
        self.wires_a: tuple[int, ...] = wa
        self.wires_b: tuple[int, ...] = wb
        cliff = all(op.is_clifford for op in self.prep_ops)
        super().__init__("TwoCopyPrepare", wa + wb, (), is_clifford=cliff, record=record)

    def decomposition(self) -> list[Operation]:
        k = len(self.wires_a)
        map_a = {i: self.wires_a[i] for i in range(k)}
        map_b = {i: self.wires_b[i] for i in range(k)}
        out: list[Operation] = []
        with pause_recording():
            for op in self.prep_ops:
                out.append(op.map_wires(map_a, record=False))
            for op in self.prep_ops:
                out.append(op.map_wires(map_b, record=False))
        return out

    def matrix(self) -> np.ndarray:
        k = len(self.wires_a)
        dim = 2**k
        u = np.eye(dim, dtype=np.complex128).reshape((2,) * (2 * k))
        for op in self.prep_ops:
            m = op.matrix().reshape((2,) * (2 * op.num_wires))
            axes_in = list(range(op.num_wires, 2 * op.num_wires))
            contracted = np.tensordot(m, u, axes=(axes_in, list(op.wires)))
            u = np.moveaxis(contracted, list(range(op.num_wires)), list(op.wires))
        u_mat = u.reshape(dim, dim)
        return np.kron(u_mat, u_mat)

    def adjoint(self) -> Operation:
        with pause_recording():
            inv_ops = [op.adjoint() for op in reversed(self.prep_ops)]
        return TwoCopyPrepare(inv_ops, self.wires_a, self.wires_b, record=False)

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        _ = params
        half = len(wires) // 2
        return TwoCopyPrepare(self.prep_ops, wires[:half], wires[half:], record=record)


class DestructiveBellMap(Operation):
    """Destructive Bell-basis readout map: applies ``CNOT(a, b); Hadamard(a)`` per pair (0 magic cuts!)."""

    def __init__(
        self,
        wires_a: int | Sequence[int],
        wires_b: int | Sequence[int],
        *,
        record: bool = True,
    ) -> None:
        wa = _normalize_wires(wires_a)
        wb = _normalize_wires(wires_b)
        if len(wa) != len(wb):
            raise ValueError("wires_a and wires_b must have equal length")
        if set(wa) & set(wb):
            raise ValueError(f"wires_a={wa} and wires_b={wb} must be disjoint")
        self.wires_a: tuple[int, ...] = wa
        self.wires_b: tuple[int, ...] = wb
        super().__init__("DestructiveBellMap", wa + wb, (), is_clifford=True, record=record)

    def decomposition(self) -> list[Operation]:
        out: list[Operation] = []
        with pause_recording():
            for a, b in zip(self.wires_a, self.wires_b):
                out.append(CNOT([a, b], record=False))
                out.append(Hadamard(a, record=False))
        return out

    def matrix(self) -> np.ndarray:
        k = len(self.wires_a)
        n = 2 * k
        dim = 2**n
        tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * (2 * n))
        cx = CNOT([0, 1], record=False).matrix().reshape(2, 2, 2, 2)
        h = Hadamard(0, record=False).matrix()
        for j in range(k):
            a_pos, b_pos = j, k + j
            tensor = np.moveaxis(np.tensordot(cx, tensor, axes=([2, 3], [a_pos, b_pos])), (0, 1), (a_pos, b_pos))
            tensor = np.moveaxis(np.tensordot(h, tensor, axes=([1], [a_pos])), 0, a_pos)
        return tensor.reshape(dim, dim)

    def adjoint(self) -> Operation:
        return AdjointOperation(self, record=False)

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        _ = params
        half = len(wires) // 2
        return DestructiveBellMap(wires[:half], wires[half:], record=record)


class MemoryReset(Operation):
    """Non-unitary CPTP reset channel projecting target wire(s) back to ``|0><0|``."""

    def __init__(self, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires)
        super().__init__("MemoryReset", w, (), is_channel=True, is_clifford=False, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        k0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        k1 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
        ops = [k0, k1]
        for _ in range(self.num_wires - 1):
            ops = [np.kron(a, b) for a in ops for b in (k0, k1)]
        return ops

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        raise ValueError("MemoryReset is a non-unitary reset channel and cannot be lowered to unitary OpenQASM IR")


class MidCircuitMeasure(Operation):
    """Non-unitary projective computational-basis mid-circuit measurement (with optional reset)."""

    def __init__(
        self,
        wires: int | Sequence[int],
        *,
        reset: bool = False,
        record: bool = True,
    ) -> None:
        w = _normalize_wires(wires)
        self.reset: bool = bool(reset)
        super().__init__("MidCircuitMeasure", w, (), is_channel=True, is_clifford=False, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        if self.reset:
            k0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
            k1 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
        else:
            k0 = _PROJ0.copy()
            k1 = _PROJ1.copy()
        ops = [k0, k1]
        for _ in range(self.num_wires - 1):
            ops = [np.kron(a, b) for a in ops for b in (k0, k1)]
        return ops

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        _ = params
        return MidCircuitMeasure(wires, reset=self.reset, record=record)

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        raise ValueError("MidCircuitMeasure is a non-unitary channel and cannot be lowered to unitary OpenQASM IR")


# ---------------------------------------------------------------------------
# 6 Noise & Open-System CPTP Kraus Channels
# ---------------------------------------------------------------------------


class DepolarizingChannel(Operation):
    """Single-qubit depolarizing channel ``(1-p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)``."""

    def __init__(self, p: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        p_val = _param_to_float(p)
        if not (0.0 <= p_val <= 1.0):
            raise ValueError(f"Depolarizing probability p must lie in [0, 1], got {p_val}")
        super().__init__("DepolarizingChannel", w, (p,), is_channel=True, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        p = _param_to_float(self.params[0])
        s0 = math.sqrt(max(0.0, 1.0 - p))
        s1 = math.sqrt(max(0.0, p / 3.0))
        return [s0 * _I2, s1 * _X2, s1 * _Y2, s1 * _Z2]


class AmplitudeDamping(Operation):
    """Single-qubit amplitude damping (T1 decay) channel with decay probability ``gamma``."""

    def __init__(self, gamma: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        g_val = _param_to_float(gamma)
        if not (0.0 <= g_val <= 1.0):
            raise ValueError(f"AmplitudeDamping gamma must lie in [0, 1], got {g_val}")
        super().__init__("AmplitudeDamping", w, (gamma,), is_channel=True, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        g = _param_to_float(self.params[0])
        k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - g))]], dtype=np.complex128)
        k1 = np.array([[0.0, math.sqrt(max(0.0, g))], [0.0, 0.0]], dtype=np.complex128)
        return [k0, k1]


class PhaseDamping(Operation):
    """Single-qubit phase damping (pure dephasing) channel with parameter ``gamma``."""

    def __init__(self, gamma: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        g_val = _param_to_float(gamma)
        if not (0.0 <= g_val <= 1.0):
            raise ValueError(f"PhaseDamping gamma must lie in [0, 1], got {g_val}")
        super().__init__("PhaseDamping", w, (gamma,), is_channel=True, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        g = _param_to_float(self.params[0])
        k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - g))]], dtype=np.complex128)
        k1 = np.array([[0.0, 0.0], [0.0, math.sqrt(max(0.0, g))]], dtype=np.complex128)
        return [k0, k1]


class BitFlip(Operation):
    """Single-qubit bit-flip channel ``(1-p) rho + p X rho X``."""

    def __init__(self, p: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        p_val = _param_to_float(p)
        if not (0.0 <= p_val <= 1.0):
            raise ValueError(f"BitFlip probability p must lie in [0, 1], got {p_val}")
        super().__init__("BitFlip", w, (p,), is_channel=True, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        p = _param_to_float(self.params[0])
        return [math.sqrt(max(0.0, 1.0 - p)) * _I2, math.sqrt(max(0.0, p)) * _X2]


class PhaseFlip(Operation):
    """Single-qubit phase-flip channel ``(1-p) rho + p Z rho Z``."""

    def __init__(self, p: Any, wires: int | Sequence[int], *, record: bool = True) -> None:
        w = _normalize_wires(wires, expected=1)
        p_val = _param_to_float(p)
        if not (0.0 <= p_val <= 1.0):
            raise ValueError(f"PhaseFlip probability p must lie in [0, 1], got {p_val}")
        super().__init__("PhaseFlip", w, (p,), is_channel=True, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        p = _param_to_float(self.params[0])
        return [math.sqrt(max(0.0, 1.0 - p)) * _I2, math.sqrt(max(0.0, p)) * _Z2]


class ThermalRelaxation(Operation):
    """Exact single-qubit T1/T2 thermal relaxation channel (handles both ``T2 <= T1`` and ``T1 < T2 <= 2*T1``)."""

    def __init__(
        self,
        t1: Any,
        t2: Any,
        time: Any,
        wires: int | Sequence[int],
        *,
        excited_state_population: float = 0.0,
        record: bool = True,
    ) -> None:
        w = _normalize_wires(wires, expected=1)
        t1_f, t2_f, tg_f = _param_to_float(t1), _param_to_float(t2), _param_to_float(time)
        pe = float(excited_state_population)
        if t1_f <= 0.0 or t2_f <= 0.0:
            raise ValueError(f"t1 and t2 must be strictly positive, got t1={t1_f}, t2={t2_f}")
        if t2_f > 2.0 * t1_f + 1e-12:
            raise ValueError(f"Physical thermal relaxation requires t2 <= 2*t1, got t1={t1_f}, t2={t2_f}")
        if tg_f < 0.0:
            raise ValueError(f"Gate time must be non-negative, got {tg_f}")
        if not (0.0 <= pe <= 1.0):
            raise ValueError(f"excited_state_population must lie in [0, 1], got {pe}")
        self.excited_state_population = pe
        super().__init__("ThermalRelaxation", w, (t1, t2, time), is_channel=True, record=record)

    def kraus_ops(self) -> list[np.ndarray]:
        t1, t2, tg = self.float_params()
        pe = self.excited_state_population
        p0 = 1.0 - pe
        p1 = pe
        e1 = math.exp(-tg / t1)
        e2 = math.exp(-tg / t2)
        p_reset = 1.0 - e1

        if t2 <= t1 + 1e-15:
            p_z = max(0.0, 0.5 * (e1 - e2))
            p_id = max(0.0, 1.0 - p_reset - p_z)
            ops: list[np.ndarray] = []
            if p_id > 1e-16:
                ops.append(math.sqrt(p_id) * _I2)
            if p_z > 1e-16:
                ops.append(math.sqrt(p_z) * _Z2)
            if p_reset * p0 > 1e-16:
                s = math.sqrt(p_reset * p0)
                ops.append(s * np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128))
                ops.append(s * np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128))
            if p_reset * p1 > 1e-16:
                s = math.sqrt(p_reset * p1)
                ops.append(s * np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128))
                ops.append(s * np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128))
            return ops or [_I2.copy()]

        # Exact Choi eigendecomposition for T1 < T2 <= 2*T1
        choi = np.array(
            [
                [1.0 - p_reset * p1, 0.0, 0.0, e2],
                [0.0, p_reset * p1, 0.0, 0.0],
                [0.0, 0.0, p_reset * p0, 0.0],
                [e2, 0.0, 0.0, 1.0 - p_reset * p0],
            ],
            dtype=np.complex128,
        )
        eigvals, eigvecs = np.linalg.eigh(choi)
        ops = []
        for lam, vec in zip(eigvals, eigvecs.T):
            if lam > 1e-15:
                ops.append(math.sqrt(float(lam)) * vec.reshape((2, 2), order="F"))
        return ops or [_I2.copy()]

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        return ThermalRelaxation(
            params[0],
            params[1],
            params[2],
            wires=wires,
            excited_state_population=self.excited_state_population,
            record=record,
        )


# ---------------------------------------------------------------------------
# Operator Modifiers: adjoint(op) & ctrl(op, control_wire)
# ---------------------------------------------------------------------------


class AdjointOperation(Operation):
    """Exact unitary adjoint ``U^dagger`` wrapper for an arbitrary unitary ``Operation``."""

    def __init__(self, base: Operation, *, record: bool = True) -> None:
        if base.is_channel:
            raise ValueError(f"Cannot take unitary adjoint of non-unitary channel {base.name!r}")
        remove_op(base)
        self.base: Operation = base
        super().__init__(
            f"Adjoint({base.name})",
            base.wires,
            base.params,
            is_channel=False,
            is_clifford=base.is_clifford,
            record=record,
        )

    def matrix(self) -> np.ndarray:
        return self.base.matrix().conj().T

    def adjoint(self) -> Operation:
        return self.base.copy_with_params(self.params, record=False)

    def generator(self) -> tuple[np.ndarray, float] | None:
        gen = self.base.generator()
        if gen is None:
            return None
        return (gen[0].copy(), -float(gen[1]))

    def decomposition(self) -> list[Operation] | None:
        base_decomp = self.base.decomposition()
        if base_decomp is None:
            return None
        with pause_recording():
            return [sub.adjoint() for sub in reversed(base_decomp)]

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        base_gates = self.base.to_ir_gates()
        inv: list[tuple[object, ...]] = []
        for g in reversed(base_gates):
            name = str(g[0])
            if name in ("id", "x", "y", "z", "h", "cx", "cz", "cy", "swap", "ccx", "cswap"):
                inv.append(g)
            elif name == "s":
                inv.append(("sdg", g[1]))
            elif name == "sdg":
                inv.append(("s", g[1]))
            elif name == "t":
                inv.append(("tdg", g[1]))
            elif name == "tdg":
                inv.append(("t", g[1]))
            elif name in ("rx", "ry", "rz", "p", "u1"):
                inv.append((name, g[1], -float(g[2])))  # type: ignore[arg-type]
            elif name in ("u", "u3"):
                inv.append(("u3", g[1], -float(g[2]), -float(g[4]), -float(g[3])))  # type: ignore[arg-type]
            else:
                raise ValueError(f"Cannot invert IR gate {g!r}")
        return inv

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        new_base = self.base._rebuild(params, wires, record=False)
        return AdjointOperation(new_base, record=record)


class ControlledOperation(Operation):
    """Exact controlled unitary wrapper ``C^{|control_wires|}(base)``."""

    def __init__(
        self,
        base: Operation,
        control_wires: int | Sequence[int],
        *,
        control_values: Sequence[int] | None = None,
        record: bool = True,
    ) -> None:
        if base.is_channel:
            raise ValueError(f"Cannot control non-unitary channel {base.name!r}")
        remove_op(base)
        ctrls = _normalize_wires(control_wires)
        if set(ctrls) & set(base.wires):
            raise ValueError(f"control_wires {ctrls} overlap target wires {base.wires}")
        if control_values is None:
            cvals = (1,) * len(ctrls)
        else:
            cvals = tuple(int(v) for v in control_values)
            if len(cvals) != len(ctrls) or any(v not in (0, 1) for v in cvals):
                raise ValueError("control_values must match control_wires length with entries in {0, 1}")
        self.base: Operation = base
        self.control_wires: tuple[int, ...] = ctrls
        self.control_values: tuple[int, ...] = cvals
        super().__init__(
            f"C({base.name})",
            ctrls + base.wires,
            base.params,
            is_channel=False,
            is_clifford=False,
            record=record,
        )

    def matrix(self) -> np.ndarray:
        k = len(self.control_wires)
        m_dim = 2 ** self.base.num_wires
        c_dim = 2**k
        full_dim = c_dim * m_dim
        out = np.eye(full_dim, dtype=np.complex128)
        ctrl_idx = 0
        for bit in self.control_values:
            ctrl_idx = (ctrl_idx << 1) | bit
        start = ctrl_idx * m_dim
        out[start : start + m_dim, start : start + m_dim] = self.base.matrix()
        return out

    def adjoint(self) -> Operation:
        with pause_recording():
            inv_base = self.base.adjoint()
        return ControlledOperation(
            inv_base,
            self.control_wires,
            control_values=self.control_values,
            record=False,
        )

    def generator(self) -> tuple[np.ndarray, float] | None:
        gen = self.base.generator()
        if gen is None:
            return None
        g_mat, s = gen
        k = len(self.control_wires)
        c_dim = 2**k
        proj = np.zeros((c_dim, c_dim), dtype=np.complex128)
        ctrl_idx = 0
        for bit in self.control_values:
            ctrl_idx = (ctrl_idx << 1) | bit
        proj[ctrl_idx, ctrl_idx] = 1.0
        return (np.kron(proj, g_mat), float(s))

    def to_ir_gates(self) -> list[tuple[object, ...]]:
        prefix: list[tuple[object, ...]] = []
        suffix: list[tuple[object, ...]] = []
        for cw, cv in zip(self.control_wires, self.control_values):
            if cv == 0:
                prefix.append(("x", cw))
                suffix.append(("x", cw))
        if len(self.control_wires) == 1:
            c = self.control_wires[0]
            if isinstance(self.base, PauliX):
                return prefix + [("cx", c, self.base.wires[0])] + suffix
            if isinstance(self.base, PauliZ):
                return prefix + [("cz", c, self.base.wires[0])] + suffix
            if isinstance(self.base, PauliY):
                return prefix + CY([c, self.base.wires[0]], record=False).to_ir_gates() + suffix
            if isinstance(self.base, RX):
                return prefix + CRX(self.base.params[0], [c, self.base.wires[0]], record=False).to_ir_gates() + suffix
            if isinstance(self.base, RY):
                return prefix + CRY(self.base.params[0], [c, self.base.wires[0]], record=False).to_ir_gates() + suffix
            if isinstance(self.base, RZ):
                return prefix + CRZ(self.base.params[0], [c, self.base.wires[0]], record=False).to_ir_gates() + suffix
            if isinstance(self.base, PhaseShift):
                return prefix + CPhase(self.base.params[0], [c, self.base.wires[0]], record=False).to_ir_gates() + suffix
            if isinstance(self.base, SWAP):
                return prefix + [("cswap", c, self.base.wires[0], self.base.wires[1])] + suffix
            if isinstance(self.base, CNOT):
                return prefix + [("ccx", c, self.base.wires[0], self.base.wires[1])] + suffix
            if self.base.num_wires == 1:
                alpha, phi, theta, lam = _zyz_decompose_1q(self.base.matrix())
                t = self.base.wires[0]
                # Barenco Lemma 4.3: U = e^{i alpha} A X B X C with ABC = I
                # A = RZ(phi) RY(theta/2), B = RY(-theta/2) RZ(-(phi+lam)/2), C = RZ((lam-phi)/2)
                gates: list[tuple[object, ...]] = []
                if abs(alpha) > 1e-14:
                    gates.append(("rz", c, alpha))
                if abs(lam - phi) > 1e-14:
                    gates.append(("rz", t, 0.5 * (lam - phi)))
                gates.append(("cx", c, t))
                if abs(phi + lam) > 1e-14:
                    gates.append(("rz", t, -0.5 * (phi + lam)))
                if abs(theta) > 1e-14:
                    gates.append(("ry", t, -0.5 * theta))
                gates.append(("cx", c, t))
                if abs(theta) > 1e-14:
                    gates.append(("ry", t, 0.5 * theta))
                if abs(phi) > 1e-14:
                    gates.append(("rz", t, phi))
                return prefix + gates + suffix
        if isinstance(self.base, PauliX):
            return (
                prefix
                + MultiControlledX(self.control_wires, self.base.wires[0], record=False).to_ir_gates()
                + suffix
            )
        raise NotImplementedError(
            f"IR lowering not implemented for multi-controlled {self.base.name!r} with {len(self.control_wires)} controls"
        )

    def _rebuild(
        self,
        params: tuple[Any, ...],
        wires: tuple[int, ...],
        *,
        record: bool = False,
    ) -> Operation:
        k = len(self.control_wires)
        new_ctrls = wires[:k]
        new_base = self.base._rebuild(params, wires[k:], record=False)
        return ControlledOperation(
            new_base,
            new_ctrls,
            control_values=self.control_values,
            record=record,
        )


def adjoint(op: Operation) -> Operation:
    """Return the exact adjoint ``op^dagger`` and queue it on the active tape if recording."""
    remove_op(op)
    inv = op.adjoint()
    record_op(inv)
    return inv


def ctrl(
    op: Operation,
    control_wire: int | Sequence[int],
    *,
    control_values: Sequence[int] | None = None,
) -> ControlledOperation:
    """Return a controlled version of ``op`` and queue it on the active tape if recording."""
    return ControlledOperation(op, control_wire, control_values=control_values, record=True)


__all__ = [
    "AdjointOperation",
    "AmplitudeDamping",
    "BitFlip",
    "CCX",
    "CNOT",
    "CPhase",
    "CRX",
    "CRY",
    "CRZ",
    "CSWAP",
    "CX",
    "CY",
    "CZ",
    "ControlledOperation",
    "DepolarizingChannel",
    "DestructiveBellMap",
    "ECR",
    "GlobalPhase",
    "H",
    "Hadamard",
    "I",
    "ISWAP",
    "Identity",
    "IsingXX",
    "IsingYY",
    "IsingZZ",
    "MemoryReset",
    "MidCircuitMeasure",
    "MultiControlledX",
    "Operation",
    "PauliX",
    "PauliY",
    "PauliZ",
    "PhaseDamping",
    "PhaseFlip",
    "PhaseShift",
    "QubitUnitary",
    "RX",
    "RY",
    "RZ",
    "Rot",
    "S",
    "SWAP",
    "SX",
    "SXdg",
    "Sdg",
    "T",
    "Tdg",
    "ThermalRelaxation",
    "Toffoli",
    "TwoCopyPrepare",
    "U3",
    "X",
    "Y",
    "Z",
    "active_tape",
    "adjoint",
    "ctrl",
    "pause_recording",
    "pop_tape",
    "push_tape",
    "record_op",
    "remove_op",
]
