"""Abstract QuantumDevice interface and pluggable DeviceRegistry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from ..qnode import CircuitTape


class QuantumDevice(ABC):
    """Base interface for all QMemNet v2.0 execution backends (simulators and QPUs)."""

    name: str = "base.device"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = None,
        seed: int | None = None,
    ) -> None:
        w = int(wires)
        if w < 1:
            raise ValueError(f"wires must be >= 1, got {wires}")
        if shots is not None and int(shots) < 1:
            raise ValueError(f"shots must be >= 1 or None, got {shots}")
        self.wires: int = w
        self.shots: int | None = None if shots is None else int(shots)
        self.seed: int | None = seed
        self.last_receipt: dict[str, Any] | None = None

    @abstractmethod
    def execute(self, tape: CircuitTape) -> Any:
        """Execute a single ``CircuitTape`` and return its measurement result(s)."""

    def batch_execute(self, tapes: Sequence[CircuitTape]) -> list[Any]:
        """Execute a sequence of ``CircuitTape`` instances (overridden by QPU multiplexers)."""
        return [self.execute(t) for t in tapes]

    @staticmethod
    def _unwrap_results(tape: CircuitTape, values: list[Any]) -> Any:
        if len(values) == 1 and bool(getattr(tape, "_single_return", True)):
            return values[0]
        return values

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, wires={self.wires}, shots={self.shots})"


class DeviceRegistry:
    """Thread-safe registry mapping device names (e.g. ``'default.statevector'``) to device classes."""

    def __init__(self) -> None:
        self._devices: dict[str, type[QuantumDevice]] = {}

    def register(self, name: str, cls: type[QuantumDevice]) -> None:
        key = str(name).strip().lower()
        if not key:
            raise ValueError("Device name must be non-empty")
        self._devices[key] = cls

    def list_devices(self) -> list[str]:
        return sorted(self._devices.keys())

    def create(
        self,
        name: str,
        *,
        wires: int = 4,
        shots: int | None = None,
        **kwargs: Any,
    ) -> QuantumDevice:
        key = str(name).strip().lower()
        if key not in self._devices:
            raise KeyError(
                f"Unknown device {name!r}. Registered devices: {self.list_devices()}"
            )
        cls = self._devices[key]
        return cls(wires=wires, shots=shots, **kwargs)


_GLOBAL_REGISTRY = DeviceRegistry()


def register_device(name: str, cls: type[QuantumDevice]) -> None:
    """Register a ``QuantumDevice`` subclass under ``name``."""
    _GLOBAL_REGISTRY.register(name, cls)


def list_devices() -> list[str]:
    """Return sorted names of all registered QMemNet devices."""
    return _GLOBAL_REGISTRY.list_devices()


def device(
    name: str,
    *,
    wires: int = 4,
    shots: int | None = None,
    **kwargs: Any,
) -> QuantumDevice:
    """Instantiate a registered QMemNet device by name (e.g. ``'default.statevector'``, ``'ojanvu.replay'``)."""
    return _GLOBAL_REGISTRY.create(name, wires=wires, shots=shots, **kwargs)


__all__ = [
    "DeviceRegistry",
    "QuantumDevice",
    "device",
    "list_devices",
    "register_device",
]
