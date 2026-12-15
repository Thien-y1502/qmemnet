"""QMemNet v2.0 Execution Backends: statevector, mixed, Clifford tableau (336Q+), Ojanvu, and Qiskit."""

from .base import DeviceRegistry, QuantumDevice, device, list_devices, register_device
from .clifford import CliffordTableau, CliffordTableauDevice
from .mixed import MixedStateDevice, apply_kraus_to_density
from .ojanvu_device import OjanvuDevice, OjanvuReplayDevice
from .qiskit_device import QiskitBackendDevice
from .statevector import (
    StatevectorDevice,
    apply_matrix_to_state,
    apply_observable_to_state,
    apply_op_to_state,
)

# Register all built-in devices
register_device("default.statevector", StatevectorDevice)
register_device("default.qubit", StatevectorDevice)
register_device("default.mixed", MixedStateDevice)
register_device("default.clifford", CliffordTableauDevice)
register_device("ojanvu.planck2", OjanvuDevice)
register_device("ojanvu.replay", OjanvuReplayDevice)
register_device("qiskit.backend", QiskitBackendDevice)

__all__ = [
    "CliffordTableau",
    "CliffordTableauDevice",
    "DeviceRegistry",
    "MixedStateDevice",
    "OjanvuDevice",
    "OjanvuReplayDevice",
    "QiskitBackendDevice",
    "QuantumDevice",
    "StatevectorDevice",
    "apply_kraus_to_density",
    "apply_matrix_to_state",
    "apply_observable_to_state",
    "apply_op_to_state",
    "device",
    "list_devices",
    "register_device",
]
