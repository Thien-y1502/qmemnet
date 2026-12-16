"""QMemNet v3.0 Execution Backends: statevector, mixed, Clifford tableau (336Q+), 64Q MPS, Ojanvu, Qiskit, and Multi-Vendor Interop."""

from .base import DeviceRegistry, QuantumDevice, device, list_devices, register_device
from .clifford import CliffordTableau, CliffordTableauDevice
from .interop import (
    AzureQuantumDeviceAdapter,
    BraketDeviceAdapter,
    PennyLaneDeviceAdapter,
    TranslatedPennyLaneCircuit,
    openqasm3_to_tape,
    safe_eval_qasm3_angle,
    tape_to_openqasm3,
)
from .mixed import MixedStateDevice, apply_kraus_to_density
from .mps import MPSDevice, MPSState
from .ojanvu_device import OjanvuDevice, OjanvuReplayDevice
from .qiskit_device import QiskitBackendDevice
from .statevector import (
    StatevectorDevice,
    apply_matrix_to_state,
    apply_observable_to_state,
    apply_op_to_state,
)

# Register all built-in devices (preserving all v2.0 registrations + v3.0 additions)
register_device("default.statevector", StatevectorDevice)
register_device("default.qubit", StatevectorDevice)
register_device("default.mixed", MixedStateDevice)
register_device("default.clifford", CliffordTableauDevice)
register_device("default.mps", MPSDevice)
register_device("ojanvu.planck2", OjanvuDevice)
register_device("ojanvu.replay", OjanvuReplayDevice)
register_device("qiskit.backend", QiskitBackendDevice)
register_device("pennylane.device", PennyLaneDeviceAdapter)
register_device("braket.device", BraketDeviceAdapter)
register_device("azure.device", AzureQuantumDeviceAdapter)

__all__ = [
    "AzureQuantumDeviceAdapter",
    "BraketDeviceAdapter",
    "CliffordTableau",
    "CliffordTableauDevice",
    "DeviceRegistry",
    "MPSDevice",
    "MPSState",
    "MixedStateDevice",
    "OjanvuDevice",
    "OjanvuReplayDevice",
    "PennyLaneDeviceAdapter",
    "QiskitBackendDevice",
    "QuantumDevice",
    "StatevectorDevice",
    "TranslatedPennyLaneCircuit",
    "apply_kraus_to_density",
    "apply_matrix_to_state",
    "apply_observable_to_state",
    "apply_op_to_state",
    "device",
    "list_devices",
    "openqasm3_to_tape",
    "register_device",
    "safe_eval_qasm3_angle",
    "tape_to_openqasm3",
]
