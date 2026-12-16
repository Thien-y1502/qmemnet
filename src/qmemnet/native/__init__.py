"""QMemNet v3.0 Native Quantum-to-Quantum Deep Learning Core (0 nn.Linear weights, 100% PyTorch-optional)."""

from .containers import (
    NativeQuantumLayer,
    QuantumChannelSequential,
    QuantumCircuitSequential,
)
from .dqnn import (
    DissipativeQNN,
    DissipativeQNNLayer,
)
from .frontier import (
    QuantumEquivariantLayer,
    QuantumReservoirComputer,
    TensorNetworkNativeLayer,
)
from .generative import (
    PureQuantumStateAutoencoder,
    QuantumBoltzmannMachine,
    QuantumBornMachine,
    QuantumDiffusionModel,
)
from .losses import (
    BuresDistanceLoss,
    MMDLoss,
    PureStateFidelityLoss,
    QuantumRelativeEntropyLoss,
    TraceDistanceLoss,
)
from .memory_stack import (
    PureQuantumMemoryStack,
    PureQuantumSwapAttention,
)
from .qcnn import (
    NativeQCNN,
    QuantumConvLayer,
    QuantumPoolLayer,
)
from .state_tensor import (
    QuantumStateTensor,
    coerce_state_tensor,
)
from .trainer import (
    LowShotPreflightReport,
    NativeQuantumTrainer,
    preflight_low_shot_audit,
)

__all__ = [
    "BuresDistanceLoss",
    "DissipativeQNN",
    "DissipativeQNNLayer",
    "LowShotPreflightReport",
    "MMDLoss",
    "NativeQCNN",
    "NativeQuantumLayer",
    "NativeQuantumTrainer",
    "PureQuantumMemoryStack",
    "PureQuantumStateAutoencoder",
    "PureQuantumSwapAttention",
    "PureStateFidelityLoss",
    "QuantumBoltzmannMachine",
    "QuantumBornMachine",
    "QuantumChannelSequential",
    "QuantumCircuitSequential",
    "QuantumConvLayer",
    "QuantumDiffusionModel",
    "QuantumEquivariantLayer",
    "QuantumPoolLayer",
    "QuantumRelativeEntropyLoss",
    "QuantumReservoirComputer",
    "QuantumStateTensor",
    "TensorNetworkNativeLayer",
    "TraceDistanceLoss",
    "coerce_state_tensor",
    "preflight_low_shot_audit",
]
