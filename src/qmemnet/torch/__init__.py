"""QMemNet v2.0 PyTorch Quantum Deep Learning Zoo (15 nn.Modules) and 5 Specialized QDL Losses."""

from .attention import QuantumAttention, QuantumTransformerBlock
from .core_layers import (
    OpticalLinearReadout,
    QuantumBilinearLayer,
    QuantumLinear,
    QuantumResidualBlock,
)
from .graph_and_adapters import QuantumGraphConv, QuantumLoRA
from .layer import TorchLayer
from .losses import (
    FidelityLoss,
    KernelAlignmentLoss,
    MemoryDisturbanceLoss,
    PhysicsInformedPDELoss,
    SwapOverlapLoss,
)
from .sequence import QuantumGRU, QuantumLSTM, QuantumMemoryCell
from .vision import QuantumAutoencoder, QuantumConv1D, QuantumConv2D

__all__ = [
    "FidelityLoss",
    "KernelAlignmentLoss",
    "MemoryDisturbanceLoss",
    "OpticalLinearReadout",
    "PhysicsInformedPDELoss",
    "QuantumAttention",
    "QuantumAutoencoder",
    "QuantumBilinearLayer",
    "QuantumConv1D",
    "QuantumConv2D",
    "QuantumGRU",
    "QuantumGraphConv",
    "QuantumLSTM",
    "QuantumLinear",
    "QuantumLoRA",
    "QuantumMemoryCell",
    "QuantumResidualBlock",
    "QuantumTransformerBlock",
    "SwapOverlapLoss",
    "TorchLayer",
]
