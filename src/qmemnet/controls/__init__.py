"""Matched-resource scientific controls for QMemNet."""

from .baselines import (
    ClassicalRecordProductControl,
    ClassicalShadowControl,
    CubicDegreeAuditResult,
    CubicDegreeNegativeControl,
    EntanglementBreakingControl,
)
from .dequantized import DequantizedClassicalSurrogate

__all__ = [
    "ClassicalRecordProductControl",
    "ClassicalShadowControl",
    "CubicDegreeAuditResult",
    "CubicDegreeNegativeControl",
    "DequantizedClassicalSurrogate",
    "EntanglementBreakingControl",
]
