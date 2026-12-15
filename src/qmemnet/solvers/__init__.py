"""Optical QUBO feature selection and iterative linear refinement solvers."""

from .optical_solvers import (
    OpticalIterativeRefinementSolver,
    OpticalLinearRefinementResult,
    OpticalQUBOSelector,
    QUBOSelectionResult,
)

OpticalIterativeRefinementResult = OpticalLinearRefinementResult

__all__ = [
    "OpticalIterativeRefinementResult",
    "OpticalIterativeRefinementSolver",
    "OpticalLinearRefinementResult",
    "OpticalQUBOSelector",
    "QUBOSelectionResult",
]
