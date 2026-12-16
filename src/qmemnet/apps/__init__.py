"""QMemNet v3.0 Cross-Domain Quantum Application Verticals (6 Research-Grade Domains)."""

from .bio_vision_nlp import (
    MedicalImageQCNN,
    MolecularGraphClassifier,
    QuantumLoRAFineTuner,
)
from .chemistry import (
    BravyiKitaevMapper,
    JordanWignerMapper,
    LatticeProteinFolderQUBO,
    MolecularVQESolver,
    fock_space_hamiltonian_matrix,
    molecular_hamiltonian,
)
from .cyber import (
    CyberCryptoBenchmark,
    QuantumEntropySpectralEncoder,
    QuantumGraphMotifSelector,
    QuantumZeroDayDetector,
)
from .finance import (
    PortfolioQUBOSolver,
    QuantumOptionPricer,
    QuantumVaREstimator,
    black_scholes_price,
)
from .optimization import (
    GraphColoringSolver,
    JobShopScheduler,
    MaxCutSolver,
    TSPSolver,
)
from .physics import (
    QuantumMetrologyProbe,
    QuantumPDESolver,
    QuantumPhaseRecognizer,
    SpinChainHamiltonian,
    spin_chain_hamiltonian,
)

__all__ = [
    "BravyiKitaevMapper",
    "CyberCryptoBenchmark",
    "GraphColoringSolver",
    "JobShopScheduler",
    "JordanWignerMapper",
    "LatticeProteinFolderQUBO",
    "MaxCutSolver",
    "MedicalImageQCNN",
    "MolecularGraphClassifier",
    "MolecularVQESolver",
    "PortfolioQUBOSolver",
    "QuantumEntropySpectralEncoder",
    "QuantumGraphMotifSelector",
    "QuantumLoRAFineTuner",
    "QuantumMetrologyProbe",
    "QuantumOptionPricer",
    "QuantumPDESolver",
    "QuantumPhaseRecognizer",
    "QuantumVaREstimator",
    "QuantumZeroDayDetector",
    "SpinChainHamiltonian",
    "TSPSolver",
    "black_scholes_price",
    "fock_space_hamiltonian_matrix",
    "molecular_hamiltonian",
    "spin_chain_hamiltonian",
]
