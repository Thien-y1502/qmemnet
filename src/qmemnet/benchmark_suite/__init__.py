"""QMemNet v3.1.0 Standardized Scientific Benchmark Suite: 6-baseline harness, statistics & cost accounting."""

from .cost_accounting import (
    CostAccountant,
    SixTermCostRecord,
    compute_six_term_cost,
)
from .harness import (
    STANDARD_BASELINE_ROLES,
    BaselineEntry,
    SplitLeakageError,
    SplitLeakageGuard,
    StandardizedBenchmarkSuite,
)
from .statistics import (
    PairedComparisonResult,
    WilsonInterval,
    cumulative_running_convergence,
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    paired_statistical_comparison,
    wilson_confidence_interval,
)

__all__ = [
    "BaselineEntry",
    "CostAccountant",
    "PairedComparisonResult",
    "STANDARD_BASELINE_ROLES",
    "SixTermCostRecord",
    "SplitLeakageError",
    "SplitLeakageGuard",
    "StandardizedBenchmarkSuite",
    "WilsonInterval",
    "compute_six_term_cost",
    "cumulative_running_convergence",
    "holm_bonferroni_adjust",
    "paired_bootstrap_ci",
    "paired_statistical_comparison",
    "wilson_confidence_interval",
]
