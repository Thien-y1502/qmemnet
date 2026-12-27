"""Statistical inference engine for paired quantum/classical benchmark evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats


def _validate_1d_finite(
    values: Sequence[float] | np.ndarray,
    name: str,
    *,
    min_len: int = 1,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence/array, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValueError(f"{name} requires at least {min_len} observations, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return arr


@dataclass(frozen=True)
class WilsonInterval:
    """Exact Wilson binomial score confidence interval."""

    estimate: float
    low: float
    high: float
    n: int
    alpha: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedComparisonResult:
    """Complete paired statistical comparison between method A (proposed) and method B (baseline)."""

    comparison: str
    name_a: str
    name_b: str
    role_b: str
    metric: str
    orientation: str
    n_paired_units: int
    mean_a: float
    sd_a: float
    mean_b: float
    sd_b: float
    mean_diff_a_minus_b: float
    median_diff_a_minus_b: float
    ci_95_low: float
    ci_95_high: float
    bootstrap_resamples: int
    wilcoxon_stat: float
    wilcoxon_p_raw: float
    wilcoxon_note: str
    paired_t_stat: float | None
    paired_t_p_raw: float | None
    cohens_dz: float | None
    hedges_gz: float | None
    improvement_ratio_b_over_a: float | None
    favored_by_95ci: str
    holm_bonferroni_p_adj: float | None = None
    significant_holm: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def wilson_confidence_interval(
    successes: int | None = None,
    total: int | None = None,
    *,
    p: float | None = None,
    n: int | None = None,
    alpha: float = 0.05,
) -> WilsonInterval:
    """Compute the exact Wilson score confidence interval for a binomial proportion."""
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    if successes is not None or total is not None:
        if successes is None or total is None or p is not None or n is not None:
            raise ValueError("Provide either (successes, total) or (p=..., n=...), not a mixture")
        if isinstance(successes, bool) or isinstance(total, bool):
            raise ValueError("successes and total must be integers, not bool")
        n_eff = int(total)
        k_eff = int(successes)
        if n_eff < 1:
            raise ValueError(f"total must be >= 1, got {total!r}")
        if k_eff < 0 or k_eff > n_eff:
            raise ValueError(f"successes ({k_eff}) must satisfy 0 <= successes <= total ({n_eff})")
        p_hat = float(k_eff) / float(n_eff)
    elif p is not None and n is not None:
        if isinstance(n, bool) or isinstance(p, bool):
            raise ValueError("p and n must be numeric, not bool")
        n_eff = int(n)
        p_hat = float(p)
        if n_eff < 1:
            raise ValueError(f"n must be >= 1, got {n!r}")
        if not math.isfinite(p_hat) or not (0.0 <= p_hat <= 1.0):
            raise ValueError(f"p must be finite and in [0, 1], got {p!r}")
    else:
        raise ValueError("Must provide either (successes, total) or (p=..., n=...)")

    z = float(stats.norm.ppf(1.0 - alpha_f / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / float(n_eff)
    center = (p_hat + z2 / (2.0 * float(n_eff))) / denom
    half = (
        z
        * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * float(n_eff))) / float(n_eff))
    ) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return WilsonInterval(
        estimate=float(p_hat),
        low=float(low),
        high=float(high),
        n=int(n_eff),
        alpha=alpha_f,
    )


def paired_bootstrap_ci(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
    statistic: str = "mean",
) -> tuple[float, float, float]:
    """Deterministic paired percentile bootstrap confidence interval on ``a - b``."""
    arr_a = _validate_1d_finite(a, "a", min_len=2)
    arr_b = _validate_1d_finite(b, "b", min_len=2)
    if arr_a.size != arr_b.size:
        raise ValueError(f"Paired arrays must have equal length, got {arr_a.size} vs {arr_b.size}")
    n_res = int(n_resamples)
    if n_res < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples!r}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    stat_kind = str(statistic).strip().lower()
    if stat_kind not in ("mean", "median"):
        raise ValueError(f"statistic must be 'mean' or 'median', got {statistic!r}")

    diff = arr_a - arr_b
    n = diff.size
    point = float(np.mean(diff) if stat_kind == "mean" else np.median(diff))

    rng = np.random.default_rng(int(seed))
    boot = np.empty(n_res, dtype=np.float64)
    chunk_size = 2048
    for start in range(0, n_res, chunk_size):
        stop = min(n_res, start + chunk_size)
        m = stop - start
        idx = rng.integers(0, n, size=(m, n))
        sample_mat = diff[idx]
        if stat_kind == "mean":
            boot[start:stop] = np.mean(sample_mat, axis=1)
        else:
            boot[start:stop] = np.median(sample_mat, axis=1)

    ci_low = float(np.percentile(boot, 100.0 * (alpha_f / 2.0)))
    ci_high = float(np.percentile(boot, 100.0 * (1.0 - alpha_f / 2.0)))
    return point, ci_low, ci_high


def paired_statistical_comparison(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    name_a: str = "proposed",
    name_b: str = "baseline",
    role_b: str = "baseline",
    metric: str = "metric",
    orientation: str = "minimize",
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> PairedComparisonResult:
    """Run paired bootstrap CI, exact Wilcoxon, paired t-test, Cohen's d_z, and Hedges' g_z."""
    orient = str(orientation).strip().lower()
    if orient not in ("minimize", "maximize"):
        raise ValueError(f"orientation must be 'minimize' or 'maximize', got {orientation!r}")

    arr_a = _validate_1d_finite(a, "a", min_len=2)
    arr_b = _validate_1d_finite(b, "b", min_len=2)
    if arr_a.size != arr_b.size:
        raise ValueError(f"Paired arrays must have equal length, got {arr_a.size} vs {arr_b.size}")

    n = int(arr_a.size)
    diff = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    sd_a = float(np.std(arr_a, ddof=1))
    mean_b = float(np.mean(arr_b))
    sd_b = float(np.std(arr_b, ddof=1))
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))

    _, ci_low, ci_high = paired_bootstrap_ci(
        arr_a,
        arr_b,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
        statistic="mean",
    )

    if np.all(diff == 0.0):
        w_stat = 0.0
        w_p = 1.0
        w_note = "all_differences_zero"
    else:
        w_res = stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)
        if not math.isfinite(w_p):
            w_p = 1.0
            w_note = "nonfinite_wilcoxon_fallback"
        else:
            w_note = "two_sided_wilcox"

    sd_diff = float(np.std(diff, ddof=1))
    if sd_diff == 0.0:
        if mean_diff == 0.0:
            t_stat: float | None = 0.0
            t_p: float | None = 1.0
            dz: float | None = 0.0
            gz: float | None = 0.0
        else:
            t_stat = None
            t_p = 0.0
            dz = None
            gz = None
    else:
        t_res = stats.ttest_rel(arr_a, arr_b, alternative="two-sided")
        t_stat_raw = float(t_res.statistic)
        t_p_raw = float(t_res.pvalue)
        t_stat = t_stat_raw if math.isfinite(t_stat_raw) else None
        t_p = t_p_raw if math.isfinite(t_p_raw) else None
        dz = float(mean_diff / sd_diff)
        if n > 2:
            gz = float(dz * (1.0 - 3.0 / (4.0 * (n - 1) - 1.0)))
        else:
            gz = float(dz)

    if orient == "minimize" and mean_a > 1e-15 and mean_b >= 0.0:
        ratio: float | None = float(mean_b / mean_a)
    else:
        ratio = None

    if orient == "minimize":
        if ci_high < 0.0:
            favored = str(name_a)
        elif ci_low > 0.0:
            favored = str(name_b)
        else:
            favored = "INDISTINGUISHABLE_95CI"
    else:
        if ci_low > 0.0:
            favored = str(name_a)
        elif ci_high < 0.0:
            favored = str(name_b)
        else:
            favored = "INDISTINGUISHABLE_95CI"

    return PairedComparisonResult(
        comparison=f"{name_a}_vs_{name_b}",
        name_a=str(name_a),
        name_b=str(name_b),
        role_b=str(role_b),
        metric=str(metric),
        orientation=orient,
        n_paired_units=n,
        mean_a=mean_a,
        sd_a=sd_a,
        mean_b=mean_b,
        sd_b=sd_b,
        mean_diff_a_minus_b=mean_diff,
        median_diff_a_minus_b=median_diff,
        ci_95_low=float(ci_low),
        ci_95_high=float(ci_high),
        bootstrap_resamples=int(n_resamples),
        wilcoxon_stat=w_stat,
        wilcoxon_p_raw=w_p,
        wilcoxon_note=w_note,
        paired_t_stat=t_stat,
        paired_t_p_raw=t_p,
        cohens_dz=dz,
        hedges_gz=gz,
        improvement_ratio_b_over_a=ratio,
        favored_by_95ci=favored,
    )


def holm_bonferroni_adjust(
    comparisons: Sequence[PairedComparisonResult | Mapping[str, Any]],
    *,
    p_key: str = "wilcoxon_p_raw",
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Apply step-down Holm-Bonferroni multiplicity correction preserving input order."""
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    items: list[dict[str, Any]] = []
    for item in comparisons:
        if isinstance(item, PairedComparisonResult):
            items.append(item.as_dict())
        elif isinstance(item, Mapping):
            items.append(dict(item))
        else:
            raise TypeError(
                f"Expected PairedComparisonResult or Mapping, got {type(item).__name__}"
            )

    m = len(items)
    if m == 0:
        return []

    p_vals: list[float] = []
    for idx, d in enumerate(items):
        if p_key not in d or d[p_key] is None:
            raise ValueError(f"Comparison index {idx} is missing p-value key {p_key!r}")
        pv = float(d[p_key])
        if not math.isfinite(pv) or not (0.0 <= pv <= 1.0):
            raise ValueError(f"Invalid p-value at index {idx} ({p_key}={pv!r})")
        p_vals.append(pv)

    order = sorted(range(m), key=lambda i: p_vals[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * p_vals[orig_idx]
        running_max = min(1.0, max(running_max, scaled))
        adjusted[orig_idx] = float(running_max)

    out: list[dict[str, Any]] = []
    for idx, d in enumerate(items):
        updated = dict(d)
        p_adj = adjusted[idx]
        updated["holm_bonferroni_p_adj"] = p_adj
        updated["significant_holm"] = bool(p_adj <= alpha_f)
        out.append(updated)
    return out


def cumulative_running_convergence(
    values: Sequence[float] | np.ndarray,
    *,
    min_k: int = 3,
    n_resamples: int = 2500,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Compute cumulative running mean and empirical bootstrap 95% CI funnel for k = 1..N."""
    arr = _validate_1d_finite(values, "values", min_len=2)
    min_k_i = int(min_k)
    if min_k_i < 2:
        raise ValueError(f"min_k must be >= 2, got {min_k!r}")
    n_res = int(n_resamples)
    if n_res < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples!r}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    n = arr.size
    ks = np.arange(1, n + 1, dtype=np.int64)
    running_mean = np.cumsum(arr) / ks.astype(np.float64)
    ci_low = np.full(n, np.nan, dtype=np.float64)
    ci_high = np.full(n, np.nan, dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    lo_q = 100.0 * (alpha_f / 2.0)
    hi_q = 100.0 * (1.0 - alpha_f / 2.0)

    for k in range(min_k_i, n + 1):
        prefix = arr[:k]
        idx = rng.integers(0, k, size=(n_res, k))
        means = np.mean(prefix[idx], axis=1)
        ci_low[k - 1] = float(np.percentile(means, lo_q))
        ci_high[k - 1] = float(np.percentile(means, hi_q))

    return {
        "ks": ks,
        "running_mean": running_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


__all__ = [
    "PairedComparisonResult",
    "WilsonInterval",
    "cumulative_running_convergence",
    "holm_bonferroni_adjust",
    "paired_bootstrap_ci",
    "paired_statistical_comparison",
    "wilson_confidence_interval",
]
