"""Publication-grade pure-vector process-convergence and statistical visualization for QMemNet."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..benchmark_suite.statistics import (
    cumulative_running_convergence,
    paired_bootstrap_ci,
)

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#E69F00",
    "#CC79A7",
    "#56B4E9",
    "#2B2D42",
    "#6C757D",
)


def _publication_rc_params(*, context: str = "nature", font_size: float = 8.0) -> dict[str, Any]:
    ctx = str(context).strip().lower()
    if ctx not in ("nature", "paper", "talk", "poster"):
        raise ValueError(
            f"Unsupported style context {context!r}. Expected 'nature', 'paper', 'talk', or 'poster'"
        )
    fs = float(font_size)
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"font_size must be positive and finite, got {font_size!r}")
    scale = 1.0 if ctx in ("nature", "paper") else (1.25 if ctx == "talk" else 1.45)
    eff_fs = fs * scale
    return {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": eff_fs,
        "axes.titlesize": eff_fs + 0.5,
        "axes.labelsize": eff_fs,
        "xtick.labelsize": max(6.0, eff_fs - 0.5),
        "ytick.labelsize": max(6.0, eff_fs - 0.5),
        "legend.fontsize": max(6.0, eff_fs - 0.5),
        "axes.edgecolor": "#2B2D42",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#D9DDE2",
        "grid.alpha": 0.45,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.6,
    }


def apply_publication_style(*, context: str = "nature", font_size: float = 8.0) -> dict[str, Any]:
    """Configure Matplotlib rcParams for Nature-quality Type-42 pure-vector output."""
    import matplotlib as mpl

    params = _publication_rc_params(context=context, font_size=font_size)
    mpl.rcParams.update(params)
    return dict(params)


def _validate_finite_1d(values: Sequence[float] | np.ndarray, name: str, *, min_len: int = 1) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValueError(f"{name} must contain at least {min_len} element(s), got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return arr


def _validate_1d_or_2d_trajectory(
    values: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    name: str,
    expected_steps: int,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != expected_steps:
            raise ValueError(
                f"{name} length ({arr.size}) does not match epochs length ({expected_steps})"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
        return arr[None, :]
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] != expected_steps:
            raise ValueError(
                f"{name} must have shape (n_seeds >= 1, {expected_steps}), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
        return arr
    raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")


def _mean_and_ci95(mat: np.ndarray, *, seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(mat, axis=0)
    n_seeds = mat.shape[0]
    if n_seeds == 1:
        return mean, mean.copy(), mean.copy()
    rng = np.random.default_rng(int(seed))
    n_boot = 2000
    idx = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    boot_means = np.mean(mat[idx, :], axis=1)
    ci_low = np.percentile(boot_means, 2.5, axis=0)
    ci_high = np.percentile(boot_means, 97.5, axis=0)
    return mean, ci_low, ci_high


def _save_figure(fig: Any, save_path: str | Path | None) -> None:
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")


def plot_training_convergence(
    epochs: Sequence[float] | np.ndarray,
    train_loss: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    val_loss: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None = None,
    val_metric: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    train_label: str = "Train loss",
    val_label: str = "Val loss",
    metric_label: str = "Val metric",
    loss_ylabel: str = "Loss",
    metric_ylabel: str = "Metric",
    xlabel: str = "Step / Epoch",
    title: str | None = None,
    figsize: tuple[float, float] = (7.09, 2.85),
    save_path: str | Path | None = None,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Standard 1 iterative training plot: Train/Val loss panel + separate Val metric panel (no twinx)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    ep = _validate_finite_1d(epochs, "epochs", min_len=1)
    tr = _validate_1d_or_2d_trajectory(train_loss, "train_loss", ep.size)
    vl = (
        None
        if val_loss is None
        else _validate_1d_or_2d_trajectory(val_loss, "val_loss", ep.size)
    )
    vm = (
        None
        if val_metric is None
        else _validate_1d_or_2d_trajectory(val_metric, "val_metric", ep.size)
    )

    rc = _publication_rc_params(context="nature", font_size=8.0)
    with mpl.rc_context(rc):
        n_panels = 2 if vm is not None else 1
        fig, raw_axes = plt.subplots(1, n_panels, figsize=figsize)
        axes_tuple: tuple[Axes, ...] = (
            tuple(raw_axes) if isinstance(raw_axes, np.ndarray) else (raw_axes,)
        )
        fig.patch.set_facecolor("#FFFFFF")

        ax_loss = axes_tuple[0]
        ax_loss.set_facecolor("#FFFFFF")

        def _plot_band(ax: Any, mat: np.ndarray, color: str, label: str, linestyle: str = "-") -> None:
            if mat.shape[0] > 1:
                for row in mat:
                    ax.plot(ep, row, color=color, alpha=0.22, linewidth=0.75, linestyle=linestyle)
                m, lo, hi = _mean_and_ci95(mat)
                ax.fill_between(ep, lo, hi, color=color, alpha=0.18, linewidth=0.0)
            else:
                m = mat[0]
            ax.plot(ep, m, color=color, linewidth=1.8, linestyle=linestyle, label=label)

        _plot_band(ax_loss, tr, OKABE_ITO_PALETTE[0], train_label, linestyle="-")
        if vl is not None:
            _plot_band(ax_loss, vl, OKABE_ITO_PALETTE[1], val_label, linestyle="--")

        ax_loss.set_xlabel(xlabel)
        ax_loss.set_ylabel(loss_ylabel)
        ax_loss.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2 if vl is not None else 1,
            frameon=False,
        )

        if vm is not None:
            ax_met = axes_tuple[1]
            ax_met.set_facecolor("#FFFFFF")
            _plot_band(ax_met, vm, OKABE_ITO_PALETTE[2], metric_label, linestyle="-")
            ax_met.set_xlabel(xlabel)
            ax_met.set_ylabel(metric_ylabel)
            ax_met.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=1,
                frameon=False,
            )

        if title:
            fig.suptitle(title, y=0.985, fontsize=9.0, color="#1A1A1A")
            fig.subplots_adjust(top=0.77, bottom=0.19, left=0.10, right=0.98, wspace=0.28)
        else:
            fig.subplots_adjust(top=0.84, bottom=0.19, left=0.10, right=0.98, wspace=0.28)

        _save_figure(fig, save_path)

    return fig, axes_tuple


def plot_process_convergence_2layer(
    series_dict: Mapping[str, Sequence[float] | np.ndarray],
    *,
    xlabel: str = "Ordered unit k",
    ylabel: str = "Metric",
    title_top: str = "Per-unit observations",
    title_bottom: str = "Cumulative convergence (95% CI)",
    min_k: int = 3,
    n_resamples: int = 2500,
    seed: int = 2026,
    orientation: str = "minimize",
    figsize: tuple[float, float] = (5.4, 4.6),
    save_path: str | Path | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Standard 2 two-layer process-convergence plot: raw observations (top) + cumulative CI funnel (bottom)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if not series_dict:
        raise ValueError("series_dict must not be empty")
    orient = str(orientation).strip().lower()
    if orient not in ("minimize", "maximize"):
        raise ValueError(f"orientation must be 'minimize' or 'maximize', got {orientation!r}")

    validated: dict[str, np.ndarray] = {}
    for label, vals in series_dict.items():
        lbl = str(label).strip()
        if not lbl:
            raise ValueError("Series label must be non-empty")
        validated[lbl] = _validate_finite_1d(vals, f"series[{lbl!r}]", min_len=2)

    rc = _publication_rc_params(context="nature", font_size=8.0)
    with mpl.rc_context(rc):
        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        fig.patch.set_facecolor("#FFFFFF")
        ax_top.set_facecolor("#FFFFFF")
        ax_bot.set_facecolor("#FFFFFF")

        for idx, (lbl, arr) in enumerate(validated.items()):
            color = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
            ks = np.arange(1, arr.size + 1, dtype=np.int64)
            ax_top.plot(
                ks,
                arr,
                marker="o",
                markersize=3.2,
                linewidth=0.9,
                alpha=0.75,
                color=color,
                label=lbl,
            )
            ax_top.axhline(float(np.mean(arr)), color=color, linestyle=":", linewidth=1.0, alpha=0.85)

            conv = cumulative_running_convergence(
                arr,
                min_k=min_k,
                n_resamples=n_resamples,
                seed=seed + idx,
            )
            c_ks = conv["ks"]
            c_mean = conv["running_mean"]
            c_lo = conv["ci_low"]
            c_hi = conv["ci_high"]
            mask = np.isfinite(c_lo) & np.isfinite(c_hi)
            if np.any(mask):
                ax_bot.fill_between(
                    c_ks[mask],
                    c_lo[mask],
                    c_hi[mask],
                    color=color,
                    alpha=0.18,
                    linewidth=0.0,
                )
            ax_bot.plot(c_ks, c_mean, color=color, linewidth=1.7, label=lbl)

        ax_top.set_ylabel(ylabel)
        ax_top.set_title(title_top, loc="left", pad=16)
        ax_top.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=min(3, len(validated)),
            frameon=False,
        )

        ax_bot.set_xlabel(xlabel)
        ax_bot.set_ylabel(ylabel)
        ax_bot.set_title(title_bottom, loc="left", pad=6)

        fig.subplots_adjust(top=0.87, bottom=0.12, left=0.14, right=0.97, hspace=0.28)
        _save_figure(fig, save_path)

    return fig, (ax_top, ax_bot)


def plot_paired_ecdf(
    series_dict: Mapping[str, Sequence[float] | np.ndarray],
    *,
    xlabel: str = "Metric",
    ylabel: str = "Empirical CDF",
    log_x: bool = False,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (4.5, 3.2),
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot empirical cumulative distribution functions across paired baselines/methods."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if not series_dict:
        raise ValueError("series_dict must not be empty")

    validated: dict[str, np.ndarray] = {}
    for label, vals in series_dict.items():
        lbl = str(label).strip()
        if not lbl:
            raise ValueError("Series label must be non-empty")
        arr = _validate_finite_1d(vals, f"series[{lbl!r}]", min_len=1)
        if log_x and np.any(arr <= 0.0):
            raise ValueError(f"series[{lbl!r}] must be strictly positive when log_x=True")
        validated[lbl] = arr

    rc = _publication_rc_params(context="nature", font_size=8.0)
    with mpl.rc_context(rc):
        own_fig = ax is None
        if own_fig:
            fig, target_ax = plt.subplots(1, 1, figsize=figsize)
            fig.patch.set_facecolor("#FFFFFF")
        else:
            target_ax = ax
            fig = target_ax.figure

        target_ax.set_facecolor("#FFFFFF")
        for idx, (lbl, arr) in enumerate(validated.items()):
            color = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
            xs = np.sort(arr)
            ys = np.arange(1, xs.size + 1, dtype=np.float64) / float(xs.size)
            target_ax.step(xs, ys, where="post", color=color, linewidth=1.7, label=lbl)

        if log_x:
            target_ax.set_xscale("log")
        target_ax.set_xlabel(xlabel)
        target_ax.set_ylabel(ylabel)
        target_ax.set_ylim(-0.02, 1.04)
        if title:
            target_ax.set_title(title, pad=18)
        target_ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=min(3, len(validated)),
            frameon=False,
        )
        if own_fig:
            fig.subplots_adjust(top=0.82, bottom=0.17, left=0.15, right=0.97)
        _save_figure(fig, save_path)

    return fig, target_ax


def plot_ablation_paired_shifts(
    ablation_labels: Sequence[str],
    full_values: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    ablated_values: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    mode: str = "ratio",
    xlabel: str = "Full -> Ablated shift",
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (5.0, 3.4),
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot paired ablation shifts (ratios or differences) with 95% bootstrap CIs when paired samples exist."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    labels = [str(lbl) for lbl in ablation_labels]
    if not labels:
        raise ValueError("ablation_labels must not be empty")
    m_mode = str(mode).strip().lower()
    if m_mode not in ("ratio", "diff"):
        raise ValueError(f"mode must be 'ratio' or 'diff', got {mode!r}")

    if len(full_values) != len(labels) or len(ablated_values) != len(labels):
        raise ValueError(
            f"Length mismatch: labels={len(labels)}, full={len(full_values)}, ablated={len(ablated_values)}"
        )

    points: list[float] = []
    err_lo: list[float] = []
    err_hi: list[float] = []
    has_ci = False

    for idx in range(len(labels)):
        f_item = np.asarray(full_values[idx], dtype=np.float64)
        a_item = np.asarray(ablated_values[idx], dtype=np.float64)
        if not np.all(np.isfinite(f_item)) or not np.all(np.isfinite(a_item)):
            raise ValueError(f"Non-finite values at ablation index {idx} ({labels[idx]!r})")

        if f_item.ndim == 0 and a_item.ndim == 0:
            fv = float(f_item)
            av = float(a_item)
            if m_mode == "ratio":
                if abs(fv) <= 1e-15:
                    raise ValueError(f"Full value at {labels[idx]!r} is zero; ratio undefined")
                val = av / fv
            else:
                val = av - fv
            points.append(val)
            err_lo.append(0.0)
            err_hi.append(0.0)
        else:
            f_arr = _validate_finite_1d(f_item, f"full_values[{idx}]", min_len=2)
            a_arr = _validate_finite_1d(a_item, f"ablated_values[{idx}]", min_len=2)
            if f_arr.size != a_arr.size:
                raise ValueError(
                    f"Paired ablation arrays at {labels[idx]!r} have mismatched lengths "
                    f"({f_arr.size} vs {a_arr.size})"
                )
            has_ci = True
            if m_mode == "diff":
                pt, lo, hi = paired_bootstrap_ci(a_arr, f_arr, n_resamples=2500, seed=2026 + idx)
            else:
                mf = float(np.mean(f_arr))
                if abs(mf) <= 1e-15:
                    raise ValueError(f"Mean full value at {labels[idx]!r} is zero; ratio undefined")
                pt = float(np.mean(a_arr)) / mf
                rng = np.random.default_rng(2026 + idx)
                b_idx = rng.integers(0, f_arr.size, size=(2500, f_arr.size))
                f_b = np.mean(f_arr[b_idx], axis=1)
                a_b = np.mean(a_arr[b_idx], axis=1)
                if np.any(np.abs(f_b) <= 1e-15):
                    raise ValueError(f"Bootstrap denominator hit zero at {labels[idx]!r}")
                ratios = a_b / f_b
                lo = float(np.percentile(ratios, 2.5))
                hi = float(np.percentile(ratios, 97.5))
            points.append(pt)
            err_lo.append(max(0.0, pt - lo))
            err_hi.append(max(0.0, hi - pt))

    rc = _publication_rc_params(context="nature", font_size=8.0)
    with mpl.rc_context(rc):
        own_fig = ax is None
        if own_fig:
            fig, target_ax = plt.subplots(1, 1, figsize=figsize)
            fig.patch.set_facecolor("#FFFFFF")
        else:
            target_ax = ax
            fig = target_ax.figure

        target_ax.set_facecolor("#FFFFFF")
        ys = np.arange(len(labels), dtype=np.float64)
        ref_x = 1.0 if m_mode == "ratio" else 0.0
        target_ax.axvline(ref_x, color=OKABE_ITO_PALETTE[7], linestyle="--", linewidth=1.1, label="Parity")

        for idx, pt in enumerate(points):
            color = OKABE_ITO_PALETTE[idx % 6]
            target_ax.plot([ref_x, pt], [ys[idx], ys[idx]], color=color, linewidth=1.5, alpha=0.8)
            if has_ci and (err_lo[idx] > 0.0 or err_hi[idx] > 0.0):
                target_ax.errorbar(
                    [pt],
                    [ys[idx]],
                    xerr=[[err_lo[idx]], [err_hi[idx]]],
                    fmt="o",
                    color=color,
                    markersize=5.2,
                    capsize=3.0,
                    linewidth=1.3,
                )
            else:
                target_ax.plot([pt], [ys[idx]], marker="o", color=color, markersize=5.2)

        target_ax.set_yticks(ys)
        target_ax.set_yticklabels(labels)
        target_ax.invert_yaxis()
        target_ax.set_xlabel(xlabel)
        if title:
            target_ax.set_title(title, pad=18)
        target_ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=1,
            frameon=False,
        )
        if own_fig:
            fig.subplots_adjust(top=0.84, bottom=0.17, left=0.28, right=0.96)
        _save_figure(fig, save_path)

    return fig, target_ax


def plot_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    *,
    x_key: str = "shots",
    y_key: str = "error",
    label_key: str = "name",
    pareto_key: str | None = None,
    xlabel: str = "Total hardware shots",
    ylabel: str = "Error / Fallback",
    log_x: bool = True,
    title: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (4.6, 3.3),
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot cost-vs-error Pareto frontier (pure vector, Okabe-Ito, outside-above legend)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if not points:
        raise ValueError("points sequence must not be empty")

    xs_list: list[float] = []
    ys_list: list[float] = []
    labels: list[str] = []
    explicit_pareto: list[bool] = []

    for idx, pt in enumerate(points):
        if x_key not in pt or y_key not in pt:
            raise ValueError(f"Point index {idx} is missing required keys {x_key!r} or {y_key!r}")
        xv = float(pt[x_key])
        yv = float(pt[y_key])
        if not math.isfinite(xv) or not math.isfinite(yv):
            raise ValueError(f"Point index {idx} contains non-finite coordinates ({xv!r}, {yv!r})")
        if log_x and xv <= 0.0:
            raise ValueError(f"Point index {idx} has non-positive x={xv!r} with log_x=True")
        xs_list.append(xv)
        ys_list.append(yv)
        labels.append(str(pt.get(label_key, f"P{idx}")))
        if pareto_key is not None:
            explicit_pareto.append(bool(pt.get(pareto_key, False)))

    xs = np.asarray(xs_list, dtype=np.float64)
    ys = np.asarray(ys_list, dtype=np.float64)

    if pareto_key is not None:
        is_pareto = np.asarray(explicit_pareto, dtype=bool)
    else:
        n = xs.size
        is_pareto = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if (xs[j] <= xs[i] and ys[j] <= ys[i]) and (xs[j] < xs[i] or ys[j] < ys[i]):
                    is_pareto[i] = False
                    break

    rc = _publication_rc_params(context="nature", font_size=8.0)
    with mpl.rc_context(rc):
        own_fig = ax is None
        if own_fig:
            fig, target_ax = plt.subplots(1, 1, figsize=figsize)
            fig.patch.set_facecolor("#FFFFFF")
        else:
            target_ax = ax
            fig = target_ax.figure

        target_ax.set_facecolor("#FFFFFF")

        dom_idx = np.where(~is_pareto)[0]
        par_idx = np.where(is_pareto)[0]
        if dom_idx.size > 0:
            target_ax.scatter(
                xs[dom_idx],
                ys[dom_idx],
                color=OKABE_ITO_PALETTE[7],
                s=34,
                alpha=0.78,
                label="Dominated",
                zorder=3,
            )
        if par_idx.size > 0:
            order = par_idx[np.argsort(xs[par_idx])]
            target_ax.plot(
                xs[order],
                ys[order],
                color=OKABE_ITO_PALETTE[0],
                linestyle="--",
                linewidth=1.4,
                zorder=2,
            )
            target_ax.scatter(
                xs[order],
                ys[order],
                color=OKABE_ITO_PALETTE[1],
                edgecolor="#1A1A1A",
                linewidth=0.6,
                s=46,
                label="Pareto frontier",
                zorder=4,
            )

        for idx, (xv, yv, lbl) in enumerate(zip(xs, ys, labels)):
            y_off = 5 if (idx % 2 == 0) else -9
            target_ax.annotate(
                lbl,
                (xv, yv),
                textcoords="offset points",
                xytext=(4, y_off),
                fontsize=6.8,
                color="#1A1A1A",
            )

        if log_x:
            target_ax.set_xscale("log")
        target_ax.set_xlabel(xlabel)
        target_ax.set_ylabel(ylabel)
        if title:
            target_ax.set_title(title, pad=18)
        target_ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
        )
        if own_fig:
            fig.subplots_adjust(top=0.83, bottom=0.17, left=0.15, right=0.96)
        _save_figure(fig, save_path)

    return fig, target_ax


__all__ = [
    "OKABE_ITO_PALETTE",
    "apply_publication_style",
    "plot_ablation_paired_shifts",
    "plot_paired_ecdf",
    "plot_pareto_frontier",
    "plot_process_convergence_2layer",
    "plot_training_convergence",
]
