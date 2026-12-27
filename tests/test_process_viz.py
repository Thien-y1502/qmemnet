"""Black-box acceptance tests for QMemNet v3.1.0 pure-vector process_viz plotting API."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pymupdf  # PyMuPDF for pure-vector PDF verification (imgs == 0)
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qmemnet.viz import (
    OKABE_ITO_PALETTE,
    apply_publication_style,
    plot_ablation_paired_shifts,
    plot_paired_ecdf,
    plot_pareto_frontier,
    plot_process_convergence_2layer,
    plot_training_convergence,
)


def _assert_pure_vector_type42_pdf(pdf_path: Path) -> None:
    assert pdf_path.is_file() and pdf_path.stat().st_size > 0
    with pymupdf.open(pdf_path) as doc:
        assert len(doc) == 1
        page = doc[0]
        # Strict zero raster images
        assert len(page.get_images(full=True)) == 0
        # Strict embedded non-Type3 fonts (Type-42 TrueType/CID fonts)
        fonts = page.get_fonts(full=True)
        assert len(fonts) > 0
        for f in fonts:
            font_type = str(f[2]).lower()
            assert "type3" not in font_type, f"Unexpected Type-3 bitmap font in {pdf_path.name}: {f}"


def _boxes_disjoint(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> bool:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    return (x1 + w1 <= x2 + 1e-6) or (x2 + w2 <= x1 + 1e-6) or (y1 + h1 <= y2 + 1e-6) or (y2 + h2 <= y1 + 1e-6)


# ---------------------------------------------------------------------------
# 1. Lazy Matplotlib Import Safety (Core-Only Install Compatibility)
# ---------------------------------------------------------------------------


def test_lazy_matplotlib_import_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify qmemnet and qmemnet.viz.process_viz import cleanly without matplotlib."""
    orig_qmemnet_modules = {
        k: v for k, v in sys.modules.items() if k == "qmemnet" or k.startswith("qmemnet.")
    }

    for name in list(sys.modules):
        if name == "matplotlib" or name.startswith("matplotlib."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    try:
        for qmod in list(orig_qmemnet_modules):
            sys.modules.pop(qmod, None)

        qmn_mod = importlib.import_module("qmemnet")
        pv_mod = importlib.import_module("qmemnet.viz.process_viz")

        assert len(pv_mod.OKABE_ITO_PALETTE) == 8
        assert pv_mod.OKABE_ITO_PALETTE[0].upper() == "#0072B2"
        assert hasattr(qmn_mod, "plot_training_convergence")
        assert hasattr(qmn_mod, "apply_publication_style")

        # Actual plotting call must fail only when matplotlib is imported lazily inside the function
        with pytest.raises((ImportError, ModuleNotFoundError)):
            pv_mod.plot_paired_ecdf({"A": [0.1, 0.2, 0.3]})
    finally:
        for qmod in [k for k in sys.modules if k == "qmemnet" or k.startswith("qmemnet.")]:
            sys.modules.pop(qmod, None)
        sys.modules.update(orig_qmemnet_modules)


# ---------------------------------------------------------------------------
# 2. Okabe-Ito Palette & Publication Style
# ---------------------------------------------------------------------------


def test_palette_and_apply_publication_style() -> None:
    expected = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#2B2D42", "#6C757D")
    assert tuple(c.upper() for c in OKABE_ITO_PALETTE) == tuple(c.upper() for c in expected)

    rc = apply_publication_style(context="nature", font_size=8.0)
    assert rc["pdf.fonttype"] == 42
    assert rc["ps.fonttype"] == 42
    assert rc["svg.fonttype"] == "none"


# ---------------------------------------------------------------------------
# 3. Standard 1 & Standard 2 + ECDF + Ablation + Pareto Vector PDFs
# ---------------------------------------------------------------------------


def test_plot_training_convergence_1d_and_multiseed_2d(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    epochs = np.arange(1, 21)
    rng = np.random.default_rng(101)
    # 5-seed 2D trajectories (5, 20)
    decay = np.exp(-0.18 * epochs)[None, :]
    train_2d = 0.7 * decay + 0.03 * rng.normal(size=(5, 20))
    val_2d = 0.75 * decay + 0.04 * rng.normal(size=(5, 20))
    acc_2d = 1.0 - 0.45 * decay + 0.02 * rng.normal(size=(5, 20))

    pdf_2panel = tmp_path / "train_conv_2panel.pdf"
    fig, axes = plot_training_convergence(
        epochs,
        train_2d,
        val_loss=val_2d,
        val_metric=acc_2d,
        save_path=pdf_2panel,
    )
    assert len(fig.axes) == 2
    assert len(axes) == 2
    # Must be two separate panels, NEVER twinx()!
    assert _boxes_disjoint(axes[0].get_position().bounds, axes[1].get_position().bounds)
    _assert_pure_vector_type42_pdf(pdf_2panel)
    plt.close(fig)

    # Single-panel 1D fallback when val_metric is None
    pdf_1panel = tmp_path / "train_conv_1panel.pdf"
    fig1, axes1 = plot_training_convergence(epochs, train_2d[0], val_loss=val_2d[0], val_metric=None, save_path=pdf_1panel)
    assert len(fig1.axes) == 1
    assert len(axes1) == 1
    _assert_pure_vector_type42_pdf(pdf_1panel)
    plt.close(fig1)


def test_plot_process_convergence_2layer_vector_and_layout(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(202)
    series = {
        "Coherent QMem": 0.08 + 0.02 * rng.normal(size=18),
        "EB Control": 0.36 + 0.04 * rng.normal(size=18),
        "Classical Shadow": 0.25 + 0.03 * rng.normal(size=18),
    }
    pdf_path = tmp_path / "process_conv_2layer.pdf"
    fig, (ax_top, ax_bot) = plot_process_convergence_2layer(series, min_k=3, n_resamples=300, seed=2026, save_path=pdf_path)
    assert len(fig.axes) == 2
    assert _boxes_disjoint(ax_top.get_position().bounds, ax_bot.get_position().bounds)
    _assert_pure_vector_type42_pdf(pdf_path)
    plt.close(fig)


def test_plot_paired_ecdf_ablation_shifts_and_pareto(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    # 1. Paired ECDF (also verify custom ax support)
    ecdf_pdf = tmp_path / "paired_ecdf.pdf"
    fig_e, ax_e = plot_paired_ecdf(
        {
            "Coherent QMem": np.array([0.04, 0.06, 0.07, 0.08, 0.09, 0.11]),
            "EB-Z Control": np.array([0.28, 0.31, 0.35, 0.38, 0.40, 0.44]),
        },
        log_x=True,
        save_path=ecdf_pdf,
    )
    assert len(fig_e.axes) == 1
    _assert_pure_vector_type42_pdf(ecdf_pdf)
    plt.close(fig_e)

    # 2. Ablation paired shifts (ratio + diff modes)
    ab_labels = ["No Coherent Pool", "No Bell Overlap", "Zero-Angle Unfused"]
    full_vals = np.array([0.08, 0.09, 0.10])
    abl_vals = np.array([0.32, 0.38, 0.28])
    for mode in ("ratio", "diff"):
        ab_pdf = tmp_path / f"ablation_{mode}.pdf"
        fig_a, ax_a = plot_ablation_paired_shifts(ab_labels, full_vals, abl_vals, mode=mode, save_path=ab_pdf)
        assert len(fig_a.axes) == 1
        _assert_pure_vector_type42_pdf(ab_pdf)
        plt.close(fig_a)

    # 3. Pareto frontier (both with explicit pareto_key and pareto_key=None)
    pareto_pdf = tmp_path / "pareto.pdf"
    points = [
        {"name": "Clifford-336Q", "shots": 128, "error": 0.02, "pareto": True},
        {"name": "Cut-Hybrid", "shots": 512, "error": 0.04, "pareto": True},
        {"name": "Bloch-Fallback", "shots": 2048, "error": 0.29, "pareto": False},
        {"name": "Shadow-Ctrl", "shots": 1024, "error": 0.21, "pareto": False},
    ]
    fig_p, ax_p = plot_pareto_frontier(points, pareto_key="pareto", log_x=True, save_path=pareto_pdf)
    assert len(fig_p.axes) == 1
    _assert_pure_vector_type42_pdf(pareto_pdf)
    plt.close(fig_p)

    fig_p2, ax_p2 = plt.subplots(figsize=(4.6, 3.3))
    fig_out, ax_out = plot_pareto_frontier(points, pareto_key=None, ax=ax_p2, log_x=False)
    assert fig_out is fig_p2 and ax_out is ax_p2
    plt.close(fig_p2)


# ---------------------------------------------------------------------------
# 4. Fail-Closed Input Validation
# ---------------------------------------------------------------------------


def test_process_viz_fail_closed_on_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        plot_training_convergence([], [])
    with pytest.raises(ValueError):
        plot_training_convergence([1, 2, 3], [0.5, 0.4])
    with pytest.raises(ValueError):
        plot_training_convergence([1, 2, 3], [0.5, float("nan"), 0.3])
    with pytest.raises(ValueError):
        plot_training_convergence([1, 2, 3], [0.5, float("inf"), 0.3])

    with pytest.raises(ValueError):
        plot_process_convergence_2layer({})
    with pytest.raises(ValueError):
        plot_process_convergence_2layer({"bad": [0.1, float("nan"), 0.3]})

    with pytest.raises(ValueError):
        plot_paired_ecdf({})
    with pytest.raises(ValueError):
        plot_paired_ecdf({"empty": []})
    with pytest.raises(ValueError):
        plot_paired_ecdf({"nonfinite": [0.1, float("inf")]})

    with pytest.raises(ValueError):
        plot_ablation_paired_shifts(["A", "B"], [0.1], [0.2, 0.3])
    with pytest.raises(ValueError):
        plot_ablation_paired_shifts(["A"], [0.1], [float("nan")])

    with pytest.raises(ValueError):
        plot_pareto_frontier([])
    with pytest.raises(ValueError):
        plot_pareto_frontier([{"name": "bad", "shots": float("nan"), "error": 0.1}])
