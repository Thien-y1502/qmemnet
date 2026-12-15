"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures from live Ojanvu Planck 2 data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = REPO_ROOT / "benchmarks" / "results" / "planck2_flagship_summary.json"
FIG_DIR = REPO_ROOT / "assets" / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#666666"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 8.8,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_bell_vs_cswap(summary: dict) -> None:
    b1 = summary["benchmark_1_qiskit_and_destructive_bell"]
    rows = b1["rows"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.16, 2.95), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left panel: Exact vs Planck 2 Destructive-Bell estimates across pure, mixed, and 2Q states
    bell_rows = [r for r in rows if "Destructive_Bell" in r["protocol"]]
    short_labels = ["1Q |+>\n(P=1.0)", "1Q Tilted\n(P=1.0)", "1Q Mixed\n(P=0.82)", "1Q Mixed\n(P=0.58)", "2Q ZZ\nOverlap"]
    x = np.arange(len(bell_rows))
    w = 0.34
    exact_vals = [float(r["exact_target"]) for r in bell_rows]
    hw_vals = [float(r["hardware_estimate"]) for r in bell_rows]

    ax_l.bar(x - 0.5 * w, exact_vals, width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.6, label="Exact Theory")
    ax_l.bar(x + 0.5 * w, hw_vals, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.6, label="Planck 2 (1-Cut Bell)")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(short_labels)
    ax_l.set_ylim(0.0, 1.32)
    ax_l.set_ylabel("Purity / Overlap Value")
    ax_l.set_title("(a) Live Planck 2 Two-Copy Estimation", pad=8)
    ax_l.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.0)

    for xi, hv, r in zip(x, hw_vals, bell_rows):
        ax_l.text(
            xi + 0.5 * w,
            hv + 0.025,
            f"k={r['non_clifford_cuts']}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=C_DARK,
        )

    # Right panel: Cut Budget & Absolute Error on 1Q Tilted State (Destructive-Bell vs Naive CSWAP)
    tilted_bell = bell_rows[1]
    cswap_row = [r for r in rows if "CSWAP" in r["protocol"]][0]

    cats = ["QMemNet\nDestructive-Bell", "Textbook\nHadamard-CSWAP"]
    cuts = [int(tilted_bell["non_clifford_cuts"]), int(cswap_row["non_clifford_cuts"])]
    errs = [float(tilted_bell["abs_error_or_tvd"]), float(cswap_row["abs_error_or_tvd"])]

    x2 = np.arange(2)
    bars = ax_r.bar(x2, cuts, width=0.46, color=[C_TEAL, C_VERMILION], edgecolor=C_DARK, linewidth=0.7)
    ax_r.axhline(5.0, color=C_VERMILION, linestyle=":", linewidth=1.3, label="Planck 2 Ceiling (k = 5)")
    ax_r.set_xticks(x2)
    ax_r.set_xticklabels(cats)
    ax_r.set_ylim(0, max(cuts) + 3.2)
    ax_r.set_ylabel("Effective Non-Clifford Cuts (k_eff)")
    ax_r.set_title("(b) Cut Ceiling & Error Impact")
    ax_r.legend(frameon=False, loc="upper left")

    for bar, k_val, err_val in zip(bars, cuts, errs):
        ax_r.text(
            bar.get_x() + 0.5 * bar.get_width(),
            k_val + 0.35,
            f"k={k_val}\n|err|={err_val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )

    fig.tight_layout(pad=1.0, w_pad=1.8)
    _save(fig, "fig1_planck2_bell_vs_cswap")


def plot_fig2_coherent_memory_vs_controls(summary: dict) -> None:
    b2 = summary["benchmark_2_coherent_memory_vs_controls"]
    cubic = b2["cubic_degree_negative_control"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.16, 2.95), gridspec_kw={"width_ratios": [1.28, 1.0]})

    methods = [
        "Planck 2\nShared Q-Mem\n(k=1 qubit)",
        "Best Fixed\nEB Channel\n(1 bit)",
        "EB-Z\nChannel\n(1 bit)",
        "Classical\nShadows\n(matched)",
        "Product\nRecord\n(0 mem)",
    ]
    mses = [
        float(b2["joint_mse_planck2_coherent_memory"]),
        float(b2["joint_mse_best_fixed_EB"]),
        float(b2["joint_mse_entanglement_breaking_Z"]),
        float(b2["joint_mse_classical_shadows_matched"]),
        float(b2["joint_mse_classical_product_record"]),
    ]
    colors = [C_BLUE, C_AMBER, C_VERMILION, C_PURPLE, C_GRAY]
    x = np.arange(len(methods))
    bars = ax_l.bar(x, mses, width=0.56, color=colors, edgecolor=C_DARK, linewidth=0.65)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(methods, fontsize=7.3)
    ax_l.set_ylim(0.0, max(mses) * 1.24)
    ax_l.set_ylabel("Joint Dual-Head MSE")
    ax_l.set_title("(a) Shared Q-Memory vs Matched Controls", pad=8)

    for bar, v in zip(bars, mses):
        ax_l.text(
            bar.get_x() + 0.5 * bar.get_width(),
            v + max(mses) * 0.025,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )

    # Right panel: Cubic Degree-3 Negative Control f*(rho_z) = z^3 vs Best Two-Copy Degree-2 Polynomial
    zs = np.linspace(-1.0, 1.0, 201)
    target_z3 = zs**3
    best_deg2 = 0.6 * zs
    ax_r.plot(zs, target_z3, color=C_DARK, linewidth=1.8, label="Target: f*(rho_z) = z^3")
    ax_r.plot(zs, best_deg2, color=C_VERMILION, linestyle="--", linewidth=1.6, label="Optimal 2-Copy Fit: (3/5)z")
    ax_r.fill_between(zs, best_deg2, target_z3, color=C_VERMILION, alpha=0.16, label=f"Floor MSE = {cubic['best_degree2_mse']:.4f}")
    ax_r.set_xlabel("Bloch Z Polarization z")
    ax_r.set_ylabel("Functional Value")
    ax_r.set_title("(b) Degree-2 Negative Control", pad=8)
    ax_r.legend(frameon=False, loc="upper left", fontsize=7.2)

    fig.tight_layout(pad=1.0, w_pad=1.8)
    _save(fig, "fig2_coherent_memory_and_controls")


def plot_fig3_optical_iterative_refinement(summary: dict) -> None:
    b3 = summary["benchmark_3_optical_iterative_refinement"]
    systems = b3["systems"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.16, 2.90), gridspec_kw={"width_ratios": [1.25, 1.0]})

    palette = [C_TEAL, C_BLUE, C_VERMILION]
    markers = ["o", "s", "^"]
    for sys_item, col, mk in zip(systems, palette, markers):
        hist = [max(1e-16, float(v)) for v in sys_item["residual_history"]]
        rds = np.arange(len(hist))
        kappa_val = sys_item["actual_cond_2norm"]
        ax_l.semilogy(
            rds,
            hist,
            marker=mk,
            markersize=5.2,
            linewidth=1.7,
            color=col,
            label=f"cond(A) = {kappa_val:.0f}",
        )

    ax_l.axhline(1e-2, color=C_GRAY, linestyle=":", linewidth=1.1, label="Raw %.4f Single-Call Floor")
    ax_l.set_xticks([0, 1, 2, 3])
    ax_l.set_xticklabels(["Init (0)", "Round 1\n(Raw)", "Round 2\n(Refined)", "Round 3\n(Refined)"])
    ax_l.set_ylabel("Relative Residual ||b - Ax||_2 / ||b||_2")
    ax_l.set_title("(a) Optical Iterative Refinement", pad=8)
    ax_l.legend(frameon=False, loc="lower left", fontsize=7.3)

    # Right panel: Round-1 Raw vs Round-3 Refined Solution Error on log10 scale
    x = np.arange(len(systems))
    w = 0.34
    r1_err = [max(1e-16, float(s["round1_solution_rel_error"])) for s in systems]
    r3_err = [max(1e-16, float(s["final_solution_rel_error"])) for s in systems]
    k_lbls = [f"cond={s['actual_cond_2norm']:.0f}" for s in systems]

    ax_r.bar(x - 0.5 * w, r1_err, width=w, color=C_AMBER, edgecolor=C_DARK, linewidth=0.6, label="Single Raw Optical Call")
    ax_r.bar(x + 0.5 * w, r3_err, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.6, label="3-Round Refined (QMemNet)")
    ax_r.set_yscale("log")
    ax_r.set_ylim(2e-3, 4.2)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(k_lbls)
    ax_r.set_ylabel("Solution Error ||x - x*||_2 / ||x*||_2")
    ax_r.set_title("(b) Solution Accuracy Gain (N = 10)", pad=8)
    ax_r.legend(frameon=False, loc="upper left", fontsize=7.1)

    fig.tight_layout(pad=1.0, w_pad=1.8)
    _save(fig, "fig3_optical_linear_refinement")


def plot_fig4_trimodal_pipeline(summary: dict) -> None:
    b4 = summary["benchmark_4_trimodal_pipeline"]
    qa = summary["quota_audit"]
    rows = b4["rows"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.16, 2.90), gridspec_kw={"width_ratios": [1.15, 1.05]})

    train_r = [r for r in rows if r["split"] == "train"]
    test_r = [r for r in rows if r["split"] == "test"]

    all_t = [float(r["exact_target"]) for r in rows]
    lo, hi = min(all_t) - 0.12, max(all_t) + 0.12
    ax_l.plot([lo, hi], [lo, hi], color=C_GRAY, linestyle="--", linewidth=1.2, label="Ideal Parity y_hat = y")
    ax_l.scatter(
        [float(r["exact_target"]) for r in train_r],
        [float(r["trimodal_prediction"]) for r in train_r],
        color=C_BLUE,
        s=44,
        edgecolor=C_DARK,
        linewidth=0.6,
        label=f"Train (MSE={b4['train_mse']:.4f})",
        zorder=3,
    )
    ax_l.scatter(
        [float(r["exact_target"]) for r in test_r],
        [float(r["trimodal_prediction"]) for r in test_r],
        color=C_VERMILION,
        marker="D",
        s=46,
        edgecolor=C_DARK,
        linewidth=0.6,
        label=f"Held-Out Test (MSE={b4['test_mse']:.4f})",
        zorder=4,
    )
    ax_l.set_xlim(lo, hi)
    ax_l.set_ylim(lo, hi)
    ax_l.set_xlabel("Exact Two-Copy Functional Value")
    ax_l.set_ylabel("Planck 2 Tri-Modal Prediction")
    ax_l.set_title("(a) End-to-End Tri-Modal QML Parity")
    ax_l.legend(frameon=False, loc="upper left", fontsize=7.3)

    # Right panel: Authoritative Planck 2 Shot Budget Breakdown across all 4 Benchmarks
    b_names = ["Bench 1\nQiskit+Bell", "Bench 2\nQ-Mem vs EB", "Bench 3\nLinear Refine", "Bench 4\nTri-Modal"]
    b_shots = [
        int(qa["bench1_billed_shots"]),
        int(qa["bench2_billed_shots"]),
        int(qa["bench3_billed_shots"]),
        int(qa["bench4_billed_shots"]),
    ]
    x = np.arange(4)
    bars = ax_r.bar(x, b_shots, width=0.52, color=[C_SKY, C_BLUE, C_TEAL, C_PURPLE], edgecolor=C_DARK, linewidth=0.65)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(b_names, fontsize=7.5)
    ax_r.set_ylim(0, max(b_shots) * 1.25)
    ax_r.set_ylabel("Authoritative Billed Shots (/v1/auth/me)")
    ax_r.set_title(f"(b) Shot Audit (Total = {qa['authoritative_provider_billed_shots']} <= 4,500)")

    for bar, sv in zip(bars, b_shots):
        ax_r.text(
            bar.get_x() + 0.5 * bar.get_width(),
            sv + max(b_shots) * 0.025,
            f"{sv}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    fig.tight_layout(pad=1.0, w_pad=1.8)
    _save(fig, "fig4_trimodal_pipeline_and_budget")


def main() -> int:
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Missing live benchmark summary: {SUMMARY_PATH}")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    _configure_style()
    plot_fig1_bell_vs_cswap(summary)
    plot_fig2_coherent_memory_vs_controls(summary)
    plot_fig3_optical_iterative_refinement(summary)
    plot_fig4_trimodal_pipeline(summary)
    print(f"Generated 4 vector PDF + 300-DPI PNG figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
