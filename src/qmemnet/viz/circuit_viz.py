"""PennyLane-style quantum circuit inspection, Unicode/ASCII drawing, and pure-vector Matplotlib renderer."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..circuits.compiler import CutAnalysis, QuantumCircuitIR, count_effective_zz_cuts
from ..core.observables import Observable
from ..measurements import Hamiltonian, MeasurementProcess, PauliWord
from ..ops import (
    CCX,
    CNOT,
    CSWAP,
    CY,
    CZ,
    AdjointOperation,
    ControlledOperation,
    Hadamard,
    Identity,
    Operation,
    PauliX,
    PauliY,
    PauliZ,
    PhaseShift,
    RX,
    RY,
    RZ,
    S,
    SWAP,
    SX,
    Sdg,
    T,
    Tdg,
    U3,
    _param_to_float,
    pause_recording,
)
from ..qnode import CircuitTape, QNode, _compute_circuit_depth
from ..transforms.dag_zz_fuser import dag_zz_fuse


# ---------------------------------------------------------------------------
# Okabe-Ito colorblind-safe academic palettes (pure vector, zero raster)
# ---------------------------------------------------------------------------

_STYLES: dict[str, dict[str, str]] = {
    "nature": {
        "bg": "#FFFFFF",
        "wire": "#2C3E50",
        "text": "#1A1A1A",
        "clifford_fill": "#D6EAF8",
        "clifford_edge": "#0072B2",
        "rot_fill": "#FDEBD0",
        "rot_edge": "#E69F00",
        "entangle_fill": "#D1F2EB",
        "entangle_edge": "#009E73",
        "channel_fill": "#FADBD8",
        "channel_edge": "#D55E00",
        "meas_fill": "#EEF2F5",
        "meas_edge": "#34495E",
        "ctrl_dot": "#0072B2",
    },
    "minimal": {
        "bg": "#FFFFFF",
        "wire": "#222222",
        "text": "#111111",
        "clifford_fill": "#FFFFFF",
        "clifford_edge": "#222222",
        "rot_fill": "#F7F7F7",
        "rot_edge": "#333333",
        "entangle_fill": "#FFFFFF",
        "entangle_edge": "#0072B2",
        "channel_fill": "#FFF3F0",
        "channel_edge": "#D55E00",
        "meas_fill": "#F2F2F2",
        "meas_edge": "#222222",
        "ctrl_dot": "#111111",
    },
    "dark": {
        "bg": "#161B22",
        "wire": "#8B949E",
        "text": "#F0F6FC",
        "clifford_fill": "#1F3A56",
        "clifford_edge": "#56B4E9",
        "rot_fill": "#4A3614",
        "rot_edge": "#E69F00",
        "entangle_fill": "#134237",
        "entangle_edge": "#009E73",
        "channel_fill": "#4D2016",
        "channel_edge": "#D55E00",
        "meas_fill": "#262C36",
        "meas_edge": "#C9D1D9",
        "ctrl_dot": "#56B4E9",
    },
}


# ---------------------------------------------------------------------------
# Short gate labels, classification, and layered ASAP column layout
# ---------------------------------------------------------------------------

_SHORT_NAMES: dict[str, str] = {
    "Identity": "I",
    "PauliX": "X",
    "PauliY": "Y",
    "PauliZ": "Z",
    "Hadamard": "H",
    "S": "S",
    "Sdg": "S†",
    "T": "T",
    "Tdg": "T†",
    "SX": "√X",
    "SXdg": "√X†",
    "RX": "RX",
    "RY": "RY",
    "RZ": "RZ",
    "PhaseShift": "P",
    "Rot": "Rot",
    "U3": "U3",
    "GlobalPhase": "GPh",
    "CNOT": "X",
    "CZ": "Z",
    "CY": "Y",
    "SWAP": "SWAP",
    "ISWAP": "iSWAP",
    "ECR": "ECR",
    "IsingXX": "XX",
    "IsingYY": "YY",
    "IsingZZ": "ZZ",
    "CRX": "RX",
    "CRY": "RY",
    "CRZ": "RZ",
    "CPhase": "P",
    "CCX": "X",
    "Toffoli": "X",
    "CSWAP": "SWAP",
    "MultiControlledX": "X",
    "QubitUnitary": "U",
    "DepolarizingChannel": "Depol",
    "AmplitudeDamping": "AmpD",
    "PhaseDamping": "PhD",
    "BitFlip": "BitF",
    "PhaseFlip": "PhF",
    "ThermalRelaxation": "Therm",
    "DestructiveBellMap": "Bell",
    "TwoCopyPrepare": "2Copy",
    "MemoryReset": "|0⟩",
    "MidCircuitMeasure": "M",
}


def _ir_to_tape(ir: QuantumCircuitIR) -> CircuitTape:
    ops: list[Operation] = []
    with pause_recording():
        for g in ir.gates:
            name = str(g[0]).lower()
            if name == "barrier":
                continue
            if name == "id":
                ops.append(Identity(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "x":
                ops.append(PauliX(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "y":
                ops.append(PauliY(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "z":
                ops.append(PauliZ(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "h":
                ops.append(Hadamard(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "s":
                ops.append(S(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "sdg":
                ops.append(Sdg(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "t":
                ops.append(T(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "tdg":
                ops.append(Tdg(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "sx":
                ops.append(SX(int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "rx":
                ops.append(RX(float(g[2]), int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "ry":
                ops.append(RY(float(g[2]), int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "rz":
                ops.append(RZ(float(g[2]), int(g[1]), record=False))  # type: ignore[arg-type]
            elif name in ("p", "u1"):
                ops.append(PhaseShift(float(g[2]), int(g[1]), record=False))  # type: ignore[arg-type]
            elif name in ("u", "u3"):
                ops.append(U3(float(g[2]), float(g[3]), float(g[4]), int(g[1]), record=False))  # type: ignore[arg-type]
            elif name == "cx":
                ops.append(CNOT([int(g[1]), int(g[2])], record=False))  # type: ignore[arg-type]
            elif name == "cz":
                ops.append(CZ([int(g[1]), int(g[2])], record=False))  # type: ignore[arg-type]
            elif name == "cy":
                ops.append(CY([int(g[1]), int(g[2])], record=False))  # type: ignore[arg-type]
            elif name == "swap":
                ops.append(SWAP([int(g[1]), int(g[2])], record=False))  # type: ignore[arg-type]
            elif name == "ccx":
                ops.append(CCX([int(g[1]), int(g[2]), int(g[3])], record=False))  # type: ignore[arg-type]
            elif name == "cswap":
                ops.append(CSWAP([int(g[1]), int(g[2]), int(g[3])], record=False))  # type: ignore[arg-type]
    return CircuitTape(ops=ops, measurements=[], num_wires=ir.num_qubits, name=ir.name)


def _format_params(op: Operation, *, show_params: bool, decimals: int) -> str:
    if not show_params or not op.params:
        return ""
    parts: list[str] = []
    for p in op.params:
        try:
            v = _param_to_float(p)
            parts.append(f"{v:.{decimals}f}")
        except Exception:
            parts.append("θ")
    return "(" + ",".join(parts) + ")"


def _op_descriptor(op: Operation, *, show_params: bool = True, decimals: int = 2) -> dict[str, Any]:
    """Classify an Operation into controls, targets, swap_wires, label, and visual category."""
    if isinstance(op, AdjointOperation):
        base_desc = _op_descriptor(op.base, show_params=show_params, decimals=decimals)
        if not base_desc["label"].endswith("†"):
            base_desc["label"] = base_desc["label"] + "†"
        return base_desc

    if isinstance(op, ControlledOperation):
        base_desc = _op_descriptor(op.base, show_params=show_params, decimals=decimals)
        ctrls = tuple(op.control_wires)
        cvals = tuple(op.control_values)
        return {
            "kind": "controlled",
            "controls": ctrls,
            "control_values": cvals,
            "targets": tuple(op.base.wires),
            "label": base_desc["label"],
            "category": "entangle",
        }

    name = op.name
    short = _SHORT_NAMES.get(name, name[:6])
    p_str = _format_params(op, show_params=show_params, decimals=decimals)
    label = f"{short}{p_str}"

    if name in ("CNOT",):
        return {
            "kind": "cnot",
            "controls": (op.wires[0],),
            "control_values": (1,),
            "targets": (op.wires[1],),
            "label": "⊕",
            "category": "entangle",
        }
    if name in ("CCX", "Toffoli", "MultiControlledX"):
        return {
            "kind": "cnot",
            "controls": tuple(op.wires[:-1]),
            "control_values": (1,) * (len(op.wires) - 1),
            "targets": (op.wires[-1],),
            "label": "⊕",
            "category": "entangle",
        }
    if name == "CZ":
        return {
            "kind": "cz",
            "controls": (op.wires[0],),
            "control_values": (1,),
            "targets": (op.wires[1],),
            "label": "Z",
            "category": "entangle",
        }
    if name in ("CY", "CRX", "CRY", "CRZ", "CPhase"):
        return {
            "kind": "controlled",
            "controls": (op.wires[0],),
            "control_values": (1,),
            "targets": (op.wires[1],),
            "label": label,
            "category": "entangle",
        }
    if name == "SWAP":
        return {
            "kind": "swap",
            "controls": (),
            "control_values": (),
            "targets": tuple(op.wires),
            "label": "×",
            "category": "entangle",
        }
    if name == "CSWAP":
        return {
            "kind": "cswap",
            "controls": (op.wires[0],),
            "control_values": (1,),
            "targets": (op.wires[1], op.wires[2]),
            "label": "×",
            "category": "entangle",
        }
    if op.is_channel or name in ("MemoryReset", "MidCircuitMeasure"):
        return {
            "kind": "box",
            "controls": (),
            "control_values": (),
            "targets": tuple(op.wires),
            "label": label,
            "category": "channel",
        }
    if op.num_wires >= 2:
        return {
            "kind": "multi_box",
            "controls": (),
            "control_values": (),
            "targets": tuple(op.wires),
            "label": label,
            "category": "entangle",
        }

    category = "clifford" if op.is_clifford and not op.params else "rot"
    return {
        "kind": "box",
        "controls": (),
        "control_values": (),
        "targets": tuple(op.wires),
        "label": label,
        "category": category,
    }


def _schedule_columns(ops: Sequence[Operation], num_wires: int) -> list[list[Operation]]:
    """Assign operations to ASAP visual columns so vertical multi-qubit spans never collide."""
    columns: list[list[Operation]] = []
    occupied_spans: list[set[int]] = []

    for op in ops:
        if not op.wires:
            continue
        lo, hi = min(op.wires), max(op.wires)
        span = set(range(lo, hi + 1))

        # Place in the earliest column >= last column touching any wire in op.wires
        # without colliding with any column's occupied vertical span
        min_col = 0
        for c_idx in range(len(columns) - 1, -1, -1):
            if any(w in occupied_spans[c_idx] for w in op.wires):
                min_col = c_idx + 1
                break

        placed = False
        for c_idx in range(min_col, len(columns)):
            if not (occupied_spans[c_idx] & span):
                columns[c_idx].append(op)
                occupied_spans[c_idx].update(span)
                placed = True
                break
        if not placed:
            columns.append([op])
            occupied_spans.append(set(span))
    _ = num_wires
    return columns


def _measurement_labels_per_wire(tape: CircuitTape) -> dict[int, list[str]]:
    """Map each wire to concise measurement badge strings."""
    n = tape.num_wires
    per_wire: dict[int, list[str]] = {w: [] for w in range(n)}
    for m in tape.measurements:
        rt = m.return_type
        if rt == "expval":
            if isinstance(m.obs, Operation):
                lbl = f"⟨{_SHORT_NAMES.get(m.obs.name, m.obs.name)}⟩"
                for w in m.obs.wires:
                    per_wire[w].append(lbl)
            elif isinstance(m.obs, PauliWord):
                for w, sym in m.obs.paulis.items():
                    per_wire[w].append(f"⟨{sym}⟩")
            elif isinstance(m.obs, Hamiltonian):
                ws = m.obs.wires or tuple(range(n))
                for w in ws:
                    per_wire[w].append("⟨H⟩")
            else:
                ws = m.wires or tuple(range(n))
                for w in ws:
                    per_wire[w].append("⟨O⟩")
        elif rt == "var":
            ws = m.wires or tuple(range(n))
            for w in ws:
                per_wire[w].append("Var")
        elif rt == "probs":
            ws = m.wires or tuple(range(n))
            for w in ws:
                per_wire[w].append("Pr")
        elif rt == "counts":
            ws = m.wires or tuple(range(n))
            for w in ws:
                per_wire[w].append("Cnt")
        elif rt == "sample":
            ws = m.wires or tuple(range(n))
            for w in ws:
                per_wire[w].append("Smp")
        elif rt == "state":
            for w in range(n):
                per_wire[w].append("|ψ⟩")
        elif rt == "density_matrix":
            ws = m.wires or tuple(range(n))
            for w in ws:
                per_wire[w].append("ρ")
        elif rt == "bell_overlap":
            wa = m.extra.get("wires_a", ())
            wb = m.extra.get("wires_b", ())
            for w in wa:
                per_wire[w].append("BellA")
            for w in wb:
                per_wire[w].append("BellB")
        elif rt == "purity":
            ws = m.wires or tuple(range(n))
            for w in ws:
                per_wire[w].append("Trρ²")
        elif rt == "mutual_info":
            ws = m.wires or tuple(range(n))
            for w in ws:
                per_wire[w].append("I(A:B)")
    return per_wire


# ---------------------------------------------------------------------------
# 1. Unicode / ASCII Circuit Renderer: draw()
# ---------------------------------------------------------------------------


def _render_tape_text(tape: CircuitTape, *, show_params: bool = True, decimals: int = 2) -> str:
    sample_tape = tape.unroll_batch()[0] if tape.batch_size is not None else tape
    n = sample_tape.num_wires
    columns = _schedule_columns(sample_tape.operations, n)

    prefix_w = len(f"q{n - 1}")
    wire_lines: list[list[str]] = [[f"q{w}".rjust(prefix_w) + ": ─"] for w in range(n)]
    inter_lines: list[list[str]] = [[" " * (prefix_w + 3)] for _ in range(max(0, n - 1))]

    for col_ops in columns:
        # Build token for every wire in this column
        wire_tokens: dict[int, str] = {}
        connectors: set[tuple[int, int]] = set()

        for op in col_ops:
            desc = _op_descriptor(op, show_params=show_params, decimals=decimals)
            kind = desc["kind"]
            all_w = op.wires
            lo, hi = min(all_w), max(all_w)
            for mid in range(lo, hi):
                connectors.add((mid, mid + 1))

            if kind == "cnot":
                for cw, cv in zip(desc["controls"], desc["control_values"]):
                    wire_tokens[cw] = "●" if cv == 1 else "○"
                wire_tokens[desc["targets"][0]] = "⊕"
            elif kind == "cz":
                wire_tokens[desc["controls"][0]] = "●"
                wire_tokens[desc["targets"][0]] = "●"
            elif kind == "controlled":
                for cw, cv in zip(desc["controls"], desc["control_values"]):
                    wire_tokens[cw] = "●" if cv == 1 else "○"
                for tw in desc["targets"]:
                    wire_tokens[tw] = f"[{desc['label']}]"
            elif kind == "swap":
                for tw in desc["targets"]:
                    wire_tokens[tw] = "×"
            elif kind == "cswap":
                wire_tokens[desc["controls"][0]] = "●"
                for tw in desc["targets"]:
                    wire_tokens[tw] = "×"
            elif kind == "multi_box":
                for tw in desc["targets"]:
                    wire_tokens[tw] = f"[{desc['label']}]"
            else:
                for tw in desc["targets"]:
                    wire_tokens[tw] = f"[{desc['label']}]"

        col_width = max((len(tok) for tok in wire_tokens.values()), default=1)
        col_width = max(col_width, 3)
        center = col_width // 2

        # Determine which wires have a vertical connector passing through them
        crossing_wires: set[int] = set()
        for a, b in connectors:
            crossing_wires.add(a)
            crossing_wires.add(b)

        for w in range(n):
            if w in wire_tokens:
                tok = wire_tokens[w]
                pad_tot = col_width - len(tok)
                pad_l = pad_tot // 2
                pad_r = pad_tot - pad_l
                cell = ("─" * pad_l) + tok + ("─" * pad_r)
            else:
                has_up = (w - 1, w) in connectors
                has_dn = (w, w + 1) in connectors
                if has_up and has_dn:
                    cell = ("─" * center) + "┼" + ("─" * (col_width - center - 1))
                else:
                    cell = "─" * col_width
            wire_lines[w].append("─" + cell + "─")

        for w in range(n - 1):
            if (w, w + 1) in connectors:
                inter = " " + (" " * center) + "│" + (" " * (col_width - center - 1)) + " "
            else:
                inter = " " * (col_width + 2)
            inter_lines[w].append(inter)

    # Append measurements on right edge
    meas_map = _measurement_labels_per_wire(sample_tape)
    has_meas = any(meas_map[w] for w in range(n))
    for w in range(n):
        if has_meas and meas_map[w]:
            badges = ",".join(dict.fromkeys(meas_map[w]))
            wire_lines[w].append(f"─┤ {badges}")
        else:
            wire_lines[w].append("─")

    # Assemble interleaved wire and vertical-connector rows
    out_rows: list[str] = []
    for w in range(n):
        out_rows.append("".join(wire_lines[w]).rstrip())
        if w < n - 1:
            inter_str = "".join(inter_lines[w]).rstrip()
            if inter_str.strip():
                out_rows.append(inter_str)
            else:
                out_rows.append("")
    return "\n".join(out_rows)


def draw(
    qnode_or_tape: QNode | CircuitTape | QuantumCircuitIR,
    *,
    show_params: bool = True,
    decimals: int = 2,
) -> Callable[..., str] | str:
    """Render a quantum circuit as a clean Unicode/ASCII diagram.

    Supports both direct ``draw(tape) -> str`` and PennyLane-style ``draw(qnode)(*args, **kwargs) -> str``.
    """
    if isinstance(qnode_or_tape, CircuitTape):
        return _render_tape_text(qnode_or_tape, show_params=show_params, decimals=decimals)
    if isinstance(qnode_or_tape, QuantumCircuitIR):
        return _render_tape_text(_ir_to_tape(qnode_or_tape), show_params=show_params, decimals=decimals)
    if isinstance(qnode_or_tape, QNode):
        def _drawer(*args: Any, **kwargs: Any) -> str:
            tape = qnode_or_tape.construct_tape(*args, **kwargs)
            return _render_tape_text(tape, show_params=show_params, decimals=decimals)
        return _drawer
    raise TypeError(f"draw() expects a QNode, CircuitTape, or QuantumCircuitIR, got {type(qnode_or_tape).__name__}")


# ---------------------------------------------------------------------------
# 2. Pure-Vector Matplotlib Renderer: draw_mpl()
# ---------------------------------------------------------------------------


def _render_tape_mpl(
    tape: CircuitTape,
    *,
    style: str = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> tuple[Any, Any]:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Circle, FancyBboxPatch

    pal = _STYLES.get(str(style).strip().lower(), _STYLES["nature"])
    sample_tape = tape.unroll_batch()[0] if tape.batch_size is not None else tape
    n = sample_tape.num_wires
    columns = _schedule_columns(sample_tape.operations, n)
    meas_map = _measurement_labels_per_wire(sample_tape)
    has_meas = any(meas_map[w] for w in range(n))

    n_cols = len(columns) + (1 if has_meas else 0)
    col_step = 1.45
    row_step = 0.85

    if figsize is None:
        fig_w = max(4.2, min(14.0, 1.4 + n_cols * 0.92))
        fig_h = max(1.6, min(10.0, 0.75 + n * 0.62))
        figsize = (fig_w, fig_h)

    rc_ctx = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "none",
    }

    with matplotlib.rc_context(rc_ctx):
        fig, ax = plt.subplots(figsize=figsize, dpi=150)
        fig.patch.set_facecolor(pal["bg"])
        ax.set_facecolor(pal["bg"])

        x_start = 0.0
        x_end = 0.9 + max(1, n_cols) * col_step

        # Horizontal qubit wires + crisp labels
        for w in range(n):
            y = (n - 1 - w) * row_step
            ax.plot([x_start, x_end], [y, y], color=pal["wire"], linewidth=1.25, zorder=1)
            ax.text(
                x_start - 0.16,
                y,
                f"$q_{{{w}}}$",
                ha="right",
                va="center",
                fontsize=10.0,
                color=pal["text"],
                zorder=4,
            )

        # Draw each scheduled column
        for c_idx, col_ops in enumerate(columns):
            cx = 0.95 + c_idx * col_step
            for op in col_ops:
                desc = _op_descriptor(op, show_params=True, decimals=2)
                kind = desc["kind"]
                cat = desc["category"]
                fill_c = pal[f"{cat}_fill"]
                edge_c = pal[f"{cat}_edge"]
                all_w = op.wires
                y_coords = [(n - 1 - w) * row_step for w in all_w]

                # Vertical connector line for multi-qubit ops
                if len(all_w) >= 2:
                    ax.plot(
                        [cx, cx],
                        [min(y_coords), max(y_coords)],
                        color=edge_c,
                        linewidth=1.6,
                        zorder=2,
                    )

                if kind in ("cnot", "cz", "controlled", "cswap"):
                    # Control dots
                    for cw, cv in zip(desc["controls"], desc["control_values"]):
                        cy = (n - 1 - cw) * row_step
                        dot = Circle(
                            (cx, cy),
                            radius=0.085,
                            facecolor=edge_c if cv == 1 else pal["bg"],
                            edgecolor=edge_c,
                            linewidth=1.5,
                            zorder=4,
                        )
                        ax.add_patch(dot)

                    if kind == "cnot":
                        ty = (n - 1 - desc["targets"][0]) * row_step
                        r = 0.18
                        ring = Circle((cx, ty), radius=r, facecolor=pal["bg"], edgecolor=edge_c, linewidth=1.6, zorder=4)
                        ax.add_patch(ring)
                        ax.plot([cx - r, cx + r], [ty, ty], color=edge_c, linewidth=1.5, zorder=5)
                        ax.plot([cx, cx], [ty - r, ty + r], color=edge_c, linewidth=1.5, zorder=5)
                    elif kind == "cz":
                        ty = (n - 1 - desc["targets"][0]) * row_step
                        dot2 = Circle((cx, ty), radius=0.085, facecolor=edge_c, edgecolor=edge_c, linewidth=1.5, zorder=4)
                        ax.add_patch(dot2)
                    elif kind == "cswap":
                        for tw in desc["targets"]:
                            ty = (n - 1 - tw) * row_step
                            d = 0.12
                            ax.plot([cx - d, cx + d], [ty - d, ty + d], color=edge_c, linewidth=1.7, zorder=5)
                            ax.plot([cx - d, cx + d], [ty + d, ty - d], color=edge_c, linewidth=1.7, zorder=5)
                    else:
                        lbl = desc["label"]
                        bw = min(1.22, max(0.54, 0.125 * len(lbl) + 0.24))
                        bh = 0.46
                        for tw in desc["targets"]:
                            ty = (n - 1 - tw) * row_step
                            box = FancyBboxPatch(
                                (cx - 0.5 * bw, ty - 0.5 * bh),
                                bw,
                                bh,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                facecolor=fill_c,
                                edgecolor=edge_c,
                                linewidth=1.4,
                                zorder=4,
                            )
                            ax.add_patch(box)
                            ax.text(cx, ty, lbl, ha="center", va="center", fontsize=8.2, color=pal["text"], zorder=5)
                elif kind == "swap":
                    for tw in desc["targets"]:
                        ty = (n - 1 - tw) * row_step
                        d = 0.12
                        ax.plot([cx - d, cx + d], [ty - d, ty + d], color=edge_c, linewidth=1.7, zorder=5)
                        ax.plot([cx - d, cx + d], [ty + d, ty - d], color=edge_c, linewidth=1.7, zorder=5)
                else:
                    lbl = desc["label"]
                    bw = min(1.22, max(0.54, 0.125 * len(lbl) + 0.24))
                    bh = 0.46
                    # If multi-qubit contiguous wires, draw a single spanning gate box; else per-wire boxes
                    tws = sorted(desc["targets"])
                    if len(tws) >= 2 and tws == list(range(tws[0], tws[-1] + 1)):
                        y_bot = (n - 1 - tws[-1]) * row_step - 0.5 * bh
                        y_top = (n - 1 - tws[0]) * row_step + 0.5 * bh
                        box = FancyBboxPatch(
                            (cx - 0.5 * bw, y_bot),
                            bw,
                            y_top - y_bot,
                            boxstyle="round,pad=0.03,rounding_size=0.08",
                            facecolor=fill_c,
                            edgecolor=edge_c,
                            linewidth=1.4,
                            zorder=4,
                        )
                        ax.add_patch(box)
                        ax.text(
                            cx,
                            0.5 * (y_bot + y_top),
                            lbl,
                            ha="center",
                            va="center",
                            fontsize=8.3,
                            color=pal["text"],
                            zorder=5,
                        )
                    else:
                        for tw in tws:
                            ty = (n - 1 - tw) * row_step
                            box = FancyBboxPatch(
                                (cx - 0.5 * bw, ty - 0.5 * bh),
                                bw,
                                bh,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                facecolor=fill_c,
                                edgecolor=edge_c,
                                linewidth=1.4,
                                zorder=4,
                            )
                            ax.add_patch(box)
                            ax.text(cx, ty, lbl, ha="center", va="center", fontsize=8.2, color=pal["text"], zorder=5)

        # Draw pure-vector measurement boxes on final column
        if has_meas:
            mx = 0.95 + len(columns) * col_step
            bw, bh = 0.68, 0.46
            for w in range(n):
                if not meas_map[w]:
                    continue
                ty = (n - 1 - w) * row_step
                box = FancyBboxPatch(
                    (mx - 0.5 * bw, ty - 0.5 * bh),
                    bw,
                    bh,
                    boxstyle="round,pad=0.03,rounding_size=0.06",
                    facecolor=pal["meas_fill"],
                    edgecolor=pal["meas_edge"],
                    linewidth=1.35,
                    zorder=4,
                )
                ax.add_patch(box)
                # Pure-vector measurement meter arc + needle
                arc = Arc(
                    (mx, ty - 0.11),
                    width=0.34,
                    height=0.28,
                    angle=0.0,
                    theta1=15.0,
                    theta2=165.0,
                    color=pal["meas_edge"],
                    linewidth=1.1,
                    zorder=5,
                )
                ax.add_patch(arc)
                ax.plot([mx, mx + 0.12], [ty - 0.11, ty + 0.08], color=pal["meas_edge"], linewidth=1.1, zorder=5)
                badge = ",".join(dict.fromkeys(meas_map[w]))
                ax.text(
                    mx + 0.5 * bw + 0.12,
                    ty,
                    badge,
                    ha="left",
                    va="center",
                    fontsize=8.0,
                    color=pal["text"],
                    zorder=5,
                )

        ax.set_xlim(x_start - 0.65, x_end + (1.05 if has_meas else 0.25))
        ax.set_ylim(-0.55, (n - 1) * row_step + 0.55)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")
        fig.tight_layout(pad=0.25)

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight", facecolor=pal["bg"])

    return fig, ax


def draw_mpl(
    qnode_or_tape: QNode | CircuitTape | QuantumCircuitIR,
    *,
    style: str = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> Callable[..., tuple[Any, Any]] | tuple[Any, Any]:
    """Render a publication-grade pure-vector Matplotlib circuit diagram (Okabe-Ito, Type-42 fonts).

    Supports both direct ``draw_mpl(tape) -> (fig, ax)`` and PennyLane-style
    ``draw_mpl(qnode)(*args, **kwargs) -> (fig, ax)``.
    """
    if isinstance(qnode_or_tape, CircuitTape):
        return _render_tape_mpl(qnode_or_tape, style=style, figsize=figsize, save_path=save_path)
    if isinstance(qnode_or_tape, QuantumCircuitIR):
        return _render_tape_mpl(_ir_to_tape(qnode_or_tape), style=style, figsize=figsize, save_path=save_path)
    if isinstance(qnode_or_tape, QNode):
        def _mpl_drawer(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
            tape = qnode_or_tape.construct_tape(*args, **kwargs)
            return _render_tape_mpl(tape, style=style, figsize=figsize, save_path=save_path)
        return _mpl_drawer
    raise TypeError(f"draw_mpl() expects a QNode, CircuitTape, or QuantumCircuitIR, got {type(qnode_or_tape).__name__}")


# ---------------------------------------------------------------------------
# 3. Comprehensive Circuit Resource Profiler: specs()
# ---------------------------------------------------------------------------


def _estimate_measurement_groups(tape: CircuitTape) -> int:
    if not tape.measurements:
        return 1
    n = tape.num_wires
    n_groups = 0
    saw_z_basis = False
    for m in tape.measurements:
        rt = m.return_type
        if rt in ("probs", "counts") or (rt == "sample" and m.obs is None):
            if not saw_z_basis:
                n_groups += 1
                saw_z_basis = True
        elif rt == "bell_overlap":
            n_groups += 1
        elif rt in ("expval", "var", "sample"):
            obs = m.obs
            if isinstance(obs, Hamiltonian):
                n_groups += max(1, len(obs.bell_frame_groups(num_qubits=n)))
            elif isinstance(obs, Observable):
                ham = Hamiltonian.from_pauli_dict(obs.decompose_pauli())
                n_groups += max(1, len(ham.bell_frame_groups(num_qubits=n)))
            else:
                n_groups += 1
        else:
            n_groups += 1
    return max(1, n_groups)


def _compute_tape_specs(
    tape: CircuitTape,
    *,
    device: Any | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    sample_tape = tape.unroll_batch()[0] if tape.batch_size is not None else tape
    exp_tape = sample_tape.expand()
    num_wires = int(exp_tape.num_wires)
    gate_counts = dict(sorted(Counter(op.name for op in exp_tape.operations).items()))
    total_gates = len(exp_tape.operations)
    depth = _compute_circuit_depth(exp_tape.operations, num_wires)
    trainable_params = len(sample_tape.trainable_params)
    has_channels = any(op.is_channel for op in exp_tape.operations)

    raw_cut_info: CutAnalysis | None = None
    fused_cut_info: CutAnalysis | None = None
    if not has_channels:
        try:
            ir = exp_tape.to_circuit_ir()
            raw_cut_info = count_effective_zz_cuts(ir)
            fused_ir = dag_zz_fuse(ir)
            fused_cut_info = count_effective_zz_cuts(fused_ir)
        except Exception:
            raw_cut_info = None
            fused_cut_info = None

    if fused_cut_info is not None:
        two_q = int(fused_cut_info.two_qubit_gates)
        eff_cuts: int | None = int(fused_cut_info.effective_cuts)
        mode = str(fused_cut_info.predicted_execution_mode)
        is_cliff = bool(fused_cut_info.is_pure_clifford)
    else:
        two_q = sum(1 for o in exp_tape.operations if o.num_wires >= 2)
        eff_cuts = None
        mode = "MIXED_CHANNEL_SIMULATOR" if has_channels else "EXACT_SIMULATOR"
        is_cliff = False

    # Spatial packing capacity on Ojanvu Planck 2 (336 wires, k_eff <= 5 non-Clifford cuts)
    if eff_cuts is None:
        packing = 1
    elif eff_cuts == 0:
        packing = max(1, 336 // max(1, num_wires))
    elif eff_cuts <= 5:
        packing = max(1, min(336 // max(1, num_wires), 5 // eff_cuts))
    else:
        packing = 1

    shots_per_circ = getattr(device, "shots", None) if device is not None else None
    n_groups = _estimate_measurement_groups(sample_tape)
    batch_mult = max(1, int(tape.batch_size or 1))
    est_shots = 0 if shots_per_circ is None else int(shots_per_circ) * n_groups * batch_mult

    return {
        "name": name or tape.name,
        "device": getattr(device, "name", None) if device is not None else None,
        "num_wires": num_wires,
        "total_gates": total_gates,
        "gate_counts": gate_counts,
        "two_qubit_gates": two_q,
        "depth": depth,
        "trainable_params": trainable_params,
        "effective_cuts": eff_cuts,
        "raw_effective_cuts": int(raw_cut_info.effective_cuts) if raw_cut_info is not None else None,
        "is_pure_clifford": is_cliff,
        "predicted_execution_mode": mode,
        "estimated_shots_per_eval": est_shots,
        "recommended_packing_factor": packing,
        "measurements": [m.return_type for m in sample_tape.measurements],
    }


def specs(
    qnode_or_tape: QNode | CircuitTape | QuantumCircuitIR,
) -> Callable[..., dict[str, Any]] | dict[str, Any]:
    """Profile exact circuit resources, Planck 2 cut count, execution mode, and packing factor.

    Supports both direct ``specs(tape) -> dict`` and PennyLane-style ``specs(qnode)(*args, **kwargs) -> dict``.
    """
    if isinstance(qnode_or_tape, CircuitTape):
        return _compute_tape_specs(qnode_or_tape)
    if isinstance(qnode_or_tape, QuantumCircuitIR):
        return _compute_tape_specs(_ir_to_tape(qnode_or_tape), name=qnode_or_tape.name)
    if isinstance(qnode_or_tape, QNode):
        def _profiler(*args: Any, **kwargs: Any) -> dict[str, Any]:
            tape = qnode_or_tape.construct_tape(*args, **kwargs)
            return _compute_tape_specs(tape, device=qnode_or_tape.device, name=qnode_or_tape.__name__)
        return _profiler
    raise TypeError(f"specs() expects a QNode, CircuitTape, or QuantumCircuitIR, got {type(qnode_or_tape).__name__}")


__all__ = [
    "draw",
    "draw_mpl",
    "specs",
]
