"""OpenQASM 3.0 bidirectional compiler and zero-hard-dependency multi-vendor QPU adapters."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..circuits.compiler import QuantumCircuitIR
from ..core.observables import group_qwc_pauli_terms
from ..core.resources import ShotBudgetGuard
from ..measurements import (
    BellFrameGroup,
    Hamiltonian,
    MeasurementProcess,
    bell_eigenvalue_from_bits,
    counts as counts_measurement,
)
from ..ops import (
    CNOT,
    CPhase,
    CRX,
    CRY,
    CRZ,
    CSWAP,
    CY,
    CZ,
    ECR,
    GlobalPhase,
    Hadamard,
    ISWAP,
    Identity,
    IsingXX,
    IsingYY,
    IsingZZ,
    MemoryReset,
    MidCircuitMeasure,
    Operation,
    PauliX,
    PauliY,
    PauliZ,
    PhaseShift,
    RX,
    RY,
    RZ,
    Rot,
    S,
    SWAP,
    SX,
    SXdg,
    Sdg,
    T,
    Tdg,
    Toffoli,
    U3,
    _param_to_float,
    pause_recording,
)
from ..qnode import CircuitTape
from .base import QuantumDevice
from .ojanvu_device import (
    _counts_to_probs,
    _counts_to_wire_order_dict,
    _little_to_wire_bits,
    _obs_to_hamiltonian_dev,
)


# ---------------------------------------------------------------------------
# Safe AST Angle Evaluation & Full-Precision IEEE-754 Angle Formatting
# ---------------------------------------------------------------------------

_QASM3_QUBIT_ARR_RE = re.compile(r"^\s*qubit\s*\[\s*(\d+)\s*\]\s*([A-Za-z_]\w*)\s*$")
_QASM3_QUBIT_SINGLE_RE = re.compile(r"^\s*qubit\s+([A-Za-z_]\w*)\s*$")
_QASM3_BIT_ARR_RE = re.compile(r"^\s*bit\s*\[\s*(\d+)\s*\]\s*([A-Za-z_]\w*)\s*$")
_QASM3_BIT_SINGLE_RE = re.compile(r"^\s*bit\s+([A-Za-z_]\w*)\s*$")
_QASM2_QREG_RE = re.compile(r"^\s*qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*$")
_QASM2_CREG_RE = re.compile(r"^\s*creg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*$")

_QASM3_MEAS_ASSIGN_RE = re.compile(
    r"^\s*([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*=\s*measure\s+([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*$"
)
_QASM2_MEAS_ARROW_RE = re.compile(
    r"^\s*measure\s+([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*->\s*([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*$"
)
_QASM3_MEAS_BARE_RE = re.compile(
    r"^\s*measure\s+([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*$"
)
_RESET_RE = re.compile(r"^\s*reset\s+([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*$")
_IDENT_PREFIX_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*(.*)$")
_WIRE_REF_RE = re.compile(r"^\s*([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?\s*$")


def _parse_balanced_gate_stmt(stmt: str) -> tuple[str, list[str], str]:
    """Parse ``gate_name[(p0, p1, ...)] wire_args`` supporting arbitrarily nested angle parentheses."""
    m = _IDENT_PREFIX_RE.match(stmt)
    if not m:
        raise ValueError(f"Cannot parse OpenQASM 3.0 statement: {stmt!r}")
    gname = m.group(1)
    rest = m.group(2).strip()
    param_exprs: list[str] = []
    if rest.startswith("("):
        depth = 0
        close_idx = -1
        for idx, ch in enumerate(rest):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_idx = idx
                    break
        if close_idx < 0:
            raise ValueError(f"Unbalanced parentheses in OpenQASM 3.0 statement: {stmt!r}")
        inner = rest[1:close_idx].strip()
        if inner:
            # Split at top-level commas only
            cur: list[str] = []
            d2 = 0
            for ch in inner:
                if ch == "(":
                    d2 += 1
                    cur.append(ch)
                elif ch == ")":
                    d2 -= 1
                    cur.append(ch)
                elif ch == "," and d2 == 0:
                    param_exprs.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
            param_exprs.append("".join(cur).strip())
        arg_blob = rest[close_idx + 1 :].strip()
    else:
        arg_blob = rest
    return gname, param_exprs, arg_blob


def _fmt_angle_exact(theta: float) -> str:
    """Format an angle with full IEEE-754 double-precision round-trip fidelity (17 sig figs)."""
    val = float(theta)
    if not math.isfinite(val):
        raise ValueError(f"Gate angle must be finite, got {theta!r}")
    if abs(val) < 1e-16:
        val = 0.0
    return f"{val:.17g}"


def safe_eval_qasm3_angle(expr: str) -> float:
    """Safely evaluate an OpenQASM 3.0 arithmetic angle expression via Python AST (zero ``eval``)."""
    s = str(expr).strip()
    if not s or len(s) > 256:
        raise ValueError(f"Invalid OpenQASM 3.0 angle expression: {expr!r}")
    tree = ast.parse(s, mode="eval")
    constants = {
        "pi": math.pi,
        "tau": math.tau,
        "euler": math.e,
        "e": math.e,
    }

    def _walk(node: ast.AST, depth: int = 0) -> float:
        if depth > 32:
            raise ValueError("Angle AST nesting depth exceeded")
        if isinstance(node, ast.Expression):
            return _walk(node.body, depth + 1)
        if (
            isinstance(node, ast.Constant)
            and not isinstance(node.value, bool)
            and isinstance(node.value, (int, float))
        ):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite numeric constant in angle")
            return val
        if isinstance(node, ast.Name) and node.id in constants:
            return constants[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _walk(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
        if isinstance(node, ast.BinOp):
            left = _walk(node.left, depth + 1)
            right = _walk(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if abs(right) < 1e-30:
                    raise ValueError("Division by zero in OpenQASM 3.0 angle expression")
                return left / right
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100:
                    raise ValueError("Exponent magnitude too large in angle expression")
                return float(left**right)
        raise ValueError(f"Unsupported OpenQASM 3.0 angle expression: {expr!r}")

    out = _walk(tree)
    if not math.isfinite(out):
        raise ValueError(f"Evaluated OpenQASM 3.0 angle is non-finite: {expr!r}")
    return out


# ---------------------------------------------------------------------------
# Bidirectional OpenQASM 3.0 <-> CircuitTape Compiler
# ---------------------------------------------------------------------------

def _ir_gate_to_qasm3_line(gate: tuple[object, ...]) -> str | None:
    g = str(gate[0]).strip().lower()
    if g in ("barrier",):
        return None
    if g in ("id", "i"):
        return f"id q[{int(gate[1])}];"  # type: ignore[arg-type]
    if g in ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
        return f"{g} q[{int(gate[1])}];"  # type: ignore[arg-type]
    if g in ("rx", "ry", "rz", "p"):
        return f"{g}({_fmt_angle_exact(float(gate[2]))}) q[{int(gate[1])}];"  # type: ignore[arg-type]
    if g == "u1":
        return f"p({_fmt_angle_exact(float(gate[2]))}) q[{int(gate[1])}];"  # type: ignore[arg-type]
    if g in ("u", "u3"):
        th, ph, lm = float(gate[2]), float(gate[3]), float(gate[4])  # type: ignore[arg-type]
        return (
            f"U({_fmt_angle_exact(th)}, {_fmt_angle_exact(ph)}, {_fmt_angle_exact(lm)}) "
            f"q[{int(gate[1])}];"  # type: ignore[arg-type]
        )
    if g in ("cx", "cy", "cz", "swap"):
        return f"{g} q[{int(gate[1])}], q[{int(gate[2])}];"  # type: ignore[arg-type]
    if g == "rzz":
        return f"rzz({_fmt_angle_exact(float(gate[3]))}) q[{int(gate[1])}], q[{int(gate[2])}];"  # type: ignore[arg-type]
    if g in ("ccx", "cswap"):
        return f"{g} q[{int(gate[1])}], q[{int(gate[2])}], q[{int(gate[3])}];"  # type: ignore[arg-type]
    raise ValueError(f"Unsupported IR gate for OpenQASM 3.0 export: {gate!r}")


def _op_to_qasm3_lines(op: Operation) -> tuple[list[str], bool]:
    """Translate a QMemNet ``Operation`` into OpenQASM 3.0 statements.

    Returns ``(lines, needs_classical_register)``.
    """
    if isinstance(op, GlobalPhase):
        # OpenQASM 3.0 built-in global phase: GlobalPhase(phi) = exp(-i * phi) * I
        phi = _param_to_float(op.params[0])
        if abs(phi) > 1e-16:
            return [f"gphase({_fmt_angle_exact(-phi)});"], False
        return [], False

    if isinstance(op, MemoryReset):
        return [f"reset q[{w}];" for w in op.wires], False

    if isinstance(op, MidCircuitMeasure):
        lines: list[str] = []
        for w in op.wires:
            lines.append(f"c[{w}] = measure q[{w}];")
            if op.reset:
                lines.append(f"reset q[{w}];")
        return lines, True

    if op.is_channel:
        raise ValueError(
            f"Cannot export non-unitary Kraus channel {op.name!r} to OpenQASM 3.0"
        )

    # Emit native OpenQASM 3.0 stdgates directly to preserve zero-global-phase unitaries
    if isinstance(op, PhaseShift):
        return [f"p({_fmt_angle_exact(_param_to_float(op.params[0]))}) q[{op.wires[0]}];"], False
    if isinstance(op, U3):
        th, ph, lm = op.float_params()
        return [
            f"U({_fmt_angle_exact(th)}, {_fmt_angle_exact(ph)}, {_fmt_angle_exact(lm)}) q[{op.wires[0]}];"
        ], False
    if isinstance(op, SX):
        return [f"sx q[{op.wires[0]}];"], False
    if isinstance(op, IsingZZ):
        return [
            f"rzz({_fmt_angle_exact(_param_to_float(op.params[0]))}) q[{op.wires[0]}], q[{op.wires[1]}];"
        ], False
    if isinstance(op, CPhase):
        return [
            f"cp({_fmt_angle_exact(_param_to_float(op.params[0]))}) q[{op.wires[0]}], q[{op.wires[1]}];"
        ], False
    if isinstance(op, CRX):
        return [
            f"crx({_fmt_angle_exact(_param_to_float(op.params[0]))}) q[{op.wires[0]}], q[{op.wires[1]}];"
        ], False
    if isinstance(op, CRY):
        return [
            f"cry({_fmt_angle_exact(_param_to_float(op.params[0]))}) q[{op.wires[0]}], q[{op.wires[1]}];"
        ], False
    if isinstance(op, CRZ):
        return [
            f"crz({_fmt_angle_exact(_param_to_float(op.params[0]))}) q[{op.wires[0]}], q[{op.wires[1]}];"
        ], False
    if isinstance(op, CY):
        return [f"cy q[{op.wires[0]}], q[{op.wires[1]}];"], False

    # Lower all remaining operations via op.to_ir_gates()
    out_lines: list[str] = []
    for ir_gate in op.to_ir_gates():
        ln = _ir_gate_to_qasm3_line(ir_gate)
        if ln is not None:
            out_lines.append(ln)
    return out_lines, False


def tape_to_openqasm3(
    tape: CircuitTape | QuantumCircuitIR,
    *,
    include_measurements: bool = True,
) -> str:
    """Emit standard OpenQASM 3.0 source from a ``CircuitTape`` or ``QuantumCircuitIR``."""
    if isinstance(tape, QuantumCircuitIR):
        n = tape.num_qubits
        body_lines: list[str] = []
        for g in tape.gates:
            ln = _ir_gate_to_qasm3_line(g)
            if ln is not None:
                body_lines.append(ln)
        needs_creg = include_measurements
    elif isinstance(tape, CircuitTape):
        n = tape.num_wires
        body_lines = []
        needs_creg = include_measurements
        for op in tape.operations:
            lines, op_needs_c = _op_to_qasm3_lines(op)
            body_lines.extend(lines)
            needs_creg = needs_creg or op_needs_c
    else:
        raise TypeError(f"Expected CircuitTape or QuantumCircuitIR, got {type(tape).__name__}")

    header = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{n}] q;",
    ]
    if needs_creg:
        header.append(f"bit[{n}] c;")
    out = header + body_lines
    if include_measurements:
        out.append("c = measure q;")
    return "\n".join(out) + "\n"


def _strip_qasm_comments(source: str) -> str:
    # Remove /* ... */ block comments first, then // line comments
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    lines = [ln.split("//", 1)[0] for ln in no_block.splitlines()]
    return "\n".join(lines)


def _resolve_wire_refs(
    arg_blob: str,
    qregs: Mapping[str, tuple[int, int]],
) -> list[list[int]]:
    """Resolve OpenQASM wire operands into lists of wire indices (supporting broadcast registers)."""
    resolved: list[list[int]] = []
    for raw_arg in arg_blob.split(","):
        m = _WIRE_REF_RE.match(raw_arg)
        if not m:
            raise ValueError(f"Unsupported OpenQASM 3.0 wire argument: {raw_arg!r}")
        rname = m.group(1)
        idx_str = m.group(2)
        if rname not in qregs:
            raise ValueError(f"Unknown quantum register {rname!r} in argument {raw_arg!r}")
        offset, size = qregs[rname]
        if idx_str is None:
            resolved.append([offset + k for k in range(size)])
        else:
            idx = int(idx_str)
            if not (0 <= idx < size):
                raise ValueError(f"Qubit index {idx} out of range for register {rname}[{size}]")
            resolved.append([offset + idx])
    return resolved


def _build_op_from_qasm3(gname: str, params: list[float], wires: list[int]) -> Operation:
    g = gname.lower()
    if g in ("id", "i"):
        return Identity(wires[0], record=False)
    if g == "x":
        return PauliX(wires[0], record=False)
    if g == "y":
        return PauliY(wires[0], record=False)
    if g == "z":
        return PauliZ(wires[0], record=False)
    if g == "h":
        return Hadamard(wires[0], record=False)
    if g == "s":
        return S(wires[0], record=False)
    if g == "sdg":
        return Sdg(wires[0], record=False)
    if g == "t":
        return T(wires[0], record=False)
    if g == "tdg":
        return Tdg(wires[0], record=False)
    if g == "sx":
        return SX(wires[0], record=False)
    if g == "sxdg":
        return SXdg(wires[0], record=False)
    if g == "rx":
        return RX(params[0], wires[0], record=False)
    if g == "ry":
        return RY(params[0], wires[0], record=False)
    if g == "rz":
        return RZ(params[0], wires[0], record=False)
    if g in ("p", "phase", "u1"):
        return PhaseShift(params[0], wires[0], record=False)
    if g == "u2":
        return U3(0.5 * math.pi, params[0], params[1], wires[0], record=False)
    if g in ("u", "u3"):
        return U3(params[0], params[1], params[2], wires[0], record=False)
    if g == "rot":
        return Rot(params[0], params[1], params[2], wires[0], record=False)
    if g in ("cx", "cnot"):
        return CNOT([wires[0], wires[1]], record=False)
    if g == "cy":
        return CY([wires[0], wires[1]], record=False)
    if g == "cz":
        return CZ([wires[0], wires[1]], record=False)
    if g == "swap":
        return SWAP([wires[0], wires[1]], record=False)
    if g == "iswap":
        return ISWAP([wires[0], wires[1]], record=False)
    if g == "ecr":
        return ECR([wires[0], wires[1]], record=False)
    if g == "rzz":
        return IsingZZ(params[0], [wires[0], wires[1]], record=False)
    if g == "rxx":
        return IsingXX(params[0], [wires[0], wires[1]], record=False)
    if g == "ryy":
        return IsingYY(params[0], [wires[0], wires[1]], record=False)
    if g in ("cp", "cphase"):
        return CPhase(params[0], [wires[0], wires[1]], record=False)
    if g == "crx":
        return CRX(params[0], [wires[0], wires[1]], record=False)
    if g == "cry":
        return CRY(params[0], [wires[0], wires[1]], record=False)
    if g == "crz":
        return CRZ(params[0], [wires[0], wires[1]], record=False)
    if g in ("ccx", "toffoli"):
        return Toffoli([wires[0], wires[1], wires[2]], record=False)
    if g in ("cswap", "fredkin"):
        return CSWAP([wires[0], wires[1], wires[2]], record=False)
    raise ValueError(f"Unsupported OpenQASM 3.0 gate {gname!r}")


def openqasm3_to_tape(qasm3_str: str, *, name: str = "qasm3_tape") -> CircuitTape:
    """Parse OpenQASM 3.0 (or 2.0) circuit text into a QMemNet ``CircuitTape``."""
    if not isinstance(qasm3_str, str) or not qasm3_str.strip():
        raise ValueError("qasm3_str must be a non-empty OpenQASM 3.0 string")

    cleaned = _strip_qasm_comments(qasm3_str)
    statements = [s.strip() for s in cleaned.split(";") if s.strip()]

    qregs: dict[str, tuple[int, int]] = {}  # name -> (offset, size)
    total_qubits = 0
    ops: list[Operation] = []
    measured_wires: list[int] = []

    with pause_recording():
        for stmt in statements:
            up = stmt.upper()
            if up.startswith("OPENQASM ") or stmt.startswith("include "):
                continue
            if stmt.startswith("barrier"):
                continue
            if (
                _QASM3_BIT_ARR_RE.match(stmt)
                or _QASM3_BIT_SINGLE_RE.match(stmt)
                or _QASM2_CREG_RE.match(stmt)
            ):
                continue

            m_q3 = _QASM3_QUBIT_ARR_RE.match(stmt)
            if m_q3:
                size, rname = int(m_q3.group(1)), m_q3.group(2)
                if size < 1:
                    raise ValueError(f"Qubit register size must be >= 1, got {size}")
                qregs[rname] = (total_qubits, size)
                total_qubits += size
                continue

            m_q3s = _QASM3_QUBIT_SINGLE_RE.match(stmt)
            if m_q3s:
                rname = m_q3s.group(1)
                qregs[rname] = (total_qubits, 1)
                total_qubits += 1
                continue

            m_q2 = _QASM2_QREG_RE.match(stmt)
            if m_q2:
                rname, size = m_q2.group(1), int(m_q2.group(2))
                if size < 1:
                    raise ValueError(f"Qubit register size must be >= 1, got {size}")
                qregs[rname] = (total_qubits, size)
                total_qubits += size
                continue

            m_ma = _QASM3_MEAS_ASSIGN_RE.match(stmt)
            if m_ma:
                qr_name, qr_idx = m_ma.group(3), m_ma.group(4)
                if qr_name not in qregs:
                    raise ValueError(f"Unknown quantum register {qr_name!r} in {stmt!r}")
                off, sz = qregs[qr_name]
                if qr_idx is None:
                    measured_wires.extend(range(off, off + sz))
                else:
                    idx = int(qr_idx)
                    if not (0 <= idx < sz):
                        raise ValueError(f"Measured qubit index {idx} out of bounds for {qr_name}[{sz}]")
                    measured_wires.append(off + idx)
                continue

            m_m2 = _QASM2_MEAS_ARROW_RE.match(stmt)
            if m_m2:
                qr_name, qr_idx = m_m2.group(1), m_m2.group(2)
                if qr_name not in qregs:
                    raise ValueError(f"Unknown quantum register {qr_name!r} in {stmt!r}")
                off, sz = qregs[qr_name]
                if qr_idx is None:
                    measured_wires.extend(range(off, off + sz))
                else:
                    measured_wires.append(off + int(qr_idx))
                continue

            m_mb = _QASM3_MEAS_BARE_RE.match(stmt)
            if m_mb:
                qr_name, qr_idx = m_mb.group(1), m_mb.group(2)
                if qr_name not in qregs:
                    raise ValueError(f"Unknown quantum register {qr_name!r} in {stmt!r}")
                off, sz = qregs[qr_name]
                if qr_idx is None:
                    measured_wires.extend(range(off, off + sz))
                else:
                    measured_wires.append(off + int(qr_idx))
                continue

            m_rst = _RESET_RE.match(stmt)
            if m_rst:
                qr_name, qr_idx = m_rst.group(1), m_rst.group(2)
                if qr_name not in qregs:
                    raise ValueError(f"Unknown quantum register {qr_name!r} in {stmt!r}")
                off, sz = qregs[qr_name]
                targets = [off + int(qr_idx)] if qr_idx is not None else list(range(off, off + sz))
                for w in targets:
                    ops.append(MemoryReset(w, record=False))
                continue

            gname, param_exprs, arg_blob = _parse_balanced_gate_stmt(stmt)
            if gname.lower() == "gphase":
                if len(param_exprs) != 1:
                    raise ValueError(f"gphase expects exactly 1 angle parameter: {stmt!r}")
                angle = safe_eval_qasm3_angle(param_exprs[0])
                # gphase(alpha) applies exp(i * alpha); GlobalPhase(phi) applies exp(-i * phi)
                ops.append(GlobalPhase(-angle, 0, record=False))
                continue

            if not arg_blob:
                raise ValueError(f"Missing qubit operands in OpenQASM 3.0 statement: {stmt!r}")

            params: list[float] = [safe_eval_qasm3_angle(tok) for tok in param_exprs]

            wire_groups = _resolve_wire_refs(arg_blob, qregs)
            # Support OpenQASM 3.0 single-register broadcasting (e.g. `h q;`)
            max_len = max(len(g) for g in wire_groups)
            if any(len(g) not in (1, max_len) for g in wire_groups):
                raise ValueError(f"Incompatible broadcast wire sizes in statement: {stmt!r}")
            for k in range(max_len):
                wires_k = [g[k] if len(g) == max_len else g[0] for g in wire_groups]
                ops.append(_build_op_from_qasm3(gname, params, wires_k))

    if total_qubits < 1:
        raise ValueError("No quantum registers declared in OpenQASM 3.0 source")

    measurements: list[MeasurementProcess] = []
    if measured_wires:
        dedup_wires = list(dict.fromkeys(measured_wires))
        measurements.append(counts_measurement(dedup_wires))

    return CircuitTape(
        ops=ops,
        measurements=measurements,
        num_wires=total_qubits,
        name=name,
    )


# ---------------------------------------------------------------------------
# Shared Shot-Based Measurement Execution Helper for Cloud/Vendor Adapters
# ---------------------------------------------------------------------------

def _normalize_bitstring_key(key: Any, num_qubits: int) -> str:
    s = str(key).strip()
    if s.startswith("[") and s.endswith("]"):
        # Azure Quantum QIR tuple/list formatting like "[0, 1, 0]"
        bits = [tok.strip() for tok in s[1:-1].split(",") if tok.strip()]
        s = "".join(bits)
    elif s.startswith("(") and s.endswith(")"):
        bits = [tok.strip() for tok in s[1:-1].split(",") if tok.strip()]
        s = "".join(bits)
    s = s.replace(" ", "")
    if len(s) < num_qubits:
        s = s.zfill(num_qubits)
    return s


def _normalize_counts_mapping(
    raw: Mapping[Any, Any],
    num_qubits: int,
    shots: int,
) -> dict[str, int]:
    """Normalize integer counts OR floating-point probability histograms into integer counts."""
    if not raw:
        return {}
    vals = [float(v) for v in raw.values()]
    is_prob_hist = all(0.0 <= v <= 1.0 + 1e-9 for v in vals) and any(
        abs(v - round(v)) > 1e-6 for v in vals
    ) and abs(sum(vals) - 1.0) < 1e-2
    out: dict[str, int] = {}
    if is_prob_hist:
        for k, p in raw.items():
            bk = _normalize_bitstring_key(k, num_qubits)
            cnt = int(round(float(p) * shots))
            if cnt > 0:
                out[bk] = out.get(bk, 0) + cnt
        if not out:
            best_k = max(raw.items(), key=lambda kv: float(kv[1]))[0]
            out[_normalize_bitstring_key(best_k, num_qubits)] = shots
    else:
        for k, c in raw.items():
            bk = _normalize_bitstring_key(k, num_qubits)
            ci = int(round(float(c)))
            if ci > 0:
                out[bk] = out.get(bk, 0) + ci
    return dict(sorted(out.items()))


def _execute_counts_tape(
    tape: CircuitTape,
    num_wires: int,
    run_qasm_fn: Callable[[CircuitTape], dict[str, int]],
    *,
    shots: int,
    bit_order: str,
    use_bell_frame: bool,
    device_name: str,
) -> list[Any]:
    """Evaluate all measurement processes on ``tape`` via a counts-returning backend callable."""
    n = max(int(num_wires), tape.num_wires)
    id_lbl = "I" * n
    z_counts_cache: dict[str, int] | None = None

    def _get_z_counts() -> dict[str, int]:
        nonlocal z_counts_cache
        if z_counts_cache is None:
            z_counts_cache = run_qasm_fn(
                CircuitTape(ops=list(tape.operations), num_wires=n, name=tape.name)
            )
        return z_counts_cache

    results: list[Any] = []
    for m in tape.measurements:
        rt = m.return_type
        if rt == "probs":
            w = m.wires if m.wires else tuple(range(n))
            results.append(_counts_to_probs(_get_z_counts(), w, n, bit_order))
        elif rt == "counts":
            w = m.wires if m.wires else tuple(range(n))
            results.append(_counts_to_wire_order_dict(_get_z_counts(), w, n, bit_order))
        elif rt == "sample" and m.obs is None:
            w = m.wires if m.wires else tuple(range(n))
            rows: list[list[int]] = []
            for bstr, cnt in _get_z_counts().items():
                bits = _little_to_wire_bits(bstr, n, bit_order)
                row = [bits[wire] for wire in w]
                rows.extend([row] * int(cnt))
            results.append(np.asarray(rows, dtype=np.int64))
        elif rt == "bell_overlap":
            wa: tuple[int, ...] = m.extra["wires_a"]
            wb: tuple[int, ...] = m.extra["wires_b"]
            with pause_recording():
                ops = list(tape.operations)
                for a, b in zip(wa, wb):
                    ops.append(CNOT([a, b], record=False))
                    ops.append(Hadamard(a, record=False))
            sub_tape = CircuitTape(ops=ops, num_wires=n, name=f"{tape.name}_bell")
            cnts = run_qasm_fn(sub_tape)
            tot = max(1, sum(cnts.values()))
            acc = 0.0
            for bstr, cnt in cnts.items():
                bits = _little_to_wire_bits(bstr, n, bit_order)
                par = 0
                for a, b in zip(wa, wb):
                    par ^= (bits[a] & bits[b])
                acc += (-1.0 if par else 1.0) * float(cnt)
            results.append(float(acc / float(tot)))
        elif rt in ("expval", "var", "sample"):
            ham = _obs_to_hamiltonian_dev(m.obs)
            pdict = ham.pauli_dict(n)
            const_val = float(pdict.get(id_lbl, 0.0))
            non_id = {k: v for k, v in pdict.items() if k != id_lbl}
            if not non_id:
                if rt == "expval":
                    results.append(const_val)
                elif rt == "var":
                    results.append(0.0)
                else:
                    results.append(np.full(shots, const_val, dtype=np.float64))
                continue

            if use_bell_frame:
                groups: list[BellFrameGroup] = ham.bell_frame_groups(num_qubits=n)
            else:
                qwc = group_qwc_pauli_terms(list(non_id.keys()))
                groups = [
                    BellFrameGroup("qwc", (), b, {lbl: non_id[lbl] for lbl in mems})
                    for b, mems in qwc
                ]

            mean_acc = const_val
            var_acc = 0.0
            last_draws = np.zeros(0, dtype=np.float64)
            for g_idx, grp in enumerate(groups):
                if grp.kind == "qwc" and all(ax == "Z" for ax in grp.basis):
                    cnts = _get_z_counts()
                else:
                    with pause_recording():
                        ops = list(tape.operations)
                        if grp.kind == "bell":
                            paired: set[int] = set()
                            for a, b in grp.pair_wires:
                                ops.append(CNOT([a, b], record=False))
                                ops.append(Hadamard(a, record=False))
                                paired.add(a)
                                paired.add(b)
                            for w, ax in enumerate(grp.basis):
                                if w not in paired:
                                    if ax == "X":
                                        ops.append(Hadamard(w, record=False))
                                    elif ax == "Y":
                                        ops.append(Sdg(w, record=False))
                                        ops.append(Hadamard(w, record=False))
                        else:
                            for w, ax in enumerate(grp.basis):
                                if ax == "X":
                                    ops.append(Hadamard(w, record=False))
                                elif ax == "Y":
                                    ops.append(Sdg(w, record=False))
                                    ops.append(Hadamard(w, record=False))
                    sub_tape = CircuitTape(ops=ops, num_wires=n, name=f"{tape.name}_{grp.kind}{g_idx}")
                    cnts = run_qasm_fn(sub_tape)

                draws: list[float] = []
                for bstr, cnt in cnts.items():
                    bits = _little_to_wire_bits(bstr, n, bit_order)
                    val = 0.0
                    for lbl, coeff in grp.terms.items():
                        if grp.kind == "bell":
                            ev = bell_eigenvalue_from_bits(bits, lbl, grp.pair_wires)
                        else:
                            par = 0
                            for w, ch in enumerate(lbl):
                                if ch != "I":
                                    par ^= bits[w]
                            ev = -1.0 if par else 1.0
                        val += coeff * ev
                    draws.extend([val] * int(cnt))
                arr = np.asarray(draws, dtype=np.float64)
                mean_acc += float(np.mean(arr)) if arr.size else 0.0
                var_acc += float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0
                last_draws = arr

            if rt == "expval":
                results.append(mean_acc)
            elif rt == "var":
                results.append(max(0.0, var_acc))
            else:
                results.append(last_draws)
        else:
            raise ValueError(f"Measurement {rt!r} is not supported on {device_name!r}")

    return results


# ---------------------------------------------------------------------------
# 1. PennyLane Device Adapter ('pennylane.device')
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TranslatedPennyLaneCircuit:
    """Backend-neutral PennyLane-style translated tape descriptor for duck-typed devices/mocks."""

    num_wires: int
    wires: tuple[int, ...]
    operations: tuple[tuple[str, tuple[float, ...], tuple[int, ...]], ...]
    measurements: tuple[MeasurementProcess, ...]
    shots: int | None
    openqasm3: str
    name: str = "qmemnet_pl_circuit"


def _translate_tape_to_pl_ops(
    tape: CircuitTape,
    qml: Any,
) -> tuple[list[Any], list[Any]]:
    """Translate a QMemNet ``CircuitTape`` into real ``pennylane`` operators & measurements."""
    op_map = {
        "Identity": lambda op: qml.Identity(wires=op.wires[0]),
        "PauliX": lambda op: qml.PauliX(wires=op.wires[0]),
        "PauliY": lambda op: qml.PauliY(wires=op.wires[0]),
        "PauliZ": lambda op: qml.PauliZ(wires=op.wires[0]),
        "Hadamard": lambda op: qml.Hadamard(wires=op.wires[0]),
        "S": lambda op: qml.S(wires=op.wires[0]),
        "Sdg": lambda op: qml.adjoint(qml.S(wires=op.wires[0])),
        "T": lambda op: qml.T(wires=op.wires[0]),
        "Tdg": lambda op: qml.adjoint(qml.T(wires=op.wires[0])),
        "SX": lambda op: qml.SX(wires=op.wires[0]),
        "RX": lambda op: qml.RX(_param_to_float(op.params[0]), wires=op.wires[0]),
        "RY": lambda op: qml.RY(_param_to_float(op.params[0]), wires=op.wires[0]),
        "RZ": lambda op: qml.RZ(_param_to_float(op.params[0]), wires=op.wires[0]),
        "PhaseShift": lambda op: qml.PhaseShift(_param_to_float(op.params[0]), wires=op.wires[0]),
        "Rot": lambda op: qml.Rot(*op.float_params(), wires=op.wires[0]),
        "U3": lambda op: qml.U3(*op.float_params(), wires=op.wires[0]),
        "CNOT": lambda op: qml.CNOT(wires=list(op.wires)),
        "CY": lambda op: qml.CY(wires=list(op.wires)),
        "CZ": lambda op: qml.CZ(wires=list(op.wires)),
        "SWAP": lambda op: qml.SWAP(wires=list(op.wires)),
        "ISWAP": lambda op: qml.ISWAP(wires=list(op.wires)),
        "CRX": lambda op: qml.CRX(_param_to_float(op.params[0]), wires=list(op.wires)),
        "CRY": lambda op: qml.CRY(_param_to_float(op.params[0]), wires=list(op.wires)),
        "CRZ": lambda op: qml.CRZ(_param_to_float(op.params[0]), wires=list(op.wires)),
        "IsingXX": lambda op: qml.IsingXX(_param_to_float(op.params[0]), wires=list(op.wires)),
        "IsingYY": lambda op: qml.IsingYY(_param_to_float(op.params[0]), wires=list(op.wires)),
        "IsingZZ": lambda op: qml.IsingZZ(_param_to_float(op.params[0]), wires=list(op.wires)),
        "Toffoli": lambda op: qml.Toffoli(wires=list(op.wires)),
        "CSWAP": lambda op: qml.CSWAP(wires=list(op.wires)),
    }

    pl_ops: list[Any] = []
    for op in tape.expand().operations:
        if isinstance(op, GlobalPhase):
            continue
        builder = op_map.get(op.name)
        if builder is not None:
            pl_ops.append(builder(op))
        else:
            pl_ops.append(qml.QubitUnitary(op.matrix(), wires=list(op.wires)))

    def _to_pl_obs(obs: Any) -> Any:
        ham = _obs_to_hamiltonian_dev(obs)
        coeffs: list[float] = []
        terms: list[Any] = []
        pauli_cls = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
        for c, pw in zip(ham.coeffs, ham.ops):
            coeffs.append(float(c))
            if not pw.paulis:
                terms.append(qml.Identity(wires=0))
            else:
                factors = [pauli_cls[sym](wires=w) for w, sym in pw.paulis.items()]
                prod = factors[0]
                for f in factors[1:]:
                    prod = prod @ f
                terms.append(prod)
        if len(terms) == 1 and math.isclose(coeffs[0], 1.0):
            return terms[0]
        return qml.Hamiltonian(coeffs, terms)

    pl_meas: list[Any] = []
    for m in tape.measurements:
        rt = m.return_type
        if rt == "expval":
            pl_meas.append(qml.expval(_to_pl_obs(m.obs)))
        elif rt == "var":
            pl_meas.append(qml.var(_to_pl_obs(m.obs)))
        elif rt == "probs":
            w = list(m.wires) if m.wires else list(range(tape.num_wires))
            pl_meas.append(qml.probs(wires=w))
        elif rt == "counts":
            w = list(m.wires) if m.wires else list(range(tape.num_wires))
            pl_meas.append(qml.counts(wires=w))
        elif rt == "state":
            pl_meas.append(qml.state())
        elif rt == "sample":
            if m.obs is not None:
                pl_meas.append(qml.sample(_to_pl_obs(m.obs)))
            else:
                w = list(m.wires) if m.wires else list(range(tape.num_wires))
                pl_meas.append(qml.sample(wires=w))
        else:
            raise ValueError(f"Unsupported measurement {rt!r} in PennyLaneDeviceAdapter")

    return pl_ops, pl_meas


class PennyLaneDeviceAdapter(QuantumDevice):
    """Zero-hard-dependency adapter executing QMemNet tapes on any PennyLane device or mock."""

    name: str = "pennylane.device"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = None,
        pl_device: Any = None,
        device_name: str = "default.qubit",
        device_kwargs: Mapping[str, Any] | None = None,
        budget_guard: ShotBudgetGuard | None = None,
        max_session_shots: int = 10000,
        seed: int | None = None,
    ) -> None:
        super().__init__(wires=wires, shots=shots, seed=seed)
        self.device_name = str(device_name)
        self.budget_guard: ShotBudgetGuard = (
            budget_guard if budget_guard is not None else ShotBudgetGuard(max_shots=max_session_shots)
        )
        self._job_counter: int = 0

        if pl_device is not None:
            self.pl_device: Any = pl_device
        else:
            try:
                import pennylane as qml
            except ImportError as exc:
                raise ImportError(
                    "PennyLaneDeviceAdapter requires either a 'pl_device' instance or the optional "
                    "'pennylane' package. Install it with: pip install pennylane"
                ) from exc
            kwargs = dict(device_kwargs or {})
            self.pl_device = qml.device(self.device_name, wires=self.wires, shots=self.shots, **kwargs)

    def translate_tape(self, tape: CircuitTape) -> TranslatedPennyLaneCircuit:
        """Translate ``tape`` into a backend-neutral PennyLane circuit descriptor."""
        n = max(self.wires, tape.num_wires)
        exp_tape = tape.expand()
        translated_ops = tuple(
            (op.name, op.float_params(), op.wires)
            for op in exp_tape.operations
        )
        qasm3 = tape_to_openqasm3(exp_tape, include_measurements=True)
        return TranslatedPennyLaneCircuit(
            num_wires=n,
            wires=tuple(range(n)),
            operations=translated_ops,
            measurements=tuple(tape.measurements),
            shots=self.shots,
            openqasm3=qasm3,
            name=tape.name,
        )

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        est_shots = int(self.shots) if self.shots is not None else 0
        if est_shots > 0:
            self.budget_guard.check_available(est_shots, endpoint="pennylane.execute")

        self._job_counter += 1
        jid = f"pl_job_{self._job_counter}"

        is_real_pl = type(self.pl_device).__module__.startswith("pennylane")
        if is_real_pl:
            import pennylane as qml

            pl_ops, pl_meas = _translate_tape_to_pl_ops(tape, qml)
            script = qml.tape.QuantumScript(pl_ops, pl_meas, shots=self.shots)
            raw_res = self.pl_device.execute([script])
            res = raw_res[0] if isinstance(raw_res, (list, tuple)) and len(raw_res) == 1 else raw_res
        else:
            descriptor = self.translate_tape(tape)
            if hasattr(self.pl_device, "execute") and callable(self.pl_device.execute):
                res = self.pl_device.execute(descriptor)
            elif callable(self.pl_device):
                res = self.pl_device(descriptor)
            else:
                raise TypeError(
                    f"pl_device of type {type(self.pl_device).__name__} must implement .execute(...) or be callable"
                )

        if est_shots > 0:
            self.budget_guard.record(est_shots, endpoint="pennylane.execute", job_id=jid)

        self.last_receipt = {
            "provider": "pennylane",
            "device": getattr(self.pl_device, "name", type(self.pl_device).__name__),
            "job_id": jid,
            "num_wires": n,
            "shots": self.shots,
            "num_ops": len(tape.operations),
        }

        if len(tape.measurements) == 1 and bool(getattr(tape, "_single_return", True)):
            if isinstance(res, (list, tuple)) and len(res) == 1 and tape.measurements[0].return_type != "probs":
                return res[0]
            return res
        if isinstance(res, (list, tuple)):
            return list(res)
        return [res]


# ---------------------------------------------------------------------------
# 2. Amazon Braket Device Adapter ('braket.device')
# ---------------------------------------------------------------------------

class BraketDeviceAdapter(QuantumDevice):
    """Zero-hard-dependency Amazon Braket OpenQASM 3.0 adapter with ``ShotBudgetGuard``."""

    name: str = "braket.device"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = 1024,
        braket_device: Any = None,
        device_arn: str | None = None,
        backend_name: str = "braket_sv",
        budget_guard: ShotBudgetGuard | None = None,
        max_session_shots: int = 10000,
        bit_order: str = "big",
        use_bell_frame: bool = True,
        seed: int | None = None,
    ) -> None:
        eff_shots = 1024 if shots is None else int(shots)
        super().__init__(wires=wires, shots=eff_shots, seed=seed)
        if bit_order not in ("big", "little"):
            raise ValueError(f"bit_order must be 'big' or 'little', got {bit_order!r}")
        self.bit_order = bit_order
        self.use_bell_frame = bool(use_bell_frame)
        self.budget_guard: ShotBudgetGuard = (
            budget_guard if budget_guard is not None else ShotBudgetGuard(max_shots=max_session_shots)
        )
        self._job_counter: int = 0

        if braket_device is not None:
            self.braket_device: Any = braket_device
        else:
            try:
                if device_arn is not None:
                    from braket.aws import AwsDevice

                    self.braket_device = AwsDevice(device_arn)
                else:
                    from braket.devices import LocalSimulator

                    self.braket_device = LocalSimulator(backend_name)
            except ImportError as exc:
                raise ImportError(
                    "BraketDeviceAdapter requires either a 'braket_device' instance or the optional "
                    "'amazon-braket-sdk' package. Install it with: pip install amazon-braket-sdk"
                ) from exc

    def _dispatch_subtape(self, sub_tape: CircuitTape) -> dict[str, int]:
        n = max(self.wires, sub_tape.num_wires)
        shots = int(self.shots or 1024)
        self.budget_guard.check_available(shots, endpoint="braket.run")

        qasm3 = tape_to_openqasm3(sub_tape, include_measurements=True)
        payload: Any = qasm3
        if type(self.braket_device).__module__.startswith("braket"):
            from braket.ir.openqasm import Program

            payload = Program(source=qasm3)

        if hasattr(self.braket_device, "run") and callable(self.braket_device.run):
            task = self.braket_device.run(payload, shots=shots)
        elif callable(self.braket_device):
            task = self.braket_device(payload, shots=shots)
        else:
            raise TypeError(
                f"braket_device of type {type(self.braket_device).__name__} must implement .run(qasm3, shots=...) or be callable"
            )

        raw_counts: Any
        if isinstance(task, Mapping):
            raw_counts = task
        elif hasattr(task, "result") and callable(task.result):
            res = task.result()
            if hasattr(res, "measurement_counts"):
                raw_counts = dict(res.measurement_counts)
            elif hasattr(res, "get_counts") and callable(res.get_counts):
                raw_counts = dict(res.get_counts())
            elif isinstance(res, Mapping):
                raw_counts = dict(res)
            else:
                raise RuntimeError(f"Could not extract measurement_counts from Braket result {res!r}")
        elif hasattr(task, "measurement_counts"):
            raw_counts = dict(task.measurement_counts)
        else:
            raise RuntimeError(f"Unsupported Braket task return type: {type(task).__name__}")

        counts = _normalize_counts_mapping(raw_counts, n, shots)
        billed = max(shots, sum(counts.values())) if counts else shots
        self._job_counter += 1
        jid = (
            str(task.id)
            if hasattr(task, "id") and task.id
            else f"braket_task_{self._job_counter}"
        )
        self.budget_guard.record(billed, endpoint="braket.run", job_id=jid)
        self.last_receipt = {
            "provider": "amazon_braket",
            "device": getattr(self.braket_device, "name", type(self.braket_device).__name__),
            "job_id": jid,
            "num_wires": n,
            "shots": shots,
            "billed_shots": billed,
            "openqasm3": qasm3,
        }
        return counts

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        shots = int(self.shots or 1024)
        results = _execute_counts_tape(
            tape,
            n,
            self._dispatch_subtape,
            shots=shots,
            bit_order=self.bit_order,
            use_bell_frame=self.use_bell_frame,
            device_name=self.name,
        )
        return self._unwrap_results(tape, results)


# ---------------------------------------------------------------------------
# 3. Azure Quantum Device Adapter ('azure.device')
# ---------------------------------------------------------------------------

class AzureQuantumDeviceAdapter(QuantumDevice):
    """Zero-hard-dependency Azure Quantum OpenQASM 3.0 / Qiskit adapter with ``ShotBudgetGuard``."""

    name: str = "azure.device"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = 1024,
        target: Any = None,
        target_name: str | None = None,
        workspace: Any = None,
        budget_guard: ShotBudgetGuard | None = None,
        max_session_shots: int = 10000,
        bit_order: str = "little",
        use_bell_frame: bool = True,
        emit_format: str = "openqasm3",
        seed: int | None = None,
    ) -> None:
        eff_shots = 1024 if shots is None else int(shots)
        super().__init__(wires=wires, shots=eff_shots, seed=seed)
        if bit_order not in ("big", "little"):
            raise ValueError(f"bit_order must be 'big' or 'little', got {bit_order!r}")
        fmt = str(emit_format).strip().lower()
        if fmt not in ("openqasm3", "qiskit"):
            raise ValueError(f"emit_format must be 'openqasm3' or 'qiskit', got {emit_format!r}")
        self.bit_order = bit_order
        self.use_bell_frame = bool(use_bell_frame)
        self.emit_format = fmt
        self.budget_guard: ShotBudgetGuard = (
            budget_guard if budget_guard is not None else ShotBudgetGuard(max_shots=max_session_shots)
        )
        self._job_counter: int = 0

        if target is not None:
            self.target: Any = target
        elif workspace is not None and target_name is not None:
            self.target = workspace.get_targets(name=target_name)
        else:
            try:
                import azure.quantum  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "AzureQuantumDeviceAdapter requires either a 'target' instance or the optional "
                    "'azure-quantum' package. Install it with: pip install azure-quantum"
                ) from exc
            raise ValueError(
                "AzureQuantumDeviceAdapter requires either a 'target' instance or both 'workspace' and 'target_name'."
            )

    def _extract_azure_counts(self, job: Any, num_qubits: int, shots: int) -> dict[str, int]:
        raw: Any
        if isinstance(job, Mapping):
            raw = job
        elif hasattr(job, "get_results") and callable(job.get_results):
            raw = job.get_results()
        elif hasattr(job, "result") and callable(job.result):
            res = job.result()
            if hasattr(res, "get_counts") and callable(res.get_counts):
                raw = res.get_counts()
            elif isinstance(res, Mapping):
                raw = res
            else:
                raise RuntimeError(f"Could not extract counts from Azure Quantum result {res!r}")
        else:
            raise RuntimeError(f"Unsupported Azure Quantum job return type: {type(job).__name__}")

        if isinstance(raw, Mapping):
            if "counts" in raw and isinstance(raw["counts"], Mapping):
                raw = raw["counts"]
            elif "histogram" in raw and isinstance(raw["histogram"], Mapping):
                raw = raw["histogram"]
            elif "results" in raw and isinstance(raw["results"], Mapping):
                raw = raw["results"]
            return _normalize_counts_mapping(raw, num_qubits, shots)
        raise RuntimeError(f"Unexpected Azure Quantum results payload type: {type(raw).__name__}")

    def _dispatch_subtape(self, sub_tape: CircuitTape) -> dict[str, int]:
        n = max(self.wires, sub_tape.num_wires)
        shots = int(self.shots or 1024)
        self.budget_guard.check_available(shots, endpoint="azure.submit")

        qasm3 = tape_to_openqasm3(sub_tape, include_measurements=True)
        if self.emit_format == "qiskit":
            payload: Any = sub_tape.to_circuit_ir().to_qiskit(include_measurements=True)
        else:
            payload = qasm3

        if hasattr(self.target, "submit") and callable(self.target.submit):
            job = self.target.submit(payload, shots=shots)
        elif hasattr(self.target, "run") and callable(self.target.run):
            job = self.target.run(payload, shots=shots)
        elif callable(self.target):
            job = self.target(payload, shots=shots)
        else:
            raise TypeError(
                f"Azure Quantum target of type {type(self.target).__name__} must implement .submit(...), .run(...), or be callable"
            )

        counts = self._extract_azure_counts(job, n, shots)
        billed = max(shots, sum(counts.values())) if counts else shots
        self._job_counter += 1
        jid = (
            str(job.id)
            if hasattr(job, "id") and job.id
            else f"azure_job_{self._job_counter}"
        )
        self.budget_guard.record(billed, endpoint="azure.submit", job_id=jid)
        self.last_receipt = {
            "provider": "azure_quantum",
            "target": getattr(self.target, "name", type(self.target).__name__),
            "job_id": jid,
            "num_wires": n,
            "shots": shots,
            "billed_shots": billed,
            "emit_format": self.emit_format,
            "openqasm3": qasm3,
        }
        return counts

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        shots = int(self.shots or 1024)
        results = _execute_counts_tape(
            tape,
            n,
            self._dispatch_subtape,
            shots=shots,
            bit_order=self.bit_order,
            use_bell_frame=self.use_bell_frame,
            device_name=self.name,
        )
        return self._unwrap_results(tape, results)


__all__ = [
    "AzureQuantumDeviceAdapter",
    "BraketDeviceAdapter",
    "PennyLaneDeviceAdapter",
    "TranslatedPennyLaneCircuit",
    "openqasm3_to_tape",
    "safe_eval_qasm3_angle",
    "tape_to_openqasm3",
]
