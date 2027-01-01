"""QuantumCircuitIR, OpenQASM 2.0/3.0 & Qiskit converters, and Planck 2 cut-optimal compiler."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from ..core.neuron import QuantumMemoryNeuron, SharedQuantumMemoryNetwork, ShotEstimate
from ..core.observables import Observable, group_qwc_pauli_terms
from ..core.state import StatePrepSpec, validate_density


class CutBudgetExceededError(RuntimeError):
    """Raised fail-closed when a circuit exceeds Planck 2's k <= 5 hybrid cutting ceiling."""


_QREG_RE = re.compile(r"^\s*qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;\s*$")
_CREG_RE = re.compile(r"^\s*creg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;\s*$")
_QUBIT3_RE = re.compile(r"^\s*qubit\s*\[\s*(\d+)\s*\]\s*([A-Za-z_]\w*)\s*;\s*$")
_BIT3_RE = re.compile(r"^\s*bit\s*\[\s*(\d+)\s*\]\s*([A-Za-z_]\w*)\s*;\s*$")
_GATE_LINE_RE = re.compile(
    r"^\s*([A-Za-z_]\w*)(?:\s*\(([^)]*)\))?\s+(.+?)\s*;\s*$"
)
_WIRE_ARG_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*$")


def safe_eval_angle(expr: str) -> float:
    """Evaluate an OpenQASM arithmetic angle expression safely using Python's AST (no eval)."""
    s = str(expr).strip()
    if not s or len(s) > 128:
        raise ValueError(f"Invalid OpenQASM angle expression: {expr!r}")
    tree = ast.parse(s, mode="eval")

    def _walk(node: ast.AST, depth: int = 0) -> float:
        if depth > 24:
            raise ValueError("Angle AST depth exceeded")
        if isinstance(node, ast.Expression):
            return _walk(node.body, depth + 1)
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite angle constant")
            return val
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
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
                    raise ValueError("Division by zero in OpenQASM angle")
                return left / right
        raise ValueError(f"Unsupported OpenQASM angle expression: {expr!r}")

    out = _walk(tree)
    if not math.isfinite(out):
        raise ValueError(f"Non-finite evaluated OpenQASM angle: {expr!r}")
    return out


def _is_clifford_angle(theta: float, *, tol: float = 1e-7) -> bool:
    """Return True if rotation angle ``theta`` is an integer multiple of pi/2."""
    ratio = float(theta) / (0.5 * math.pi)
    return abs(ratio - round(ratio)) <= tol


def _fmt_angle(theta: float) -> str:
    val = float(theta)
    if not math.isfinite(val):
        raise ValueError(f"Gate angle must be finite, got {theta!r}")
    if abs(val) < 1e-15:
        val = 0.0
    return f"{val:.12g}"


def _gate_1q_matrix(name: str, params: Sequence[float]) -> np.ndarray:
    g = name.lower()
    if g in ("id", "i"):
        return np.eye(2, dtype=np.complex128)
    if g == "x":
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    if g == "y":
        return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    if g == "z":
        return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    if g == "h":
        s = 1.0 / math.sqrt(2.0)
        return np.array([[s, s], [s, -s]], dtype=np.complex128)
    if g == "s":
        return np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    if g == "sdg":
        return np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
    if g == "t":
        return np.array([[1.0, 0.0], [0.0, np.exp(0.25j * math.pi)]], dtype=np.complex128)
    if g == "tdg":
        return np.array([[1.0, 0.0], [0.0, np.exp(-0.25j * math.pi)]], dtype=np.complex128)
    if g == "sx":
        return 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)
    if g == "rx":
        th = float(params[0])
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
    if g == "ry":
        th = float(params[0])
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if g == "rz":
        th = float(params[0])
        return np.array([[np.exp(-0.5j * th), 0.0], [0.0, np.exp(0.5j * th)]], dtype=np.complex128)
    if g in ("p", "u1"):
        th = float(params[0])
        return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * th)]], dtype=np.complex128)
    if g in ("u", "u3"):
        th, phi, lam = float(params[0]), float(params[1]), float(params[2])
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        return np.array(
            [
                [c, -np.exp(1.0j * lam) * s],
                [np.exp(1.0j * phi) * s, np.exp(1.0j * (phi + lam)) * c],
            ],
            dtype=np.complex128,
        )
    raise ValueError(f"Unsupported single-qubit gate {name!r}")


_CX_MAT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    dtype=np.complex128,
)
_CZ_MAT = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
_CY_MAT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]],
    dtype=np.complex128,
)
_SWAP_MAT = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=np.complex128,
)
_TWO_Q_MATS = {"cx": _CX_MAT, "cnot": _CX_MAT, "cz": _CZ_MAT, "cy": _CY_MAT, "swap": _SWAP_MAT}


def _decompose_ccx(a: int, b: int, c: int) -> list[tuple[object, ...]]:
    """Exact 6-CX + 7-T/Tdg Clifford+T decomposition of Toffoli CCX(a, b, c)."""
    return [
        ("h", c),
        ("cx", b, c),
        ("tdg", c),
        ("cx", a, c),
        ("t", c),
        ("cx", b, c),
        ("tdg", c),
        ("cx", a, c),
        ("t", b),
        ("t", c),
        ("h", c),
        ("cx", a, b),
        ("t", a),
        ("tdg", b),
        ("cx", a, b),
    ]


def _decompose_cswap(ctrl: int, u: int, v: int) -> list[tuple[object, ...]]:
    """Exact Fredkin CSWAP(ctrl, u, v) decomposition (8 CX + 7 T/Tdg gates)."""
    return [("cx", v, u)] + _decompose_ccx(ctrl, u, v) + [("cx", v, u)]


class QuantumCircuitIR:
    """Lightweight dependency-free quantum circuit IR with exact simulation and OpenQASM/Qiskit I/O."""

    def __init__(
        self,
        num_qubits: int,
        gates: Sequence[tuple[object, ...]] = (),
        *,
        name: str = "qmemnet_circuit",
    ) -> None:
        n = int(num_qubits)
        if n < 1 or n > 336:
            raise ValueError(f"num_qubits must lie in [1, 336], got {num_qubits}")
        self.num_qubits = n
        self.name = str(name)
        self.gates: tuple[tuple[object, ...], ...] = tuple(self._normalize_gate(op, n) for op in gates)

    @staticmethod
    def _normalize_gate(op: Sequence[object], n: int) -> tuple[object, ...]:
        if not op:
            raise ValueError("Empty gate instruction")
        g = str(op[0]).strip().lower()
        if g == "cnot":
            g = "cx"
        if g == "barrier":
            return ("barrier",)
        if g in ("id", "i", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
            q = int(op[1])  # type: ignore[arg-type]
            if not (0 <= q < n):
                raise ValueError(f"Wire {q} out of bounds for {n} qubits")
            return ("id" if g == "i" else g, q)
        if g in ("rx", "ry", "rz", "p", "u1"):
            q = int(op[1])  # type: ignore[arg-type]
            theta = float(op[2])  # type: ignore[arg-type]
            if not (0 <= q < n) or not math.isfinite(theta):
                raise ValueError(f"Invalid 1Q rotation {op!r}")
            return (g, q, theta)
        if g in ("u", "u3"):
            q = int(op[1])  # type: ignore[arg-type]
            th, ph, lm = float(op[2]), float(op[3]), float(op[4])  # type: ignore[arg-type]
            if not (0 <= q < n) or not all(math.isfinite(v) for v in (th, ph, lm)):
                raise ValueError(f"Invalid U3 gate {op!r}")
            return ("u3", q, th, ph, lm)
        if g in ("cx", "cz", "cy", "swap"):
            u, v = int(op[1]), int(op[2])  # type: ignore[arg-type]
            if u == v or not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"Invalid 2Q gate wires {op!r}")
            return (g, u, v)
        if g in ("ccx", "cswap"):
            a, b, c = int(op[1]), int(op[2]), int(op[3])  # type: ignore[arg-type]
            if len({a, b, c}) != 3 or any(w < 0 or w >= n for w in (a, b, c)):
                raise ValueError(f"Invalid 3Q gate wires {op!r}")
            return (g, a, b, c)
        raise ValueError(f"Unsupported gate instruction: {op!r}")

    def lower_to_planck2_basis(self) -> QuantumCircuitIR:
        """Lower 3Q gates (CCX, CSWAP) and U3/SX/CY into Planck 2's native OpenQASM 2.0 basis."""
        lowered: list[tuple[object, ...]] = []
        for op in self.gates:
            g = str(op[0])
            if g == "barrier":
                continue
            if g == "ccx":
                lowered.extend(_decompose_ccx(int(op[1]), int(op[2]), int(op[3])))  # type: ignore[arg-type]
            elif g == "cswap":
                lowered.extend(_decompose_cswap(int(op[1]), int(op[2]), int(op[3])))  # type: ignore[arg-type]
            elif g == "u3":
                q, th, ph, lm = int(op[1]), float(op[2]), float(op[3]), float(op[4])  # type: ignore[arg-type]
                if abs(lm) > 1e-14:
                    lowered.append(("rz", q, lm))
                if abs(th) > 1e-14:
                    lowered.append(("ry", q, th))
                if abs(ph) > 1e-14:
                    lowered.append(("rz", q, ph))
            elif g == "sx":
                q = int(op[1])  # type: ignore[arg-type]
                lowered.extend([("sdg", q), ("h", q), ("sdg", q)])
            elif g == "cy":
                u, v = int(op[1]), int(op[2])  # type: ignore[arg-type]
                lowered.extend([("sdg", v), ("cx", u, v), ("s", v)])
            elif g in ("p", "u1"):
                q, th = int(op[1]), float(op[2])  # type: ignore[arg-type]
                if abs((th + 2.0 * math.pi) % (4.0 * math.pi) - 2.0 * math.pi) > 1e-12:
                    lowered.append(("rz", q, th))
            elif g in ("rx", "ry", "rz"):
                q, th = int(op[1]), float(op[2])  # type: ignore[arg-type]
                if abs((th + 2.0 * math.pi) % (4.0 * math.pi) - 2.0 * math.pi) > 1e-12:
                    lowered.append((g, q, th))
            else:
                lowered.append(op)
        # Merge consecutive same-wire rz rotations and cancel adjacent self-inverse CX/CZ pairs
        # exposed by zero-angle stripping (preserves canonical ZZ sandwiches identically).
        cleaned: list[tuple[object, ...]] = []
        n_l = len(lowered)
        idx = 0
        while idx < n_l:
            cur = lowered[idx]
            if cleaned and str(cur[0]) == "rz" and str(cleaned[-1][0]) == "rz" and cleaned[-1][1] == cur[1]:
                merged = float(cleaned[-1][2]) + float(cur[2])  # type: ignore[arg-type]
                cleaned.pop()
                if abs((merged + 2.0 * math.pi) % (4.0 * math.pi) - 2.0 * math.pi) > 1e-12:
                    cleaned.append(("rz", int(cur[1]), merged))  # type: ignore[arg-type]
                idx += 1
                continue
            if cleaned and str(cur[0]) in ("cx", "cz") and cleaned[-1] == cur:
                cleaned.pop()
                idx += 1
                continue
            cleaned.append(cur)
            idx += 1
        return QuantumCircuitIR(self.num_qubits, cleaned, name=self.name)

    def _expanded_1q_2q_ops(self) -> list[tuple[object, ...]]:
        ops: list[tuple[object, ...]] = []
        for op in self.gates:
            g = str(op[0])
            if g == "barrier":
                continue
            if g == "ccx":
                ops.extend(_decompose_ccx(int(op[1]), int(op[2]), int(op[3])))  # type: ignore[arg-type]
            elif g == "cswap":
                ops.extend(_decompose_cswap(int(op[1]), int(op[2]), int(op[3])))  # type: ignore[arg-type]
            else:
                ops.append(op)
        return ops

    def statevector(self) -> np.ndarray:
        """Simulate exact output statevector ``|psi>`` from ``|0...0>`` (wire 0 = MSB tensor axis)."""
        if self.num_qubits > 16:
            raise ValueError("Exact dense statevector simulation is capped at 16 qubits")
        tensor = np.zeros((2,) * self.num_qubits, dtype=np.complex128)
        tensor[(0,) * self.num_qubits] = 1.0 + 0.0j
        for op in self._expanded_1q_2q_ops():
            g = str(op[0])
            if g in _TWO_Q_MATS:
                u, v = int(op[1]), int(op[2])  # type: ignore[arg-type]
                g4 = _TWO_Q_MATS[g].reshape(2, 2, 2, 2)
                contracted = np.tensordot(g4, tensor, axes=([2, 3], [u, v]))
                tensor = np.moveaxis(contracted, (0, 1), (u, v))
            else:
                q = int(op[1])  # type: ignore[arg-type]
                params = [float(x) for x in op[2:]]  # type: ignore[arg-type]
                g2 = _gate_1q_matrix(g, params)
                contracted = np.tensordot(g2, tensor, axes=([1], [q]))
                tensor = np.moveaxis(contracted, 0, q)
        return tensor.reshape(-1)

    def unitary_matrix(self) -> np.ndarray:
        """Compute exact 2^n x 2^n circuit unitary in big-endian wire order."""
        if self.num_qubits > 10:
            raise ValueError("Exact dense unitary construction is capped at 10 qubits")
        n = self.num_qubits
        dim = 2**n
        tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * (2 * n))
        for op in self._expanded_1q_2q_ops():
            g = str(op[0])
            if g in _TWO_Q_MATS:
                u, v = int(op[1]), int(op[2])  # type: ignore[arg-type]
                g4 = _TWO_Q_MATS[g].reshape(2, 2, 2, 2)
                contracted = np.tensordot(g4, tensor, axes=([2, 3], [u, v]))
                tensor = np.moveaxis(contracted, (0, 1), (u, v))
            else:
                q = int(op[1])  # type: ignore[arg-type]
                params = [float(x) for x in op[2:]]  # type: ignore[arg-type]
                g2 = _gate_1q_matrix(g, params)
                contracted = np.tensordot(g2, tensor, axes=([1], [q]))
                tensor = np.moveaxis(contracted, 0, q)
        return tensor.reshape(dim, dim)

    def density_matrix(self) -> np.ndarray:
        sv = self.statevector()
        return validate_density(np.outer(sv, sv.conj()))

    def sample_counts(
        self,
        shots: int,
        *,
        rng: np.random.Generator | None = None,
        bit_order: str = "little",
    ) -> dict[str, int]:
        """Sample computational-basis counts.

        ``bit_order='little'`` matches Qiskit ``c[n-1]...c[0]``; ``bit_order='big'`` emits ``c[0]...c[n-1]``.
        """
        s = int(shots)
        if s < 1:
            raise ValueError("shots must be >= 1")
        if bit_order not in ("little", "big"):
            raise ValueError("bit_order must be 'little' or 'big'")
        sv = self.statevector()
        probs = np.clip(np.real(sv * sv.conj()), 0.0, None)
        probs /= float(probs.sum())
        gen = np.random.default_rng() if rng is None else rng
        draws = gen.choice(probs.size, size=s, p=probs)
        counts: dict[str, int] = {}
        n = self.num_qubits
        for idx in draws:
            big_str = format(int(idx), f"0{n}b")
            key = big_str[::-1] if bit_order == "little" else big_str
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def to_openqasm2(
        self,
        *,
        include_measurements: bool = True,
        emit_native_rzz: bool = False,
    ) -> str:
        """Emit clean OpenQASM 2.0 accepted natively by Ojanvu Planck 2 ``POST /v1/jobs``.

        When ``emit_native_rzz=True``, canonical ``cx(u,v); rz(theta,v); cx(u,v)`` sandwiches are
        emitted directly as Planck 2 native ``rzz(theta) q[u],q[v];`` instructions.
        """
        ir = self.lower_to_planck2_basis()
        lines = [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            f"qreg q[{ir.num_qubits}];",
        ]
        if include_measurements:
            lines.append(f"creg c[{ir.num_qubits}];")
        gates = ir.gates
        i = 0
        n_g = len(gates)
        while i < n_g:
            if (
                emit_native_rzz
                and i + 2 < n_g
                and str(gates[i][0]) == "cx"
                and str(gates[i + 1][0]) == "rz"
                and str(gates[i + 2][0]) == "cx"
                and gates[i][1] == gates[i + 2][1]
                and gates[i][2] == gates[i + 2][2]
                and gates[i + 1][1] == gates[i][2]
            ):
                u, v, ang = int(gates[i][1]), int(gates[i][2]), float(gates[i + 1][2])  # type: ignore[arg-type]
                lines.append(f"rzz({_fmt_angle(ang)}) q[{u}],q[{v}];")
                i += 3
                continue
            op = gates[i]
            g = str(op[0])
            if g in ("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg"):
                lines.append(f"{g} q[{int(op[1])}];")  # type: ignore[arg-type]
            elif g in ("rx", "ry", "rz"):
                lines.append(f"{g}({_fmt_angle(float(op[2]))}) q[{int(op[1])}];")  # type: ignore[arg-type]
            elif g in ("cx", "cz", "swap"):
                lines.append(f"{g} q[{int(op[1])}],q[{int(op[2])}];")  # type: ignore[arg-type]
            else:
                raise ValueError(f"Unexpected unlowered gate {op!r}")
            i += 1
        if include_measurements:
            for q in range(ir.num_qubits):
                lines.append(f"measure q[{q}] -> c[{q}];")
        return "\n".join(lines) + "\n"

    @classmethod
    def from_openqasm(cls, qasm_source: str, *, name: str = "parsed_qasm") -> QuantumCircuitIR:
        """Parse OpenQASM 2.0 or 3.0 circuit text into ``QuantumCircuitIR``."""
        if not isinstance(qasm_source, str) or not qasm_source.strip():
            raise ValueError("OpenQASM source must be a non-empty string")
        reg_offsets: dict[str, int] = {}
        total_qubits = 0
        ops: list[tuple[object, ...]] = []

        for raw_ln in qasm_source.splitlines():
            code_part = raw_ln.split("//", 1)[0].strip()
            if not code_part:
                continue
            for stmt in code_part.split(";"):
                ln = stmt.strip()
                if not ln:
                    continue
                ln = ln + ";"
                up = ln.upper()
                if up.startswith("OPENQASM ") or ln.startswith("include "):
                    continue
                if _CREG_RE.match(ln) or _BIT3_RE.match(ln):
                    continue
                m_q2 = _QREG_RE.match(ln)
                if m_q2:
                    rname, rsize = m_q2.group(1), int(m_q2.group(2))
                    reg_offsets[rname] = total_qubits
                    total_qubits += rsize
                    continue
                m_q3 = _QUBIT3_RE.match(ln)
                if m_q3:
                    rsize, rname = int(m_q3.group(1)), m_q3.group(2)
                    reg_offsets[rname] = total_qubits
                    total_qubits += rsize
                    continue
                if ln.startswith("measure ") or "= measure " in ln or ln.startswith("barrier"):
                    continue

                m_gate = _GATE_LINE_RE.match(ln)
                if not m_gate:
                    raise ValueError(f"Cannot parse OpenQASM statement: {raw_ln!r}")
                gname = m_gate.group(1).strip().lower()
                param_blob = m_gate.group(2)
                arg_blob = m_gate.group(3)

                params: list[float] = []
                if param_blob is not None and param_blob.strip():
                    params = [safe_eval_angle(tok) for tok in param_blob.split(",")]

                wires: list[int] = []
                for arg in arg_blob.split(","):
                    m_w = _WIRE_ARG_RE.match(arg)
                    if not m_w:
                        raise ValueError(f"Unsupported wire argument {arg!r} in {raw_ln!r}")
                    rname, idx = m_w.group(1), int(m_w.group(2))
                    if rname not in reg_offsets:
                        raise ValueError(f"Unknown quantum register {rname!r}")
                    wires.append(reg_offsets[rname] + idx)

                if gname == "rzz":
                    u, v = wires[0], wires[1]
                    ops.extend([("cx", u, v), ("rz", v, params[0]), ("cx", u, v)])
                elif gname in ("cp", "cu1"):
                    u, v, ph = wires[0], wires[1], params[0]
                    ops.extend([("rz", u, 0.5 * ph), ("rz", v, 0.5 * ph), ("cx", u, v), ("rz", v, -0.5 * ph), ("cx", u, v)])
                elif gname == "crz":
                    u, v, th = wires[0], wires[1], params[0]
                    ops.extend([("rz", v, 0.5 * th), ("cx", u, v), ("rz", v, -0.5 * th), ("cx", u, v)])
                elif gname == "sxdg":
                    q = wires[0]
                    ops.extend([("s", q), ("h", q), ("s", q)])
                elif gname == "u2":
                    ops.append(("u3", wires[0], 0.5 * math.pi, params[0], params[1]))
                else:
                    ops.append((gname, *wires, *params) if gname not in ("rx", "ry", "rz", "p", "u1", "u", "u3") else (gname, wires[0], *params))

        if total_qubits < 1:
            raise ValueError("No quantum registers declared in OpenQASM source")
        return cls(total_qubits, ops, name=name)

    def to_qiskit(self, *, include_measurements: bool = True) -> Any:
        """Convert to a ``qiskit.QuantumCircuit``."""
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(self.num_qubits, self.num_qubits if include_measurements else 0, name=self.name)
        for op in self.gates:
            g = str(op[0])
            if g == "barrier":
                qc.barrier()
            elif g == "id":
                qc.id(int(op[1]))  # type: ignore[arg-type]
            elif g in ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
                getattr(qc, g)(int(op[1]))  # type: ignore[arg-type]
            elif g in ("rx", "ry", "rz", "p"):
                getattr(qc, g)(float(op[2]), int(op[1]))  # type: ignore[arg-type]
            elif g == "u1":
                qc.p(float(op[2]), int(op[1]))  # type: ignore[arg-type]
            elif g == "u3":
                qc.u(float(op[2]), float(op[3]), float(op[4]), int(op[1]))  # type: ignore[arg-type]
            elif g in ("cx", "cz", "cy", "swap"):
                getattr(qc, g)(int(op[1]), int(op[2]))  # type: ignore[arg-type]
            elif g in ("ccx", "cswap"):
                getattr(qc, g)(int(op[1]), int(op[2]), int(op[3]))  # type: ignore[arg-type]
            else:
                raise ValueError(f"Cannot convert gate {op!r} to Qiskit")
        if include_measurements:
            qc.measure(range(self.num_qubits), range(self.num_qubits))
        return qc

    @classmethod
    def from_qiskit(cls, qc: Any) -> QuantumCircuitIR:
        """Convert a ``qiskit.QuantumCircuit`` into ``QuantumCircuitIR``."""
        qubit_map = {q: idx for idx, q in enumerate(qc.qubits)}
        ops: list[tuple[object, ...]] = []
        for inst in qc.data:
            op = inst.operation
            g = op.name.lower()
            if g in ("measure", "reset", "delay"):
                continue
            if g == "barrier":
                continue
            wires = [qubit_map[q] for q in inst.qubits]
            params = [float(p) for p in op.params]
            if g in ("id", "i", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
                ops.append((g, wires[0]))
            elif g in ("rx", "ry", "rz", "p", "u1"):
                ops.append((g, wires[0], params[0]))
            elif g in ("u", "u3"):
                ops.append(("u3", wires[0], params[0], params[1], params[2]))
            elif g == "u2":
                ops.append(("u3", wires[0], 0.5 * math.pi, params[0], params[1]))
            elif g in ("cx", "cz", "cy", "swap"):
                ops.append((g, wires[0], wires[1]))
            elif g in ("rzz",):
                # Map Qiskit rzz(theta) directly to Planck 2's canonical ZZ-fused triple!
                u, v = wires[0], wires[1]
                ops.extend([("cx", u, v), ("rz", v, params[0]), ("cx", u, v)])
            elif g in ("ccx", "cswap"):
                ops.append((g, wires[0], wires[1], wires[2]))
            else:
                # Fall back to Qiskit's qasm2 exporter if custom composite gate encountered
                from qiskit import qasm2

                return cls.from_openqasm(qasm2.dumps(qc), name=getattr(qc, "name", "qiskit_circuit"))
        return cls(len(qc.qubits), ops, name=getattr(qc, "name", "qiskit_circuit"))


@dataclass(frozen=True)
class CutAnalysis:
    """Static cut-budget analysis for Ojanvu Planck 2's MBQC / hybrid cutting compiler."""

    num_qubits: int
    is_pure_clifford: bool
    non_clifford_rotations: int
    two_qubit_gates: int
    fused_zz_blocks: int
    effective_cuts: int
    predicted_execution_mode: str
    max_connected_component_size: int = 0
    effective_cut_limit: int = 5


def _component_cut_summary(
    gates: Sequence[tuple[object, ...]],
    cut_edges: Sequence[tuple[int, int, int]],
) -> tuple[int, int]:
    """Return ``(max_connected_component_size, max_cuts_in_any_4plus_component)``."""
    adj: dict[int, set[int]] = {}
    for op in gates:
        g = str(op[0])
        if g in ("cx", "cz", "cy", "swap"):
            u, v = int(op[1]), int(op[2])  # type: ignore[arg-type]
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    visited: set[int] = set()
    comp_of: dict[int, int] = {}
    comp_sizes: dict[int, int] = {}
    cid = 0
    for node in adj:
        if node in visited:
            continue
        stack = [node]
        size = 0
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp_of[cur] = cid
            size += 1
            for nxt in adj[cur]:
                if nxt not in visited:
                    stack.append(nxt)
        comp_sizes[cid] = size
        cid += 1

    max_comp = max(comp_sizes.values(), default=0)
    comp_cuts: dict[int, int] = {}
    for u, _v, w_cuts in cut_edges:
        c = comp_of.get(u)
        if c is not None:
            comp_cuts[c] = comp_cuts.get(c, 0) + int(w_cuts)
    max_4plus_cuts = max((comp_cuts.get(c, 0) for c, sz in comp_sizes.items() if sz >= 4), default=0)
    return max_comp, max_4plus_cuts


def count_effective_zz_cuts(
    circuit: QuantumCircuitIR | str | Any,
    *,
    max_cuts: int = 5,
    connected_4q_limit: int | None = 4,
) -> CutAnalysis:
    """Analyze a circuit's effective non-Clifford cut count on Ojanvu Planck 2.

    Rules matching Planck 2's compiler (calibrated live on HYD-01):
    - Pure Clifford circuits execute natively via ``NATIVE_CLIFFORD_MBQC`` (0 cuts).
    - In non-Clifford circuits, each canonical ``cx(u, v); rz(theta, v); cx(u, v)`` sandwich
      fuses into **1 single ZZ cut** (0 cuts if ``theta`` is a Clifford multiple of pi/2).
    - Remaining unfused two-qubit entangling gates (``cx``, ``cz``, ``swap``=3) contribute
      cuts when combined with non-Clifford rotations.
    - By default ``max_cuts=5, connected_4q_limit=4`` preserves the Dec-16 frozen replay contract;
      upgraded Planck 2 (post-Dec-23 bounded non-Clifford engine) uses ``max_cuts=40,
      connected_4q_limit=None``.
    """
    if isinstance(circuit, QuantumCircuitIR):
        ir = circuit.lower_to_planck2_basis()
    elif isinstance(circuit, str):
        ir = QuantumCircuitIR.from_openqasm(circuit).lower_to_planck2_basis()
    else:
        ir = QuantumCircuitIR.from_qiskit(circuit).lower_to_planck2_basis()

    gates = ir.gates
    non_cliff_1q = 0
    two_q_total = 0
    fused_zz = 0
    unfused_2q_cuts = 0
    cut_edges: list[tuple[int, int, int]] = []

    i = 0
    n_ops = len(gates)
    while i < n_ops:
        op = gates[i]
        g = str(op[0])
        # Detect canonical cx(u, v); rz(theta, v); cx(u, v) sandwich
        if (
            g == "cx"
            and i + 2 < n_ops
            and str(gates[i + 1][0]) == "rz"
            and str(gates[i + 2][0]) == "cx"
            and gates[i][1] == gates[i + 2][1]
            and gates[i][2] == gates[i + 2][2]
            and gates[i + 1][1] == gates[i][2]
        ):
            theta = float(gates[i + 1][2])  # type: ignore[arg-type]
            two_q_total += 2
            if not _is_clifford_angle(theta):
                non_cliff_1q += 1
                fused_zz += 1
                cut_edges.append((int(gates[i][1]), int(gates[i][2]), 1))  # type: ignore[arg-type]
            i += 3
            continue

        if g in ("t", "tdg"):
            non_cliff_1q += 1
        elif g in ("rx", "ry", "rz"):
            if not _is_clifford_angle(float(op[2])):  # type: ignore[arg-type]
                non_cliff_1q += 1
        elif g in ("cx", "cz"):
            two_q_total += 1
            unfused_2q_cuts += 1
            cut_edges.append((int(op[1]), int(op[2]), 1))  # type: ignore[arg-type]
        elif g == "swap":
            two_q_total += 3
            unfused_2q_cuts += 3
            cut_edges.append((int(op[1]), int(op[2]), 3))  # type: ignore[arg-type]
        i += 1

    pure_clifford = (non_cliff_1q == 0)
    eff_cuts = 0 if pure_clifford else (fused_zz + unfused_2q_cuts)
    max_comp, max_4plus_cuts = _component_cut_summary(gates, cut_edges)
    cap_global = max(1, int(max_cuts))
    breaches_4q = (
        (not pure_clifford)
        and (connected_4q_limit is not None)
        and (max_4plus_cuts > int(connected_4q_limit))
    )
    cut_limit = int(connected_4q_limit) if (breaches_4q and connected_4q_limit is not None) else cap_global
    if pure_clifford:
        mode = "NATIVE_CLIFFORD_MBQC"
    elif (not breaches_4q) and eff_cuts <= cap_global:
        mode = "HYBRID_CIRCUIT_CUTTING"
    else:
        mode = "NATIVE_BLOCH_FALLBACK"

    return CutAnalysis(
        num_qubits=ir.num_qubits,
        is_pure_clifford=pure_clifford,
        non_clifford_rotations=non_cliff_1q,
        two_qubit_gates=two_q_total,
        fused_zz_blocks=fused_zz,
        effective_cuts=eff_cuts,
        predicted_execution_mode=mode,
        max_connected_component_size=max_comp,
        effective_cut_limit=cut_limit,
    )


def _wire_bit_from_bitstring(bitstring: str, wire: int, num_qubits: int, bit_order: str) -> int:
    if bit_order == "little":
        return 1 if bitstring[num_qubits - 1 - wire] == "1" else 0
    return 1 if bitstring[wire] == "1" else 0


class Planck2CutCompiler:
    """Cut-minimizing two-copy compiler for Ojanvu Planck 2 (k_eff <= 5 fail-closed)."""

    def __init__(self, *, max_cuts: int = 5, allow_bloch_fallback: bool = False) -> None:
        self.max_cuts = int(max_cuts)
        self.allow_bloch_fallback = bool(allow_bloch_fallback)

    @staticmethod
    def _shift_gates(gates: Sequence[tuple[object, ...]], offset: int) -> list[tuple[object, ...]]:
        if offset == 0:
            return list(gates)
        shifted: list[tuple[object, ...]] = []
        for op in gates:
            g = str(op[0])
            if g == "barrier":
                continue
            if g in ("id", "i", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
                shifted.append((g, int(op[1]) + offset))  # type: ignore[arg-type]
            elif g in ("rx", "ry", "rz", "p", "u1", "u", "u3"):
                shifted.append((g, int(op[1]) + offset, *op[2:]))  # type: ignore[arg-type]
            elif g in ("cx", "cz", "cy", "swap"):
                shifted.append((g, int(op[1]) + offset, int(op[2]) + offset))  # type: ignore[arg-type]
            elif g in ("ccx", "cswap"):
                shifted.append((g, int(op[1]) + offset, int(op[2]) + offset, int(op[3]) + offset))  # type: ignore[arg-type]
            else:
                raise ValueError(f"Unsupported gate in _shift_gates: {op!r}")
        return shifted

    def _validate_cut_budget(self, ir: QuantumCircuitIR) -> CutAnalysis:
        analysis = count_effective_zz_cuts(ir)
        eff_limit = min(self.max_cuts, analysis.effective_cut_limit)
        if not self.allow_bloch_fallback and analysis.effective_cuts > eff_limit:
            raise CutBudgetExceededError(
                f"Circuit {ir.name!r} requires k_eff={analysis.effective_cuts} cuts (> limit={eff_limit}; "
                f"max_connected_component={analysis.max_connected_component_size}), "
                f"which would degrade into NATIVE_BLOCH_FALLBACK on Planck 2. Use Destructive-Bell readout, "
                f"ZZFusedBrickworkEncoder, dag_zz_fuse, or set allow_bloch_fallback=True explicitly."
            )
        return analysis

    def compile_destructive_bell_overlap(
        self,
        prep_a: StatePrepSpec,
        prep_b: StatePrepSpec,
        *,
        pair_wires: Sequence[tuple[int, int]] | None = None,
        name: str = "destructive_bell_overlap",
    ) -> tuple[QuantumCircuitIR, tuple[tuple[int, int], ...]]:
        """Compile two-state SWAP overlap ``Tr(rho sigma)`` using 1 CX + 1 H per pair (0 ancillas)."""
        if prep_a.num_qubits != prep_b.num_qubits:
            raise ValueError("prep_a and prep_b must have equal system qubit counts")
        wa = prep_a.physical_wires_per_copy
        wb = prep_b.physical_wires_per_copy
        ops = self._shift_gates(prep_a.gates, 0) + self._shift_gates(prep_b.gates, wa)
        phys_pairs = (
            tuple((q, wa + q) for q in range(prep_a.num_qubits))
            if pair_wires is None
            else tuple((int(a), int(b)) for a, b in pair_wires)
        )
        for pa, pb in phys_pairs:
            ops.append(("cx", pa, pb))
            ops.append(("h", pa))
        ir = QuantumCircuitIR(wa + wb, ops, name=name)
        self._validate_cut_budget(ir)
        return ir, phys_pairs

    def compile_naive_cswap_overlap(
        self,
        prep_a: StatePrepSpec,
        prep_b: StatePrepSpec,
        *,
        name: str = "naive_hadamard_cswap_overlap",
    ) -> QuantumCircuitIR:
        """Compile textbook Hadamard-CSWAP test (1 ancilla + n CSWAP gates = 8*n CX + 7*n T cuts).

        Provided as an explicit benchmark baseline illustrating why textbook CSWAP overflows
        Planck 2's ``k <= 5`` hybrid cutting ceiling even for 1-qubit states (``k_eff >= 8``).
        """
        if prep_a.num_qubits != prep_b.num_qubits:
            raise ValueError("prep_a and prep_b must have equal system qubit counts")
        wa = prep_a.physical_wires_per_copy
        wb = prep_b.physical_wires_per_copy
        # Wire 0 is the Hadamard control ancilla; Copy A starts at 1; Copy B starts at 1 + wa
        ops: list[tuple[object, ...]] = [("h", 0)]
        ops.extend(self._shift_gates(prep_a.gates, 1))
        ops.extend(self._shift_gates(prep_b.gates, 1 + wa))
        for q in range(prep_a.num_qubits):
            ops.append(("cswap", 0, 1 + q, 1 + wa + q))
        ops.append(("h", 0))
        ir = QuantumCircuitIR(1 + wa + wb, ops, name=name)
        self._validate_cut_budget(ir)
        return ir

    def _run_ir_on_backend(
        self,
        ir: QuantumCircuitIR,
        backend: Any,
        shots: int,
    ) -> tuple[dict[str, int], str, str, int, str]:
        """Dispatch a compiled QuantumCircuitIR to OjanvuBackend, Qiskit BackendV2, or callable."""
        analysis = self._validate_cut_budget(ir)
        job = backend.run(ir, shots=int(shots), allow_bloch_fallback=self.allow_bloch_fallback)
        res = job.result()
        counts = dict(res.get_counts())
        bit_order = getattr(res, "bit_order", "little")
        exec_mode = (
            res.execution_mode()
            if callable(getattr(res, "execution_mode", None))
            else getattr(res, "execution_mode", None)
        ) or analysis.predicted_execution_mode
        if not self.allow_bloch_fallback and str(exec_mode).upper() in {
            "NATIVE_BLOCH_FALLBACK",
            "CQO_BLOCH_OPTICAL",
            "BLOCH_FALLBACK",
        }:
            raise CutBudgetExceededError(
                f"Backend returned approximate fallback mode {exec_mode!r} while allow_bloch_fallback=False"
            )
        jid = job.job_id() if callable(getattr(job, "job_id", None)) else str(getattr(job, "job_id", ""))
        billed = int(getattr(res, "billed_shots", sum(counts.values())))
        return counts, str(bit_order), str(exec_mode), billed, jid

    def execute_two_state_overlap(
        self,
        prep_a: StatePrepSpec,
        prep_b: StatePrepSpec,
        *,
        backend: Any,
        shots: int = 256,
    ) -> ShotEstimate:
        """Execute 1-cut-per-pair Destructive-Bell overlap ``Tr(rho sigma)`` on ``backend``."""
        ir, phys_pairs = self.compile_destructive_bell_overlap(prep_a, prep_b)
        analysis = count_effective_zz_cuts(ir)
        counts, bit_order, exec_mode, billed, jid = self._run_ir_on_backend(ir, backend, shots)
        total = sum(counts.values())
        vals_expanded: list[float] = []
        for bstr, cnt in counts.items():
            parity = 0
            for pa, pb in phys_pairs:
                ma = _wire_bit_from_bitstring(bstr, pa, ir.num_qubits, bit_order)
                mb = _wire_bit_from_bitstring(bstr, pb, ir.num_qubits, bit_order)
                parity ^= (ma & mb)
            v = -1.0 if parity else 1.0
            vals_expanded.extend([v] * int(cnt))
        arr = np.asarray(vals_expanded, dtype=np.float64)
        var = float(np.var(arr, ddof=1)) if total > 1 else 0.0
        return ShotEstimate(
            value=float(np.mean(arr)),
            sample_variance=var,
            standard_error=float(np.sqrt(var / max(1, total))),
            shots=total,
            execution_mode=exec_mode,
            non_clifford_cuts=analysis.effective_cuts,
            billed_shots=billed,
            provider_job_ids=(jid,) if jid else (),
        )

    def _prepare_two_copy_base_ops(
        self,
        state_prep: StatePrepSpec,
        encoder_gates: Sequence[tuple[object, ...]],
        kept_wires: Sequence[int],
    ) -> tuple[int, list[tuple[object, ...]], tuple[int, ...]]:
        w_copy = state_prep.physical_wires_per_copy
        n = state_prep.num_qubits
        base_ops = (
            self._shift_gates(state_prep.gates, 0)
            + self._shift_gates(encoder_gates, 0)
            + self._shift_gates(state_prep.gates, w_copy)
        )
        obs_to_phys = tuple(int(w) for w in kept_wires) + tuple(w_copy + q for q in range(n))
        return 2 * w_copy, base_ops, obs_to_phys

    def execute_neuron(
        self,
        neuron: QuantumMemoryNeuron,
        *,
        state_prep: StatePrepSpec,
        backend: Any,
        shots: int = 256,
    ) -> ShotEstimate:
        net = SharedQuantumMemoryNetwork({neuron.name: neuron})
        return self.execute_shared_network(net, state_prep=state_prep, backend=backend, shots=shots)[neuron.name]

    def execute_shared_network(
        self,
        network: SharedQuantumMemoryNetwork,
        *,
        state_prep: StatePrepSpec,
        backend: Any,
        shots: int = 256,
    ) -> dict[str, ShotEstimate]:
        """Compile and execute all heads of a ``SharedQuantumMemoryNetwork`` with pooled QWC & Bell batching."""
        encoder = network.encoder
        if state_prep.num_qubits != encoder.input_qubits:
            raise ValueError("state_prep.num_qubits does not match encoder.input_qubits")

        # Handle convex ensemble StatePrepSpecs seamlessly by weighted branch aggregation
        if state_prep.ensemble_branches is not None and state_prep.mixing_weights is not None:
            return self._execute_ensemble_branches(network, state_prep=state_prep, backend=backend, shots=shots)

        enc_gates = encoder.gate_sequence()
        if enc_gates is None:
            raise ValueError(
                f"Encoder {encoder.__class__.__name__} does not provide gate-level instructions for hardware compilation"
            )

        total_wires, base_ops, obs_to_phys = self._prepare_two_copy_base_ops(
            state_prep,
            enc_gates,
            encoder.kept_wires(),
        )
        nq_obs = len(obs_to_phys)
        id_label = "I" * nq_obs

        # Separate Bell-SWAP heads from general Pauli-decomposed heads
        bell_groups: dict[tuple[tuple[int, int], ...], list[str]] = {}
        head_pauli_maps: dict[str, dict[str, float]] = {}
        non_id_paulis: list[str] = []

        for h_name, neuron in network.neurons.items():
            obs = neuron.observable
            if obs.is_destructive_bell_swap:
                logical_pairs = (
                    obs.bell_pairs
                    if obs.bell_pairs is not None
                    else tuple((j, encoder.memory_qubits + j) for j in range(encoder.memory_qubits))
                )
                bell_groups.setdefault(logical_pairs, []).append(h_name)
            else:
                p_terms = obs.decompose_pauli()
                head_pauli_maps[h_name] = p_terms
                for lbl in p_terms:
                    if lbl != id_label and lbl not in non_id_paulis:
                        non_id_paulis.append(lbl)

        estimates: dict[str, ShotEstimate] = {}
        all_job_ids: list[str] = []
        total_billed = 0

        # 1. Execute pooled Destructive-Bell circuits (1 circuit per distinct pair-topology)
        bell_results: dict[tuple[tuple[int, int], ...], tuple[float, float, int, str, int, int, str]] = {}
        for logical_pairs in bell_groups:
            ops = list(base_ops)
            phys_pairs = tuple((obs_to_phys[la], obs_to_phys[lb]) for la, lb in logical_pairs)
            for pa, pb in phys_pairs:
                ops.append(("cx", pa, pb))
                ops.append(("h", pa))
            ir = QuantumCircuitIR(total_wires, ops, name="qmemnet_bell_pool")
            analysis = count_effective_zz_cuts(ir)
            counts, bit_order, exec_mode, billed, jid = self._run_ir_on_backend(ir, backend, shots)
            if jid and jid not in all_job_ids:
                all_job_ids.append(jid)
            total_billed += billed

            tot_s = sum(counts.values())
            draws: list[float] = []
            for bstr, cnt in counts.items():
                parity = 0
                for pa, pb in phys_pairs:
                    ma = _wire_bit_from_bitstring(bstr, pa, total_wires, bit_order)
                    mb = _wire_bit_from_bitstring(bstr, pb, total_wires, bit_order)
                    parity ^= (ma & mb)
                draws.extend([-1.0 if parity else 1.0] * int(cnt))
            arr = np.asarray(draws, dtype=np.float64)
            var = float(np.var(arr, ddof=1)) if tot_s > 1 else 0.0
            bell_results[logical_pairs] = (
                float(np.mean(arr)),
                var,
                tot_s,
                exec_mode,
                analysis.effective_cuts,
                billed,
                jid,
            )

        for logical_pairs, head_names in bell_groups.items():
            mean_v, var_v, tot_s, exec_mode, cuts, billed, jid = bell_results[logical_pairs]
            for h_name in head_names:
                bias = network.neurons[h_name].bias
                estimates[h_name] = ShotEstimate(
                    value=mean_v + bias,
                    sample_variance=var_v,
                    standard_error=float(np.sqrt(var_v / max(1, tot_s))),
                    shots=tot_s,
                    execution_mode=exec_mode,
                    non_clifford_cuts=cuts,
                    billed_shots=billed,
                    provider_job_ids=(jid,) if jid else (),
                )

        # 2. Execute pooled QWC Pauli-group circuits for all remaining heads
        if head_pauli_maps:
            qwc_groups = group_qwc_pauli_terms(non_id_paulis)
            # Store raw per-shot array of +-1 eigenvalues per Pauli label in each QWC group
            group_outcomes: list[tuple[dict[str, np.ndarray], int, str, int, int, str]] = []
            for g_idx, (basis_str, members) in enumerate(qwc_groups):
                ops = list(base_ops)
                for l_idx, axis in enumerate(basis_str):
                    pw = obs_to_phys[l_idx]
                    if axis == "X":
                        ops.append(("h", pw))
                    elif axis == "Y":
                        ops.append(("sdg", pw))
                        ops.append(("h", pw))
                ir = QuantumCircuitIR(total_wires, ops, name=f"qmemnet_qwc_{g_idx}")
                analysis = count_effective_zz_cuts(ir)
                counts, bit_order, exec_mode, billed, jid = self._run_ir_on_backend(ir, backend, shots)
                if jid and jid not in all_job_ids:
                    all_job_ids.append(jid)
                total_billed += billed

                tot_s = sum(counts.values())
                lbl_draws: dict[str, list[float]] = {m: [] for m in members}
                for bstr, cnt in counts.items():
                    wire_bits = [
                        _wire_bit_from_bitstring(bstr, obs_to_phys[l_idx], total_wires, bit_order)
                        for l_idx in range(nq_obs)
                    ]
                    for m_lbl in members:
                        par = 0
                        for l_idx, ch in enumerate(m_lbl):
                            if ch != "I":
                                par ^= wire_bits[l_idx]
                        lbl_draws[m_lbl].extend([-1.0 if par else 1.0] * int(cnt))
                group_outcomes.append(
                    (
                        {m: np.asarray(v, dtype=np.float64) for m, v in lbl_draws.items()},
                        tot_s,
                        exec_mode,
                        analysis.effective_cuts,
                        billed,
                        jid,
                    )
                )

            qwc_billed = sum(item[4] for item in group_outcomes)
            qwc_jids = tuple(item[5] for item in group_outcomes if item[5])
            max_cuts_seen = max((item[3] for item in group_outcomes), default=0)
            mode_seen = group_outcomes[0][2] if group_outcomes else "EXACT_IDENTITY_ONLY"

            for h_name, p_terms in head_pauli_maps.items():
                neuron = network.neurons[h_name]
                acc_mean = float(neuron.bias + p_terms.get(id_label, 0.0))
                acc_var = 0.0
                acc_se_sq = 0.0
                shots_rep = int(shots)
                for lbl_arrs, tot_s, _, _, _, _ in group_outcomes:
                    shots_rep = tot_s
                    active = [coeff * lbl_arrs[lbl] for lbl, coeff in p_terms.items() if lbl in lbl_arrs]
                    if active:
                        g_sum = np.sum(active, axis=0)
                        acc_mean += float(np.mean(g_sum))
                        g_var = float(np.var(g_sum, ddof=1)) if tot_s > 1 else 0.0
                        acc_var += g_var
                        acc_se_sq += g_var / max(1, tot_s)
                estimates[h_name] = ShotEstimate(
                    value=acc_mean,
                    sample_variance=acc_var,
                    standard_error=float(np.sqrt(acc_se_sq)),
                    shots=shots_rep,
                    execution_mode=mode_seen,
                    non_clifford_cuts=max_cuts_seen,
                    billed_shots=qwc_billed,
                    provider_job_ids=qwc_jids,
                )

        return estimates

    def _execute_ensemble_branches(
        self,
        network: SharedQuantumMemoryNetwork,
        *,
        state_prep: StatePrepSpec,
        backend: Any,
        shots: int,
    ) -> dict[str, ShotEstimate]:
        assert state_prep.ensemble_branches is not None and state_prep.mixing_weights is not None
        weights = [float(w) for w in state_prep.mixing_weights]
        branches = [
            StatePrepSpec(
                num_qubits=state_prep.num_qubits,
                purified_total_qubits=state_prep.purified_total_qubits,
                gates=b_ops,
                label=f"{state_prep.label}_b{idx}",
            )
            for idx, b_ops in enumerate(state_prep.ensemble_branches)
        ]
        k_b = len(branches)
        acc_val = {name: 0.0 for name in network.neurons}
        acc_se_sq = {name: 0.0 for name in network.neurons}
        all_jids: list[str] = []
        tot_billed = 0
        max_cuts = 0
        mode_seen = "HYBRID_CIRCUIT_CUTTING"

        # Two copies of rho = sum_a w_a rho_a expand bilinearly into sum_{a, b} w_a w_b (E(rho_a) tensor rho_b)
        for a_idx in range(k_b):
            for b_idx in range(k_b):
                wab = weights[a_idx] * weights[b_idx]
                if wab <= 1e-12:
                    continue
                if a_idx == b_idx:
                    b_ests = self.execute_shared_network(network, state_prep=branches[a_idx], backend=backend, shots=shots)
                else:
                    b_ests = self._execute_cross_branch_pair(
                        network,
                        prep_mem=branches[a_idx],
                        prep_in=branches[b_idx],
                        backend=backend,
                        shots=shots,
                    )
                for name, est in b_ests.items():
                    acc_val[name] += wab * (est.value - network.neurons[name].bias)
                    acc_se_sq[name] += (wab * est.standard_error) ** 2
                    max_cuts = max(max_cuts, est.non_clifford_cuts)
                    mode_seen = est.execution_mode
                    for jid in est.provider_job_ids:
                        if jid not in all_jids:
                            all_jids.append(jid)
                if b_ests:
                    tot_billed += next(iter(b_ests.values())).billed_shots

        return {
            name: ShotEstimate(
                value=acc_val[name] + network.neurons[name].bias,
                sample_variance=acc_se_sq[name] * shots,
                standard_error=float(np.sqrt(acc_se_sq[name])),
                shots=shots,
                execution_mode=mode_seen,
                non_clifford_cuts=max_cuts,
                billed_shots=tot_billed,
                provider_job_ids=tuple(all_jids),
            )
            for name in network.neurons
        }

    def _execute_cross_branch_pair(
        self,
        network: SharedQuantumMemoryNetwork,
        *,
        prep_mem: StatePrepSpec,
        prep_in: StatePrepSpec,
        backend: Any,
        shots: int,
    ) -> dict[str, ShotEstimate]:
        encoder = network.encoder
        enc_gates = encoder.gate_sequence()
        if enc_gates is None:
            raise ValueError("Encoder lacks gate_sequence for hardware execution")
        wm = prep_mem.physical_wires_per_copy
        wi = prep_in.physical_wires_per_copy
        combined_spec = StatePrepSpec(
            num_qubits=prep_mem.num_qubits,
            purified_total_qubits=max(wm, wi),
            gates=prep_mem.gates,
        )
        # Build explicit asymmetric base ops (prep_mem on copy 1, prep_in on copy 2)
        base_ops = (
            self._shift_gates(prep_mem.gates, 0)
            + self._shift_gates(enc_gates, 0)
            + self._shift_gates(prep_in.gates, wm)
        )
        obs_to_phys = tuple(int(w) for w in encoder.kept_wires()) + tuple(wm + q for q in range(prep_in.num_qubits))
        total_wires = wm + wi
        nq_obs = len(obs_to_phys)
        id_label = "I" * nq_obs

        out: dict[str, ShotEstimate] = {}
        for h_name, neuron in network.neurons.items():
            obs = neuron.observable
            if obs.is_destructive_bell_swap:
                lp = obs.bell_pairs or tuple((j, encoder.memory_qubits + j) for j in range(encoder.memory_qubits))
                ops = list(base_ops)
                pp = tuple((obs_to_phys[a], obs_to_phys[b]) for a, b in lp)
                for pa, pb in pp:
                    ops.extend([("cx", pa, pb), ("h", pa)])
                ir = QuantumCircuitIR(total_wires, ops, name="qmemnet_cross_bell")
                analysis = count_effective_zz_cuts(ir)
                counts, bit_order, exec_mode, billed, jid = self._run_ir_on_backend(ir, backend, shots)
                tot_s = sum(counts.values())
                draws: list[float] = []
                for bstr, cnt in counts.items():
                    par = 0
                    for pa, pb in pp:
                        par ^= (
                            _wire_bit_from_bitstring(bstr, pa, total_wires, bit_order)
                            & _wire_bit_from_bitstring(bstr, pb, total_wires, bit_order)
                        )
                    draws.extend([-1.0 if par else 1.0] * int(cnt))
                arr = np.asarray(draws, dtype=np.float64)
                var = float(np.var(arr, ddof=1)) if tot_s > 1 else 0.0
                out[h_name] = ShotEstimate(
                    value=float(np.mean(arr) + neuron.bias),
                    sample_variance=var,
                    standard_error=float(np.sqrt(var / max(1, tot_s))),
                    shots=tot_s,
                    execution_mode=exec_mode,
                    non_clifford_cuts=analysis.effective_cuts,
                    billed_shots=billed,
                    provider_job_ids=(jid,) if jid else (),
                )
            else:
                p_terms = obs.decompose_pauli()
                non_id = [k for k in p_terms if k != id_label]
                qwc = group_qwc_pauli_terms(non_id)
                acc_m = float(neuron.bias + p_terms.get(id_label, 0.0))
                acc_v = 0.0
                acc_se2 = 0.0
                jids: list[str] = []
                b_sum = 0
                max_c = 0
                m_seen = "HYBRID_CIRCUIT_CUTTING"
                for basis_str, members in qwc:
                    ops = list(base_ops)
                    for l_idx, ax in enumerate(basis_str):
                        pw = obs_to_phys[l_idx]
                        if ax == "X":
                            ops.append(("h", pw))
                        elif ax == "Y":
                            ops.extend([("sdg", pw), ("h", pw)])
                    ir = QuantumCircuitIR(total_wires, ops, name="qmemnet_cross_qwc")
                    an = count_effective_zz_cuts(ir)
                    counts, bit_order, exec_mode, billed, jid = self._run_ir_on_backend(ir, backend, shots)
                    max_c = max(max_c, an.effective_cuts)
                    m_seen = exec_mode
                    b_sum += billed
                    if jid:
                        jids.append(jid)
                    tot_s = sum(counts.values())
                    shot_vals: list[float] = []
                    for bstr, cnt in counts.items():
                        wb = [_wire_bit_from_bitstring(bstr, obs_to_phys[l], total_wires, bit_order) for l in range(nq_obs)]
                        sv = 0.0
                        for m_lbl in members:
                            par = 0
                            for l, ch in enumerate(m_lbl):
                                if ch != "I":
                                    par ^= wb[l]
                            sv += p_terms[m_lbl] * (-1.0 if par else 1.0)
                        shot_vals.extend([sv] * int(cnt))
                    arr = np.asarray(shot_vals, dtype=np.float64)
                    gv = float(np.var(arr, ddof=1)) if tot_s > 1 else 0.0
                    acc_m += float(np.mean(arr))
                    acc_v += gv
                    acc_se2 += gv / max(1, tot_s)
                _ = combined_spec
                out[h_name] = ShotEstimate(
                    value=acc_m,
                    sample_variance=acc_v,
                    standard_error=float(np.sqrt(acc_se2)),
                    shots=shots,
                    execution_mode=m_seen,
                    non_clifford_cuts=max_c,
                    billed_shots=b_sum,
                    provider_job_ids=tuple(jids),
                )
        return out
