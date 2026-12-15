"""Commutation-aware DAG dependency graph ZZ fuser for Ojanvu Planck 2 cut minimization."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any

from ..circuits.compiler import QuantumCircuitIR
from ..ops import (
    CNOT,
    CPhase,
    CZ,
    Hadamard,
    Identity,
    IsingXX,
    IsingYY,
    IsingZZ,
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
    SXdg,
    Sdg,
    T,
    Tdg,
    _param_to_float,
    pause_recording,
)
from ..qnode import CircuitTape, QNode


_Z_DIAGONAL = frozenset({"id", "z", "s", "sdg", "t", "tdg", "rz", "p", "u1", "cz", "cphase", "isingzz"})
_X_DIAGONAL = frozenset({"id", "x", "sx", "sxdg", "rx", "isingxx"})
_Y_DIAGONAL = frozenset({"id", "y", "ry", "isingyy"})
_SELF_INVERSE_IR = frozenset({"x", "y", "z", "h", "cx", "cz", "cy", "swap", "ecr"})
_INVERSE_IR_PAIRS = frozenset(
    {("s", "sdg"), ("sdg", "s"), ("t", "tdg"), ("tdg", "t"), ("sx", "sxdg"), ("sxdg", "sx")}
)
_ROT_PERIODS = {
    "rx": 4.0 * math.pi,
    "ry": 4.0 * math.pi,
    "rz": 4.0 * math.pi,
    "p": 2.0 * math.pi,
    "isingxx": 4.0 * math.pi,
    "isingyy": 4.0 * math.pi,
    "isingzz": 4.0 * math.pi,
    "cphase": 2.0 * math.pi,
}
_SYMMETRIC_2Q = frozenset({"cz", "swap", "isingxx", "isingyy", "isingzz", "cphase"})


@dataclass
class _DAGNode:
    kind: str
    wires: tuple[int, ...]
    param: float | None = None
    orig_op: Operation | None = None
    ir_tuple: tuple[object, ...] | None = None


def _is_zero_mod(angle: float, period: float, atol: float = 1e-12) -> bool:
    rem = angle % period
    return rem <= atol or (period - rem) <= atol


def _nodes_commute(a: _DAGNode, b: _DAGNode) -> bool:
    """Sound algebraic commutation oracle preserving exact unitary (including global phase)."""
    if a.kind == "id" or b.kind == "id":
        return True
    wa = set(a.wires)
    wb = set(b.wires)
    if not (wa & wb):
        return True
    if a.kind == "opaque" or b.kind == "opaque":
        return False
    if a.kind in _Z_DIAGONAL and b.kind in _Z_DIAGONAL:
        return True
    if a.kind in _X_DIAGONAL and b.kind in _X_DIAGONAL:
        return True
    if a.kind in _Y_DIAGONAL and b.kind in _Y_DIAGONAL:
        return True
    if a.kind == "cx" and b.kind == "cx":
        c1, t1 = a.wires
        c2, t2 = b.wires
        return c1 != t2 and t1 != c2
    if a.kind == "cx":
        c, t = a.wires
        if b.kind in _Z_DIAGONAL and t not in wb:
            return True
        if b.kind in _X_DIAGONAL and c not in wb:
            return True
    if b.kind == "cx":
        c, t = b.wires
        if a.kind in _Z_DIAGONAL and t not in wa:
            return True
        if a.kind in _X_DIAGONAL and c not in wa:
            return True
    return False


def _build_commutation_dag(nodes: list[_DAGNode]) -> tuple[list[set[int]], list[set[int]]]:
    n = len(nodes)
    succ: list[set[int]] = [set() for _ in range(n)]
    pred: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if not _nodes_commute(nodes[i], nodes[j]):
                succ[i].add(j)
                pred[j].add(i)
    return succ, pred


def _compute_reachability(n: int, succ: list[set[int]], pred: list[set[int]]) -> tuple[list[int], list[int]]:
    """Compute bitmask transitive reachability (descendants & ancestors) in O(n * E / 64)."""
    desc = [0] * n
    for i in range(n - 1, -1, -1):
        mask = 0
        for j in succ[i]:
            mask |= (1 << j) | desc[j]
        desc[i] = mask

    anc = [0] * n
    for j in range(n):
        mask = 0
        for i in pred[j]:
            mask |= (1 << i) | anc[i]
        anc[j] = mask
    return desc, anc


def _is_convex_set(subset: tuple[int, ...], desc: list[int], anc: list[int]) -> bool:
    """A vertex subset S is schedule-contiguous iff no x not in S satisfies s1 ->* x ->* s2."""
    s_mask = 0
    for idx in subset:
        s_mask |= 1 << idx
    all_desc = 0
    all_anc = 0
    for idx in subset:
        all_desc |= desc[idx]
        all_anc |= anc[idx]
    between = (all_desc & all_anc) & ~s_mask
    return between == 0


def _topo_sort_contracted(
    nodes: list[_DAGNode],
    succ: list[set[int]],
    replacements: dict[int, _DAGNode | None],
    merged_groups: list[tuple[tuple[int, ...], _DAGNode | None]],
) -> list[_DAGNode]:
    """Contract disjoint convex groups in a DAG and emit a valid topological ordering."""
    n = len(nodes)
    # Map each original vertex to its group representative id (negative ids for merged supernodes)
    owner: list[int] = list(range(n))
    group_node: dict[int, _DAGNode | None] = {i: replacements.get(i, nodes[i]) for i in range(n)}
    order_key: dict[int, int] = {i: i for i in range(n)}

    for g_idx, (members, new_node) in enumerate(merged_groups):
        rep = n + g_idx
        for m in members:
            owner[m] = rep
        group_node[rep] = new_node
        order_key[rep] = min(members)

    active_reps = sorted(set(owner))
    g_succ: dict[int, set[int]] = {r: set() for r in active_reps}
    indeg: dict[int, int] = {r: 0 for r in active_reps}

    for u in range(n):
        ru = owner[u]
        for v in succ[u]:
            rv = owner[v]
            if ru != rv and rv not in g_succ[ru]:
                g_succ[ru].add(rv)
                indeg[rv] += 1

    # Min-heap keyed by original earliest index to keep output deterministic & faithful
    heap: list[tuple[int, int]] = [(order_key[r], r) for r in active_reps if indeg[r] == 0]
    heapq.heapify(heap)
    out: list[_DAGNode] = []
    visited = 0
    while heap:
        _, r = heapq.heappop(heap)
        visited += 1
        nd = group_node[r]
        if nd is not None and nd.kind != "id":
            out.append(nd)
        for nxt in g_succ[r]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (order_key[nxt], nxt))

    if visited != len(active_reps):  # pragma: no cover - convex contraction mathematically guarantees acyclicity
        raise RuntimeError("Internal cycle detected during DAG ZZ fusion")
    return out


def _fuse_nodes_dag(nodes: list[_DAGNode], *, max_passes: int = 32, atol: float = 1e-12) -> list[_DAGNode]:
    """Run iterative commutation-aware DAG ZZ fusion, rotation merging, and inverse cancellation."""
    cur = [nd for nd in nodes if nd.kind != "id"]
    for _ in range(max_passes):
        n = len(cur)
        if n <= 1:
            break
        succ, pred = _build_commutation_dag(cur)
        desc, anc = _compute_reachability(n, succ, pred)

        used: set[int] = set()
        merged_groups: list[tuple[tuple[int, ...], _DAGNode | None]] = []
        changed = False

        # Priority 1: Form IsingZZ(theta, (min(u,v), max(u,v))) from convex CX(u,v) - RZ(theta,v) - CX(u,v)
        for i in range(n):
            if i in used or cur[i].kind != "cx":
                continue
            u, v = cur[i].wires
            # Find candidate RZ on target v directly after i
            best_triple: tuple[int, int, int] | None = None
            for j in sorted(succ[i]):
                if j in used or cur[j].kind != "rz" or cur[j].wires != (v,):
                    continue
                for k in sorted(succ[j]):
                    if k in used or cur[k].kind != "cx" or cur[k].wires != (u, v):
                        continue
                    if _is_convex_set((i, j, k), desc, anc):
                        best_triple = (i, j, k)
                        break
                if best_triple is not None:
                    break
            if best_triple is not None:
                i0, j0, k0 = best_triple
                theta = float(cur[j0].param or 0.0)
                used.update(best_triple)
                pair = (min(u, v), max(u, v))
                new_nd = None if _is_zero_mod(theta, 4.0 * math.pi, atol) else _DAGNode("isingzz", pair, theta)
                merged_groups.append((best_triple, new_nd))
                changed = True

        # Priority 2: Fuse adjacent/commuting IsingZZ / IsingXX / IsingYY / 1Q rotations on identical wires
        for i in range(n):
            if i in used or cur[i].kind not in _ROT_PERIODS:
                continue
            ki = cur[i].kind
            wi = cur[i].wires
            period = _ROT_PERIODS[ki]
            for j in range(i + 1, n):
                if j in used or cur[j].kind != ki:
                    continue
                same_w = (cur[j].wires == wi) or (ki in _SYMMETRIC_2Q and set(cur[j].wires) == set(wi))
                if not same_w:
                    continue
                if _is_convex_set((i, j), desc, anc):
                    theta = float(cur[i].param or 0.0) + float(cur[j].param or 0.0)
                    canon_w = (min(wi[0], wi[1]), max(wi[0], wi[1])) if ki in _SYMMETRIC_2Q else wi
                    new_nd = None if _is_zero_mod(theta, period, atol) else _DAGNode(ki, canon_w, theta)
                    used.add(i)
                    used.add(j)
                    merged_groups.append(((i, j), new_nd))
                    changed = True
                    break

        # Priority 3: Cancel exact convex inverse pairs (CX-CX, CZ-CZ, H-H, S-Sdg, T-Tdg, ...)
        for i in range(n):
            if i in used:
                continue
            ki = cur[i].kind
            wi = cur[i].wires
            if ki not in _SELF_INVERSE_IR and not any(p[0] == ki for p in _INVERSE_IR_PAIRS):
                continue
            for j in range(i + 1, n):
                if j in used:
                    continue
                kj = cur[j].kind
                is_inv = (ki == kj and ki in _SELF_INVERSE_IR) or ((ki, kj) in _INVERSE_IR_PAIRS)
                if not is_inv:
                    continue
                same_w = (cur[j].wires == wi) or (ki in _SYMMETRIC_2Q and set(cur[j].wires) == set(wi))
                if not same_w:
                    continue
                if _is_convex_set((i, j), desc, anc):
                    used.add(i)
                    used.add(j)
                    merged_groups.append(((i, j), None))
                    changed = True
                    break

        if not changed:
            break
        cur = _topo_sort_contracted(cur, succ, {}, merged_groups)

    return cur


# ---------------------------------------------------------------------------
# Conversion helpers between CircuitTape / QuantumCircuitIR and _DAGNode
# ---------------------------------------------------------------------------


def _op_to_node(op: Operation) -> _DAGNode:
    if op.is_channel:
        return _DAGNode("opaque", op.wires, orig_op=op)
    name = op.name
    simple_map = {
        "Identity": "id",
        "PauliX": "x",
        "PauliY": "y",
        "PauliZ": "z",
        "Hadamard": "h",
        "S": "s",
        "Sdg": "sdg",
        "T": "t",
        "Tdg": "tdg",
        "SX": "sx",
        "SXdg": "sxdg",
        "CNOT": "cx",
        "CY": "cy",
        "CZ": "cz",
        "SWAP": "swap",
        "ECR": "ecr",
    }
    if name in simple_map:
        k = simple_map[name]
        w = (min(op.wires[0], op.wires[1]), max(op.wires[0], op.wires[1])) if k in _SYMMETRIC_2Q else op.wires
        return _DAGNode(k, w, orig_op=op)
    param_map = {
        "RX": "rx",
        "RY": "ry",
        "RZ": "rz",
        "PhaseShift": "p",
        "CPhase": "cphase",
        "IsingXX": "isingxx",
        "IsingYY": "isingyy",
        "IsingZZ": "isingzz",
    }
    if name in param_map and op.num_params == 1:
        k = param_map[name]
        w = (min(op.wires[0], op.wires[1]), max(op.wires[0], op.wires[1])) if k in _SYMMETRIC_2Q else op.wires
        return _DAGNode(k, w, param=_param_to_float(op.params[0]), orig_op=op)
    return _DAGNode("opaque", op.wires, orig_op=op)


def _node_to_op(nd: _DAGNode) -> Operation:
    if nd.kind == "opaque":
        assert nd.orig_op is not None
        return nd.orig_op
    with pause_recording():
        k, w, p = nd.kind, nd.wires, nd.param
        if k == "id":
            return Identity(w, record=False)
        if k == "x":
            return PauliX(w, record=False)
        if k == "y":
            return PauliY(w, record=False)
        if k == "z":
            return PauliZ(w, record=False)
        if k == "h":
            return Hadamard(w, record=False)
        if k == "s":
            return S(w, record=False)
        if k == "sdg":
            return Sdg(w, record=False)
        if k == "t":
            return T(w, record=False)
        if k == "tdg":
            return Tdg(w, record=False)
        if k == "sx":
            return SX(w, record=False)
        if k == "sxdg":
            return SXdg(w, record=False)
        if k == "cx":
            return CNOT(w, record=False)
        if k == "cz":
            return CZ(w, record=False)
        if k == "swap":
            return SWAP(w, record=False)
        if k == "rx":
            return RX(float(p or 0.0), w, record=False)
        if k == "ry":
            return RY(float(p or 0.0), w, record=False)
        if k == "rz":
            return RZ(float(p or 0.0), w, record=False)
        if k == "p":
            return PhaseShift(float(p or 0.0), w, record=False)
        if k == "cphase":
            return CPhase(float(p or 0.0), w, record=False)
        if k == "isingxx":
            return IsingXX(float(p or 0.0), w, record=False)
        if k == "isingyy":
            return IsingYY(float(p or 0.0), w, record=False)
        if k == "isingzz":
            return IsingZZ(float(p or 0.0), w, record=False)
        if nd.orig_op is not None:
            return nd.orig_op
    raise ValueError(f"Cannot reconstruct Operation from DAG node {nd!r}")


def _ir_to_nodes(ir: QuantumCircuitIR) -> list[_DAGNode]:
    nodes: list[_DAGNode] = []
    for op in ir.gates:
        g = str(op[0]).lower()
        if g == "barrier":
            continue
        if g in ("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
            nodes.append(_DAGNode(g, (int(op[1]),), ir_tuple=op))  # type: ignore[arg-type]
        elif g in ("rx", "ry", "rz", "p", "u1"):
            k = "p" if g == "u1" else g
            nodes.append(_DAGNode(k, (int(op[1]),), param=float(op[2]), ir_tuple=op))  # type: ignore[arg-type]
        elif g in ("cx", "cz", "cy", "swap"):
            u, v = int(op[1]), int(op[2])  # type: ignore[arg-type]
            w = (min(u, v), max(u, v)) if g in _SYMMETRIC_2Q else (u, v)
            nodes.append(_DAGNode(g, w, ir_tuple=op))
        elif g in ("ccx", "cswap"):
            nodes.append(_DAGNode("opaque", (int(op[1]), int(op[2]), int(op[3])), ir_tuple=op))  # type: ignore[arg-type]
        elif g == "u3":
            nodes.append(_DAGNode("opaque", (int(op[1]),), ir_tuple=op))  # type: ignore[arg-type]
        else:
            nodes.append(_DAGNode("opaque", (), ir_tuple=op))
    return nodes


def _nodes_to_ir(nodes: list[_DAGNode], num_qubits: int, name: str) -> QuantumCircuitIR:
    gates: list[tuple[object, ...]] = []
    for nd in nodes:
        k, w, p = nd.kind, nd.wires, nd.param
        if k == "opaque":
            assert nd.ir_tuple is not None
            gates.append(nd.ir_tuple)
        elif k in ("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx"):
            gates.append((k, w[0]))
        elif k in ("rx", "ry", "rz", "p"):
            gates.append((k, w[0], float(p or 0.0)))
        elif k in ("cx", "cz", "cy", "swap"):
            gates.append((k, w[0], w[1]))
        elif k == "isingzz":
            # Emit Planck 2 canonical 1-cut fused ZZ triple!
            u, v = w
            gates.extend([("cx", u, v), ("rz", v, float(p or 0.0)), ("cx", u, v)])
        elif k == "isingxx":
            u, v = w
            gates.extend([("h", u), ("h", v), ("cx", u, v), ("rz", v, float(p or 0.0)), ("cx", u, v), ("h", u), ("h", v)])
        elif k == "isingyy":
            u, v = w
            gates.extend(
                [
                    ("sdg", u),
                    ("sdg", v),
                    ("h", u),
                    ("h", v),
                    ("cx", u, v),
                    ("rz", v, float(p or 0.0)),
                    ("cx", u, v),
                    ("h", u),
                    ("h", v),
                    ("s", u),
                    ("s", v),
                ]
            )
        elif k == "cphase":
            u, v = w
            ph = float(p or 0.0)
            gates.extend([("rz", u, 0.5 * ph), ("rz", v, 0.5 * ph), ("cx", u, v), ("rz", v, -0.5 * ph), ("cx", u, v)])
        else:
            assert nd.ir_tuple is not None
            gates.append(nd.ir_tuple)
    return QuantumCircuitIR(num_qubits, gates, name=name)


def dag_zz_fuse(
    circuit: CircuitTape | QuantumCircuitIR | QNode,
    *,
    atol: float = 1e-12,
) -> Any:
    """Commutation-aware DAG ZZ fusion pass preserving exact unitary (<1e-12) while minimizing Planck 2 cuts.

    Works on ``CircuitTape``, ``QuantumCircuitIR``, or directly as a ``@dag_zz_fuse`` decorator on ``@qnode``.
    """
    if isinstance(circuit, QNode):
        return circuit.with_transform(lambda t: dag_zz_fuse(t, atol=atol))

    if isinstance(circuit, QuantumCircuitIR):
        nodes = _ir_to_nodes(circuit)
        fused = _fuse_nodes_dag(nodes, atol=atol)
        return _nodes_to_ir(fused, circuit.num_qubits, circuit.name)

    if isinstance(circuit, CircuitTape):
        nodes = [_op_to_node(op) for op in circuit.operations]
        fused = _fuse_nodes_dag(nodes, atol=atol)
        new_ops = [_node_to_op(nd) for nd in fused]
        return CircuitTape(
            ops=new_ops,
            measurements=list(circuit.measurements),
            num_wires=circuit.num_wires,
            name=circuit.name,
        )

    raise TypeError(f"dag_zz_fuse expects CircuitTape, QuantumCircuitIR, or QNode, got {type(circuit).__name__}")


__all__ = ["dag_zz_fuse"]
