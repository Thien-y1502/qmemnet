"""Variational ansatz layers, ZZ-fused brickwork, stabilizer cortices, and tensor-network layers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..ops import (
    CNOT,
    CZ,
    Hadamard,
    IsingZZ,
    Operation,
    Rot,
    RX,
    RY,
    RZ,
    S,
    _normalize_wires,
)


def _tensor_shape(arr: Any) -> tuple[int, ...]:
    if hasattr(arr, "shape"):
        return tuple(int(s) for s in arr.shape)
    return tuple(int(s) for s in np.asarray(arr).shape)


def _grid_edges(n: int) -> list[tuple[int, int]]:
    """Build nearest-neighbor horizontal and vertical edges on a 2D rectangular grid of ``n`` nodes."""
    if n <= 1:
        return []
    cols = max(1, int(math.ceil(math.sqrt(n))))
    edges: list[tuple[int, int]] = []
    for idx in range(n):
        r, c = divmod(idx, cols)
        if c + 1 < cols and idx + 1 < n:
            edges.append((idx, idx + 1))
        if idx + cols < n:
            edges.append((idx, idx + cols))
    return edges


def BasicEntanglerLayers(
    weights: Any,
    wires: int | Sequence[int],
    *,
    rotation: type[Operation] = RX,
) -> list[Operation]:
    """Parameterized single-qubit rotations followed by ring CNOT entanglers (PennyLane-compatible)."""
    w = _normalize_wires(wires)
    n = len(w)
    shape = _tensor_shape(weights)
    if len(shape) != 2 or shape[1] != n:
        raise ValueError(f"BasicEntanglerLayers weights must have shape (L, {n}), got {shape}")
    n_layers = shape[0]
    ops: list[Operation] = []
    for l in range(n_layers):
        for i in range(n):
            ops.append(rotation(weights[l, i], w[i]))  # type: ignore[call-arg]
        if n == 2:
            ops.append(CNOT([w[0], w[1]]))
        elif n > 2:
            for i in range(n):
                ops.append(CNOT([w[i], w[(i + 1) % n]]))
    return ops


def StronglyEntanglingLayers(
    weights: Any,
    wires: int | Sequence[int],
    *,
    ranges: Sequence[int] | None = None,
    imprimitive: type[Operation] = CNOT,
) -> list[Operation]:
    """Schuld et al. strongly entangling ansatz with ``Rot`` + variable-range cyclic entanglers."""
    w = _normalize_wires(wires)
    n = len(w)
    shape = _tensor_shape(weights)
    if len(shape) != 3 or shape[1] != n or shape[2] != 3:
        raise ValueError(f"StronglyEntanglingLayers weights must have shape (L, {n}, 3), got {shape}")
    n_layers = shape[0]
    if ranges is None:
        r_list = [(l % (n - 1)) + 1 if n > 1 else 0 for l in range(n_layers)]
    else:
        r_list = [int(r) for r in ranges]
        if len(r_list) != n_layers:
            raise ValueError(f"ranges length {len(r_list)} != n_layers {n_layers}")

    ops: list[Operation] = []
    for l in range(n_layers):
        for i in range(n):
            ops.append(Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], w[i]))
        if n > 1:
            r = r_list[l]
            for i in range(n):
                ops.append(imprimitive([w[i], w[(i + r) % n]]))  # type: ignore[call-arg]
    return ops


def HardwareEfficientAnsatz(
    weights: Any,
    wires: int | Sequence[int],
    *,
    entangler: str = "cz",
    topology: str = "linear",
) -> list[Operation]:
    """Hardware-efficient ansatz supporting ``cz``/``cx`` entanglers and ``linear``/``ring``/``2d_grid`` topologies."""
    w = _normalize_wires(wires)
    n = len(w)
    ent = str(entangler).strip().lower()
    if ent == "cz":
        ent_cls: type[Operation] = CZ
    elif ent in ("cx", "cnot"):
        ent_cls = CNOT
    else:
        raise ValueError(f"entangler must be 'cz' or 'cx', got {entangler!r}")

    topo = str(topology).strip().lower()
    if topo == "linear":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif topo == "ring":
        edges = [(i, (i + 1) % n) for i in range(n)] if n > 2 else ([(0, 1)] if n == 2 else [])
    elif topo == "2d_grid":
        edges = _grid_edges(n)
    else:
        raise ValueError(f"topology must be 'linear', 'ring', or '2d_grid', got {topology!r}")

    shape = _tensor_shape(weights)
    if len(shape) == 2 and shape[1] == n:
        n_layers, mode = shape[0], 1
    elif len(shape) == 3 and shape[1] == n and shape[2] in (2, 3):
        n_layers, mode = shape[0], shape[2]
    else:
        raise ValueError(
            f"HardwareEfficientAnsatz weights must have shape (L, {n}), (L, {n}, 2), or (L, {n}, 3), got {shape}"
        )

    ops: list[Operation] = []
    for l in range(n_layers):
        for i in range(n):
            if mode == 1:
                ops.append(RY(weights[l, i], w[i]))
            elif mode == 2:
                ops.append(RY(weights[l, i, 0], w[i]))
                ops.append(RZ(weights[l, i, 1], w[i]))
            else:
                ops.append(Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], w[i]))
        for u, v in edges:
            ops.append(ent_cls([w[u], w[v]]))  # type: ignore[call-arg]
    return ops


def ZZBrickworkLayer(
    weights: Any,
    wires: int | Sequence[int],
    *,
    include_ry: bool = True,
) -> list[Operation]:
    """Planck 2 cut-optimal ZZ brickwork layer (1 fused ZZ cut per active bond)."""
    w = _normalize_wires(wires)
    n = len(w)
    even_pairs = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd_pairs = [(i, i + 1) for i in range(1, n - 1, 2)]
    all_pairs = even_pairs + odd_pairs
    n_pairs = len(all_pairs)

    shape = _tensor_shape(weights)
    ops: list[Operation] = []

    if len(shape) == 1:
        # 1D parameter vector: interpret as single brickwork layer of ZZ angles (and optional RY)
        if shape[0] == n_pairs:
            for idx, (u, v) in enumerate(all_pairs):
                ops.append(IsingZZ(weights[idx], [w[u], w[v]]))
            return ops
        if shape[0] == n + n_pairs:
            for i in range(n):
                ops.append(RY(weights[i], w[i]))
            for idx, (u, v) in enumerate(all_pairs):
                ops.append(IsingZZ(weights[n + idx], [w[u], w[v]]))
            return ops
        raise ValueError(f"1D ZZBrickworkLayer weights must have length {n_pairs} or {n + n_pairs}, got {shape[0]}")

    if len(shape) == 2:
        n_layers, d = shape
        if d == n_pairs:
            for l in range(n_layers):
                for idx, (u, v) in enumerate(all_pairs):
                    ops.append(IsingZZ(weights[l, idx], [w[u], w[v]]))
            return ops
        if d == n + n_pairs:
            for l in range(n_layers):
                if include_ry:
                    for i in range(n):
                        ops.append(RY(weights[l, i], w[i]))
                for idx, (u, v) in enumerate(all_pairs):
                    ops.append(IsingZZ(weights[l, n + idx], [w[u], w[v]]))
            return ops
        raise ValueError(
            f"2D ZZBrickworkLayer weights must have shape (L, {n_pairs}) or (L, {n + n_pairs}), got {shape}"
        )

    raise ValueError(f"ZZBrickworkLayer expects 1D or 2D weights, got shape {shape}")


def StabilizerCortexLayer(
    wires: int | Sequence[int],
    *,
    depth: int = 2,
    topology: str = "1d",
    seed: int | None = None,
) -> list[Operation]:
    """Pure Clifford stabilizer entangling cortex (``k_eff = 0`` natively up to 336+ qubits!)."""
    w = _normalize_wires(wires)
    n = len(w)
    d = int(depth)
    if d < 1:
        raise ValueError("depth must be >= 1")
    topo = str(topology).strip().lower()
    if topo not in ("1d", "2d_cluster", "ring"):
        raise ValueError(f"topology must be '1d', '2d_cluster', or 'ring', got {topology!r}")

    rng = np.random.default_rng(seed) if seed is not None else None
    ops: list[Operation] = []

    if topo == "2d_cluster":
        # Genuine 2D cluster state preparation: H^{x n} followed by 2D grid CZ entanglers
        for wire in w:
            ops.append(Hadamard(wire))
        edges = _grid_edges(n)
        for u, v in edges:
            ops.append(CZ([w[u], w[v]]))
        # Additional Clifford scrambling layers when depth > 1
        for layer in range(1, d):
            for idx, wire in enumerate(w):
                if rng is not None:
                    if int(rng.integers(0, 2)) == 1:
                        ops.append(S(wire))
                    ops.append(Hadamard(wire))
                else:
                    if (idx + layer) % 2 == 0:
                        ops.append(S(wire))
                    ops.append(Hadamard(wire))
            for u, v in edges:
                ops.append(CZ([w[u], w[v]]))
        return ops

    edges = [(i, i + 1) for i in range(n - 1)]
    if topo == "ring" and n > 2:
        edges.append((n - 1, 0))

    for layer in range(d):
        for idx, wire in enumerate(w):
            ops.append(Hadamard(wire))
            if (idx + layer) % 2 == 1 or (rng is not None and int(rng.integers(0, 2)) == 1):
                ops.append(S(wire))
        # Brickwork even then odd CZs
        even_edges = edges[0::2]
        odd_edges = edges[1::2]
        for u, v in even_edges:
            ops.append(CZ([w[u], w[v]]))
        for u, v in odd_edges:
            ops.append(CZ([w[u], w[v]]))
    return ops


def SimplifiedTwoDesign(
    initial_layer_weights: Any,
    weights: Any,
    wires: int | Sequence[int],
) -> list[Operation]:
    """Cerezo et al. Simplified 2-Design ansatz (initial RY + alternating CZ-RY-RY brickwork)."""
    w = _normalize_wires(wires)
    n = len(w)
    init_shape = _tensor_shape(initial_layer_weights)
    if init_shape != (n,):
        raise ValueError(f"initial_layer_weights must have shape ({n},), got {init_shape}")
    ops: list[Operation] = [RY(initial_layer_weights[i], w[i]) for i in range(n)]
    if n < 2:
        return ops

    w_shape = _tensor_shape(weights)
    if len(w_shape) != 3 or w_shape[1] != n - 1 or w_shape[2] != 2:
        raise ValueError(f"SimplifiedTwoDesign weights must have shape (L, {n - 1}, 2), got {w_shape}")

    n_layers = w_shape[0]
    for l in range(n_layers):
        # Even bonds then odd bonds
        pair_idx = 0
        for start in (0, 1):
            for i in range(start, n - 1, 2):
                ops.append(CZ([w[i], w[i + 1]]))
                ops.append(RY(weights[l, pair_idx, 0], w[i]))
                ops.append(RY(weights[l, pair_idx, 1], w[i + 1]))
                pair_idx += 1
    return ops


def TreeTensorLayer(
    weights: Any,
    wires: int | Sequence[int],
) -> list[Operation]:
    """Hierarchical binary Tree Tensor Network (TTN) variational circuit."""
    w = _normalize_wires(wires)
    n = len(w)
    # Count required parameters: 2 per tree-reduction gate + 1 final root RY
    active = list(w)
    pairs_by_level: list[list[tuple[int, int]]] = []
    while len(active) > 1:
        level_pairs: list[tuple[int, int]] = []
        next_active: list[int] = []
        i = 0
        while i + 1 < len(active):
            level_pairs.append((active[i], active[i + 1]))
            next_active.append(active[i + 1])
            i += 2
        if i < len(active):
            next_active.append(active[i])
        pairs_by_level.append(level_pairs)
        active = next_active

    n_pairs = sum(len(lp) for lp in pairs_by_level)
    needed = 2 * n_pairs + 1
    shape = _tensor_shape(weights)
    flat_size = int(np.prod(shape))
    if flat_size < needed:
        raise ValueError(f"TreeTensorLayer on {n} wires requires at least {needed} weights, got {flat_size}")

    flat_w = weights.reshape(-1) if hasattr(weights, "reshape") else np.asarray(weights).reshape(-1)
    cursor = 0
    ops: list[Operation] = []
    for level_pairs in pairs_by_level:
        for u, v in level_pairs:
            ops.append(RY(flat_w[cursor], u))
            ops.append(RY(flat_w[cursor + 1], v))
            ops.append(CNOT([u, v]))
            cursor += 2
    ops.append(RY(flat_w[cursor], active[0]))
    return ops


def MPSLayer(
    weights: Any,
    wires: int | Sequence[int],
    *,
    bond_layers: int = 1,
) -> list[Operation]:
    """Matrix Product State (MPS) staircase variational ansatz."""
    w = _normalize_wires(wires)
    n = len(w)
    bl = int(bond_layers)
    if bl < 1:
        raise ValueError("bond_layers must be >= 1")
    if n < 2:
        flat_w = weights.reshape(-1) if hasattr(weights, "reshape") else np.asarray(weights).reshape(-1)
        return [RY(flat_w[0], w[0])]

    n_blocks = bl * (n - 1)
    needed = 4 * n_blocks
    shape = _tensor_shape(weights)
    flat_size = int(np.prod(shape))
    if flat_size < needed:
        raise ValueError(
            f"MPSLayer(wires={n}, bond_layers={bl}) requires at least {needed} parameters, got {flat_size}"
        )
    flat_w = weights.reshape(-1) if hasattr(weights, "reshape") else np.asarray(weights).reshape(-1)
    cursor = 0
    ops: list[Operation] = []
    for _ in range(bl):
        for i in range(n - 1):
            u, v = w[i], w[i + 1]
            ops.append(RY(flat_w[cursor], u))
            ops.append(RY(flat_w[cursor + 1], v))
            ops.append(CNOT([u, v]))
            ops.append(RY(flat_w[cursor + 2], u))
            ops.append(RZ(flat_w[cursor + 3], v))
            cursor += 4
    return ops


__all__ = [
    "BasicEntanglerLayers",
    "HardwareEfficientAnsatz",
    "MPSLayer",
    "SimplifiedTwoDesign",
    "StabilizerCortexLayer",
    "StronglyEntanglingLayers",
    "TreeTensorLayer",
    "ZZBrickworkLayer",
]
