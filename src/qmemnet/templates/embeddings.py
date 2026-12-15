"""Quantum feature-map and state-preparation embedding templates."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..ops import (
    CNOT,
    GlobalPhase,
    Hadamard,
    IsingZZ,
    Operation,
    PauliX,
    PhaseShift,
    Rot,
    RX,
    RY,
    RZ,
    _normalize_wires,
)


def _extract_last_axis_features(features: Any) -> tuple[list[Any], int]:
    """Slice ``features`` along its last axis, supporting scalar/1D and batched (B, D) inputs."""
    if hasattr(features, "detach") and callable(features.detach):
        if len(features.shape) == 1:
            d = int(features.shape[0])
            return [features[i] for i in range(d)], d
        if len(features.shape) == 2:
            d = int(features.shape[1])
            return [features[:, i] for i in range(d)], d
        raise ValueError(f"Expected 1D or 2D features tensor, got shape {tuple(features.shape)}")
    arr = np.asarray(features)
    if arr.ndim == 1:
        return [arr[i] for i in range(arr.shape[0])], int(arr.shape[0])
    if arr.ndim == 2:
        return [arr[:, i] for i in range(arr.shape[1])], int(arr.shape[1])
    raise ValueError(f"Expected 1D or 2D feature array, got shape {arr.shape}")


def AngleEmbedding(
    features: Any,
    wires: int | Sequence[int],
    *,
    rotation: str = "X",
) -> list[Operation]:
    """Encode real feature vector ``x`` (or batch ``(B, D)``) as single-qubit rotations."""
    w = _normalize_wires(wires)
    slices, d = _extract_last_axis_features(features)
    if d > len(w):
        raise ValueError(f"Feature dimension {d} exceeds number of wires {len(w)}")
    rot = str(rotation).strip().upper()
    gate_map = {"X": RX, "Y": RY, "Z": RZ}
    if rot not in gate_map:
        raise ValueError(f"rotation must be 'X', 'Y', or 'Z', got {rotation!r}")
    gate_cls = gate_map[rot]
    return [gate_cls(slices[i], w[i]) for i in range(d)]


def _gray_code(i: int) -> int:
    return i ^ (i >> 1)


def _uniformly_controlled_rot(
    axis: str,
    angles: np.ndarray,
    control_wires: tuple[int, ...],
    target_wire: int,
) -> list[Operation]:
    """Exact Mottonen Gray-code uniformly controlled RY or RZ rotation using 2^k CNOTs."""
    k = len(control_wires)
    gate_cls = RY if axis == "Y" else RZ
    if k == 0:
        ang = float(angles[0])
        return [gate_cls(ang, target_wire)] if abs(ang) > 1e-15 else []

    dim = 1 << k
    # Walsh-Hadamard transform with reflected Gray ordering: M[i, j] = (-1)^popcount(i & gray(j))
    gray = np.array([_gray_code(j) for j in range(dim)], dtype=np.int64)
    idx = np.arange(dim, dtype=np.int64)
    # Vectorized parity of (i & gray[j])
    bits = idx[:, None] & gray[None, :]
    par = np.zeros_like(bits)
    tmp = bits.copy()
    while np.any(tmp):
        par ^= (tmp & 1)
        tmp >>= 1
    m_mat = np.where(par == 0, 1.0, -1.0)
    thetas = (m_mat.T @ angles) / float(dim)

    ops: list[Operation] = []
    for j in range(dim):
        th = float(thetas[j])
        if abs(th) > 1e-15:
            ops.append(gate_cls(th, target_wire))
        diff = int(gray[j] ^ gray[(j + 1) % dim])
        bit_lsb = diff.bit_length() - 1
        ctrl_wire = control_wires[k - 1 - bit_lsb]
        ops.append(CNOT([ctrl_wire, target_wire]))
    return ops


def AmplitudeEmbedding(
    features: Sequence[complex] | np.ndarray,
    wires: int | Sequence[int],
    *,
    pad_with: complex | None = None,
    normalize: bool = False,
) -> list[Operation]:
    """Exact Mottonen amplitude encoding of an arbitrary ``2^n`` complex vector into ``n`` qubits."""
    w = _normalize_wires(wires)
    n = len(w)
    dim = 1 << n

    if hasattr(features, "detach") and callable(features.detach):
        vec = np.asarray(features.detach().cpu().numpy(), dtype=np.complex128).reshape(-1)
    else:
        vec = np.asarray(features, dtype=np.complex128).reshape(-1)

    if vec.size < dim:
        if pad_with is None:
            raise ValueError(
                f"AmplitudeEmbedding requires length {dim} for {n} wires (got {vec.size}); pass pad_with=... to pad"
            )
        padded = np.full(dim, complex(pad_with), dtype=np.complex128)
        padded[: vec.size] = vec
        vec = padded
    elif vec.size > dim:
        raise ValueError(f"AmplitudeEmbedding vector length {vec.size} exceeds 2^{n}={dim}")

    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1e-15:
        raise ValueError("AmplitudeEmbedding requires a finite non-zero vector")
    if normalize:
        vec = vec / norm
    elif not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"AmplitudeEmbedding input vector is not normalized (||x||_2 = {norm:.6g}); pass normalize=True"
        )

    mags = np.abs(vec)
    phases = np.angle(vec)
    ops: list[Operation] = []

    # Step 1: Exact magnitude binary tree via uniformly controlled RY rotations
    for level in range(1, n + 1):
        block = 1 << (n - level)
        n_parents = 1 << (level - 1)
        betas = np.zeros(n_parents, dtype=np.float64)
        for j in range(n_parents):
            s0 = (2 * j) * block
            s1 = (2 * j + 1) * block
            a0 = float(np.linalg.norm(mags[s0 : s0 + block]))
            a1 = float(np.linalg.norm(mags[s1 : s1 + block]))
            if a0 > 1e-15 or a1 > 1e-15:
                betas[j] = 2.0 * math.atan2(a1, a0)
        ops.extend(_uniformly_controlled_rot("Y", betas, w[: level - 1], w[level - 1]))

    # Step 2: Exact phase tree via diagonal uniformly controlled RZ rotations + GlobalPhase
    if np.any(np.abs(phases) > 1e-14):
        for level in range(1, n + 1):
            block = 1 << (n - level)
            n_parents = 1 << (level - 1)
            alphas = np.zeros(n_parents, dtype=np.float64)
            for j in range(n_parents):
                s0 = (2 * j) * block
                s1 = (2 * j + 1) * block
                avg0 = float(np.mean(phases[s0 : s0 + block]))
                avg1 = float(np.mean(phases[s1 : s1 + block]))
                alphas[j] = avg1 - avg0
            if np.any(np.abs(alphas) > 1e-15):
                ops.extend(_uniformly_controlled_rot("Z", alphas, w[: level - 1], w[level - 1]))
        mean_phase = float(np.mean(phases))
        if abs(mean_phase) > 1e-15:
            ops.append(GlobalPhase(-mean_phase, w[0]))

    return ops


def IQPEmbedding(
    features: Any,
    wires: int | Sequence[int],
    *,
    n_repeats: int = 1,
    pattern: Sequence[tuple[int, int]] | None = None,
) -> list[Operation]:
    """Instantaneous Quantum Polynomial (IQP) diagonal feature map using fused ``IsingZZ`` gates."""
    w = _normalize_wires(wires)
    slices, d = _extract_last_axis_features(features)
    if d != len(w):
        raise ValueError(f"IQPEmbedding expects feature length {len(w)}, got {d}")
    if int(n_repeats) < 1:
        raise ValueError("n_repeats must be >= 1")

    if pattern is None:
        pairs = [(i, j) for i in range(len(w)) for j in range(i + 1, len(w))]
    else:
        pairs = [(int(a), int(b)) for a, b in pattern]

    ops: list[Operation] = []
    for _ in range(int(n_repeats)):
        for wire in w:
            ops.append(Hadamard(wire))
        for i, wire in enumerate(w):
            ops.append(RZ(slices[i], wire))
        for a, b in pairs:
            ops.append(IsingZZ(2.0 * slices[a] * slices[b], [w[a], w[b]]))
    return ops


def DataReuploadingEmbedding(
    features: Any,
    weights: Any,
    wires: int | Sequence[int],
) -> list[Operation]:
    """Perez-Salinas data-reuploading embedding interleaving input features and trainable layers."""
    w = _normalize_wires(wires)
    n = len(w)
    slices, d = _extract_last_axis_features(features)
    w_shape = tuple(weights.shape) if hasattr(weights, "shape") else np.asarray(weights).shape
    if len(w_shape) not in (2, 3):
        raise ValueError(f"weights must have shape (L, n_wires) or (L, n_wires, 3), got {w_shape}")
    if w_shape[1] != n:
        raise ValueError(f"weights second dimension {w_shape[1]} != len(wires)={n}")
    n_layers = int(w_shape[0])

    ops: list[Operation] = []
    for layer in range(n_layers):
        for i, wire in enumerate(w):
            feat_i = slices[i % d]
            ops.append(RY(feat_i, wire))
            if len(w_shape) == 3:
                ops.append(Rot(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wire))
            else:
                ops.append(RZ(weights[layer, i], wire))
        if n > 1:
            for i in range(n - 1):
                ops.append(CNOT([w[i], w[i + 1]]))
            if n > 2:
                ops.append(CNOT([w[-1], w[0]]))
    return ops


def DisplacementPhaseEmbedding(
    features: Any,
    wires: int | Sequence[int],
    *,
    gain: float = 1.0,
) -> list[Operation]:
    """Photonic displacement + Kerr-like quadratic phase feature map (0 two-qubit cuts)."""
    w = _normalize_wires(wires)
    slices, d = _extract_last_axis_features(features)
    if d > len(w):
        raise ValueError(f"Feature dimension {d} exceeds number of wires {len(w)}")
    g = float(gain)
    ops: list[Operation] = []
    for i in range(d):
        x_i = slices[i]
        ops.append(Hadamard(w[i]))
        ops.append(RZ(g * x_i, w[i]))
        ops.append(RY(g * x_i, w[i]))
        ops.append(PhaseShift(0.5 * g * (x_i * x_i), w[i]))
    return ops


def BasisEmbedding(
    features: int | str | Sequence[int] | np.ndarray,
    wires: int | Sequence[int],
) -> list[Operation]:
    """Encode a binary bitstring, integer, or ``{0, 1}^n`` vector into computational basis ``|b>``."""
    w = _normalize_wires(wires)
    n = len(w)
    if isinstance(features, (int, np.integer)) and not isinstance(features, bool):
        val = int(features)
        if val < 0 or val >= (1 << n):
            raise ValueError(f"Integer {val} out of range for {n} wires")
        bits = [int(ch) for ch in format(val, f"0{n}b")]
    elif isinstance(features, str):
        s = features.strip()
        if len(s) != n or any(ch not in ("0", "1") for ch in s):
            raise ValueError(f"Bitstring {features!r} must have length {n} over '0'/'1'")
        bits = [int(ch) for ch in s]
    else:
        arr = np.asarray(features).reshape(-1)
        if arr.size != n:
            raise ValueError(f"BasisEmbedding requires {n} bits, got {arr.size}")
        bits = [int(round(float(b))) for b in arr]
        if any(b not in (0, 1) for b in bits):
            raise ValueError(f"BasisEmbedding bits must lie in {{0, 1}}, got {bits}")

    return [PauliX(w[i]) for i, b in enumerate(bits) if b == 1]


__all__ = [
    "AmplitudeEmbedding",
    "AngleEmbedding",
    "BasisEmbedding",
    "DataReuploadingEmbedding",
    "DisplacementPhaseEmbedding",
    "IQPEmbedding",
]
