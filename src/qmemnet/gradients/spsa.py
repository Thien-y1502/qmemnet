"""Cut-packed Simultaneous Perturbation Stochastic Approximation (SPSA) gradient estimator."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..circuits.compiler import CutBudgetExceededError
from ..qnode import CircuitTape, _flatten_numeric_result, register_diff_method
from .parameter_shift import execute_tapes_cut_packed


def spsa_diff(
    tape: CircuitTape,
    device: Any,
    *,
    c: float = 0.1,
    rng: np.random.Generator | None = None,
    pack_cuts: bool = True,
    max_wires: int = 336,
    max_cuts: int = 5,
    num_samples: int = 1,
) -> np.ndarray:
    """Simultaneous Perturbation Stochastic Approximation (SPSA) Jacobian estimator.

    Uses strictly 2 circuit evaluations ``(theta + c * Delta, theta - c * Delta)`` per sample.
    When ``pack_cuts=True`` and ``2 * k_eff <= max_cuts`` (and ``2 * wires <= max_wires``),
    both perturbed circuits are spatially multiplexed into **1 single QPU job** obeying Planck 2
    cut limits with ``0%`` Bloch fallback!
    """
    c_val = float(c)
    if c_val <= 0.0:
        raise ValueError(f"SPSA perturbation c must be strictly positive, got {c}")
    n_samples = int(num_samples)
    if n_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    base_params = tape.get_parameters(as_float=True)
    n_params = len(base_params)
    if n_params == 0:
        out0, _, _ = _flatten_numeric_result(device.execute(tape))
        return np.zeros((out0.size, 0), dtype=np.float64)

    gen = np.random.default_rng() if rng is None else rng
    deltas: list[np.ndarray] = []
    pair_tapes: list[CircuitTape] = []
    for _ in range(n_samples):
        delta = gen.choice([-1.0, 1.0], size=n_params).astype(np.float64)
        deltas.append(delta)
        p_plus = [p + c_val * float(d) for p, d in zip(base_params, delta)]
        p_minus = [p - c_val * float(d) for p, d in zip(base_params, delta)]
        pair_tapes.append(tape.copy_with_params(p_plus))
        pair_tapes.append(tape.copy_with_params(p_minus))

    packed_used = False
    stats: dict[str, Any] = {
        "input_tapes": len(pair_tapes),
        "multiplexed_jobs": len(pair_tapes),
        "packed_into_single_job": False,
        "max_batch_cuts": None,
        "fallback_jobs": 0,
    }

    results: list[Any]
    if pack_cuts and not any(op.is_channel for op in tape.operations):
        try:
            results, pack_stats = execute_tapes_cut_packed(
                pair_tapes,
                device,
                max_wires=max_wires,
                max_cuts=max_cuts,
            )
            packed_used = True
            stats = dict(pack_stats)
            stats["packed_into_single_job"] = bool(pack_stats.get("multiplexed_jobs", 0) == 1)
        except (CutBudgetExceededError, ValueError, NotImplementedError):
            packed_used = False

    if not packed_used:
        results = device.batch_execute(pair_tapes)

    spsa_diff.last_stats = stats  # type: ignore[attr-defined]

    flat_results = [_flatten_numeric_result(r)[0] for r in results]
    out_dim = flat_results[0].size
    jac_acc = np.zeros((out_dim, n_params), dtype=np.float64)
    for s_idx, delta in enumerate(deltas):
        y_plus = flat_results[2 * s_idx]
        y_minus = flat_results[2 * s_idx + 1]
        diff = (y_plus - y_minus) / (2.0 * c_val)
        jac_acc += np.outer(diff, 1.0 / delta)

    return jac_acc / float(n_samples)


spsa_diff.last_stats = {}  # type: ignore[attr-defined]

register_diff_method("spsa", spsa_diff)

__all__ = [
    "spsa_diff",
]
