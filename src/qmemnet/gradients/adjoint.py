"""Exact O(P) reverse-mode statevector adjoint differentiation engine."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..backends.statevector import (
    StatevectorDevice,
    apply_matrix_to_state,
    apply_observable_to_state,
    apply_op_to_state,
)
from ..ops import (
    AdjointOperation,
    ControlledOperation,
    Operation,
    Rot,
    U3,
    _Z2,
    _Y2,
)
from ..qnode import CircuitTape, register_diff_method


def _apply_bell_swap_to_state(
    state: np.ndarray,
    wires_a: Sequence[int],
    wires_b: Sequence[int],
    n_wires: int,
) -> np.ndarray:
    """Apply the Hermitian unitary two-copy SWAP operator ``F_{A,B}`` to ``state`` in O(2^n)."""
    wa = [int(w) for w in wires_a]
    wb = [int(w) for w in wires_b]
    tensor = state.reshape((2,) * n_wires)
    swapped = np.moveaxis(tensor, wa + wb, wb + wa)
    return swapped.reshape(-1).copy()


def _apply_basis_projector_to_state(
    state: np.ndarray,
    wires: Sequence[int],
    basis_index: int,
    n_wires: int,
) -> np.ndarray:
    """Project ``state`` onto computational basis outcome ``basis_index`` on ``wires``."""
    w = tuple(int(x) for x in wires)
    k = len(w)
    tensor = state.reshape((2,) * n_wires)
    out = np.zeros_like(tensor)
    sl: list[Any] = [slice(None)] * n_wires
    for j, wire in enumerate(w):
        sl[wire] = (basis_index >> (k - 1 - j)) & 1
    out[tuple(sl)] = tensor[tuple(sl)]
    return out.reshape(-1)


def _rot_param_derivatives(phi: float, theta: float, omega: float) -> list[np.ndarray]:
    """Exact analytic derivatives of ``Rot(phi, theta, omega) = RZ(omega) @ RY(theta) @ RZ(phi)``."""
    rz1 = np.array([[np.exp(-0.5j * phi), 0.0], [0.0, np.exp(0.5j * phi)]], dtype=np.complex128)
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    ry = np.array([[c, -s], [s, c]], dtype=np.complex128)
    rz2 = np.array([[np.exp(-0.5j * omega), 0.0], [0.0, np.exp(0.5j * omega)]], dtype=np.complex128)
    d_rz1 = (-0.5j * _Z2) @ rz1
    d_ry = (-0.5j * _Y2) @ ry
    d_rz2 = (-0.5j * _Z2) @ rz2
    return [
        rz2 @ ry @ d_rz1,
        rz2 @ d_ry @ rz1,
        d_rz2 @ ry @ rz1,
    ]


def _u3_param_derivatives(th: float, ph: float, lm: float) -> list[np.ndarray]:
    """Exact analytic derivatives of ``U3(theta, phi, lam)``."""
    c, s = math.cos(0.5 * th), math.sin(0.5 * th)
    eph = np.exp(1.0j * ph)
    elm = np.exp(1.0j * lm)
    ephlm = np.exp(1.0j * (ph + lm))
    d_th = np.array(
        [[-0.5 * s, -0.5 * elm * c], [0.5 * eph * c, -0.5 * ephlm * s]],
        dtype=np.complex128,
    )
    d_ph = np.array(
        [[0.0, 0.0], [1.0j * eph * s, 1.0j * ephlm * c]],
        dtype=np.complex128,
    )
    d_lm = np.array(
        [[0.0, -1.0j * elm * s], [0.0, 1.0j * ephlm * c]],
        dtype=np.complex128,
    )
    return [d_th, d_ph, d_lm]


def op_param_derivative_matrices(op: Operation) -> list[np.ndarray] | None:
    """Return exact list ``[dU/dtheta_0, ..., dU/dtheta_{m-1}]`` for a parameterized unitary ``op``."""
    if op.num_params == 0 or op.is_channel:
        return []
    if isinstance(op, AdjointOperation):
        base_derivs = op_param_derivative_matrices(op.base)
        if base_derivs is None:
            return None
        return [d.conj().T for d in base_derivs]
    if isinstance(op, ControlledOperation):
        base_derivs = op_param_derivative_matrices(op.base)
        if base_derivs is None:
            return None
        k = len(op.control_wires)
        c_dim = 1 << k
        proj = np.zeros((c_dim, c_dim), dtype=np.complex128)
        ctrl_idx = 0
        for bit in op.control_values:
            ctrl_idx = (ctrl_idx << 1) | bit
        proj[ctrl_idx, ctrl_idx] = 1.0
        return [np.kron(proj, d) for d in base_derivs]
    if op.num_params == 1:
        gen = op.generator()
        if gen is not None:
            g_mat, s = gen
            return [(-1.0j * float(s)) * (g_mat @ op.matrix())]
    if isinstance(op, Rot):
        phi, theta, omega = op.float_params()
        return _rot_param_derivatives(phi, theta, omega)
    if isinstance(op, U3):
        th, ph, lm = op.float_params()
        return _u3_param_derivatives(th, ph, lm)
    return None


def adjoint_diff(tape: CircuitTape, device: Any) -> np.ndarray:
    """Exact O(P) reverse-mode statevector adjoint differentiation.

    Computes the exact Jacobian ``d(measurements) / d(trainable_params)`` of shape
    ``(out_dim, num_params)`` using one forward pass and one reverse pass through ``tape``:
      ``|psi> <- U_i^dag |psi>``
      ``|lambda> <- U_i^dag |lambda>``
      ``d<O>/dtheta_i = 2 Re <lambda | (-i * s * G_i) | psi>``

    Supports multiple ``expval(obs)``, ``bell_overlap(wires_a, wires_b)``, and ``probs(wires)``
    measurements, as well as single-parameter generator gates and multi-parameter ``Rot``/``U3``.
    """
    if not getattr(device, "supports_adjoint", False):
        raise ValueError(
            f"adjoint_diff requires an adjoint-capable StatevectorDevice, got {getattr(device, 'name', type(device).__name__)!r}"
        )
    if getattr(device, "shots", None) is not None:
        raise ValueError("adjoint_diff requires analytic execution (shots=None)")
    if not tape.measurements:
        raise ValueError("adjoint_diff requires at least one measurement on the tape")

    n_wires = max(int(device.wires), tape.num_wires)

    # Validate measurements and operations upfront
    for op in tape.operations:
        if op.is_channel:
            raise ValueError(
                f"adjoint_diff cannot differentiate non-unitary channel {op.name!r}; use parameter-shift on default.mixed"
            )

    t_params = tape.trainable_params
    n_params = len(t_params)

    # Forward pass
    if hasattr(device, "statevector_and_tape"):
        psi, _ = device.statevector_and_tape(tape)
    else:
        sv = np.zeros(1 << n_wires, dtype=np.complex128)
        sv[0] = 1.0 + 0.0j
        for op in tape.operations:
            sv = apply_op_to_state(sv, op, n_wires)
        psi = sv

    # Initialize adjoint co-states |lambda_m> = O_m |psi> for every scalar output component
    bra_list: list[np.ndarray] = []
    for m in tape.measurements:
        rt = m.return_type
        if rt == "expval":
            bra_list.append(apply_observable_to_state(psi, m.obs, n_wires))
        elif rt == "bell_overlap":
            wa = m.extra["wires_a"]
            wb = m.extra["wires_b"]
            bra_list.append(_apply_bell_swap_to_state(psi, wa, wb, n_wires))
        elif rt == "probs":
            w = m.wires if m.wires else tuple(range(n_wires))
            for b_idx in range(1 << len(w)):
                bra_list.append(_apply_basis_projector_to_state(psi, w, b_idx, n_wires))
        else:
            raise ValueError(
                f"adjoint_diff supports 'expval', 'bell_overlap', and 'probs' measurements, got {rt!r}"
            )

    n_out = len(bra_list)
    if n_params == 0:
        return np.zeros((n_out, 0), dtype=np.float64)

    # Group parameter column indices by operation index
    op_to_cols: dict[int, list[tuple[int, int]]] = {}
    for col, (op_idx, p_idx) in enumerate(t_params):
        op_to_cols.setdefault(op_idx, []).append((p_idx, col))

    apply_op_fn = getattr(device, "apply_op_to_state", StatevectorDevice.apply_op_to_state)
    apply_mat_fn = getattr(device, "apply_matrix_to_state", StatevectorDevice.apply_matrix_to_state)

    jac = np.zeros((n_out, n_params), dtype=np.float64)
    ket = psi.copy()

    for op_idx in range(len(tape.operations) - 1, -1, -1):
        op = tape.operations[op_idx]
        inv_op = op.adjoint()

        # Step forward ket backwards: |psi_before> <- U_i^dag |psi_after>
        ket = apply_op_fn(ket, inv_op, n_wires)

        if op_idx in op_to_cols:
            cols_for_op = op_to_cols[op_idx]
            gen = op.generator() if op.num_params == 1 else None
            if gen is not None:
                # Standard generator path: |lambda> <- U_i^dag |lambda>, then 2 Re <lambda | (-i s G_i) | psi>
                g_mat, s = gen
                bra_list = [apply_op_fn(b, inv_op, n_wires) for b in bra_list]
                g_ket = apply_mat_fn(ket, (-1.0j * float(s)) * g_mat, op.wires, n_wires)
                col = cols_for_op[0][1]
                for out_i, bra in enumerate(bra_list):
                    jac[out_i, col] = 2.0 * float(np.real(np.vdot(bra, g_ket)))
            else:
                # Multi-parameter unitary path (e.g. Rot, U3): d/dp <O> = 2 Re <lambda_after | (dU/dp) | psi_before>
                deriv_mats = op_param_derivative_matrices(op)
                if deriv_mats is None:
                    raise ValueError(
                        f"adjoint_diff does not have an analytic generator/derivative for operation {op.name!r}"
                    )
                for p_idx, col in cols_for_op:
                    d_ket = apply_mat_fn(ket, deriv_mats[p_idx], op.wires, n_wires)
                    for out_i, bra in enumerate(bra_list):
                        jac[out_i, col] = 2.0 * float(np.real(np.vdot(bra, d_ket)))
                bra_list = [apply_op_fn(b, inv_op, n_wires) for b in bra_list]
        else:
            bra_list = [apply_op_fn(b, inv_op, n_wires) for b in bra_list]

    return jac


register_diff_method("adjoint", adjoint_diff)

__all__ = [
    "adjoint_diff",
    "op_param_derivative_matrices",
]
