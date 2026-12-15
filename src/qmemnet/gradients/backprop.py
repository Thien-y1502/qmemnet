"""Pure-PyTorch differentiable statevector engine supporting exact higher-order autograd (1st, 2nd, ...)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from ..backends.statevector import StatevectorDevice
from ..core.observables import Observable
from ..measurements import Hamiltonian, MeasurementProcess, PauliWord
from ..ops import (
    AdjointOperation,
    CPhase,
    CRX,
    CRY,
    CRZ,
    ControlledOperation,
    DestructiveBellMap,
    GlobalPhase,
    IsingXX,
    IsingYY,
    IsingZZ,
    Operation,
    PhaseShift,
    RX,
    RY,
    RZ,
    Rot,
    TwoCopyPrepare,
    U3,
    _param_to_float,
)
from ..qnode import CircuitTape, QNode, register_diff_method


_SUPPORTED_BACKPROP_MEASUREMENTS = frozenset(
    {"expval", "var", "probs", "state", "density_matrix", "bell_overlap", "purity"}
)


def _c_exp_i(angle: torch.Tensor) -> torch.Tensor:
    """Compute ``exp(i * angle)`` in ``torch.complex128`` with exact higher-order autograd support."""
    a64 = angle.to(dtype=torch.float64)
    return torch.complex(torch.cos(a64), torch.sin(a64))


def _as_real64_scalar(val: Any, device: torch.device | None) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.reshape(()) if val.numel() == 1 else val
        if device is not None and t.device != device:
            t = t.to(device=device)
        return t.to(dtype=torch.float64)
    return torch.tensor(float(_param_to_float(val)), dtype=torch.float64, device=device)


# ---------------------------------------------------------------------------
# Differentiable Torch gate matrices (scalar & batched) in torch.complex128
# ---------------------------------------------------------------------------


def torch_rx_mat(theta: torch.Tensor) -> torch.Tensor:
    """Differentiable ``RX(theta)`` matrix of shape ``(..., 2, 2)`` in ``torch.complex128``."""
    half = 0.5 * theta.to(dtype=torch.float64)
    c = torch.cos(half)
    s = torch.sin(half)
    zeros = torch.zeros_like(c)
    c_z = torch.complex(c, zeros)
    ms_i = torch.complex(zeros, -s)
    row0 = torch.stack([c_z, ms_i], dim=-1)
    row1 = torch.stack([ms_i, c_z], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def torch_ry_mat(theta: torch.Tensor) -> torch.Tensor:
    """Differentiable ``RY(theta)`` matrix of shape ``(..., 2, 2)`` in ``torch.complex128``."""
    half = 0.5 * theta.to(dtype=torch.float64)
    c = torch.cos(half)
    s = torch.sin(half)
    zeros = torch.zeros_like(c)
    row0 = torch.stack([torch.complex(c, zeros), torch.complex(-s, zeros)], dim=-1)
    row1 = torch.stack([torch.complex(s, zeros), torch.complex(c, zeros)], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def torch_rz_mat(theta: torch.Tensor) -> torch.Tensor:
    """Differentiable ``RZ(theta)`` matrix of shape ``(..., 2, 2)`` in ``torch.complex128``."""
    half = 0.5 * theta.to(dtype=torch.float64)
    em = _c_exp_i(-half)
    ep = _c_exp_i(half)
    z0 = torch.zeros_like(em)
    row0 = torch.stack([em, z0], dim=-1)
    row1 = torch.stack([z0, ep], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def torch_phaseshift_mat(phi: torch.Tensor) -> torch.Tensor:
    """Differentiable ``PhaseShift(phi)`` matrix of shape ``(..., 2, 2)`` in ``torch.complex128``."""
    ep = _c_exp_i(phi)
    ones = torch.ones_like(ep)
    z0 = torch.zeros_like(ep)
    row0 = torch.stack([ones, z0], dim=-1)
    row1 = torch.stack([z0, ep], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def torch_rot_mat(phi: torch.Tensor, theta: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Differentiable ``Rot(phi, theta, omega) = RZ(omega) @ RY(theta) @ RZ(phi)``."""
    return torch.matmul(torch.matmul(torch_rz_mat(omega), torch_ry_mat(theta)), torch_rz_mat(phi))


def torch_u3_mat(theta: torch.Tensor, phi: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Differentiable ``U3(theta, phi, lam)`` matrix of shape ``(..., 2, 2)``."""
    half = 0.5 * theta.to(dtype=torch.float64)
    c = torch.cos(half)
    s = torch.sin(half)
    zeros = torch.zeros_like(c)
    c_c = torch.complex(c, zeros)
    s_c = torch.complex(s, zeros)
    eph = _c_exp_i(phi)
    elm = _c_exp_i(lam)
    ephlm = _c_exp_i(phi.to(dtype=torch.float64) + lam.to(dtype=torch.float64))
    row0 = torch.stack([c_c, -elm * s_c], dim=-1)
    row1 = torch.stack([eph * s_c, ephlm * c_c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def torch_ising_zz_mat(phi: torch.Tensor) -> torch.Tensor:
    """Differentiable ``IsingZZ(phi) = diag(e^{-i phi/2}, e^{i phi/2}, e^{i phi/2}, e^{-i phi/2})``."""
    half = 0.5 * phi.to(dtype=torch.float64)
    em = _c_exp_i(-half)
    ep = _c_exp_i(half)
    z0 = torch.zeros_like(em)
    r0 = torch.stack([em, z0, z0, z0], dim=-1)
    r1 = torch.stack([z0, ep, z0, z0], dim=-1)
    r2 = torch.stack([z0, z0, ep, z0], dim=-1)
    r3 = torch.stack([z0, z0, z0, em], dim=-1)
    return torch.stack([r0, r1, r2, r3], dim=-2)


def torch_ising_xx_mat(phi: torch.Tensor) -> torch.Tensor:
    """Differentiable ``IsingXX(phi) = cos(phi/2) I4 - i sin(phi/2) (X (x) X)``."""
    half = 0.5 * phi.to(dtype=torch.float64)
    c = torch.complex(torch.cos(half), torch.zeros_like(half))
    ms = torch.complex(torch.zeros_like(half), -torch.sin(half))
    z0 = torch.zeros_like(c)
    r0 = torch.stack([c, z0, z0, ms], dim=-1)
    r1 = torch.stack([z0, c, ms, z0], dim=-1)
    r2 = torch.stack([z0, ms, c, z0], dim=-1)
    r3 = torch.stack([ms, z0, z0, c], dim=-1)
    return torch.stack([r0, r1, r2, r3], dim=-2)


def torch_ising_yy_mat(phi: torch.Tensor) -> torch.Tensor:
    """Differentiable ``IsingYY(phi) = cos(phi/2) I4 - i sin(phi/2) (Y (x) Y)``."""
    half = 0.5 * phi.to(dtype=torch.float64)
    c = torch.complex(torch.cos(half), torch.zeros_like(half))
    ms = torch.complex(torch.zeros_like(half), -torch.sin(half))
    ps = -ms
    z0 = torch.zeros_like(c)
    # Y (x) Y has anti-diagonal [-1, +1, +1, -1]; -i*sin * (Y(x)Y) has [+i*sin, -i*sin, -i*sin, +i*sin]
    r0 = torch.stack([c, z0, z0, ps], dim=-1)
    r1 = torch.stack([z0, c, ms, z0], dim=-1)
    r2 = torch.stack([z0, ms, c, z0], dim=-1)
    r3 = torch.stack([ps, z0, z0, c], dim=-1)
    return torch.stack([r0, r1, r2, r3], dim=-2)


def _torch_controlled_2q_from_1q(u1q: torch.Tensor) -> torch.Tensor:
    """Build exact 4x4 ``|0><0| (x) I + |1><1| (x) U`` cleanly without in-place ops."""
    one = torch.ones_like(u1q[..., 0, 0])
    z0 = torch.zeros_like(one)
    r0 = torch.stack([one, z0, z0, z0], dim=-1)
    r1 = torch.stack([z0, one, z0, z0], dim=-1)
    r2 = torch.stack([z0, z0, u1q[..., 0, 0], u1q[..., 0, 1]], dim=-1)
    r3 = torch.stack([z0, z0, u1q[..., 1, 0], u1q[..., 1, 1]], dim=-1)
    return torch.stack([r0, r1, r2, r3], dim=-2)


def _torch_op_matrix(
    op: Operation,
    op_params: Sequence[torch.Tensor],
    device: torch.device | None,
) -> torch.Tensor:
    """Build exact differentiable ``torch.complex128`` unitary matrix for ``op``."""
    if isinstance(op, AdjointOperation):
        base_m = _torch_op_matrix(op.base, op_params, device)
        return base_m.conj().transpose(-1, -2)

    if isinstance(op, ControlledOperation):
        base_m = _torch_op_matrix(op.base, op_params, device)
        k = len(op.control_wires)
        c_dim = 1 << k
        m_dim = base_m.shape[0]
        ctrl_idx = 0
        for bit in op.control_values:
            ctrl_idx = (ctrl_idx << 1) | bit
        eye_c = torch.eye(c_dim, dtype=torch.complex128, device=device)
        eye_m = torch.eye(m_dim, dtype=torch.complex128, device=device)
        proj = torch.zeros((c_dim, c_dim), dtype=torch.complex128, device=device)
        proj[ctrl_idx, ctrl_idx] = 1.0 + 0.0j
        return torch.kron(eye_c - proj, eye_m) + torch.kron(proj, base_m)

    if isinstance(op, RX):
        return torch_rx_mat(op_params[0])
    if isinstance(op, RY):
        return torch_ry_mat(op_params[0])
    if isinstance(op, RZ):
        return torch_rz_mat(op_params[0])
    if isinstance(op, PhaseShift):
        return torch_phaseshift_mat(op_params[0])
    if isinstance(op, Rot):
        return torch_rot_mat(op_params[0], op_params[1], op_params[2])
    if isinstance(op, U3):
        return torch_u3_mat(op_params[0], op_params[1], op_params[2])
    if isinstance(op, CRX):
        return _torch_controlled_2q_from_1q(torch_rx_mat(op_params[0]))
    if isinstance(op, CRY):
        return _torch_controlled_2q_from_1q(torch_ry_mat(op_params[0]))
    if isinstance(op, CRZ):
        return _torch_controlled_2q_from_1q(torch_rz_mat(op_params[0]))
    if isinstance(op, CPhase):
        return _torch_controlled_2q_from_1q(torch_phaseshift_mat(op_params[0]))
    if isinstance(op, IsingXX):
        return torch_ising_xx_mat(op_params[0])
    if isinstance(op, IsingYY):
        return torch_ising_yy_mat(op_params[0])
    if isinstance(op, IsingZZ):
        return torch_ising_zz_mat(op_params[0])
    if isinstance(op, GlobalPhase):
        ph = _c_exp_i(-op_params[0])
        z0 = torch.zeros_like(ph)
        return torch.stack([torch.stack([ph, z0]), torch.stack([z0, ph])])

    if op.num_params == 0:
        return torch.as_tensor(op.matrix(), dtype=torch.complex128, device=device)

    raise NotImplementedError(f"Pure-PyTorch backprop matrix is not implemented for {op.name!r}")


# ---------------------------------------------------------------------------
# Tensor contraction primitives (single statevector & vectorized batched)
# ---------------------------------------------------------------------------


def _torch_apply_matrix(
    state: torch.Tensor,
    mat: torch.Tensor,
    wires: Sequence[int],
    n_wires: int,
) -> torch.Tensor:
    w = [int(x) for x in wires]
    k = len(w)
    if k == 0:
        return state
    tensor = state.reshape((2,) * n_wires)
    op_t = mat.reshape((2,) * (2 * k))
    axes_in = list(range(k, 2 * k))
    contracted = torch.tensordot(op_t, tensor, dims=(axes_in, w))
    moved = torch.movedim(contracted, list(range(k)), w)
    return moved.reshape(-1)


def _torch_apply_op(
    state: torch.Tensor,
    op: Operation,
    op_params: Sequence[torch.Tensor],
    n_wires: int,
    device: torch.device | None,
) -> torch.Tensor:
    if op.is_channel:
        raise ValueError(
            f"torch_statevector_execute does not support non-unitary channel {op.name!r}"
        )
    if isinstance(op, GlobalPhase):
        return _c_exp_i(-op_params[0]) * state
    if isinstance(op, TwoCopyPrepare):
        cur = state
        for sub in op.decomposition():
            sub_p = [_as_real64_scalar(p, device) for p in sub.params]
            cur = _torch_apply_op(cur, sub, sub_p, n_wires, device)
        return cur
    if isinstance(op, DestructiveBellMap) and op.num_wires > 3:
        cur = state
        for sub in op.decomposition():
            cur = _torch_apply_op(cur, sub, (), n_wires, device)
        return cur
    mat = _torch_op_matrix(op, op_params, device)
    return _torch_apply_matrix(state, mat, op.wires, n_wires)


def _torch_pauli_2x2(sym: str, device: torch.device | None) -> torch.Tensor:
    if sym == "X":
        return torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128, device=device)
    if sym == "Y":
        return torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128, device=device)
    if sym == "Z":
        return torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128, device=device)
    return torch.eye(2, dtype=torch.complex128, device=device)


def _torch_apply_pauli_word(
    state: torch.Tensor,
    pw: PauliWord,
    n_wires: int,
    device: torch.device | None,
) -> torch.Tensor:
    cur = state * float(pw.coeff)
    for w, sym in pw.paulis.items():
        cur = _torch_apply_matrix(cur, _torch_pauli_2x2(sym, device), (w,), n_wires)
    return cur


def _torch_apply_observable(
    state: torch.Tensor,
    obs: Any,
    n_wires: int,
    device: torch.device | None,
) -> torch.Tensor:
    if isinstance(obs, PauliWord):
        return _torch_apply_pauli_word(state, obs, n_wires, device)
    if isinstance(obs, Hamiltonian):
        acc = torch.zeros_like(state)
        for c, pw in zip(obs.coeffs, obs.ops):
            acc = acc + float(c) * _torch_apply_pauli_word(state, pw, n_wires, device)
        return acc
    if isinstance(obs, Operation):
        mat = torch.as_tensor(obs.matrix(), dtype=torch.complex128, device=device)
        return _torch_apply_matrix(state, mat, obs.wires, n_wires)
    if isinstance(obs, Observable):
        if obs.pauli_terms is not None:
            ham = Hamiltonian.from_pauli_dict(obs.pauli_terms)
            return _torch_apply_observable(state, ham, n_wires, device)
        mat = torch.as_tensor(obs.matrix, dtype=torch.complex128, device=device)
        return torch.matmul(mat, state)
    if isinstance(obs, str):
        s = obs.strip().upper()
        pw = PauliWord({i: ch for i, ch in enumerate(s) if ch != "I"}, 1.0)
        return _torch_apply_pauli_word(state, pw, n_wires, device)
    raise TypeError(f"Unsupported observable type for torch backprop: {type(obs).__name__}")


def _torch_reduced_density(state: torch.Tensor, wires: Sequence[int], n_wires: int) -> torch.Tensor:
    w = tuple(int(x) for x in wires)
    comp = tuple(i for i in range(n_wires) if i not in w)
    tensor = state.reshape((2,) * n_wires)
    mat = tensor.permute(w + comp).reshape(1 << len(w), 1 << len(comp))
    return torch.matmul(mat, mat.conj().transpose(-1, -2))


def _torch_eval_measurement(
    state: torch.Tensor,
    m: MeasurementProcess,
    n_wires: int,
    device: torch.device | None,
) -> torch.Tensor:
    rt = m.return_type
    if rt == "state":
        return state
    if rt == "density_matrix":
        w = m.wires if m.wires else tuple(range(n_wires))
        return _torch_reduced_density(state, w, n_wires)
    if rt == "purity":
        w = m.wires if m.wires else tuple(range(n_wires))
        rho = _torch_reduced_density(state, w, n_wires)
        # Tr(rho^2) = sum_{i,j} rho_{ij} rho_{ji} = sum_{i,j} |rho_{ij}|^2 (smooth everywhere)
        return torch.sum(rho.real * rho.real + rho.imag * rho.imag)
    if rt == "probs":
        w = m.wires if m.wires else tuple(range(n_wires))
        probs_nd = (state.real * state.real + state.imag * state.imag).reshape((2,) * n_wires)
        comp = tuple(i for i in range(n_wires) if i not in w)
        marg = torch.sum(probs_nd, dim=comp) if comp else probs_nd
        kept_sorted = sorted(w)
        perm = [kept_sorted.index(wire) for wire in w]
        if perm != list(range(len(w))):
            marg = marg.permute(perm)
        return marg.reshape(-1)
    if rt == "bell_overlap":
        wa = [int(w) for w in m.extra["wires_a"]]
        wb = [int(w) for w in m.extra["wires_b"]]
        tensor = state.reshape((2,) * n_wires)
        swapped = torch.movedim(tensor, wa + wb, wb + wa)
        return torch.real(torch.sum(tensor.conj() * swapped))
    if rt == "expval":
        o_psi = _torch_apply_observable(state, m.obs, n_wires, device)
        return torch.real(torch.sum(state.conj() * o_psi))
    if rt == "var":
        o_psi = _torch_apply_observable(state, m.obs, n_wires, device)
        ev = torch.real(torch.sum(state.conj() * o_psi))
        ev2 = torch.real(torch.sum(o_psi.conj() * o_psi))
        return torch.clamp(ev2 - ev * ev, min=0.0)
    raise ValueError(f"Unsupported measurement {rt!r} for Pure-PyTorch backprop engine")


# ---------------------------------------------------------------------------
# Vectorized batched PyTorch statevector helpers (for fast QDL nn.Modules)
# ---------------------------------------------------------------------------


def torch_init_batch_state(
    batch_size: int,
    n_wires: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Initialize batched ``|0...0>`` statevector tensor of shape ``(B, 2, 2, ..., 2)`` in ``complex128``."""
    flat = torch.zeros((batch_size, 1 << n_wires), dtype=torch.complex128, device=device)
    flat[:, 0] = 1.0 + 0.0j
    return flat.reshape((batch_size,) + (2,) * n_wires)


def torch_apply_1q_batch(
    state: torch.Tensor,
    mat_batch: torch.Tensor,
    wire: int,
    n_wires: int,
) -> torch.Tensor:
    """Apply batched 1-qubit unitary ``(B, 2, 2)`` (or shared ``(2, 2)``) on ``wire`` of ``(B, 2, ..., 2)``."""
    bsz = state.shape[0]
    w_axis = int(wire) + 1
    moved = torch.movedim(state, w_axis, 1).reshape(bsz, 2, -1)
    if mat_batch.ndim == 2:
        out = torch.matmul(mat_batch.unsqueeze(0), moved)
    else:
        out = torch.bmm(mat_batch, moved)
    out = out.reshape((bsz, 2) + (2,) * (n_wires - 1))
    return torch.movedim(out, 1, w_axis)


def torch_apply_2q_batch(
    state: torch.Tensor,
    mat_batch: torch.Tensor,
    wires: tuple[int, int],
    n_wires: int,
) -> torch.Tensor:
    """Apply batched 2-qubit unitary ``(B, 4, 4)`` (or shared ``(4, 4)``) on ``wires`` of ``(B, 2, ..., 2)``."""
    bsz = state.shape[0]
    a0, a1 = int(wires[0]) + 1, int(wires[1]) + 1
    moved = torch.movedim(state, (a0, a1), (1, 2)).reshape(bsz, 4, -1)
    if mat_batch.ndim == 2:
        out = torch.matmul(mat_batch.unsqueeze(0), moved)
    else:
        out = torch.bmm(mat_batch, moved)
    out = out.reshape((bsz, 2, 2) + (2,) * (n_wires - 2))
    return torch.movedim(out, (1, 2), (a0, a1))


def torch_expval_z_batch(state: torch.Tensor, n_wires: int) -> torch.Tensor:
    """Measure ``[<Z_0>, ..., <Z_{n-1}>]`` for batched state ``(B, 2, ..., 2)`` -> ``(B, n_wires)``."""
    probs = state.real * state.real + state.imag * state.imag
    all_wire_axes = tuple(range(1, n_wires + 1))
    vals: list[torch.Tensor] = []
    for w in range(n_wires):
        sum_axes = tuple(ax for ax in all_wire_axes if ax != w + 1)
        if sum_axes:
            marg = torch.sum(probs, dim=sum_axes)  # (B, 2)
        else:
            marg = probs
        vals.append(marg[:, 0] - marg[:, 1])
    return torch.stack(vals, dim=-1)


# ---------------------------------------------------------------------------
# Public API: torch_statevector_execute, backprop_diff & QNode hook
# ---------------------------------------------------------------------------


def torch_statevector_execute(
    tape: CircuitTape,
    param_tensors: Sequence[torch.Tensor] | None = None,
    *,
    n_wires: int | None = None,
    out_dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Execute ``tape`` purely in ``torch.complex128`` tensor ops with exact higher-order autograd.

    Supports ``torch.autograd.grad(..., create_graph=True)`` for exact 1st-order, 2nd-order
    (``d^2 u / dx^2``, Laplacian), and arbitrary higher-order derivatives!
    """
    t_indices = tape.trainable_params
    if param_tensors is None:
        raw_params = tape.get_parameters(as_float=False)
    else:
        if len(param_tensors) != len(t_indices):
            raise ValueError(
                f"Expected {len(t_indices)} param_tensors for tape, got {len(param_tensors)}"
            )
        raw_params = list(param_tensors)

    # Infer torch device & target output dtype from inputs
    t_dev = device
    inferred_dtype: torch.dtype = torch.float64
    for p in raw_params:
        if isinstance(p, torch.Tensor):
            if t_dev is None:
                t_dev = p.device
            if p.is_floating_point():
                inferred_dtype = p.dtype
                break
    target_dtype = inferred_dtype if out_dtype is None else out_dtype

    # Map op_idx -> list of torch scalar parameters
    op_param_map: dict[int, list[torch.Tensor]] = {}
    for (op_idx, _p_idx), p_val in zip(t_indices, raw_params):
        op_param_map.setdefault(op_idx, []).append(_as_real64_scalar(p_val, t_dev))

    nw = max(tape.num_wires, int(n_wires)) if n_wires is not None else tape.num_wires
    state = torch.zeros(1 << nw, dtype=torch.complex128, device=t_dev)
    state[0] = 1.0 + 0.0j

    for op_idx, op in enumerate(tape.operations):
        op_p = op_param_map.get(op_idx, [])
        state = _torch_apply_op(state, op, op_p, nw, t_dev)

    if not tape.measurements:
        return state

    outs: list[torch.Tensor] = []
    for m in tape.measurements:
        val = _torch_eval_measurement(state, m, nw, t_dev)
        if not val.is_complex():
            val = val.to(dtype=target_dtype)
        outs.append(val)

    if len(outs) == 1 and bool(getattr(tape, "_single_return", True)):
        return outs[0]
    if all(o.shape == outs[0].shape for o in outs):
        return torch.stack(outs, dim=0)
    return torch.cat([o.reshape(-1) for o in outs], dim=0)


def _is_tape_torch_backprop_compatible(tape: CircuitTape, device: Any) -> bool:
    if not isinstance(device, StatevectorDevice):
        return False
    if getattr(device, "shots", None) is not None:
        return False
    if any(op.is_channel for op in tape.operations):
        return False
    if any(m.return_type not in _SUPPORTED_BACKPROP_MEASUREMENTS for m in tape.measurements):
        return False
    return True


def backprop_diff(tape: CircuitTape, device: Any) -> np.ndarray:
    """Compute exact Jacobian ``d(out) / d(params)`` via Pure-PyTorch reverse-mode backprop."""
    if not _is_tape_torch_backprop_compatible(tape, device):
        raise ValueError(
            "backprop_diff requires an analytic StatevectorDevice (shots=None) with unitary ops and "
            f"measurements in {sorted(_SUPPORTED_BACKPROP_MEASUREMENTS)}"
        )
    base_floats = tape.get_parameters(as_float=True)
    n_params = len(base_floats)
    nw = max(int(device.wires), tape.num_wires)

    if n_params == 0:
        with torch.no_grad():
            out0 = torch_statevector_execute(tape, [], n_wires=nw, out_dtype=torch.float64)
        return np.zeros((int(out0.numel()), 0), dtype=np.float64)

    p_tensors = [torch.tensor(val, dtype=torch.float64, requires_grad=True) for val in base_floats]
    out = torch_statevector_execute(tape, p_tensors, n_wires=nw, out_dtype=torch.float64)
    if out.is_complex():
        raise TypeError("backprop_diff requires real-valued measurement outputs for Jacobian computation")
    flat = out.reshape(-1)
    out_dim = int(flat.numel())
    jac = np.zeros((out_dim, n_params), dtype=np.float64)
    for i in range(out_dim):
        grads = torch.autograd.grad(
            flat[i],
            p_tensors,
            retain_graph=(i + 1 < out_dim),
            allow_unused=True,
        )
        for j, g in enumerate(grads):
            if g is not None:
                jac[i, j] = float(g.detach().cpu().item())
    return jac


def install_torch_backprop_hook() -> None:
    """Idempotently enable native higher-order PyTorch autograd on ``@qnode(..., diff_method='backprop')``."""
    if getattr(QNode._call_torch, "_qmemnet_torch_backprop_patched", False):
        return

    _orig_call_torch = QNode._call_torch

    def _backprop_aware_call_torch(self: QNode, tape: CircuitTape) -> Any:
        if (
            self.diff_method == "backprop"
            and not self.transforms
            and _is_tape_torch_backprop_compatible(tape, self.device)
        ):
            bsz = tape.batch_size
            if bsz is not None:
                sub_tapes = tape.unroll_batch()
                outputs = [_backprop_aware_call_torch(self, st) for st in sub_tapes]
                return torch.stack(outputs, dim=0)

            raw_params = tape.get_parameters(as_float=False)
            ref_dtype = torch.float64
            ref_device = None
            for p in raw_params:
                if isinstance(p, torch.Tensor):
                    if p.is_floating_point():
                        ref_dtype = p.dtype
                    ref_device = p.device
                    break
            nw = max(int(self.device.wires), tape.num_wires)
            return torch_statevector_execute(
                tape,
                raw_params,
                n_wires=nw,
                out_dtype=ref_dtype,
                device=ref_device,
            )
        return _orig_call_torch(self, tape)

    _backprop_aware_call_torch._qmemnet_torch_backprop_patched = True  # type: ignore[attr-defined]
    QNode._call_torch = _backprop_aware_call_torch  # type: ignore[method-assign]


register_diff_method("backprop", backprop_diff)
install_torch_backprop_hook()

__all__ = [
    "backprop_diff",
    "install_torch_backprop_hook",
    "torch_apply_1q_batch",
    "torch_apply_2q_batch",
    "torch_expval_z_batch",
    "torch_init_batch_state",
    "torch_ising_xx_mat",
    "torch_ising_yy_mat",
    "torch_ising_zz_mat",
    "torch_phaseshift_mat",
    "torch_rot_mat",
    "torch_rx_mat",
    "torch_ry_mat",
    "torch_rz_mat",
    "torch_statevector_execute",
    "torch_u3_mat",
]
