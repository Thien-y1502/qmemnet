"""CircuitTape, QNode, @qnode decorator, batch broadcasting, and differentiable execution engine."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from typing import Any, Callable, Sequence

import numpy as np

from .circuits.compiler import CutAnalysis, CutBudgetExceededError, QuantumCircuitIR, count_effective_zz_cuts
from .measurements import Hamiltonian, MeasurementProcess, PauliWord
from .ops import (
    AdjointOperation,
    ControlledOperation,
    Operation,
    _is_batch_param,
    _param_to_float,
    pause_recording,
    pop_tape,
    push_tape,
)


# ---------------------------------------------------------------------------
# Differentiator plugin registry (allows qmemnet.gradients to plug in seamlessly)
# ---------------------------------------------------------------------------

_DIFF_REGISTRY: dict[str, Callable[..., np.ndarray]] = {}


def register_diff_method(name: str, fn: Callable[..., np.ndarray]) -> None:
    """Register a custom Jacobian differentiator callable ``fn(tape, device, **kwargs) -> np.ndarray``."""
    _DIFF_REGISTRY[str(name).strip().lower()] = fn


def _has_torch_tensor(obj: Any) -> bool:
    if obj is None or isinstance(obj, (int, float, str, bool, np.ndarray)):
        return False
    cls = type(obj)
    if cls.__module__.startswith("torch") and cls.__name__ in ("Tensor", "Parameter"):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_has_torch_tensor(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_torch_tensor(v) for v in obj.values())
    return False


def _slice_param(val: Any, idx: int) -> Any:
    if hasattr(val, "detach") and callable(val.detach):
        if len(val.shape) >= 1 and int(val.shape[0]) > 1:
            return val[idx]
        return val
    if isinstance(val, np.ndarray):
        if val.ndim >= 1 and val.shape[0] > 1:
            return val[idx]
        return val
    if isinstance(val, (list, tuple)) and len(val) > 1:
        return val[idx]
    return val


def _flatten_numeric_result(val: Any) -> tuple[np.ndarray, tuple[int, ...], bool]:
    if isinstance(val, (int, float, np.floating, np.integer)):
        return np.asarray([float(val)], dtype=np.float64), (), True
    if isinstance(val, np.ndarray):
        arr = np.asarray(val, dtype=np.float64)
        return arr.reshape(-1), arr.shape, False
    if isinstance(val, (list, tuple)):
        arr = np.asarray(val, dtype=np.float64)
        return arr.reshape(-1), arr.shape, False
    raise TypeError(f"Non-numeric measurement output of type {type(val).__name__} cannot be differentiated")


def _compute_circuit_depth(ops: Sequence[Operation], num_wires: int) -> int:
    if not ops:
        return 0
    layers = [0] * max(1, num_wires)
    for op in ops:
        if not op.wires:
            continue
        cur = max(layers[w] for w in op.wires) + 1
        for w in op.wires:
            layers[w] = cur
    return max(layers) if layers else 0


# ---------------------------------------------------------------------------
# CircuitTape
# ---------------------------------------------------------------------------


class CircuitTape:
    """Recorded sequence of quantum operations and measurements."""

    def __init__(
        self,
        ops: Sequence[Operation] = (),
        measurements: Sequence[MeasurementProcess] = (),
        *,
        num_wires: int | None = None,
        name: str = "qmemnet_tape",
    ) -> None:
        self.operations: list[Operation] = list(ops)
        self.measurements: list[MeasurementProcess] = list(measurements)
        self._explicit_num_wires: int | None = None if num_wires is None else int(num_wires)
        self.name: str = str(name)
        self.mid_circuit_outcomes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def __enter__(self) -> CircuitTape:
        push_tape(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        pop_tape()

    def append_op(self, op: Operation) -> None:
        self.operations.append(op)

    def remove_op(self, op: Operation) -> bool:
        for idx in range(len(self.operations) - 1, -1, -1):
            if self.operations[idx] is op:
                self.operations.pop(idx)
                return True
        return False

    @property
    def num_wires(self) -> int:
        max_w = -1
        for op in self.operations:
            if op.wires:
                max_w = max(max_w, max(op.wires))
        for m in self.measurements:
            if m.wires:
                max_w = max(max_w, max(m.wires))
        inferred = max_w + 1 if max_w >= 0 else 1
        if self._explicit_num_wires is not None:
            return max(self._explicit_num_wires, inferred)
        return inferred

    @property
    def trainable_params(self) -> list[tuple[int, int]]:
        """List of ``(op_index, param_index)`` pairs for all differentiable parameters."""
        out: list[tuple[int, int]] = []
        for op_idx, op in enumerate(self.operations):
            if op.is_channel:
                continue
            for p_idx in range(op.num_params):
                out.append((op_idx, p_idx))
        return out

    def get_parameters(self, *, as_float: bool = True) -> list[Any]:
        params: list[Any] = []
        for op_idx, p_idx in self.trainable_params:
            p = self.operations[op_idx].params[p_idx]
            params.append(_param_to_float(p) if as_float else p)
        return params

    @property
    def batch_size(self) -> int | None:
        sizes = [op.batch_size for op in self.operations if op.batch_size is not None]
        if not sizes:
            return None
        if len(set(sizes)) != 1:
            raise ValueError(f"Inconsistent parameter batch sizes across tape operations: {sizes}")
        return sizes[0]

    def unroll_batch(self) -> list[CircuitTape]:
        """Unroll a parameter-broadcasted tape of batch size ``B`` into ``B`` scalar tapes."""
        bsz = self.batch_size
        if bsz is None:
            return [self]
        tapes: list[CircuitTape] = []
        with pause_recording():
            for b in range(bsz):
                new_ops: list[Operation] = []
                for op in self.operations:
                    if op.num_params == 0:
                        new_ops.append(op)
                    else:
                        sliced = tuple(_slice_param(p, b) for p in op.params)
                        new_ops.append(op.copy_with_params(sliced, record=False))
                tapes.append(
                    CircuitTape(
                        ops=new_ops,
                        measurements=list(self.measurements),
                        num_wires=self._explicit_num_wires,
                        name=f"{self.name}_b{b}",
                    )
                )
        return tapes

    def copy_with_params(self, new_params: Sequence[Any]) -> CircuitTape:
        """Return a new ``CircuitTape`` with trainable parameters replaced by ``new_params``."""
        t_indices = self.trainable_params
        if len(new_params) != len(t_indices):
            raise ValueError(
                f"Expected {len(t_indices)} trainable parameters, got {len(new_params)}"
            )
        by_op: dict[int, list[Any]] = {}
        for (op_idx, p_idx), val in zip(t_indices, new_params):
            if op_idx not in by_op:
                by_op[op_idx] = list(self.operations[op_idx].params)
            by_op[op_idx][p_idx] = val

        new_ops: list[Operation] = []
        with pause_recording():
            for idx, op in enumerate(self.operations):
                if idx in by_op:
                    new_ops.append(op.copy_with_params(by_op[idx], record=False))
                else:
                    new_ops.append(op)
        return CircuitTape(
            ops=new_ops,
            measurements=list(self.measurements),
            num_wires=self._explicit_num_wires,
            name=self.name,
        )

    def expand(self, *, max_depth: int = 8) -> CircuitTape:
        """Recursively expand composite operations (e.g. ``TwoCopyPrepare``, ``Rot``, ``U3``)."""
        cur_ops = list(self.operations)
        with pause_recording():
            for _ in range(max_depth):
                changed = False
                next_ops: list[Operation] = []
                for op in cur_ops:
                    decomp = op.decomposition()
                    if decomp is not None:
                        next_ops.extend(decomp)
                        changed = True
                    else:
                        next_ops.append(op)
                cur_ops = next_ops
                if not changed:
                    break
        return CircuitTape(
            ops=cur_ops,
            measurements=list(self.measurements),
            num_wires=self._explicit_num_wires,
            name=self.name,
        )

    def to_circuit_ir(self) -> QuantumCircuitIR:
        """Lower this tape's unitary operations into a Planck 2 / OpenQASM ``QuantumCircuitIR``."""
        gates: list[tuple[object, ...]] = []
        for op in self.operations:
            if op.is_channel:
                raise ValueError(
                    f"Cannot lower non-unitary channel {op.name!r} to unitary QuantumCircuitIR"
                )
            gates.extend(op.to_ir_gates())
        return QuantumCircuitIR(self.num_wires, gates, name=self.name)

    def cut_analysis(self) -> CutAnalysis:
        """Analyze effective Planck 2 non-Clifford ZZ cuts for this tape."""
        return count_effective_zz_cuts(self.to_circuit_ir())

    def cache_key(self, device_name: str, shots: int | None) -> str:
        """Compute deterministic content hash for deterministic execution caching."""
        parts: list[str] = [str(device_name), str(shots), str(self.num_wires)]
        for op in self.operations:
            p_repr = ",".join(f"{_param_to_float(p):.15g}" for p in op.params)
            parts.append(f"{op.name}:{op.wires}:{p_repr}")
        for m in self.measurements:
            parts.append(f"M:{m.return_type}:{m.wires}:{repr(m.obs)}:{repr(m.extra)}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def __repr__(self) -> str:
        return (
            f"CircuitTape(name={self.name!r}, wires={self.num_wires}, "
            f"ops={len(self.operations)}, measurements={len(self.measurements)})"
        )


# ---------------------------------------------------------------------------
# Transform pipeline execution helper
# ---------------------------------------------------------------------------


def _apply_transform_pipeline(
    tapes: list[CircuitTape],
    transforms: Sequence[Callable[..., Any]],
) -> tuple[list[CircuitTape], Callable[[list[Any]], list[Any]]]:
    if not transforms:
        return tapes, (lambda results: list(results))
    t0 = transforms[0]
    next_tapes: list[CircuitTape] = []
    slices: list[tuple[int, int]] = []
    postprocs: list[Callable[[list[Any]], Any]] = []
    for tape in tapes:
        out = t0(tape)
        if isinstance(out, CircuitTape):
            start = len(next_tapes)
            next_tapes.append(out)
            slices.append((start, start + 1))
            postprocs.append(lambda rs: rs[0])
        elif isinstance(out, tuple) and len(out) == 2 and callable(out[1]):
            sub_tapes = list(out[0])
            start = len(next_tapes)
            next_tapes.extend(sub_tapes)
            slices.append((start, start + len(sub_tapes)))
            postprocs.append(out[1])
        else:
            raise TypeError(
                f"Transform {t0!r} must return CircuitTape or (Sequence[CircuitTape], postproc_fn), got {type(out).__name__}"
            )
    final_tapes, tail_post = _apply_transform_pipeline(next_tapes, transforms[1:])

    def _combined_post(raw_results: list[Any]) -> list[Any]:
        mid = tail_post(raw_results)
        return [fn(mid[a:b]) for (a, b), fn in zip(slices, postprocs)]

    return final_tapes, _combined_post


# ---------------------------------------------------------------------------
# Built-in exact Jacobian engines (Adjoint, Parameter-Shift, SPSA, Finite-Diff)
# ---------------------------------------------------------------------------


def _obs_to_pauli_matrix_apply(state: np.ndarray, obs: Any, n_wires: int) -> np.ndarray:
    """Apply observable ``obs`` to statevector ``state`` in O(k * 2^n) without building dense 2^n matrices."""
    from .backends.statevector import apply_observable_to_state

    return apply_observable_to_state(state, obs, n_wires)


def _adjoint_jacobian(tape: CircuitTape, device: Any) -> np.ndarray | None:
    """Exact reverse-mode adjoint Jacobian for statevector expval tapes (O(1) forward + backward)."""
    if not getattr(device, "supports_adjoint", False) or getattr(device, "shots", None) is not None:
        return None
    if not tape.measurements or any(m.return_type != "expval" for m in tape.measurements):
        return None

    exp_tape = tape.expand()
    t_params = exp_tape.trainable_params
    n_params = len(t_params)
    n_out = len(exp_tape.measurements)
    if n_params == 0:
        return np.zeros((n_out, 0), dtype=np.float64)

    # Verify every parameterized op in expanded tape has a single-parameter generator
    for op_idx, _ in t_params:
        op = exp_tape.operations[op_idx]
        if op.num_params != 1 or op.generator() is None:
            return None

    n_wires = max(int(device.wires), exp_tape.num_wires)
    psi, _ = device.statevector_and_tape(exp_tape)
    jac = np.zeros((n_out, n_params), dtype=np.float64)

    # Map op_idx -> parameter column index
    param_col: dict[int, int] = {op_idx: col for col, (op_idx, _) in enumerate(t_params)}

    # Run reverse pass for each measurement observable (or vectorized over observables)
    bra_list = [_obs_to_pauli_matrix_apply(psi, m.obs, n_wires) for m in exp_tape.measurements]
    ket = psi.copy()

    for op_idx in range(len(exp_tape.operations) - 1, -1, -1):
        op = exp_tape.operations[op_idx]
        if op.is_channel:
            return None
        inv_op = op.adjoint()
        # Step ket backwards: |ket> <- U_k^dag |ket>
        ket = device.apply_op_to_state(ket, inv_op, n_wires)
        if op_idx in param_col:
            col = param_col[op_idx]
            gen = op.generator()
            assert gen is not None
            g_mat, s = gen
            # d/dtheta U(theta) |ket> = -i * s * G * U(theta) |ket>
            # Notice U(theta) |ket_before> = |ket_after>; since ket was stepped back,
            # apply U_k then G (or apply G to ket_after = U_k ket, wait: G commutes with U_k = exp(-i s theta G)!)
            # So d/dtheta (U_k |ket_before>) = -i * s * U_k (G |ket_before>)!
            # And bra_after = U_{k+1}^dag ... O |psi>, so <bra_after | d/dtheta(U_k |ket_before>)>
            # = <U_k^dag bra_after | (-i * s * G) | ket_before>!
            # Step bra backwards first, then evaluate 2 Re <bra_before | -i s G | ket_before>
            bra_list = [device.apply_op_to_state(b, inv_op, n_wires) for b in bra_list]
            # Apply -i * s * G to ket on op.wires
            g_ket = device.apply_matrix_to_state(ket, (-1.0j * s) * g_mat, op.wires, n_wires)
            for out_i, bra in enumerate(bra_list):
                jac[out_i, col] = 2.0 * float(np.real(np.vdot(bra, g_ket)))
        else:
            bra_list = [device.apply_op_to_state(b, inv_op, n_wires) for b in bra_list]

    return jac


def _param_shift_rules_for_op(op: Operation) -> list[tuple[float, float]] | None:
    """Return exact parameter-shift ``[(coeff, shift), ...]`` for 1-parameter gates, else ``None``."""
    if op.num_params != 1:
        return None
    base = op.base if isinstance(op, AdjointOperation) else op
    sign = -1.0 if isinstance(op, AdjointOperation) else 1.0
    name = base.name
    # Standard 2-eigenvalue generators (gap = 1): RX, RY, RZ, PhaseShift, IsingXX, IsingYY, IsingZZ
    if name in ("RX", "RY", "RZ", "PhaseShift", "IsingXX", "IsingYY", "IsingZZ"):
        s = 0.5 * math.pi
        return [(0.5 * sign, s), (-0.5 * sign, -s)]
    # Controlled rotations (3 eigenvalues {0, +-1/2}): exact 4-point general parameter shift!
    if name in ("CRX", "CRY", "CRZ") or isinstance(base, ControlledOperation):
        r2 = math.sqrt(2.0)
        c1 = sign * (r2 + 1.0) / (4.0 * r2)
        c2 = -sign * (r2 - 1.0) / (4.0 * r2)
        return [
            (c1, 0.5 * math.pi),
            (-c1, -0.5 * math.pi),
            (c2, 1.5 * math.pi),
            (-c2, -1.5 * math.pi),
        ]
    return None


def _parameter_shift_jacobian(
    tape: CircuitTape,
    eval_batch_fn: Callable[[list[CircuitTape]], list[Any]],
) -> np.ndarray:
    """Exact 2-point / 4-point parameter-shift Jacobian with central finite-diff fallback for general ops."""
    exp_tape = tape.expand()
    t_params = exp_tape.trainable_params
    base_params = exp_tape.get_parameters(as_float=True)
    n_params = len(base_params)
    if n_params == 0:
        out0, _, _ = _flatten_numeric_result(eval_batch_fn([exp_tape])[0])
        return np.zeros((out0.size, 0), dtype=np.float64)

    shifted_tapes: list[CircuitTape] = []
    # For each param k, store list of (tape_idx, coeff)
    plan: list[list[tuple[int, float]]] = []
    eps = 1e-6

    for k, (op_idx, _) in enumerate(t_params):
        op = exp_tape.operations[op_idx]
        rules = _param_shift_rules_for_op(op)
        entries: list[tuple[int, float]] = []
        if rules is not None:
            for coeff, shift in rules:
                p = list(base_params)
                p[k] = p[k] + shift
                entries.append((len(shifted_tapes), coeff))
                shifted_tapes.append(exp_tape.copy_with_params(p))
        else:
            p_plus = list(base_params)
            p_plus[k] = p_plus[k] + eps
            p_minus = list(base_params)
            p_minus[k] = p_minus[k] - eps
            entries.append((len(shifted_tapes), 0.5 / eps))
            shifted_tapes.append(exp_tape.copy_with_params(p_plus))
            entries.append((len(shifted_tapes), -0.5 / eps))
            shifted_tapes.append(exp_tape.copy_with_params(p_minus))
        plan.append(entries)

    results = eval_batch_fn(shifted_tapes)
    flat_results = [_flatten_numeric_result(r)[0] for r in results]
    out_dim = flat_results[0].size
    jac = np.zeros((out_dim, n_params), dtype=np.float64)
    for k, entries in enumerate(plan):
        acc = np.zeros(out_dim, dtype=np.float64)
        for t_idx, coeff in entries:
            acc = acc + coeff * flat_results[t_idx]
        jac[:, k] = acc
    return jac


def _spsa_jacobian(
    tape: CircuitTape,
    eval_batch_fn: Callable[[list[CircuitTape]], list[Any]],
    *,
    epsilon: float = 0.05,
    seed: int | None = None,
) -> np.ndarray:
    """Simultaneous Perturbation Stochastic Approximation (SPSA) 2-evaluation Jacobian."""
    base_params = tape.get_parameters(as_float=True)
    n_params = len(base_params)
    if n_params == 0:
        out0, _, _ = _flatten_numeric_result(eval_batch_fn([tape])[0])
        return np.zeros((out0.size, 0), dtype=np.float64)
    rng = np.random.default_rng(seed)
    delta = rng.choice([-1.0, 1.0], size=n_params)
    p_plus = [p + epsilon * float(d) for p, d in zip(base_params, delta)]
    p_minus = [p - epsilon * float(d) for p, d in zip(base_params, delta)]
    r_plus, r_minus = eval_batch_fn([tape.copy_with_params(p_plus), tape.copy_with_params(p_minus)])
    y_plus, _, _ = _flatten_numeric_result(r_plus)
    y_minus, _, _ = _flatten_numeric_result(r_minus)
    diff = (y_plus - y_minus) / (2.0 * epsilon)
    return np.outer(diff, 1.0 / delta)


# ---------------------------------------------------------------------------
# QNode & @qnode decorator
# ---------------------------------------------------------------------------


_VALID_DIFF_METHODS = frozenset(
    {
        "auto",
        "backprop",
        "adjoint",
        "parameter-shift",
        "cut-packed-parameter-shift",
        "spsa",
        "finite-diff",
    }
)


class QNode:
    """Executable, transformable, differentiable quantum function bound to a ``QuantumDevice``."""

    def __init__(
        self,
        func: Callable[..., Any],
        device: Any,
        *,
        interface: str = "numpy",
        diff_method: str = "auto",
        transforms: Sequence[Callable[..., Any]] = (),
        cache: bool = True,
        max_cuts: int = 5,
    ) -> None:
        dm = str(diff_method).strip().lower()
        if dm not in _VALID_DIFF_METHODS:
            raise ValueError(f"Unsupported diff_method {diff_method!r}; choose from {sorted(_VALID_DIFF_METHODS)}")
        iface = str(interface).strip().lower()
        if iface not in ("numpy", "torch", "auto"):
            raise ValueError(f"Unsupported interface {interface!r}; expected 'numpy', 'torch', or 'auto'")
        self.func: Callable[..., Any] = func
        self.device: Any = device
        self.interface: str = iface
        self.diff_method: str = dm
        self.transforms: tuple[Callable[..., Any], ...] = tuple(transforms)
        self.cache: bool = bool(cache)
        self.max_cuts: int = int(max_cuts)
        self.last_tape: CircuitTape | None = None
        self.last_receipt: dict[str, Any] | None = None
        self.cache_hits: int = 0
        self._result_cache: dict[str, Any] = {}
        self.__name__ = getattr(func, "__name__", "qnode")
        self.__doc__ = getattr(func, "__doc__", None)

    def with_transform(self, transform_fn: Callable[..., Any]) -> QNode:
        """Return a new ``QNode`` with ``transform_fn`` appended to its transform pipeline."""
        return QNode(
            self.func,
            self.device,
            interface=self.interface,
            diff_method=self.diff_method,
            transforms=self.transforms + (transform_fn,),
            cache=self.cache,
            max_cuts=self.max_cuts,
        )

    def construct_tape(self, *args: Any, **kwargs: Any) -> CircuitTape:
        """Trace ``self.func(*args, **kwargs)`` into a ``CircuitTape`` without executing."""
        tape = CircuitTape(num_wires=int(self.device.wires), name=self.__name__)
        with tape:
            ret = self.func(*args, **kwargs)

        if isinstance(ret, MeasurementProcess):
            tape.measurements = [ret]
            tape._single_return = True  # type: ignore[attr-defined]
        elif isinstance(ret, (list, tuple)) and all(isinstance(m, MeasurementProcess) for m in ret):
            tape.measurements = list(ret)
            tape._single_return = False  # type: ignore[attr-defined]
        else:
            raise TypeError(
                f"QNode function {self.__name__!r} must return a MeasurementProcess or tuple/list of them, "
                f"got {type(ret).__name__}"
            )
        self.last_tape = tape
        return tape

    def _execute_tapes_with_transforms(self, tapes: list[CircuitTape]) -> list[Any]:
        final_tapes, postproc = _apply_transform_pipeline(tapes, self.transforms)

        # Deterministic execution cache (only active when cache=True and shots is None)
        use_cache = self.cache and getattr(self.device, "shots", None) is None
        if use_cache:
            keys = [t.cache_key(self.device.name, None) for t in final_tapes]
            missing_idx = [i for i, k in enumerate(keys) if k not in self._result_cache]
            if not missing_idx:
                self.cache_hits += len(final_tapes)
                raw_results = [self._result_cache[k] for k in keys]
                return postproc(raw_results)
            self.cache_hits += len(final_tapes) - len(missing_idx)
            to_run = [final_tapes[i] for i in missing_idx]
            ran = self.device.batch_execute(to_run)
            for idx, val in zip(missing_idx, ran):
                self._result_cache[keys[idx]] = val
            raw_results = [self._result_cache[k] for k in keys]
        else:
            raw_results = self.device.batch_execute(final_tapes)

        if hasattr(self.device, "last_receipt"):
            self.last_receipt = getattr(self.device, "last_receipt")
        return postproc(raw_results)

    def _execute_single_tape(self, tape: CircuitTape) -> Any:
        res = self._execute_tapes_with_transforms([tape])[0]
        return res

    def _jacobian_tape(self, tape: CircuitTape) -> np.ndarray:
        """Compute exact Jacobian ``d(out) / d(tape_params)`` for a scalar ``CircuitTape``."""
        dm = self.diff_method
        # Allow external differentiators registered by qmemnet.gradients
        if dm in _DIFF_REGISTRY and not self.transforms:
            return np.asarray(_DIFF_REGISTRY[dm](tape, self.device), dtype=np.float64)

        eval_batch = self._execute_tapes_with_transforms
        if dm in ("auto", "adjoint", "backprop"):
            if not self.transforms:
                adj = _adjoint_jacobian(tape, self.device)
                if adj is not None:
                    return adj
            return _parameter_shift_jacobian(tape, eval_batch)
        if dm in ("parameter-shift", "cut-packed-parameter-shift"):
            return _parameter_shift_jacobian(tape, eval_batch)
        if dm == "spsa":
            return _spsa_jacobian(tape, eval_batch)
        if dm == "finite-diff":
            base_params = tape.get_parameters(as_float=True)
            eps = 1e-6
            tapes: list[CircuitTape] = []
            for k in range(len(base_params)):
                p1 = list(base_params)
                p1[k] += eps
                p2 = list(base_params)
                p2[k] -= eps
                tapes.extend([tape.copy_with_params(p1), tape.copy_with_params(p2)])
            if not tapes:
                out0, _, _ = _flatten_numeric_result(eval_batch([tape])[0])
                return np.zeros((out0.size, 0), dtype=np.float64)
            res = eval_batch(tapes)
            flats = [_flatten_numeric_result(r)[0] for r in res]
            jac = np.zeros((flats[0].size, len(base_params)), dtype=np.float64)
            for k in range(len(base_params)):
                jac[:, k] = (flats[2 * k] - flats[2 * k + 1]) / (2.0 * eps)
            return jac
        raise ValueError(f"Unhandled diff_method {dm!r}")

    def _call_torch(self, tape: CircuitTape) -> Any:
        import torch

        raw_params = tape.get_parameters(as_float=False)
        # Preserve original torch dtype/device if any param is a tensor
        ref_dtype = torch.float64
        ref_device = None
        for p in raw_params:
            if isinstance(p, torch.Tensor):
                if p.is_floating_point():
                    ref_dtype = p.dtype
                ref_device = p.device
                break

        # Handle batch parameter broadcasting cleanly under torch
        bsz = tape.batch_size
        if bsz is not None:
            sub_tapes = tape.unroll_batch()
            outputs = [self._call_torch(st) for st in sub_tapes]
            return torch.stack(outputs, dim=0)

        # Convert all trainable params into scalar torch tensors (retaining autograd graph!)
        tensor_params: list[Any] = []
        any_grad = False
        for p in raw_params:
            if isinstance(p, torch.Tensor):
                t = p.reshape(()) if p.numel() == 1 else p
                if t.requires_grad:
                    any_grad = True
                tensor_params.append(t)
            else:
                tensor_params.append(torch.tensor(float(_param_to_float(p)), dtype=ref_dtype, device=ref_device))

        if not any_grad:
            val = self._execute_single_tape(tape)
            if isinstance(val, dict):
                return val
            arr = np.asarray(val)
            if np.iscomplexobj(arr):
                return torch.as_tensor(arr, device=ref_device)
            return torch.as_tensor(arr, dtype=ref_dtype, device=ref_device)

        qnode_ref = self

        class _QNodeTorchFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, *p_tensors: Any) -> Any:
                float_vals = [float(t.detach().cpu().item()) for t in p_tensors]
                num_tape = tape.copy_with_params(float_vals)
                out_val = qnode_ref._execute_single_tape(num_tape)
                flat, shape, is_scalar = _flatten_numeric_result(out_val)
                ctx.num_tape = num_tape
                ctx.out_shape = shape
                ctx.is_scalar = is_scalar
                ctx.ref_dtype = ref_dtype
                ctx.ref_device = ref_device
                out_arr = flat[0] if is_scalar else flat.reshape(shape)
                return torch.as_tensor(out_arr, dtype=ref_dtype, device=ref_device)

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
                # Note: if tape has composite ops like Rot/U3 whose expansion changes param count,
                # differentiate with respect to original tape params via chain rule / parameter mapping!
                num_tape: CircuitTape = ctx.num_tape
                orig_n = len(num_tape.trainable_params)
                exp_tape = num_tape.expand()
                if len(exp_tape.trainable_params) == orig_n:
                    jac = qnode_ref._jacobian_tape(num_tape)
                else:
                    # Direct finite-diff / shift over original composite parameters
                    base_p = num_tape.get_parameters(as_float=True)
                    eps = 1e-6
                    shift_tapes: list[CircuitTape] = []
                    for k in range(orig_n):
                        p1 = list(base_p)
                        p1[k] += eps
                        p2 = list(base_p)
                        p2[k] -= eps
                        shift_tapes.extend([num_tape.copy_with_params(p1), num_tape.copy_with_params(p2)])
                    res = qnode_ref._execute_tapes_with_transforms(shift_tapes)
                    flats = [_flatten_numeric_result(r)[0] for r in res]
                    jac = np.zeros((flats[0].size, orig_n), dtype=np.float64)
                    for k in range(orig_n):
                        jac[:, k] = (flats[2 * k] - flats[2 * k + 1]) / (2.0 * eps)

                g_np = grad_output.detach().cpu().numpy().astype(np.float64).reshape(-1)
                vjp = g_np @ jac  # shape (orig_n,)
                return tuple(
                    torch.tensor(float(vjp[k]), dtype=ctx.ref_dtype, device=ctx.ref_device)
                    for k in range(orig_n)
                )

        return _QNodeTorchFn.apply(*tensor_params)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        use_torch = self.interface == "torch" or (
            self.interface == "auto" and (_has_torch_tensor(args) or _has_torch_tensor(kwargs))
        )
        # Also auto-activate torch bridge if user passed a torch Tensor even on default interface
        if not use_torch and (_has_torch_tensor(args) or _has_torch_tensor(kwargs)):
            use_torch = True

        # Try standard tracing first (supports PennyLane parameter broadcasting natively)
        try:
            tape = self.construct_tape(*args, **kwargs)
        except (ValueError, IndexError, TypeError) as first_err:
            # Graceful row-wise batch fallback if first arg is 2D batch (B, D)
            if args and not kwargs:
                x0 = args[0]
                is_2d = (
                    (isinstance(x0, np.ndarray) and x0.ndim == 2 and x0.shape[0] >= 1)
                    or (_has_torch_tensor(x0) and len(x0.shape) == 2 and int(x0.shape[0]) >= 1)
                )
                if is_2d:
                    bsz = int(x0.shape[0])
                    row_tapes = [self.construct_tape(x0[b], *args[1:]) for b in range(bsz)]
                    if use_torch:
                        import torch

                        return torch.stack([self._call_torch(rt) for rt in row_tapes], dim=0)
                    row_results = self._execute_tapes_with_transforms(row_tapes)
                    if all(isinstance(r, dict) for r in row_results):
                        return row_results
                    return np.asarray(row_results)
            raise first_err

        if use_torch:
            return self._call_torch(tape)

        if tape.batch_size is not None:
            sub_tapes = tape.unroll_batch()
            batch_results = self._execute_tapes_with_transforms(sub_tapes)
            if all(isinstance(r, dict) for r in batch_results):
                return batch_results
            return np.asarray(batch_results)

        return self._execute_single_tape(tape)

    def specs(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Inspect circuit resource telemetry without executing on hardware."""
        tape = self.construct_tape(*args, **kwargs)
        sample_tape = tape.unroll_batch()[0] if tape.batch_size is not None else tape
        exp_tape = sample_tape.expand()
        gate_counts = dict(Counter(op.name for op in exp_tape.operations))
        has_channels = any(op.is_channel for op in exp_tape.operations)

        cut_info: CutAnalysis | None = None
        if not has_channels:
            try:
                cut_info = exp_tape.cut_analysis()
            except Exception:
                cut_info = None

        depth = _compute_circuit_depth(exp_tape.operations, exp_tape.num_wires)
        shots_per_circ = getattr(self.device, "shots", None)
        est_shots = 0 if shots_per_circ is None else int(shots_per_circ) * max(1, tape.batch_size or 1)
        return {
            "name": self.__name__,
            "device": getattr(self.device, "name", str(self.device)),
            "wires": int(exp_tape.num_wires),
            "gate_counts": gate_counts,
            "total_gates": len(exp_tape.operations),
            "depth": depth,
            "two_qubit_gates": cut_info.two_qubit_gates if cut_info is not None else sum(1 for o in exp_tape.operations if o.num_wires >= 2),
            "effective_cuts": cut_info.effective_cuts if cut_info is not None else None,
            "is_pure_clifford": cut_info.is_pure_clifford if cut_info is not None else False,
            "predicted_execution_mode": cut_info.predicted_execution_mode if cut_info is not None else "MIXED_CHANNEL_SIMULATOR",
            "estimated_shots": est_shots,
            "num_trainable_params": len(sample_tape.trainable_params),
            "batch_size": tape.batch_size,
            "measurements": [m.return_type for m in sample_tape.measurements],
        }


def qnode(
    device: Any,
    *,
    interface: str = "numpy",
    diff_method: str = "auto",
    transforms: Sequence[Callable[..., Any]] = (),
    cache: bool = True,
    max_cuts: int = 5,
) -> Callable[[Callable[..., Any]], QNode]:
    """Decorator creating a differentiable ``QNode`` bound to ``device``."""

    def _decorator(func: Callable[..., Any]) -> QNode:
        return QNode(
            func,
            device,
            interface=interface,
            diff_method=diff_method,
            transforms=transforms,
            cache=cache,
            max_cuts=max_cuts,
        )

    return _decorator


__all__ = [
    "CircuitTape",
    "QNode",
    "qnode",
    "register_diff_method",
]
