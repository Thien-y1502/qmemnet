"""Quantum-native optimizers: QNG, Batched SPSA, Rotosolve, Shot-Adaptive Adam, and PyTorch Bridge."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

from ..gradients.adjoint import adjoint_diff
from ..gradients.metric_tensor import qng_metric_tensor
from ..gradients.parameter_shift import parameter_shift_diff
from ..qnode import CircuitTape, QNode


def _flatten_params(params: Any) -> tuple[np.ndarray, tuple[int, ...], bool]:
    if isinstance(params, (int, float, np.floating, np.integer)):
        return np.array([float(params)], dtype=np.float64), (), True
    arr = np.asarray(params, dtype=np.float64)
    return arr.reshape(-1).copy(), arr.shape, False


def _unflatten_params(flat: np.ndarray, shape: tuple[int, ...], is_scalar: bool) -> Any:
    if is_scalar:
        return float(flat[0])
    return flat.reshape(shape).copy()


def _central_finite_diff(
    fn: Callable[[np.ndarray], float],
    theta: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    grad = np.zeros_like(theta, dtype=np.float64)
    for k in range(theta.size):
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += eps
        tm[k] -= eps
        grad[k] = (float(fn(tp)) - float(fn(tm))) / (2.0 * eps)
    return grad


# ---------------------------------------------------------------------------
# 1. Quantum Natural Gradient (QNG) Optimizer
# ---------------------------------------------------------------------------


class QNGOptimizer:
    """Quantum Natural Gradient optimizer using the exact Fubini-Study metric tensor.

    Performs the Riemannian natural-gradient update:
        ``theta_{t+1} = theta_t - stepsize * (g(theta_t) + lam * I)^{-1} grad L(theta_t)``
    """

    def __init__(
        self,
        stepsize: float = 0.05,
        *,
        lam: float = 1e-3,
        approx: str = "block-diag",
    ) -> None:
        if float(stepsize) <= 0.0:
            raise ValueError(f"stepsize must be > 0, got {stepsize}")
        if float(lam) < 0.0:
            raise ValueError(f"lam must be >= 0, got {lam}")
        mode = str(approx).strip().lower()
        if mode not in ("block-diag", "diag", "full"):
            raise ValueError(f"approx must be 'block-diag', 'diag', or 'full', got {approx!r}")
        self.stepsize: float = float(stepsize)
        self.lam: float = float(lam)
        self.approx: str = mode
        self.step_count: int = 0
        self.last_metric_tensor: np.ndarray | None = None
        self.last_grad: np.ndarray | None = None

    def step_and_cost(
        self,
        objective_fn: Callable[..., Any],
        params: Any,
        *,
        metric_tensor_fn: Callable[[Any], np.ndarray] | None = None,
        grad_fn: Callable[[Any], np.ndarray] | None = None,
        tape_fn: Callable[[Any], CircuitTape] | None = None,
        device: Any = None,
    ) -> tuple[Any, float]:
        """Take one QNG step and return ``(updated_params, current_cost)``."""
        theta, orig_shape, is_scalar = _flatten_params(params)
        n = theta.size

        def _eval(vec: np.ndarray) -> float:
            arg = _unflatten_params(vec, orig_shape, is_scalar)
            return float(np.asarray(objective_fn(arg)).reshape(-1)[0])

        cost = _eval(theta)
        if n == 0:
            return params, cost

        # Resolve metric tensor g(theta) and gradient grad(theta)
        if isinstance(objective_fn, QNode):
            dev = objective_fn.device if device is None else device
            tape = objective_fn.construct_tape(_unflatten_params(theta, orig_shape, is_scalar))
            g_mat = (
                np.asarray(metric_tensor_fn(_unflatten_params(theta, orig_shape, is_scalar)), dtype=np.float64)
                if metric_tensor_fn is not None
                else qng_metric_tensor(tape, dev, approx=self.approx, reg=0.0)
            )
            if grad_fn is not None:
                grad = np.asarray(grad_fn(_unflatten_params(theta, orig_shape, is_scalar)), dtype=np.float64).reshape(-1)
            else:
                if getattr(dev, "supports_adjoint", False) and getattr(dev, "shots", None) is None:
                    try:
                        jac = adjoint_diff(tape, dev)
                    except ValueError:
                        jac = parameter_shift_diff(tape, dev)
                else:
                    jac = parameter_shift_diff(tape, dev)
                grad = jac.reshape(-1)
                # Handle case where QNode reuses parameters across gates (tape_params != n)
                if grad.size != n:
                    grad = _central_finite_diff(_eval, theta)
        else:
            if metric_tensor_fn is not None:
                g_mat = np.asarray(metric_tensor_fn(_unflatten_params(theta, orig_shape, is_scalar)), dtype=np.float64)
            elif tape_fn is not None and device is not None:
                tape = tape_fn(_unflatten_params(theta, orig_shape, is_scalar))
                g_mat = qng_metric_tensor(tape, device, approx=self.approx, reg=0.0)
            else:
                g_mat = np.eye(n, dtype=np.float64)

            if grad_fn is not None:
                grad = np.asarray(grad_fn(_unflatten_params(theta, orig_shape, is_scalar)), dtype=np.float64).reshape(-1)
            else:
                grad = _central_finite_diff(_eval, theta)

        if g_mat.shape != (n, n):
            raise ValueError(f"Metric tensor shape {g_mat.shape} does not match parameter count ({n}, {n})")

        reg_g = 0.5 * (g_mat + g_mat.T) + self.lam * np.eye(n, dtype=np.float64)
        try:
            nat_grad = np.linalg.solve(reg_g, grad)
        except np.linalg.LinAlgError:
            nat_grad, _, _, _ = np.linalg.lstsq(reg_g, grad, rcond=None)

        new_theta = theta - self.stepsize * nat_grad
        self.step_count += 1
        self.last_metric_tensor = g_mat
        self.last_grad = grad
        return _unflatten_params(new_theta, orig_shape, is_scalar), cost

    def step(
        self,
        objective_fn: Callable[..., Any],
        params: Any,
        *,
        metric_tensor_fn: Callable[[Any], np.ndarray] | None = None,
        grad_fn: Callable[[Any], np.ndarray] | None = None,
        tape_fn: Callable[[Any], CircuitTape] | None = None,
        device: Any = None,
    ) -> Any:
        new_params, _ = self.step_and_cost(
            objective_fn,
            params,
            metric_tensor_fn=metric_tensor_fn,
            grad_fn=grad_fn,
            tape_fn=tape_fn,
            device=device,
        )
        return new_params


# ---------------------------------------------------------------------------
# 2. Batched SPSA Optimizer (Spall Gain Decay + 2-Point Batched Evaluation)
# ---------------------------------------------------------------------------


class BatchedSPSAOptimizer:
    """Simultaneous Perturbation Stochastic Approximation with Spall gain decay & batched QPU evaluation.

    Gain schedules:
        ``a_k = lr * ((A + 1) / (k + 1 + A))^alpha``
        ``c_k = c / (k + 1)^gamma``
    """

    def __init__(
        self,
        lr: float = 0.1,
        *,
        c: float = 0.1,
        alpha: float = 0.602,
        gamma: float = 0.101,
        A: float = 10.0,
        seed: int | None = None,
        blocking: bool = False,
        blocking_tol: float = 0.0,
        max_step_norm: float | None = None,
    ) -> None:
        if float(lr) <= 0.0 or float(c) <= 0.0:
            raise ValueError("lr and c must be strictly positive")
        self.lr: float = float(lr)
        self.c: float = float(c)
        self.alpha: float = float(alpha)
        self.gamma: float = float(gamma)
        self.A: float = float(A)
        self.blocking: bool = bool(blocking)
        self.blocking_tol: float = float(blocking_tol)
        self.max_step_norm: float | None = None if max_step_norm is None else float(max_step_norm)
        self._rng = np.random.default_rng(seed)
        self.step_count: int = 0
        self.last_grad_est: np.ndarray | None = None
        self._last_cost: float | None = None

    def current_gains(self, k: int | None = None) -> tuple[float, float]:
        idx = self.step_count if k is None else int(k)
        ak = self.lr * ((self.A + 1.0) / (idx + 1.0 + self.A)) ** self.alpha
        ck = self.c / ((idx + 1.0) ** self.gamma)
        return float(ak), float(ck)

    def step_and_cost(
        self,
        objective_fn: Callable[..., Any],
        params: Any,
        *,
        batch_eval_fn: Callable[[Sequence[Any]], Sequence[float]] | None = None,
    ) -> tuple[Any, float]:
        """Perform one 2-evaluation SPSA step and return ``(updated_params, est_cost)``."""
        theta, orig_shape, is_scalar = _flatten_params(params)
        n = theta.size
        if n == 0:
            return params, float(objective_fn(params))

        ak, ck = self.current_gains()
        delta = self._rng.choice([-1.0, 1.0], size=n).astype(np.float64)
        p_plus = _unflatten_params(theta + ck * delta, orig_shape, is_scalar)
        p_minus = _unflatten_params(theta - ck * delta, orig_shape, is_scalar)

        if batch_eval_fn is not None:
            vals = batch_eval_fn([p_plus, p_minus])
            f_plus, f_minus = float(vals[0]), float(vals[1])
        else:
            f_plus = float(np.asarray(objective_fn(p_plus)).reshape(-1)[0])
            f_minus = float(np.asarray(objective_fn(p_minus)).reshape(-1)[0])

        est_cost = 0.5 * (f_plus + f_minus)
        grad_est = ((f_plus - f_minus) / (2.0 * ck)) / delta
        step_vec = -ak * grad_est
        if self.max_step_norm is not None:
            snorm = float(np.linalg.norm(step_vec))
            if snorm > self.max_step_norm and snorm > 1e-15:
                step_vec = step_vec * (self.max_step_norm / snorm)

        cand = theta + step_vec
        accepted = True
        if self.blocking:
            cand_cost = float(np.asarray(objective_fn(_unflatten_params(cand, orig_shape, is_scalar))).reshape(-1)[0])
            ref_cost = est_cost if self._last_cost is None else self._last_cost
            if cand_cost > ref_cost + self.blocking_tol:
                accepted = False
            else:
                est_cost = cand_cost

        self.step_count += 1
        self.last_grad_est = grad_est
        if accepted:
            self._last_cost = est_cost
            return _unflatten_params(cand, orig_shape, is_scalar), est_cost
        return _unflatten_params(theta, orig_shape, is_scalar), est_cost

    def step(
        self,
        objective_fn: Callable[..., Any],
        params: Any,
        *,
        batch_eval_fn: Callable[[Sequence[Any]], Sequence[float]] | None = None,
    ) -> Any:
        new_p, _ = self.step_and_cost(objective_fn, params, batch_eval_fn=batch_eval_fn)
        return new_p

    def step_torch(
        self,
        loss_fn: Callable[[], float | torch.Tensor],
        params: Sequence[torch.nn.Parameter],
    ) -> float:
        """Apply one 2-evaluation SPSA step directly in-place on a sequence of PyTorch ``nn.Parameter``s."""
        trainable = [p for p in params if p.requires_grad]
        if not trainable:
            with torch.no_grad():
                v = loss_fn()
                return float(v.detach().cpu().item() if isinstance(v, torch.Tensor) else v)

        shapes = [tuple(p.shape) for p in trainable]
        sizes = [int(p.numel()) for p in trainable]
        orig_vec = np.concatenate(
            [p.detach().cpu().numpy().astype(np.float64).reshape(-1) for p in trainable]
        )

        def _write_vec(vec: np.ndarray) -> None:
            cursor = 0
            with torch.no_grad():
                for p, sh, sz in zip(trainable, shapes, sizes):
                    chunk = vec[cursor : cursor + sz].reshape(sh)
                    p.copy_(torch.as_tensor(chunk, dtype=p.dtype, device=p.device))
                    cursor += sz

        def _eval_vec(vec: np.ndarray) -> float:
            _write_vec(vec)
            with torch.no_grad():
                val = loss_fn()
                return float(val.detach().cpu().item() if isinstance(val, torch.Tensor) else val)

        updated, est_cost = self.step_and_cost(_eval_vec, orig_vec)
        _write_vec(np.asarray(updated, dtype=np.float64))
        return est_cost


# ---------------------------------------------------------------------------
# 3. Rotosolve Optimizer (Exact Analytical Coordinate-Wise Sinusoidal Minimization)
# ---------------------------------------------------------------------------


def _wrap_angle(theta: float) -> float:
    return float((theta + math.pi) % (2.0 * math.pi) - math.pi)


class RotosolveOptimizer:
    """Gradient-free exact analytical coordinate-wise sinusoidal minimization (Ostaszewski et al. 2021).

    For each coordinate ``k`` with single-frequency Pauli rotation dependence, evaluates
    ``M_0 = f(theta)``, ``M_+ = f(theta + pi/2 e_k)``, ``M_- = f(theta - pi/2 e_k)`` and jumps
    directly to the analytical global minimum along coordinate ``k``:
        ``Delta_k* = -pi/2 - atan2(2 M_0 - M_+ - M_-, M_+ - M_-)``
    """

    def __init__(self, max_sweeps: int = 5, *, tol: float = 1e-9) -> None:
        if int(max_sweeps) < 1:
            raise ValueError(f"max_sweeps must be >= 1, got {max_sweeps}")
        self.max_sweeps: int = int(max_sweeps)
        self.tol: float = float(tol)
        self.sweeps_executed: int = 0
        self.num_evals: int = 0

    def step_and_cost(
        self,
        objective_fn: Callable[..., Any],
        params: Any,
    ) -> tuple[Any, float]:
        """Run one full Rotosolve sweep over all coordinates and return ``(updated_params, cost)``."""
        theta, orig_shape, is_scalar = _flatten_params(params)
        n = theta.size

        def _eval(vec: np.ndarray) -> float:
            self.num_evals += 1
            arg = _unflatten_params(vec, orig_shape, is_scalar)
            return float(np.asarray(objective_fn(arg)).reshape(-1)[0])

        m0 = _eval(theta)
        half_pi = 0.5 * math.pi

        for k in range(n):
            tp = theta.copy()
            tm = theta.copy()
            tp[k] += half_pi
            tm[k] -= half_pi
            m_plus = _eval(tp)
            m_minus = _eval(tm)

            u = 2.0 * m0 - m_plus - m_minus
            v = m_plus - m_minus
            amp = math.hypot(0.5 * u, 0.5 * v)
            if amp > 1e-14:
                delta_opt = -half_pi - math.atan2(u, v)
                cand_val = _wrap_angle(theta[k] + delta_opt)
                cand = theta.copy()
                cand[k] = cand_val
                new_m0 = _eval(cand)
                if new_m0 <= m0 + 1e-12:
                    theta = cand
                    m0 = new_m0

        self.sweeps_executed += 1
        return _unflatten_params(theta, orig_shape, is_scalar), m0

    def step(self, objective_fn: Callable[..., Any], params: Any) -> Any:
        new_p, _ = self.step_and_cost(objective_fn, params)
        return new_p

    def minimize(
        self,
        objective_fn: Callable[..., Any],
        params: Any,
        *,
        max_sweeps: int | None = None,
    ) -> tuple[Any, list[float]]:
        """Run up to ``max_sweeps`` Rotosolve coordinate sweeps with early stopping."""
        limit = self.max_sweeps if max_sweeps is None else int(max_sweeps)
        cur = params
        history: list[float] = []
        for _ in range(limit):
            cur, cost = self.step_and_cost(objective_fn, cur)
            history.append(cost)
            if len(history) >= 2 and abs(history[-2] - history[-1]) <= self.tol:
                break
        return cur, history


# ---------------------------------------------------------------------------
# 4. Shot-Adaptive Adam Optimizer (Rosalin / iCANS SNR-Driven Shot Allocation)
# ---------------------------------------------------------------------------


class ShotAdaptiveAdam:
    """Rosalin / iCANS-style Shot-Adaptive Adam dynamically increasing shots as SNR decreases."""

    def __init__(
        self,
        lr: float = 0.02,
        *,
        min_shots: int = 32,
        max_shots: int = 512,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        lipschitz: float = 1.0,
        mu: float = 0.95,
    ) -> None:
        if float(lr) <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if int(min_shots) < 1 or int(max_shots) < int(min_shots):
            raise ValueError(f"Require 1 <= min_shots <= max_shots, got ({min_shots}, {max_shots})")
        self.lr: float = float(lr)
        self.min_shots: int = int(min_shots)
        self.max_shots: int = int(max_shots)
        self.beta1: float = float(beta1)
        self.beta2: float = float(beta2)
        self.eps: float = float(eps)
        self.lipschitz: float = float(lipschitz)
        self.mu: float = float(mu)

        self.step_count: int = 0
        self._m: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._xi: np.ndarray | None = None
        self.per_param_shots: np.ndarray | None = None
        self.total_shots: int = 0
        self.shot_history: list[int] = []

    def _ensure_state(self, n: int) -> None:
        if self._m is None or self._m.size != n:
            self._m = np.zeros(n, dtype=np.float64)
            self._v = np.zeros(n, dtype=np.float64)
            self._xi = np.full(n, 0.25, dtype=np.float64)
            self.per_param_shots = np.full(n, self.min_shots, dtype=np.int64)

    def _update_shots_from_snr(self, m_hat: np.ndarray, grad_var: np.ndarray) -> None:
        assert self._xi is not None and self.per_param_shots is not None
        self._xi = self.mu * self._xi + (1.0 - self.mu) * np.maximum(grad_var, 1e-6)
        # Rosalin / iCANS inverse-SNR shot rule: s_j ~ 2 * L * sigma_j^2 / (chi_j^2 + eps_snr)
        signal_sq = m_hat * m_hat
        raw_shots = np.ceil((2.0 * self.lipschitz * self._xi) / np.maximum(signal_sq, 1e-4))
        self.per_param_shots = np.clip(raw_shots, self.min_shots, self.max_shots).astype(np.int64)

    def _eval_qnode_grad_with_shots(
        self,
        qnode_obj: QNode,
        theta: np.ndarray,
        orig_shape: tuple[int, ...],
        is_scalar: bool,
        shots_vec: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray, int]:
        dev = qnode_obj.device
        orig_shots = getattr(dev, "shots", None)
        tape = qnode_obj.construct_tape(_unflatten_params(theta, orig_shape, is_scalar))
        n = theta.size
        grad = np.zeros(n, dtype=np.float64)
        grad_var = np.zeros(n, dtype=np.float64)
        shots_spent = 0
        half_pi = 0.5 * math.pi

        try:
            cost_shots = int(max(self.min_shots, int(np.mean(shots_vec))))
            dev.shots = cost_shots
            cost = float(np.asarray(dev.execute(tape)).reshape(-1)[0])
            shots_spent += cost_shots

            for k in range(n):
                sk = int(shots_vec[k])
                dev.shots = sk
                tp = theta.copy()
                tm = theta.copy()
                tp[k] += half_pi
                tm[k] -= half_pi
                t_plus = qnode_obj.construct_tape(_unflatten_params(tp, orig_shape, is_scalar))
                t_minus = qnode_obj.construct_tape(_unflatten_params(tm, orig_shape, is_scalar))
                f_plus = float(np.asarray(dev.execute(t_plus)).reshape(-1)[0])
                f_minus = float(np.asarray(dev.execute(t_minus)).reshape(-1)[0])
                shots_spent += 2 * sk
                grad[k] = 0.5 * (f_plus - f_minus)
                # Single-shot Pauli variance estimate: Var(g_k) <= 0.25 * ((1 - f_+^2) + (1 - f_-^2))
                v_plus = max(0.05, 1.0 - min(1.0, f_plus * f_plus))
                v_minus = max(0.05, 1.0 - min(1.0, f_minus * f_minus))
                grad_var[k] = 0.25 * (v_plus + v_minus)
        finally:
            dev.shots = orig_shots

        return cost, grad, grad_var, shots_spent

    def step_and_cost(
        self,
        objective_or_qnode: Callable[..., Any],
        params: Any,
        *,
        grad_fn: Callable[[Any, np.ndarray], Any] | None = None,
    ) -> tuple[Any, float]:
        """Perform one shot-adaptive Adam step and return ``(updated_params, cost)``."""
        theta, orig_shape, is_scalar = _flatten_params(params)
        n = theta.size
        self._ensure_state(n)
        assert self._m is not None and self._v is not None and self.per_param_shots is not None

        if grad_fn is not None:
            arg = _unflatten_params(theta, orig_shape, is_scalar)
            cost = float(np.asarray(objective_or_qnode(arg)).reshape(-1)[0])
            g_out = grad_fn(arg, self.per_param_shots.copy())
            if isinstance(g_out, tuple) and len(g_out) == 2:
                grad = np.asarray(g_out[0], dtype=np.float64).reshape(-1)
                grad_var = np.asarray(g_out[1], dtype=np.float64).reshape(-1)
            else:
                grad = np.asarray(g_out, dtype=np.float64).reshape(-1)
                grad_var = np.maximum(0.05, (grad - self._m) ** 2)
            step_shots = int(2 * np.sum(self.per_param_shots))
        elif isinstance(objective_or_qnode, QNode):
            cost, grad, grad_var, step_shots = self._eval_qnode_grad_with_shots(
                objective_or_qnode,
                theta,
                orig_shape,
                is_scalar,
                self.per_param_shots,
            )
        else:
            def _eval(vec: np.ndarray) -> float:
                arg = _unflatten_params(vec, orig_shape, is_scalar)
                return float(np.asarray(objective_or_qnode(arg)).reshape(-1)[0])

            cost = _eval(theta)
            grad = _central_finite_diff(_eval, theta)
            grad_var = np.maximum(0.05, (grad - self._m) ** 2)
            step_shots = int(2 * np.sum(self.per_param_shots))

        self.step_count += 1
        t = self.step_count
        self._m = self.beta1 * self._m + (1.0 - self.beta1) * grad
        self._v = self.beta2 * self._v + (1.0 - self.beta2) * (grad * grad)
        m_hat = self._m / (1.0 - self.beta1**t)
        v_hat = self._v / (1.0 - self.beta2**t)

        new_theta = theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        self.total_shots += int(step_shots)
        self.shot_history.append(int(step_shots))
        self._update_shots_from_snr(m_hat, grad_var)
        return _unflatten_params(new_theta, orig_shape, is_scalar), cost

    def step(
        self,
        objective_or_qnode: Callable[..., Any],
        params: Any,
        *,
        grad_fn: Callable[[Any, np.ndarray], Any] | None = None,
    ) -> Any:
        new_p, _ = self.step_and_cost(objective_or_qnode, params, grad_fn=grad_fn)
        return new_p


# ---------------------------------------------------------------------------
# 5. PyTorch Optimizer Bridge (AdamW + CosineAnnealingLR + Grad Clip + Shot Log)
# ---------------------------------------------------------------------------


def count_device_shots(devices: Sequence[Any]) -> int:
    """Aggregate cumulative executed/billed shots across one or more QMemNet devices."""
    total = 0
    seen: set[int] = set()
    for dev in devices:
        if dev is None or id(dev) in seen:
            continue
        seen.add(id(dev))
        receipts = getattr(dev, "receipts", None)
        if isinstance(receipts, list) and receipts:
            total += sum(int(r.get("billed_shots", r.get("shots", 0)) or 0) for r in receipts)
            continue
        guard = getattr(dev, "budget_guard", None)
        if guard is not None and hasattr(guard, "used_shots"):
            total += int(guard.used_shots)
    return total


def collect_model_quantum_devices(model: torch.nn.Module) -> list[Any]:
    """Discover all ``QuantumDevice`` instances bound to submodules of ``model``."""
    found: list[Any] = []
    seen: set[int] = set()
    for mod in model.modules():
        for attr in ("qdevice", "device"):
            dev = getattr(mod, attr, None)
            if dev is not None and hasattr(dev, "execute") and id(dev) not in seen:
                seen.add(id(dev))
                found.append(dev)
        qn = getattr(mod, "qnode", None)
        if qn is not None and hasattr(qn, "device"):
            dev = qn.device
            if dev is not None and id(dev) not in seen:
                seen.add(id(dev))
                found.append(dev)
    return found


class PyTorchOptimizerBridge:
    """Helper pairing PyTorch ``AdamW`` + ``CosineAnnealingLR`` + gradient norm clipping with QMemNet shot logging."""

    def __init__(
        self,
        model_or_params: torch.nn.Module | Iterable[torch.nn.Parameter],
        *,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
        t_max: int = 50,
        eta_min: float = 1e-5,
        max_grad_norm: float | None = 1.0,
        devices: Sequence[Any] | None = None,
    ) -> None:
        if isinstance(model_or_params, torch.nn.Module):
            self.model: torch.nn.Module | None = model_or_params
            self.params: list[torch.nn.Parameter] = [p for p in model_or_params.parameters() if p.requires_grad]
            auto_devs = collect_model_quantum_devices(model_or_params)
        else:
            self.model = None
            self.params = [p for p in model_or_params if p.requires_grad]
            auto_devs = []

        self.devices: list[Any] = list(devices) if devices is not None else auto_devs
        self.max_grad_norm: float | None = None if max_grad_norm is None else float(max_grad_norm)
        self.optimizer = torch.optim.AdamW(self.params, lr=float(lr), weight_decay=float(weight_decay))
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, int(t_max)),
            eta_min=float(eta_min),
        )
        self.history: list[dict[str, Any]] = []
        self._initial_shots: int = count_device_shots(self.devices)

    @property
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    @property
    def total_shots(self) -> int:
        devs = self.devices if self.devices else (collect_model_quantum_devices(self.model) if self.model is not None else [])
        return max(0, count_device_shots(devs) - self._initial_shots)

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def step(
        self,
        loss: torch.Tensor | None = None,
        *,
        clip: bool = True,
        step_scheduler: bool = True,
    ) -> dict[str, Any]:
        """Run backward (if ``loss`` passed), clip grad norm, step AdamW + CosineAnnealingLR, and log shots."""
        loss_val: float | None = None
        if loss is not None:
            self.zero_grad()
            loss.backward()
            loss_val = float(loss.detach().cpu().item())

        grad_norm = 0.0
        if self.params:
            if clip and self.max_grad_norm is not None:
                gn = torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
                grad_norm = float(gn.detach().cpu().item() if isinstance(gn, torch.Tensor) else gn)
            else:
                sq = sum(
                    float(p.grad.detach().norm().item()) ** 2
                    for p in self.params
                    if p.grad is not None
                )
                grad_norm = math.sqrt(sq)

        self.optimizer.step()
        if step_scheduler:
            self.scheduler.step()

        entry = {
            "step": len(self.history) + 1,
            "loss": loss_val,
            "grad_norm": grad_norm,
            "lr": self.current_lr,
            "cumulative_shots": self.total_shots,
        }
        self.history.append(entry)
        return entry


__all__ = [
    "BatchedSPSAOptimizer",
    "PyTorchOptimizerBridge",
    "QNGOptimizer",
    "RotosolveOptimizer",
    "ShotAdaptiveAdam",
    "collect_model_quantum_devices",
    "count_device_shots",
]
