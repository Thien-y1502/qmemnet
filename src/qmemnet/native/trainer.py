"""Pure NumPy/SciPy Native Quantum Trainer and Low-Shot Planck 2 Preflight Auditor (0 PyTorch required)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np

from ..circuits.compiler import count_effective_zz_cuts
from ..gradients.metric_tensor import qng_metric_tensor
from ..qnode import CircuitTape
from ..transforms.dag_zz_fuser import dag_zz_fuse
from .containers import NativeQuantumLayer, QuantumChannelSequential, QuantumCircuitSequential
from .dqnn import DissipativeQNN
from .frontier import QuantumReservoirComputer
from .generative import (
    PureQuantumStateAutoencoder,
    QuantumBoltzmannMachine,
    QuantumBornMachine,
    QuantumDiffusionModel,
)
from .losses import BuresDistanceLoss, MMDLoss, PureStateFidelityLoss
from .memory_stack import PureQuantumMemoryStack, PureQuantumSwapAttention
from .qcnn import NativeQCNN
from .state_tensor import QuantumStateTensor, coerce_state_tensor


# ---------------------------------------------------------------------------
# 1. Low-Shot Preflight Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LowShotPreflightReport:
    """Static resource, cut-budget, and shot-cost preflight audit for any ``qmemnet.native`` model."""

    model_name: str
    num_qubits: int
    num_params: int
    classical_linear_params: int
    effective_cuts: int
    predicted_planck2_mode: str
    fallback_risk: str
    estimated_shots_per_step: int
    notes: tuple[str, ...] = ()


def _count_device_shots(device: Any) -> int:
    if device is None:
        return 0
    receipts = getattr(device, "receipts", None)
    if isinstance(receipts, list) and receipts:
        return sum(int(r.get("billed_shots", r.get("shots", 0)) or 0) for r in receipts)
    guard = getattr(device, "budget_guard", None)
    if guard is not None and hasattr(guard, "used_shots"):
        return int(guard.used_shots)
    return 0


def preflight_low_shot_audit(
    model: Any,
    sample_input: Any = None,
    *,
    shots_per_circuit: int = 256,
    max_cuts: int = 5,
) -> LowShotPreflightReport:
    """Audit qubits, quantum parameter count, 0-linear-weight invariant, Planck 2 cuts, and shot cost."""
    model_name = model.__class__.__name__
    num_params = int(getattr(model, "num_params", 0))
    classical_linear_params = int(getattr(model, "classical_linear_params", 0))
    shots_unit = max(1, int(shots_per_circuit))
    notes: list[str] = []

    tape: CircuitTape | None = None
    num_qubits = int(getattr(model, "n_qubits", getattr(model, "in_qubits", getattr(model, "num_qubits", 1))))

    if isinstance(model, (NativeQCNN, QuantumCircuitSequential)):
        dummy_p = np.full(num_params, 0.37, dtype=np.float64)
        tape = model.build_tape(sample_input, dummy_p, apply_dag_fuse=True)
    elif isinstance(model, QuantumBornMachine):
        dummy_p = np.full(num_params, 0.37, dtype=np.float64)
        tape = model.build_tape(dummy_p, apply_dag_fuse=True)
    elif isinstance(model, PureQuantumStateAutoencoder):
        dummy_p = np.full(num_params, 0.37, dtype=np.float64)
        tape = model.encoder_tape(dummy_p, input_prep=sample_input, apply_dag_fuse=True)
    elif isinstance(model, (DissipativeQNN, QuantumChannelSequential)):
        dummy_p = np.full(num_params, 0.37, dtype=np.float64)
        tape = model.to_stinespring_tape(dummy_p, input_prep=sample_input)
        tape = dag_zz_fuse(tape)
        notes.append("Analyzed via exact unitary Stinespring dilation tape on parallel fresh ancillas.")
    elif isinstance(model, NativeQuantumLayer):
        dummy_p = np.full(num_params, 0.37, dtype=np.float64)
        raw = CircuitTape(num_wires=model.in_qubits, name=model_name)
        with raw:
            model.apply_to_tape(tuple(range(model.in_qubits)), dummy_p)
        tape = dag_zz_fuse(raw)

    if tape is not None:
        num_qubits = int(tape.num_wires)
        has_channels = any(op.is_channel for op in tape.operations)
        if not has_channels:
            cut_info = count_effective_zz_cuts(tape.to_circuit_ir())
            eff_cuts = int(cut_info.effective_cuts)
            pred_mode = str(cut_info.predicted_execution_mode)
            if eff_cuts == 0:
                risk = "NONE"
            elif eff_cuts <= int(max_cuts):
                risk = "LOW"
            else:
                risk = "HIGH_BLOCH_FALLBACK"
                notes.append(
                    f"Circuit effective_cuts={eff_cuts} exceeds Planck 2 ceiling k<={max_cuts}; "
                    f"use zz_brickwork/zz_pool, spatial multiplexing, or local simulator."
                )
        else:
            eff_cuts = 0
            pred_mode = "EXACT_DENSITY_CHANNEL"
            risk = "SIMULATOR_NATIVE"
            notes.append("Tape contains explicit Kraus channels; execute on default.mixed.")
        est_shots = (1 + 2 * num_params) * shots_unit
    elif isinstance(model, QuantumReservoirComputer):
        eff_cuts = 0
        pred_mode = "FIXED_RESERVOIR_ZERO_BACKPROP"
        risk = "NONE"
        est_shots = shots_unit  # Zero quantum gradient shots!
        notes.append("Fixed TFIM reservoir dynamics require 0 quantum gradient shots.")
    elif isinstance(model, QuantumBoltzmannMachine):
        eff_cuts = len(model.edges)
        pred_mode = "EXACT_GIBBS_HAMILTONIAN"
        risk = "SIMULATOR_NATIVE"
        est_shots = (1 + len(model.param_labels)) * shots_unit
        notes.append("Exact Gibbs density-matrix model using Duhamel spectral gradients.")
    elif isinstance(model, (PureQuantumMemoryStack, PureQuantumSwapAttention, QuantumDiffusionModel)):
        eff_cuts = 0
        pred_mode = "EXACT_CPTP_CHANNEL"
        risk = "SIMULATOR_NATIVE"
        est_shots = max(1, (1 + 2 * num_params)) * shots_unit
        notes.append("CPTP quantum-to-quantum density channel model.")
    else:
        eff_cuts = 0
        pred_mode = "UNKNOWN"
        risk = "SIMULATOR_NATIVE"
        est_shots = (1 + 2 * num_params) * shots_unit

    if classical_linear_params != 0:
        notes.append(f"WARNING: classical_linear_params={classical_linear_params} (expected 0 for pure-quantum native).")

    return LowShotPreflightReport(
        model_name=model_name,
        num_qubits=num_qubits,
        num_params=num_params,
        classical_linear_params=classical_linear_params,
        effective_cuts=eff_cuts,
        predicted_planck2_mode=pred_mode,
        fallback_risk=risk,
        estimated_shots_per_step=est_shots,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 2. Pure-NumPy NativeQuantumTrainer (Zero PyTorch Required!)
# ---------------------------------------------------------------------------


def _wrap_angle(val: float) -> float:
    return float((val + math.pi) % (2.0 * math.pi) - math.pi)


class NativeQuantumTrainer:
    """100% pure NumPy/SciPy training engine for all ``qmemnet.native`` quantum models.

    Supports:
    - ``NativeQCNN``
    - ``DissipativeQNN``
    - ``QuantumBornMachine``
    - ``PureQuantumStateAutoencoder``
    - ``PureQuantumMemoryStack``
    - ``QuantumBoltzmannMachine``
    - ``QuantumDiffusionModel``
    - ``QuantumCircuitSequential``

    Optimizers (all pure NumPy, zero PyTorch dependency):
    - ``"adam_quantum"``: Bias-corrected Adam with optional cosine schedule & grad clipping.
    - ``"qng"``: Quantum Natural Gradient with Fubini-Study metric tensor / diagonal Fisher preconditioning.
    - ``"rotosolve"``: Exact analytical coordinate-wise sinusoidal minimization (Ostaszewski et al. 2021).
    - ``"spsa"``: Simultaneous Perturbation Stochastic Approximation with Spall gain decay.
    """

    def __init__(
        self,
        model: Any,
        *,
        optimizer: str = "adam_quantum",
        lr: float = 0.05,
        loss_fn: Any = None,
        seed: int = 0,
        diff_method: str = "auto",
        grad_clip: float | None = 5.0,
        cosine_decay: bool = True,
        qng_reg: float = 1e-2,
        spsa_c: float = 0.1,
    ) -> None:
        opt = str(optimizer).strip().lower()
        if opt not in ("adam_quantum", "qng", "rotosolve", "spsa"):
            raise ValueError(
                f"optimizer must be 'adam_quantum', 'qng', 'rotosolve', or 'spsa', got {optimizer!r}"
            )
        if float(lr) <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")

        self.model: Any = model
        self.optimizer: str = opt
        self.lr: float = float(lr)
        self.loss_fn: Any = loss_fn
        self.seed: int = int(seed)
        self.diff_method: str = str(diff_method).strip().lower()
        self.grad_clip: float | None = None if grad_clip is None else float(grad_clip)
        self.cosine_decay: bool = bool(cosine_decay)
        self.qng_reg: float = float(qng_reg)
        self.spsa_c: float = float(spsa_c)

        self._rng = np.random.default_rng(self.seed)
        self._adam_m: np.ndarray | None = None
        self._adam_v: np.ndarray | None = None
        self._step_idx: int = 0

        self.loss_history: list[float] = []
        self.metric_history: list[float] = []
        self.grad_norm_history: list[float] = []
        self.total_qpu_shots: int = 0

    def _reset_state(self) -> None:
        self._adam_m = None
        self._adam_v = None
        self._step_idx = 0
        self.loss_history = []
        self.metric_history = []
        self.grad_norm_history = []
        self.total_qpu_shots = 0

    def _model_device(self) -> Any:
        return getattr(self.model, "device", None)

    def _record_device_shots_delta(self, before_shots: int) -> None:
        dev = self._model_device()
        after = _count_device_shots(dev)
        if after > before_shots:
            self.total_qpu_shots += after - before_shots
        elif dev is not None and getattr(dev, "shots", None) is not None and after == before_shots:
            # Shot-based simulator device without receipts (e.g. finite-shot StatevectorDevice)
            self.total_qpu_shots += int(getattr(dev, "shots", 0) or 0)

    # ------------------------------------------------------------------
    # Model-specific exact objective & gradient adapters
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_qcnn_data(data: Any) -> tuple[list[Any], np.ndarray]:
        if isinstance(data, tuple) and len(data) == 2:
            xs, ys = data
            x_list = list(xs)
            y_arr = np.asarray(ys, dtype=np.float64).reshape(-1)
        else:
            pairs = list(data)
            x_list = [p[0] for p in pairs]
            y_arr = np.asarray([p[1] for p in pairs], dtype=np.float64).reshape(-1)
        if len(x_list) != y_arr.size or len(x_list) == 0:
            raise ValueError("Invalid QCNN dataset: expected non-empty (inputs, labels) or [(x, y), ...]")
        return x_list, y_arr

    def _eval_loss_metric_grad(
        self,
        theta: np.ndarray,
        data: Any,
        *,
        need_grad: bool = True,
    ) -> tuple[float, float, np.ndarray | None]:
        m = self.model
        before = _count_device_shots(self._model_device())

        # 1. NativeQCNN
        if isinstance(m, NativeQCNN):
            xs, ys = self._unpack_qcnn_data(data)
            # Map binary labels {0, 1} -> Z targets {+1, -1} (or keep {-1, +1} if negative present)
            is_pm = bool(np.any(ys < 0.0))
            z_targets = ys if is_pm else (1.0 - 2.0 * ys)
            y_bin = np.where(z_targets < 0.0, 1, 0)

            grad_method = "adjoint" if self.diff_method in ("auto", "adjoint") else self.diff_method
            use_bce = self.loss_fn == "bce"

            preds_z = np.zeros(len(xs), dtype=np.float64)
            grad = np.zeros_like(theta) if need_grad else None
            total_loss = 0.0
            inv_n = 1.0 / float(len(xs))

            for i, (x_i, zt, yb) in enumerate(zip(xs, z_targets, y_bin)):
                # Fast fused forward+adjoint when using analytic statevector on pure states
                if need_grad and grad_method == "adjoint" and getattr(m.device, "shots", None) is None:
                    init_sv = m._extract_pure_init_state(x_i)
                    if init_sv is not None:
                        z_val, dz = m._fast_statevector_forward_and_grad(init_sv, theta)
                    else:
                        z_val = m.forward(x_i, theta)
                        dz = m.gradient(x_i, theta, method="adjoint")
                else:
                    z_val = m.forward(x_i, theta)
                    dz = m.gradient(x_i, theta, method=grad_method) if need_grad else None

                preds_z[i] = z_val
                if use_bce:
                    p1 = float(np.clip(0.5 * (1.0 - z_val), 1e-7, 1.0 - 1e-7))
                    total_loss += -inv_n * (yb * math.log(p1) + (1.0 - yb) * math.log(1.0 - p1))
                    if need_grad and grad is not None and dz is not None:
                        # d BCE / d z = (d BCE / d p1) * (-0.5) = (-yb/p1 + (1-yb)/(1-p1)) * (-0.5)
                        d_bce_dz = 0.5 * (yb / p1 - (1.0 - yb) / (1.0 - p1))
                        grad += inv_n * d_bce_dz * dz
                else:
                    diff = z_val - float(zt)
                    total_loss += inv_n * (diff * diff)
                    if need_grad and grad is not None and dz is not None:
                        grad += (2.0 * inv_n * diff) * dz

            pred_bin = np.where(preds_z < 0.0, 1, 0)
            acc = float(np.mean(pred_bin == y_bin))
            self._record_device_shots_delta(before)
            return float(total_loss), acc, grad

        # 2. DissipativeQNN
        if isinstance(m, DissipativeQNN):
            loss = m.fidelity_loss(data, theta)
            metric = float(1.0 - loss)
            grad = m.fidelity_gradient(data, theta, method="adjoint") if need_grad else None
            self._record_device_shots_delta(before)
            return loss, metric, grad

        # 3. QuantumBornMachine
        if isinstance(m, QuantumBornMachine):
            q = np.asarray(data, dtype=np.float64).reshape(-1)
            mmd = self.loss_fn if isinstance(self.loss_fn, MMDLoss) else MMDLoss()
            p = m.probabilities(theta)
            loss = float(mmd(p, q))
            tvd = 0.5 * float(np.sum(np.abs(p - q)))
            metric = float(np.clip(1.0 - tvd, 0.0, 1.0))
            grad = m.mmd_gradient(theta, q, mmd) if need_grad else None
            self._record_device_shots_delta(before)
            return loss, metric, grad

        # 4. PureQuantumStateAutoencoder
        if isinstance(m, PureQuantumStateAutoencoder):
            states = [data] if isinstance(data, (QuantumStateTensor, np.ndarray)) else list(data)
            if need_grad:
                loss, grad = m.loss_and_gradient(states, theta)
            else:
                fids = [m.trash_fidelity(s, theta) for s in states]
                loss = float(np.clip(1.0 - float(np.mean(fids)), 0.0, 1.0))
                grad = None
            metric = float(1.0 - loss)
            self._record_device_shots_delta(before)
            return loss, metric, grad

        # 5. PureQuantumMemoryStack
        if isinstance(m, PureQuantumMemoryStack):
            samples = list(data)
            if not samples:
                raise ValueError("PureQuantumMemoryStack data must be non-empty")
            inv_n = 1.0 / float(len(samples))
            total_loss = 0.0
            grad = np.zeros_like(theta) if need_grad else None
            correct = 0
            abs_err = 0.0
            binary_mode = True

            for item in samples:
                if len(item) == 3:
                    seq, probe, target_val = item
                    tgt_f = float(target_val)
                    if tgt_f not in (0.0, 1.0):
                        binary_mode = False
                    if need_grad:
                        ov, dov = m.bell_overlap_and_gradient(seq, probe, theta)
                    else:
                        ov = m.bell_overlap_readout(seq, probe, theta)
                        dov = None
                    diff = ov - tgt_f
                    total_loss += inv_n * (diff * diff)
                    abs_err += inv_n * abs(diff)
                    if (ov >= 0.5) == (tgt_f >= 0.5):
                        correct += 1
                    if need_grad and grad is not None and dov is not None:
                        grad += (2.0 * inv_n * diff) * dov
                elif len(item) == 2:
                    seq, target_state = item
                    binary_mode = False
                    if need_grad:
                        ov, dov = m.bell_overlap_and_gradient(seq, target_state, theta)
                    else:
                        ov = m.bell_overlap_readout(seq, target_state, theta)
                        dov = None
                    total_loss += inv_n * (1.0 - ov)
                    abs_err += inv_n * (1.0 - ov)
                    if need_grad and grad is not None and dov is not None:
                        grad += (-inv_n) * dov
                else:
                    raise ValueError(
                        "PureQuantumMemoryStack data items must be (seq, probe, target_overlap) or (seq, target_state)"
                    )

            metric = (float(correct) / float(len(samples))) if binary_mode else float(np.clip(1.0 - abs_err, 0.0, 1.0))
            self._record_device_shots_delta(before)
            return float(total_loss), metric, grad

        # 6. QuantumBoltzmannMachine
        if isinstance(m, QuantumBoltzmannMachine):
            if isinstance(data, QuantumStateTensor) or (isinstance(data, np.ndarray) and data.ndim == 2):
                tgt_st = coerce_state_tensor(data, num_qubits=m.n_qubits)
                loss = m.relative_entropy_loss(tgt_st, theta)
                metric = float(m.gibbs_state(theta).fidelity(tgt_st))
                grad = m.relative_entropy_gradient(tgt_st, theta) if need_grad else None
            else:
                q = np.asarray(data, dtype=np.float64).reshape(-1)
                loss = m.kl_loss(q, theta)
                p = m.probabilities(theta)
                metric = float(np.clip(1.0 - 0.5 * float(np.sum(np.abs(p - q))), 0.0, 1.0))
                grad = m.kl_gradient(q, theta) if need_grad else None
            self._record_device_shots_delta(before)
            return float(loss), metric, grad

        # 7. QuantumDiffusionModel
        if isinstance(m, QuantumDiffusionModel):
            lf = self.loss_fn if isinstance(self.loss_fn, (PureStateFidelityLoss, BuresDistanceLoss)) else PureStateFidelityLoss()
            if need_grad:
                loss, grad = m.loss_and_gradient(data, theta, loss_fn=lf)
            else:
                targets = (
                    [coerce_state_tensor(data, num_qubits=m.n_qubits)]
                    if isinstance(data, (QuantumStateTensor, np.ndarray))
                    else [coerce_state_tensor(t, num_qubits=m.n_qubits) for t in data]
                )
                losses = [float(lf(m.reverse_denoise(m.forward_diffuse(t)[-1], theta)[-1], t)) for t in targets]
                loss = float(np.mean(losses))
                grad = None
            targets = (
                [coerce_state_tensor(data, num_qubits=m.n_qubits)]
                if isinstance(data, (QuantumStateTensor, np.ndarray))
                else [coerce_state_tensor(t, num_qubits=m.n_qubits) for t in data]
            )
            fids = [m.reverse_denoise(m.forward_diffuse(t)[-1], theta)[-1].fidelity(t) for t in targets]
            metric = float(np.mean(fids))
            self._record_device_shots_delta(before)
            return float(loss), metric, grad

        # 8. Generic QuantumCircuitSequential
        if isinstance(m, QuantumCircuitSequential):
            xs, ys = self._unpack_qcnn_data(data)

            def _seq_loss(p_vec: np.ndarray) -> float:
                preds = np.array([float(np.asarray(m.forward(x, p_vec)).reshape(-1)[0]) for x in xs], dtype=np.float64)
                return float(np.mean((preds - ys) ** 2))

            loss = _seq_loss(theta)
            metric = float(max(0.0, 1.0 - loss))
            if not need_grad:
                self._record_device_shots_delta(before)
                return loss, metric, None
            eps = 1e-6
            grad = np.zeros_like(theta)
            for k in range(theta.size):
                tp = theta.copy()
                tm = theta.copy()
                tp[k] += eps
                tm[k] -= eps
                grad[k] = (_seq_loss(tp) - _seq_loss(tm)) / (2.0 * eps)
            self._record_device_shots_delta(before)
            return loss, metric, grad

        raise TypeError(f"NativeQuantumTrainer does not support model type {type(m).__name__}")

    def _compute_metric_tensor(self, theta: np.ndarray, data: Any, grad: np.ndarray) -> np.ndarray:
        """Compute exact Fubini-Study metric tensor when tape matches theta, else regularized diagonal Fisher."""
        n = theta.size
        m = self.model
        tape: CircuitTape | None = None
        dev = self._model_device()

        if isinstance(m, QuantumBornMachine):
            tape = m.build_tape(theta, apply_dag_fuse=False)
        elif isinstance(m, PureQuantumStateAutoencoder):
            tape = m.encoder_tape(theta, apply_dag_fuse=False)
        elif isinstance(m, NativeQCNN) and not m.share_weights:
            xs, _ = self._unpack_qcnn_data(data)
            tape = m.build_tape(xs[0], theta, apply_dag_fuse=False)

        if tape is not None and dev is not None and len(tape.trainable_params) == n:
            try:
                g_mat = qng_metric_tensor(tape, dev, approx="block-diag", reg=self.qng_reg)
                if g_mat.shape == (n, n):
                    return g_mat
            except Exception:
                pass

        # Positive-definite diagonal Fisher fallback for shared-weight / CPTP / Gibbs models
        diag = np.maximum(grad * grad, 0.0) + self.qng_reg
        return np.diag(diag)

    def _clip_grad(self, grad: np.ndarray) -> np.ndarray:
        if self.grad_clip is None:
            return grad
        norm = float(np.linalg.norm(grad))
        if norm > self.grad_clip and norm > 1e-15:
            return grad * (self.grad_clip / norm)
        return grad

    def step(
        self,
        params: Sequence[float] | np.ndarray,
        data: Any,
        *,
        total_steps: int = 50,
    ) -> tuple[np.ndarray, float, float, float]:
        """Perform one pure-NumPy optimization step and return ``(new_params, loss, metric, grad_norm)``."""
        theta = np.asarray(params, dtype=np.float64).reshape(-1).copy()
        n = theta.size
        self._step_idx += 1
        t = self._step_idx

        if self.cosine_decay and total_steps > 1:
            cur_lr = self.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(t - 1, total_steps) / float(total_steps))))
        else:
            cur_lr = self.lr

        if self.optimizer == "adam_quantum":
            loss, metric, grad = self._eval_loss_metric_grad(theta, data, need_grad=True)
            assert grad is not None
            gnorm = float(np.linalg.norm(grad))
            g_use = self._clip_grad(grad)
            if self._adam_m is None or self._adam_m.size != n:
                self._adam_m = np.zeros(n, dtype=np.float64)
                self._adam_v = np.zeros(n, dtype=np.float64)
            assert self._adam_v is not None
            b1, b2, eps = 0.9, 0.999, 1e-8
            self._adam_m = b1 * self._adam_m + (1.0 - b1) * g_use
            self._adam_v = b2 * self._adam_v + (1.0 - b2) * (g_use * g_use)
            m_hat = self._adam_m / (1.0 - b1**t)
            v_hat = self._adam_v / (1.0 - b2**t)
            new_theta = theta - cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        elif self.optimizer == "qng":
            loss, metric, grad = self._eval_loss_metric_grad(theta, data, need_grad=True)
            assert grad is not None
            gnorm = float(np.linalg.norm(grad))
            g_use = self._clip_grad(grad)
            metric_t = self._compute_metric_tensor(theta, data, g_use)
            try:
                nat_grad = np.linalg.solve(metric_t, g_use)
            except np.linalg.LinAlgError:
                nat_grad, _, _, _ = np.linalg.lstsq(metric_t, g_use, rcond=None)
            nat_grad = self._clip_grad(nat_grad)
            new_theta = theta - cur_lr * nat_grad

        elif self.optimizer == "rotosolve":
            half_pi = 0.5 * math.pi
            loss, metric, _ = self._eval_loss_metric_grad(theta, data, need_grad=False)
            cur = theta.copy()
            m0 = loss
            step_delta_sq = 0.0
            for k in range(n):
                tp = cur.copy()
                tm = cur.copy()
                tp[k] += half_pi
                tm[k] -= half_pi
                m_plus, _, _ = self._eval_loss_metric_grad(tp, data, need_grad=False)
                m_minus, _, _ = self._eval_loss_metric_grad(tm, data, need_grad=False)
                u = 2.0 * m0 - m_plus - m_minus
                v = m_plus - m_minus
                amp = math.hypot(0.5 * u, 0.5 * v)
                if amp > 1e-14:
                    delta_opt = -half_pi - math.atan2(u, v)
                    cand = cur.copy()
                    cand[k] = _wrap_angle(cur[k] + delta_opt)
                    new_m0, new_metric, _ = self._eval_loss_metric_grad(cand, data, need_grad=False)
                    if new_m0 <= m0 + 1e-12:
                        step_delta_sq += (cand[k] - cur[k]) ** 2
                        cur = cand
                        m0 = new_m0
                        metric = new_metric
            new_theta = cur
            loss = m0
            gnorm = math.sqrt(step_delta_sq)

        else:
            # SPSA with Spall gain decay
            big_a = 10.0
            ak = self.lr * ((big_a + 1.0) / (float(t) + big_a)) ** 0.602
            ck = self.spsa_c / (float(t) ** 0.101)
            delta = self._rng.choice([-1.0, 1.0], size=n).astype(np.float64)
            f_plus, m_plus, _ = self._eval_loss_metric_grad(theta + ck * delta, data, need_grad=False)
            f_minus, m_minus, _ = self._eval_loss_metric_grad(theta - ck * delta, data, need_grad=False)
            loss = 0.5 * (f_plus + f_minus)
            metric = 0.5 * (m_plus + m_minus)
            grad_est = ((f_plus - f_minus) / (2.0 * ck)) / delta
            gnorm = float(np.linalg.norm(grad_est))
            g_use = self._clip_grad(grad_est)
            new_theta = theta - ak * g_use

        self.loss_history.append(float(loss))
        self.metric_history.append(float(metric))
        self.grad_norm_history.append(float(gnorm))
        return new_theta, float(loss), float(metric), float(gnorm)

    def fit(
        self,
        data: Any,
        *,
        steps: int = 50,
        params: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run full pure-NumPy optimization loop and return best parameters plus complete telemetry."""
        n_steps = int(steps)
        if n_steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        self._reset_state()

        if params is None:
            theta = self.model.init_params(seed=self.seed)
        else:
            theta = np.asarray(params, dtype=np.float64).reshape(-1).copy()

        best_theta = theta.copy()
        best_loss = float("inf")
        best_metric = 0.0

        for _ in range(n_steps):
            cand_theta, loss, metric, _gnorm = self.step(theta, data, total_steps=n_steps)
            if loss < best_loss:
                best_loss = loss
                best_metric = metric
                best_theta = theta.copy()
            theta = cand_theta

        # Final evaluation at end of training
        final_loss, final_metric, _ = self._eval_loss_metric_grad(theta, data, need_grad=False)
        if final_loss < best_loss:
            best_loss = final_loss
            best_metric = final_metric
            best_theta = theta.copy()

        return {
            "params": best_theta,
            "final_params": theta,
            "best_loss": float(best_loss),
            "best_metric": float(best_metric),
            "final_loss": float(final_loss),
            "final_metric": float(final_metric),
            "loss_history": list(self.loss_history),
            "metric_history": list(self.metric_history),
            "grad_norm_history": list(self.grad_norm_history),
            "total_qpu_shots": int(self.total_qpu_shots),
        }


__all__ = [
    "LowShotPreflightReport",
    "NativeQuantumTrainer",
    "preflight_low_shot_audit",
]
