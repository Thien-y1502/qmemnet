"""Two-stage Sim-to-QPU hybrid trainer (AdamW pretraining -> QPU BatchedSPSA + Optical readout refresh)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from ..backends.base import device as create_device
from .optimizers import (
    BatchedSPSAOptimizer,
    PyTorchOptimizerBridge,
    collect_model_quantum_devices,
    count_device_shots,
)


def swap_model_device(model: nn.Module, new_device: Any) -> int:
    """Recursively invoke ``.set_device(new_device)`` on every quantum submodule of ``model``."""
    swapped = 0
    for mod in model.modules():
        fn = getattr(mod, "set_device", None)
        if callable(fn):
            fn(new_device)
            swapped += 1
    return swapped


@dataclass
class SimToQPUResult:
    """Structured telemetry returned by ``SimToQPUTrainer.fit``."""

    sim_history: list[dict[str, Any]]
    qpu_history: list[dict[str, Any]]
    best_sim_val_loss: float
    final_qpu_loss: float
    total_qpu_shots: int
    optical_refreshed: bool
    optical_fit_info: dict[str, Any] | None = None


class SimToQPUTrainer:
    """Two-stage hybrid Quantum Deep Learning trainer bridging exact/noisy simulation to QPU fine-tuning.

    - **Stage 1 (Simulation Pretraining)**: Fast PyTorch ``AdamW`` + ``CosineAnnealingLR`` + grad clipping
      on ``sim_device`` (``default.statevector`` or noisy ``default.mixed``) with validation tracking
      and best-checkpoint restore.
    - **Stage 2 (QPU Fine-Tuning)**: Swaps quantum layers seamlessly onto ``qpu_device`` (``ojanvu.replay`` /
      ``ojanvu.planck2`` / ``qiskit.backend``), executes gradient-free ``BatchedSPSAOptimizer`` fine-tuning
      plus optional closed-form ``OpticalLinearReadout.fit_optical(...)`` refresh, and logs per-step loss,
      validation metric, and cumulative QPU shots.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        sim_device: Any = None,
        qpu_device: Any = None,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        lr: float = 1e-2,
        qpu_lr: float = 0.05,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        spsa_c: float = 0.1,
        seed: int = 2026,
    ) -> None:
        self.model: nn.Module = model
        self.sim_device: Any = sim_device
        self.qpu_device: Any = qpu_device
        self.loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
            nn.MSELoss() if loss_fn is None else loss_fn
        )
        self.lr: float = float(lr)
        self.qpu_lr: float = float(qpu_lr)
        self.weight_decay: float = float(weight_decay)
        self.max_grad_norm: float = float(max_grad_norm)
        self.spsa_c: float = float(spsa_c)
        self.seed: int = int(seed)
        self.best_sim_state_dict: dict[str, torch.Tensor] | None = None
        self.sim_history: list[dict[str, Any]] = []
        self.qpu_history: list[dict[str, Any]] = []

    def _eval_loss_and_metric(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        metric_fn: Callable[[torch.Tensor, torch.Tensor], float] | None,
    ) -> tuple[float, float]:
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X)
            loss_t = self.loss_fn(preds, y)
            loss_val = float(loss_t.detach().cpu().item())
            if metric_fn is not None:
                metric_val = float(metric_fn(preds, y))
            else:
                metric_val = -loss_val
        return loss_val, metric_val

    def _refresh_optical_readouts(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        optical_backend: Any | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Locate any ``OpticalLinearReadout`` head, capture hidden features ``H``, and run ``fit_optical``."""
        readouts = [m for m in self.model.modules() if hasattr(m, "fit_optical") and callable(m.fit_optical)]
        if not readouts:
            return False, None

        head = readouts[-1]
        captured: list[torch.Tensor] = []

        def _pre_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            if inp:
                captured.append(inp[0].detach())

        handle = head.register_forward_pre_hook(_pre_hook)
        try:
            self.model.eval()
            with torch.no_grad():
                _ = self.model(X_train)
        finally:
            handle.remove()

        if not captured:
            return False, None

        h_feat = captured[0].reshape(-1, captured[0].shape[-1]).cpu().numpy().astype(np.float64)
        y_np = y_train.detach().cpu().numpy().astype(np.float64)
        if y_np.ndim == 1 and head.out_features > 1:
            # Convert integer class labels to one-hot regression targets for optical ridge readout
            eye = np.eye(int(head.out_features), dtype=np.float64)
            y_np = eye[y_np.astype(np.int64)]
        elif y_np.ndim == 1:
            y_np = y_np.reshape(-1, 1)

        eff_backend = optical_backend
        if eff_backend is None and self.qpu_device is not None:
            eff_backend = getattr(self.qpu_device, "backend", None)

        info = head.fit_optical(h_feat, y_np, backend=eff_backend)
        return True, info

    def fit(
        self,
        X_train: torch.Tensor | np.ndarray,
        y_train: torch.Tensor | np.ndarray,
        *,
        X_val: torch.Tensor | np.ndarray | None = None,
        y_val: torch.Tensor | np.ndarray | None = None,
        sim_epochs: int = 20,
        qpu_steps: int = 5,
        batch_size: int | None = None,
        metric_fn: Callable[[torch.Tensor, torch.Tensor], float] | None = None,
        refresh_optical_readout: bool = True,
        optical_backend: Any | None = None,
    ) -> SimToQPUResult:
        """Execute Stage 1 (Sim pretraining) followed by Stage 2 (QPU BatchedSPSA + optical refresh)."""
        ref_param = next(self.model.parameters(), None)
        p_dtype = ref_param.dtype if (ref_param is not None and ref_param.is_floating_point()) else torch.float32
        p_dev = ref_param.device if ref_param is not None else None

        x_tr = torch.as_tensor(X_train, dtype=p_dtype, device=p_dev)
        y_tr_raw = torch.as_tensor(y_train, device=p_dev)
        y_tr = y_tr_raw.to(dtype=p_dtype) if y_tr_raw.is_floating_point() else y_tr_raw

        if X_val is not None and y_val is not None:
            x_va = torch.as_tensor(X_val, dtype=p_dtype, device=p_dev)
            y_va_raw = torch.as_tensor(y_val, device=p_dev)
            y_va = y_va_raw.to(dtype=p_dtype) if y_va_raw.is_floating_point() else y_va_raw
        else:
            x_va, y_va = x_tr, y_tr

        # ---------------- Stage 1: Simulation Pretraining ----------------
        if self.sim_device is not None:
            swap_model_device(self.model, self.sim_device)
        elif not collect_model_quantum_devices(self.model):
            # Leave purely classical models untouched
            pass

        self.sim_history = []
        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())

        n_train = int(x_tr.shape[0])
        bsz = n_train if batch_size is None else max(1, min(int(batch_size), n_train))
        bridge = PyTorchOptimizerBridge(
            self.model,
            lr=self.lr,
            weight_decay=self.weight_decay,
            t_max=max(1, int(sim_epochs)),
            max_grad_norm=self.max_grad_norm,
        )

        for epoch in range(int(sim_epochs)):
            self.model.train()
            epoch_losses: list[float] = []
            for start in range(0, n_train, bsz):
                xb = x_tr[start : start + bsz]
                yb = y_tr[start : start + bsz]
                preds = self.model(xb)
                loss = self.loss_fn(preds, yb)
                step_info = bridge.step(loss, clip=True, step_scheduler=False)
                if step_info["loss"] is not None:
                    epoch_losses.append(float(step_info["loss"]))
            bridge.scheduler.step()

            val_loss, val_metric = self._eval_loss_and_metric(x_va, y_va, metric_fn)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())

            self.sim_history.append(
                {
                    "stage": "sim",
                    "epoch": epoch + 1,
                    "train_loss": float(np.mean(epoch_losses)) if epoch_losses else val_loss,
                    "val_loss": val_loss,
                    "val_metric": val_metric,
                    "lr": bridge.current_lr,
                    "cumulative_shots": 0,
                }
            )

        self.best_sim_state_dict = best_state
        self.model.load_state_dict(best_state)

        # ---------------- Stage 2: QPU Fine-Tuning ----------------
        self.qpu_history = []
        qpu_dev = self.qpu_device
        if qpu_dev is None and int(qpu_steps) > 0:
            qpu_dev = create_device("ojanvu.replay", wires=4, shots=128, seed=self.seed)

        optical_refreshed = False
        optical_info: dict[str, Any] | None = None
        total_qpu_shots = 0
        final_qpu_loss = best_val_loss

        if qpu_dev is not None and int(qpu_steps) > 0:
            swap_model_device(self.model, qpu_dev)
            base_shots = count_device_shots([qpu_dev])
            spsa = BatchedSPSAOptimizer(
                lr=self.qpu_lr,
                c=self.spsa_c,
                seed=self.seed,
                blocking=False,
            )
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]

            def _qpu_train_loss() -> torch.Tensor:
                self.model.eval()
                return self.loss_fn(self.model(x_tr), y_tr)

            for step_idx in range(int(qpu_steps)):
                est_loss = spsa.step_torch(_qpu_train_loss, trainable_params)
                val_loss, val_metric = self._eval_loss_and_metric(x_va, y_va, metric_fn)
                cum_shots = max(0, count_device_shots([qpu_dev]) - base_shots)
                final_qpu_loss = val_loss
                total_qpu_shots = cum_shots
                self.qpu_history.append(
                    {
                        "stage": "qpu",
                        "step": step_idx + 1,
                        "train_loss": float(est_loss),
                        "val_loss": val_loss,
                        "val_metric": val_metric,
                        "cumulative_shots": cum_shots,
                    }
                )

            if refresh_optical_readout:
                optical_refreshed, optical_info = self._refresh_optical_readouts(
                    x_tr,
                    y_tr,
                    optical_backend=optical_backend,
                )
                if optical_refreshed:
                    val_loss, _ = self._eval_loss_and_metric(x_va, y_va, metric_fn)
                    final_qpu_loss = val_loss
                    if optical_info and "total_billed_shots" in optical_info:
                        total_qpu_shots += int(optical_info["total_billed_shots"])
        elif refresh_optical_readout:
            optical_refreshed, optical_info = self._refresh_optical_readouts(
                x_tr,
                y_tr,
                optical_backend=optical_backend,
            )

        return SimToQPUResult(
            sim_history=list(self.sim_history),
            qpu_history=list(self.qpu_history),
            best_sim_val_loss=best_val_loss,
            final_qpu_loss=final_qpu_loss,
            total_qpu_shots=total_qpu_shots,
            optical_refreshed=optical_refreshed,
            optical_fit_info=optical_info,
        )


__all__ = [
    "SimToQPUResult",
    "SimToQPUTrainer",
    "swap_model_device",
]
