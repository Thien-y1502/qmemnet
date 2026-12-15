"""PennyLane-compatible TorchLayer wrapping any @qmemnet.qnode into a PyTorch nn.Module."""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn

from ..qnode import QNode


def _resolve_diff_method_for_device(diff_method: str, dev: Any) -> str:
    dm = str(diff_method).strip().lower()
    if dm == "auto":
        return "auto"
    is_analytic_sv = getattr(dev, "supports_adjoint", False) and getattr(dev, "shots", None) is None
    if dm in ("backprop", "adjoint") and not is_analytic_sv:
        return "parameter-shift"
    return dm


class TorchLayer(nn.Module):
    """Drop-in PennyLane-compatible PyTorch ``nn.Module`` wrapping any ``@qmemnet.qnode``.

    Supports arbitrary leading batch dimensions ``(..., D)``, custom weight initializers,
    seamless ``state_dict()`` serialization, exact PyTorch autograd through both inputs and
    trainable quantum weights, and ``.set_device(new_device)`` for Sim-to-QPU deployment.
    """

    def __init__(
        self,
        qnode: QNode,
        weight_shapes: Mapping[str, tuple[int, ...] | int],
        *,
        init_method: Callable[[torch.Tensor], Any] | Mapping[str, Any] | None = None,
        input_arg: str = "inputs",
    ) -> None:
        super().__init__()
        if not isinstance(qnode, QNode):
            raise TypeError(f"TorchLayer expects a QMemNet QNode, got {type(qnode).__name__}")
        self.input_arg: str = str(input_arg)
        self._orig_diff_method: str = qnode.diff_method
        self._input_is_present: bool = False

        sig = inspect.signature(qnode.func)
        param_names = list(sig.parameters.keys())
        self._param_names: tuple[str, ...] = tuple(param_names)
        if self.input_arg in param_names:
            self._input_is_present = True
        elif not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            raise ValueError(
                f"input_arg={self.input_arg!r} not found in QNode signature {param_names}"
            )

        # Ensure torch interface is enabled on internal QNode wrapper
        self.qnode: QNode = QNode(
            qnode.func,
            qnode.device,
            interface="torch",
            diff_method=qnode.diff_method,
            transforms=qnode.transforms,
            cache=qnode.cache,
            max_cuts=qnode.max_cuts,
        )
        self.qdevice: Any = qnode.device

        self.weight_shapes: dict[str, tuple[int, ...]] = {}
        self.qnode_weights: dict[str, nn.Parameter] = {}

        for name, raw_shape in weight_shapes.items():
            if isinstance(raw_shape, int):
                shape = (int(raw_shape),)
            else:
                shape = tuple(int(s) for s in raw_shape)
            if name not in param_names and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                raise ValueError(f"Weight {name!r} not found in QNode signature {param_names}")
            self.weight_shapes[name] = shape

            tensor = torch.empty(shape, dtype=torch.float32)
            if init_method is None:
                nn.init.uniform_(tensor, 0.0, 2.0 * math.pi)
            elif callable(init_method):
                ret = init_method(tensor)
                if isinstance(ret, torch.Tensor):
                    tensor = ret.to(dtype=torch.float32).reshape(shape)
            elif isinstance(init_method, Mapping):
                spec = init_method.get(name)
                if spec is None:
                    nn.init.uniform_(tensor, 0.0, 2.0 * math.pi)
                elif callable(spec):
                    ret = spec(tensor)
                    if isinstance(ret, torch.Tensor):
                        tensor = ret.to(dtype=torch.float32).reshape(shape)
                elif isinstance(spec, torch.Tensor):
                    tensor = spec.detach().clone().to(dtype=torch.float32).reshape(shape)
                else:
                    tensor = torch.as_tensor(spec, dtype=torch.float32).reshape(shape)
            else:
                raise TypeError(f"Unsupported init_method type: {type(init_method).__name__}")

            param = nn.Parameter(tensor)
            self.register_parameter(name, param)
            self.qnode_weights[name] = param

    def set_device(self, new_device: Any) -> TorchLayer:
        """Swap the underlying quantum execution device while preserving all trainable weights."""
        self.qdevice = new_device
        eff_dm = _resolve_diff_method_for_device(self._orig_diff_method, new_device)
        self.qnode = QNode(
            self.qnode.func,
            new_device,
            interface="torch",
            diff_method=eff_dm,
            transforms=self.qnode.transforms,
            cache=self.qnode.cache,
            max_cuts=self.qnode.max_cuts,
        )
        return self

    def _eval_single(self, x_single: torch.Tensor) -> torch.Tensor:
        kwargs: dict[str, Any] = {self.input_arg: x_single}
        for name in self.weight_shapes:
            kwargs[name] = getattr(self, name)
        out = self.qnode(**kwargs)
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out, dtype=x_single.dtype, device=x_single.device)
        elif out.is_floating_point() and x_single.is_floating_point() and out.dtype != x_single.dtype:
            out = out.to(dtype=x_single.dtype)
        return out

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor):
            inputs = torch.as_tensor(inputs, dtype=torch.float32)

        if inputs.ndim <= 1:
            return self._eval_single(inputs)

        lead_shape = tuple(inputs.shape[:-1])
        feat_dim = int(inputs.shape[-1])
        flat_x = inputs.reshape(-1, feat_dim)
        outputs = [self._eval_single(flat_x[i]) for i in range(flat_x.shape[0])]
        stacked = torch.stack(outputs, dim=0)
        tail_shape = tuple(stacked.shape[1:])
        return stacked.reshape(lead_shape + tail_shape)


__all__ = [
    "TorchLayer",
]
