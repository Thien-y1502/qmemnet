"""QMemNet v2.0 Quantum Differentiation Engines: Adjoint, PyTorch Backprop, Parameter-Shift, Cut-Packed, SPSA & QNG Metric Tensor."""

from .adjoint import adjoint_diff, op_param_derivative_matrices
try:
    from .backprop import (
        backprop_diff,
        install_torch_backprop_hook,
        torch_apply_1q_batch,
        torch_apply_2q_batch,
        torch_expval_z_batch,
        torch_init_batch_state,
        torch_ising_xx_mat,
        torch_ising_yy_mat,
        torch_ising_zz_mat,
        torch_phaseshift_mat,
        torch_rot_mat,
        torch_rx_mat,
        torch_ry_mat,
        torch_rz_mat,
        torch_statevector_execute,
        torch_u3_mat,
    )
    _HAS_TORCH_BACKPROP = True
except ImportError:  # pragma: no cover
    _HAS_TORCH_BACKPROP = False

    def _missing_torch(*_args: object, **_kwargs: object) -> object:
        raise ImportError(
            "PyTorch backprop differentiation requires torch. Install via: pip install \"qmemnet[torch]\""
        )

    backprop_diff = _missing_torch  # type: ignore[assignment]
    install_torch_backprop_hook = _missing_torch  # type: ignore[assignment]
    torch_statevector_execute = _missing_torch  # type: ignore[assignment]
from .metric_tensor import qng_metric_tensor
from .parameter_shift import (
    cut_packed_parameter_shift,
    execute_tapes_cut_packed,
    parameter_shift_diff,
    shift_rules_for_op,
)
from .spsa import spsa_diff

__all__ = [
    "adjoint_diff",
    "backprop_diff",
    "cut_packed_parameter_shift",
    "execute_tapes_cut_packed",
    "install_torch_backprop_hook",
    "op_param_derivative_matrices",
    "parameter_shift_diff",
    "qng_metric_tensor",
    "shift_rules_for_op",
    "spsa_diff",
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
