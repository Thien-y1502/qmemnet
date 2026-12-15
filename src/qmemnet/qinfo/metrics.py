"""Publication-grade Quantum Information, Entanglement, Expressibility & Barren-Plateau Diagnostics."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from ..backends.statevector import StatevectorDevice
from ..core.state import num_qubits_from_dim
from ..measurements import MeasurementProcess, expval
from ..ops import PauliZ, pause_recording
from ..qnode import CircuitTape, QNode


def _normalize_state_input(state: np.ndarray | Sequence[complex]) -> tuple[np.ndarray, bool]:
    """Validate and coerce input into either a normalized 1D statevector or 2D density matrix.

    Returns ``(array, is_pure_vector)``.
    """
    arr = np.asarray(state, dtype=np.complex128)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Quantum state contains non-finite values")
    if arr.ndim == 1:
        if arr.size < 2:
            raise ValueError(f"Statevector must have dimension >= 2, got {arr.size}")
        norm = float(np.linalg.norm(arr))
        if norm < 1e-15:
            raise ValueError("Statevector has zero norm")
        return arr / norm, True
    if arr.ndim == 2:
        if arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
            raise ValueError(f"Density matrix must be square with dimension >= 2, got shape {arr.shape}")
        if not np.allclose(arr, arr.conj().T, atol=1e-7, rtol=1e-7):
            raise ValueError("Density matrix must be Hermitian")
        tr = float(np.real(np.trace(arr)))
        if not math.isclose(tr, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Density matrix must have unit trace, got {tr}")
        sym = 0.5 * (arr + arr.conj().T)
        min_eig = float(np.linalg.eigvalsh(sym).min())
        if min_eig < -1e-7:
            raise ValueError(f"Density matrix is not positive semidefinite (min_eig={min_eig})")
        return sym, False
    raise ValueError(f"Quantum state must be a 1D statevector or 2D density matrix, got ndim={arr.ndim}")


def _to_density(state: np.ndarray | Sequence[complex]) -> np.ndarray:
    arr, is_vec = _normalize_state_input(state)
    if is_vec:
        return np.outer(arr, arr.conj())
    return arr


def state_fidelity(
    state_a: np.ndarray | Sequence[complex],
    state_b: np.ndarray | Sequence[complex],
) -> float:
    """Exact Uhlmann-Jozsa fidelity ``F(rho, sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2``.

    Accepts statevectors or density matrices in any combination:
    - Pure-pure: exact ``|<psi | phi>|^2``.
    - Pure-mixed: exact ``<psi | sigma | psi>``.
    - Mixed-mixed: exact Uhlmann fidelity via Hermitian eigendecomposition.
    """
    a, a_vec = _normalize_state_input(state_a)
    b, b_vec = _normalize_state_input(state_b)
    dim_a = a.size if a_vec else a.shape[0]
    dim_b = b.size if b_vec else b.shape[0]
    if dim_a != dim_b:
        raise ValueError(f"State dimension mismatch: {dim_a} vs {dim_b}")

    if a_vec and b_vec:
        fid = float(abs(np.vdot(a, b)) ** 2)
        return float(np.clip(fid, 0.0, 1.0))
    if a_vec and not b_vec:
        fid = float(np.real(np.vdot(a, b @ a)))
        return float(np.clip(fid, 0.0, 1.0))
    if not a_vec and b_vec:
        fid = float(np.real(np.vdot(b, a @ b)))
        return float(np.clip(fid, 0.0, 1.0))

    # General mixed-mixed Uhlmann fidelity
    eig_a, vec_a = np.linalg.eigh(a)
    sqrt_eig_a = np.sqrt(np.clip(eig_a, 0.0, None))
    sqrt_a = (vec_a * sqrt_eig_a[None, :]) @ vec_a.conj().T
    inner = sqrt_a @ b @ sqrt_a
    inner = 0.5 * (inner + inner.conj().T)
    eig_inner = np.clip(np.linalg.eigvalsh(inner), 0.0, None)
    fid = float(np.sum(np.sqrt(eig_inner)) ** 2)
    return float(np.clip(fid, 0.0, 1.0))


def trace_distance(
    rho: np.ndarray | Sequence[complex],
    sigma: np.ndarray | Sequence[complex],
) -> float:
    """Exact trace distance ``D(rho, sigma) = 0.5 * ||rho - sigma||_1`` in ``[0, 1]``."""
    a, a_vec = _normalize_state_input(rho)
    b, b_vec = _normalize_state_input(sigma)
    dim_a = a.size if a_vec else a.shape[0]
    dim_b = b.size if b_vec else b.shape[0]
    if dim_a != dim_b:
        raise ValueError(f"State dimension mismatch: {dim_a} vs {dim_b}")

    # Fast exact formula for two pure states: D(|psi>, |phi>) = sqrt(1 - |<psi|phi>|^2)
    if a_vec and b_vec:
        fid = float(np.clip(abs(np.vdot(a, b)) ** 2, 0.0, 1.0))
        return float(math.sqrt(max(0.0, 1.0 - fid)))

    rho_dm = np.outer(a, a.conj()) if a_vec else a
    sig_dm = np.outer(b, b.conj()) if b_vec else b
    diff = rho_dm - sig_dm
    diff = 0.5 * (diff + diff.conj().T)
    eigs = np.linalg.eigvalsh(diff)
    dist = 0.5 * float(np.sum(np.abs(eigs)))
    return float(np.clip(dist, 0.0, 1.0))


def von_neumann_entropy(
    rho: np.ndarray | Sequence[complex],
    base: float = 2.0,
) -> float:
    """Exact von Neumann entropy ``S(rho) = -Tr(rho log_base(rho))``."""
    b = float(base)
    if not math.isfinite(b) or b <= 0.0 or math.isclose(b, 1.0, abs_tol=1e-12):
        raise ValueError(f"Logarithm base must be finite, > 0, and != 1, got {base}")
    arr, is_vec = _normalize_state_input(rho)
    if is_vec:
        return 0.0
    eigs = np.clip(np.real(np.linalg.eigvalsh(arr)), 0.0, None)
    pos = eigs[eigs > 1e-15]
    if pos.size == 0:
        return 0.0
    ent = float(-np.sum(pos * np.log(pos))) / math.log(b)
    return max(0.0, ent)


def purity(rho: np.ndarray | Sequence[complex]) -> float:
    """Exact quantum state purity ``Tr(rho^2)`` in ``[1/d, 1]``."""
    arr, is_vec = _normalize_state_input(rho)
    if is_vec:
        return 1.0
    val = float(np.real(np.sum(arr * arr.conj())))
    return float(np.clip(val, 0.0, 1.0))


def meyer_wallach_entanglement(state: np.ndarray | Sequence[complex]) -> float:
    """Exact Meyer-Wallach global multi-partite entanglement ``Q(|psi>) = (2/n) sum_k (1 - Tr(rho_k^2))``.

    Returns ``0.0`` on separable product states (e.g. ``|000>``) and ``1.0`` on maximally
    entangled Bell / GHZ states (e.g. ``(|000> + |111>)/sqrt(2)``).
    """
    arr, is_vec = _normalize_state_input(state)
    dim = arr.size if is_vec else arr.shape[0]
    n = num_qubits_from_dim(dim)
    if n == 1:
        return 0.0

    purity_sum = 0.0
    if is_vec:
        tensor = arr.reshape((2,) * n)
        for k in range(n):
            mat = np.moveaxis(tensor, k, 0).reshape(2, -1)
            rho_k = mat @ mat.conj().T
            purity_sum += float(np.real(np.sum(rho_k * rho_k.conj())))
    else:
        tensor_dm = arr.reshape((2,) * (2 * n))
        for k in range(n):
            # Trace out all wires != k
            cur = tensor_dm
            cur_n = n
            for q in range(n - 1, -1, -1):
                if q != k:
                    cur = np.trace(cur, axis1=q, axis2=q + cur_n)
                    cur_n -= 1
            rho_k = np.asarray(cur, dtype=np.complex128).reshape(2, 2)
            purity_sum += float(np.real(np.sum(rho_k * rho_k.conj())))

    q_val = (2.0 / float(n)) * (float(n) - purity_sum)
    return float(np.clip(q_val, 0.0, 1.0))


def _eval_circuit_statevector(
    circuit_fn: Callable[..., Any],
    params: np.ndarray,
    n_qubits: int,
    dev: StatevectorDevice,
) -> np.ndarray:
    """Evaluate ``circuit_fn(params)`` into a normalized 2^n statevector."""
    if isinstance(circuit_fn, QNode):
        tape = circuit_fn.construct_tape(params)
        sv, _ = dev.statevector_and_tape(tape)
        return sv

    tape = CircuitTape(num_wires=n_qubits, name="qinfo_expr")
    with tape:
        ret = circuit_fn(params)

    if len(tape.operations) > 0:
        sv, _ = dev.statevector_and_tape(tape)
        return sv

    if isinstance(ret, np.ndarray):
        vec, is_vec = _normalize_state_input(ret)
        if is_vec and vec.size == (1 << n_qubits):
            return vec
    if isinstance(ret, (list, tuple)) and len(ret) == (1 << n_qubits):
        vec, is_vec = _normalize_state_input(ret)
        if is_vec:
            return vec
    # Empty circuit (identity): returns |0...0>
    sv, _ = dev.statevector_and_tape(tape)
    return sv


def expressibility_kl(
    circuit_fn: Callable[..., Any],
    n_qubits: int,
    n_params: int | tuple[int, ...],
    n_samples: int = 200,
    n_bins: int = 30,
    seed: int = 0,
) -> dict[str, Any]:
    """Sim et al. (Adv. Quantum Technol. 2019) PQC Expressibility via KL divergence to Haar.

    Samples ``n_samples`` independent parameter pairs ``(theta, phi) ~ Uniform([0, 2pi])``
    and computes exact ``D_KL(P_PQC(F) || P_Haar(F))`` against the analytically integrated
    Haar fidelity distribution ``p_Haar(F) = (N - 1) (1 - F)^{N - 2}``, ``N = 2^{n_qubits}``.
    """
    nq = int(n_qubits)
    if nq < 1 or nq > 16:
        raise ValueError(f"n_qubits must lie in [1, 16], got {n_qubits}")
    ns = int(n_samples)
    nb = int(n_bins)
    if ns < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")
    if nb < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    param_shape: tuple[int, ...] = (int(n_params),) if isinstance(n_params, (int, np.integer)) else tuple(int(s) for s in n_params)
    if any(s < 1 for s in param_shape):
        raise ValueError(f"Invalid n_params shape: {param_shape}")

    rng = np.random.default_rng(int(seed))
    dev = StatevectorDevice(wires=nq, shots=None, seed=int(seed))

    fidelities = np.zeros(ns, dtype=np.float64)
    for i in range(ns):
        theta = rng.uniform(0.0, 2.0 * math.pi, size=param_shape)
        phi = rng.uniform(0.0, 2.0 * math.pi, size=param_shape)
        psi_a = _eval_circuit_statevector(circuit_fn, theta, nq, dev)
        psi_b = _eval_circuit_statevector(circuit_fn, phi, nq, dev)
        fidelities[i] = float(np.clip(abs(np.vdot(psi_a, psi_b)) ** 2, 0.0, 1.0))

    bin_edges = np.linspace(0.0, 1.0, nb + 1, dtype=np.float64)
    counts, _ = np.histogram(fidelities, bins=bin_edges)
    p_pqc = counts.astype(np.float64) / float(ns)

    # Exact analytically integrated Haar bin probabilities: int_{a}^{b} (N-1)(1-F)^{N-2} dF = (1-a)^{N-1} - (1-b)^{N-1}
    dim = 1 << nq
    p_haar = np.power(1.0 - bin_edges[:-1], dim - 1) - np.power(1.0 - bin_edges[1:], dim - 1)
    p_haar = np.clip(p_haar, 0.0, 1.0)
    haar_sum = float(np.sum(p_haar))
    if haar_sum > 0.0:
        p_haar /= haar_sum

    # KL divergence D_KL(P_PQC || P_Haar) with numerical floor for extreme tail bins
    eps = 1e-15
    nz = p_pqc > 0.0
    kl = float(np.sum(p_pqc[nz] * np.log(p_pqc[nz] / np.maximum(p_haar[nz], eps))))
    kl = max(0.0, kl)

    return {
        "kl_divergence": kl,
        "mean_fidelity": float(np.mean(fidelities)),
        "haar_mean_fidelity": 1.0 / float(dim),
        "fidelities": fidelities,
        "pqc_hist": p_pqc,
        "haar_hist": p_haar,
        "bin_edges": bin_edges,
        "n_qubits": nq,
        "n_samples": ns,
        "n_bins": nb,
    }


def _eval_scalar_expval(
    circuit_fn: Callable[..., Any],
    params: np.ndarray,
    n_qubits: int,
    dev: StatevectorDevice,
) -> float:
    """Evaluate scalar expectation value ``<O>(params)`` for barren-plateau gradient sampling."""
    tape = CircuitTape(num_wires=n_qubits, name="bp_probe")
    with tape:
        try:
            ret = circuit_fn(params, n_qubits)
        except TypeError:
            ret = circuit_fn(params, list(range(n_qubits)))

    if isinstance(ret, MeasurementProcess):
        tape.measurements = [ret]
        tape._single_return = True  # type: ignore[attr-defined]
        val = dev.execute(tape)
        return float(np.asarray(val, dtype=np.float64).reshape(-1)[0])

    if isinstance(ret, (list, tuple)) and ret and all(isinstance(m, MeasurementProcess) for m in ret):
        tape.measurements = [ret[0]]
        tape._single_return = True  # type: ignore[attr-defined]
        val = dev.execute(tape)
        return float(np.asarray(val, dtype=np.float64).reshape(-1)[0])

    if len(tape.operations) > 0:
        with pause_recording():
            tape.measurements = [expval(PauliZ(0, record=False))]
        tape._single_return = True  # type: ignore[attr-defined]
        return float(dev.execute(tape))

    return float(ret)


def barren_plateau_variance(
    circuit_fn: Callable[..., Any],
    n_qubits_list: Sequence[int],
    param_shape_fn: Callable[[int], int | tuple[int, ...]],
    n_samples: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Empirical barren-plateau diagnostic measuring ``Var_theta[d/d(theta_0) <O>]`` vs qubit count ``n``.

    Fits the exponential decay rate ``alpha`` in ``Var(n) ~ 2^{-alpha * n}`` via ordinary
    least squares on ``log2(Var(n))`` vs ``n``.
    """
    q_list = [int(n) for n in n_qubits_list]
    if not q_list or any(n < 1 or n > 16 for n in q_list):
        raise ValueError(f"n_qubits_list must contain valid qubit counts in [1, 16], got {q_list}")
    ns = int(n_samples)
    if ns < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")

    rng = np.random.default_rng(int(seed))
    eps = 1e-6
    variances: list[float] = []
    mean_grads: list[float] = []
    log2_vars: list[float] = []

    for n in q_list:
        raw_shape = param_shape_fn(n)
        shape: tuple[int, ...] = (int(raw_shape),) if isinstance(raw_shape, (int, np.integer)) else tuple(int(s) for s in raw_shape)
        if any(s < 1 for s in shape):
            raise ValueError(f"param_shape_fn({n}) returned invalid shape {shape}")

        dev = StatevectorDevice(wires=n, shots=None, seed=int(seed) + n)
        grads = np.zeros(ns, dtype=np.float64)
        for i in range(ns):
            theta = rng.uniform(0.0, 2.0 * math.pi, size=shape)
            p_plus = theta.copy()
            p_minus = theta.copy()
            p_plus.reshape(-1)[0] += eps
            p_minus.reshape(-1)[0] -= eps
            f_plus = _eval_scalar_expval(circuit_fn, p_plus, n, dev)
            f_minus = _eval_scalar_expval(circuit_fn, p_minus, n, dev)
            grads[i] = (f_plus - f_minus) / (2.0 * eps)

        var_n = float(np.var(grads, ddof=1))
        variances.append(var_n)
        mean_grads.append(float(np.mean(grads)))
        log2_vars.append(float(math.log2(var_n)) if var_n > 1e-30 else float("-inf"))

    # Log-linear regression: log2(Var(n)) = intercept - alpha * n
    valid_idx = [i for i, v in enumerate(variances) if v > 1e-30]
    if len(valid_idx) >= 2:
        xs = np.array([float(q_list[i]) for i in valid_idx], dtype=np.float64)
        ys = np.array([math.log2(variances[i]) for i in valid_idx], dtype=np.float64)
        x_mean = float(np.mean(xs))
        y_mean = float(np.mean(ys))
        denom = float(np.sum((xs - x_mean) ** 2))
        slope = float(np.sum((xs - x_mean) * (ys - y_mean)) / denom) if denom > 1e-15 else 0.0
        alpha = -slope
        intercept = y_mean - slope * x_mean
    else:
        alpha = 0.0
        intercept = log2_vars[valid_idx[0]] if valid_idx else 0.0

    return {
        "n_qubits": q_list,
        "variances": variances,
        "mean_gradients": mean_grads,
        "log2_variances": log2_vars,
        "decay_slope_alpha": float(alpha),
        "intercept": float(intercept),
        "is_barren_plateau_indicated": bool(alpha > 0.3),
        "n_samples": ns,
    }


__all__ = [
    "barren_plateau_variance",
    "expressibility_kl",
    "meyer_wallach_entanglement",
    "purity",
    "state_fidelity",
    "trace_distance",
    "von_neumann_entropy",
]
