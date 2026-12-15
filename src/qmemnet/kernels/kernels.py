"""Quantum kernel engines: Fidelity, Projected Quantum Kernel (PQK), and 336Q Stabilizer Kernel."""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Sequence

import numpy as np

from ..backends.base import QuantumDevice, device as create_device
from ..backends.clifford import CliffordTableauDevice
from ..backends.mixed import MixedStateDevice
from ..backends.ojanvu_device import OjanvuDevice
from ..backends.statevector import StatevectorDevice
from ..circuits.compiler import CutAnalysis, count_effective_zz_cuts
from ..measurements import MeasurementProcess, PauliWord, bell_overlap, expval, probs
from ..ops import CNOT, CZ, Hadamard, IsingZZ, PauliX, PauliY, PauliZ, RX, RY, RZ, S, pause_recording
from ..qnode import CircuitTape


def _as_2d_float(X: np.ndarray | Sequence[Sequence[float]] | Sequence[float]) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D feature array, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Feature array must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature array contains non-finite values")
    return arr


def _invoke_feature_map(
    feature_map: Callable[..., Any],
    x: np.ndarray,
    wires: Sequence[int],
) -> None:
    sig = inspect.signature(feature_map)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(params) >= 2:
        feature_map(x, wires)
    else:
        feature_map(x)


def project_psd_gram(K: np.ndarray | Sequence[Sequence[float]], eps: float = 1e-9) -> np.ndarray:
    """Project a symmetric (possibly noisy finite-shot) Gram matrix onto the PSD cone.

    Computes the Frobenius-nearest symmetric positive-semidefinite matrix with minimum
    eigenvalue ``>= eps`` via exact spectral clipping:
    ``K_psd = V diag(max(lambda, eps)) V^T``.
    """
    mat = np.asarray(K, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Gram matrix K must be square 2D, got shape {mat.shape}")
    if mat.shape[0] < 1:
        raise ValueError("Gram matrix K must be non-empty")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Gram matrix K contains non-finite entries")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps}")

    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, eps_val)
    proj = (eigvecs * clipped[None, :]) @ eigvecs.T
    proj = 0.5 * (proj + proj.T)
    # Guard tiny IEEE-754 negative drift when eps == 0
    min_eig = float(np.linalg.eigvalsh(proj).min())
    if min_eig < 0.0:
        proj = proj + (abs(min_eig) + max(eps_val, 1e-15)) * np.eye(proj.shape[0], dtype=np.float64)
    return proj


def _build_target_gram(y: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape == (n, n):
        mat = np.asarray(arr, dtype=np.float64)
        return 0.5 * (mat + mat.T)

    flat = arr.reshape(-1)
    if flat.size != n:
        raise ValueError(f"Target y length {flat.size} does not match Gram size {n}")

    # Detect discrete classification labels vs continuous regression targets
    is_discrete = flat.dtype.kind in ("b", "i", "u", "U", "S", "O")
    if not is_discrete:
        f64 = flat.astype(np.float64)
        uniq = np.unique(f64)
        if uniq.size <= min(20, max(2, n // 2)) and np.allclose(uniq, np.round(uniq), atol=1e-12):
            is_discrete = True

    if is_discrete:
        classes, inv = np.unique(flat, return_inverse=True)
        n_classes = int(classes.size)
        if n_classes < 2:
            return np.ones((n, n), dtype=np.float64)
        # Equiangular simplex target Gram: +1 for same class, -1/(C-1) for different class.
        # Reduces identically to y_pm @ y_pm.T in {-1, +1}^{n x n} when C == 2.
        same = (inv[:, None] == inv[None, :]).astype(np.float64)
        return np.where(same > 0.5, 1.0, -1.0 / float(n_classes - 1))

    f64 = flat.astype(np.float64)
    if not np.all(np.isfinite(f64)):
        raise ValueError("Target y contains non-finite values")
    return np.outer(f64, f64)


def _center_gram(M: np.ndarray) -> np.ndarray:
    row_mean = np.mean(M, axis=1, keepdims=True)
    col_mean = np.mean(M, axis=0, keepdims=True)
    total_mean = float(np.mean(M))
    return M - row_mean - col_mean + total_mean


def kernel_target_alignment(
    K: np.ndarray | Sequence[Sequence[float]],
    y: np.ndarray | Sequence[Any],
    centered: bool = True,
) -> float:
    """Compute exact centered or uncentered Kernel-Target Alignment (KTA) in ``[-1, 1]``.

    ``KTA(K, Y) = <K_c, Y_c>_F / (||K_c||_F ||Y_c||_F)``
    (Cristianini et al., 2001; Cortes, Mohri & Rostamizadeh, 2012).
    """
    k_mat = np.asarray(K, dtype=np.float64)
    if k_mat.ndim != 2 or k_mat.shape[0] != k_mat.shape[1]:
        raise ValueError(f"Gram matrix K must be square 2D, got shape {k_mat.shape}")
    if not np.all(np.isfinite(k_mat)):
        raise ValueError("Gram matrix K contains non-finite values")
    n = int(k_mat.shape[0])
    y_mat = _build_target_gram(np.asarray(y), n)

    if centered:
        k_use = _center_gram(k_mat)
        y_use = _center_gram(y_mat)
    else:
        k_use = k_mat
        y_use = y_mat

    denom = float(np.linalg.norm(k_use, ord="fro") * np.linalg.norm(y_use, ord="fro"))
    if denom < 1e-15:
        return 0.0
    score = float(np.sum(k_use * y_use) / denom)
    return float(np.clip(score, -1.0, 1.0))


def _default_fidelity_feature_map(
    x: np.ndarray,
    wires: Sequence[int],
    *,
    max_zz_pairs: int | None = None,
) -> None:
    """Default cut-efficient ZZ-fused angle-encoding feature map for FidelityKernel."""
    w = tuple(int(q) for q in wires)
    n = len(w)
    vec = np.asarray(x, dtype=np.float64).reshape(-1)
    d = vec.size

    # Fold arbitrary input dimension cleanly across all wires via RY + RZ rotations
    n_blocks = max(1, int(math.ceil(d / float(n))))
    angles_y = np.zeros(n, dtype=np.float64)
    angles_z = np.zeros(n, dtype=np.float64)
    for idx in range(d):
        q = idx % n
        blk = idx // n
        scale = 1.0 / math.sqrt(float(n_blocks))
        if blk % 2 == 0:
            angles_y[q] += scale * float(vec[idx])
        else:
            angles_z[q] += scale * float(vec[idx])
    if n_blocks == 1:
        # Use quadratic / cross phase on RZ when single block
        for q in range(n):
            angles_z[q] = 0.5 * angles_y[q] * angles_y[(q + 1) % n]

    for q in range(n):
        Hadamard(w[q])
        RY(float(angles_y[q]), w[q])
        RZ(float(angles_z[q]), w[q])

    # Nearest-neighbor ZZ entanglement (fuses into 1 cut per pair on Planck 2)
    n_pairs = n - 1 if max_zz_pairs is None else min(n - 1, max(0, int(max_zz_pairs)))
    for q in range(n_pairs):
        IsingZZ(float(angles_y[q] * angles_y[q + 1]), [w[q], w[q + 1]])


class FidelityKernel:
    """Quantum state-fidelity kernel ``K(x, x') = |<psi(x) | psi(x')>|^2``.

    - On analytic statevector devices (``shots=None``): prepares ``N`` statevectors in ``O(N)``
      circuit evaluations and computes the exact overlap matrix ``|Psi_X Psi_Y^dagger|^2``.
    - On finite-shot or hardware devices (e.g. ``ojanvu.planck2`` / ``ojanvu.replay``) with
      ``use_bell_overlap=True``: compiles 1-cut-per-pair Destructive-Bell SWAP overlap circuits
      on ``2 * n_qubits`` wires and dispatches via ``device.batch_execute`` (enabling automatic
      Planck 2 spatial multiplexing).
    - With ``use_bell_overlap=False``: compiles compute-uncompute ``U(x')^dagger U(x) |0>``
      and estimates ``P(0...0)``.
    """

    def __init__(
        self,
        feature_map: Callable[..., Any] | None = None,
        n_qubits: int = 4,
        device: QuantumDevice | None = None,
        shots: int | None = None,
        use_bell_overlap: bool = True,
        seed: int = 0,
    ) -> None:
        nq = int(n_qubits)
        if nq < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        self.feature_map = feature_map
        self.n_qubits: int = nq
        self.device: QuantumDevice | None = device
        self.shots: int | None = None if shots is None else int(shots)
        self.use_bell_overlap: bool = bool(use_bell_overlap)
        self.seed: int = int(seed)
        self.last_circuit_evals: int = 0
        self.last_billed_shots: int = 0
        self.last_execution_mode: str = "EXACT_STATEVECTOR"

    def _effective_shots(self) -> int | None:
        if self.shots is not None:
            return self.shots
        if self.device is not None:
            return self.device.shots
        return None

    def _resolve_default_zz_budget(self, dev: QuantumDevice | None) -> int | None:
        if dev is not None and hasattr(dev, "max_cuts"):
            max_c = int(getattr(dev, "max_cuts", 5))
            if self.use_bell_overlap:
                # Two copies + n_qubits Bell CXs consume n_qubits cuts; split remaining across 2 copies
                return max(0, (max_c - self.n_qubits) // 2)
            return max(0, max_c // 2)
        return None

    def _apply_map(self, x: np.ndarray, wires: Sequence[int], dev: QuantumDevice | None) -> None:
        if self.feature_map is not None:
            _invoke_feature_map(self.feature_map, x, wires)
        else:
            _default_fidelity_feature_map(x, wires, max_zz_pairs=self._resolve_default_zz_budget(dev))

    def _build_state_tape(self, x: np.ndarray, dev: QuantumDevice | None) -> CircuitTape:
        tape = CircuitTape(num_wires=self.n_qubits, name="fidelity_feature_map")
        with tape:
            self._apply_map(x, tuple(range(self.n_qubits)), dev)
        return tape

    def _build_bell_pair_tape(
        self,
        x_a: np.ndarray,
        x_b: np.ndarray,
        dev: QuantumDevice | None,
    ) -> CircuitTape:
        n = self.n_qubits
        wires_a = tuple(range(n))
        wires_b = tuple(range(n, 2 * n))
        tape = CircuitTape(num_wires=2 * n, name="fidelity_bell_overlap")
        with tape:
            self._apply_map(x_a, wires_a, dev)
            self._apply_map(x_b, wires_b, dev)
        tape.measurements = [bell_overlap(wires_a, wires_b)]
        tape._single_return = True  # type: ignore[attr-defined]
        return tape

    def _build_compute_uncompute_tape(
        self,
        x_a: np.ndarray,
        x_b: np.ndarray,
        dev: QuantumDevice | None,
    ) -> CircuitTape:
        n = self.n_qubits
        wires = tuple(range(n))
        tape_a = self._build_state_tape(x_a, dev)
        tape_b = self._build_state_tape(x_b, dev)
        with pause_recording():
            inv_b = [op.adjoint() for op in reversed(tape_b.operations)]
        combined = CircuitTape(
            ops=list(tape_a.operations) + inv_b,
            measurements=[probs(wires)],
            num_wires=n,
            name="fidelity_compute_uncompute",
        )
        combined._single_return = True  # type: ignore[attr-defined]
        return combined

    def _can_use_exact_statevector(self) -> bool:
        if self._effective_shots() is not None:
            return False
        if self.device is None:
            return True
        return isinstance(self.device, StatevectorDevice) and self.device.shots is None

    def _statevectors(self, X: np.ndarray, dev: StatevectorDevice) -> np.ndarray:
        n_samples = X.shape[0]
        states = np.zeros((n_samples, 1 << self.n_qubits), dtype=np.complex128)
        for i in range(n_samples):
            tape = self._build_state_tape(X[i], dev)
            sv, _ = dev.statevector_and_tape(tape)
            states[i] = sv
        return states

    def evaluate(self, x: np.ndarray | Sequence[float], y: np.ndarray | Sequence[float]) -> float:
        """Evaluate scalar fidelity kernel ``K(x, y)`` for one pair of feature vectors."""
        mat = self.compute_matrix(np.asarray(x, dtype=np.float64).reshape(1, -1), np.asarray(y, dtype=np.float64).reshape(1, -1))
        return float(mat[0, 0])

    def compute_matrix(
        self,
        X: np.ndarray | Sequence[Sequence[float]],
        Y: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        """Compute exact or hardware/finite-shot Gram matrix ``K[i, j] = |<psi(X_i) | psi(Y_j)>|^2``."""
        X_arr = _as_2d_float(X)
        symmetric = Y is None
        Y_arr = X_arr if symmetric else _as_2d_float(Y)
        n_x, n_y = X_arr.shape[0], Y_arr.shape[0]

        if self._can_use_exact_statevector():
            sv_dev = (
                self.device
                if isinstance(self.device, StatevectorDevice)
                else StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
            )
            psi_x = self._statevectors(X_arr, sv_dev)
            psi_y = psi_x if symmetric else self._statevectors(Y_arr, sv_dev)
            overlaps = psi_x @ psi_y.conj().T
            gram = np.abs(overlaps) ** 2
            gram = np.clip(np.real(gram), 0.0, 1.0)
            if symmetric:
                gram = 0.5 * (gram + gram.T)
                np.fill_diagonal(gram, 1.0)
            self.last_circuit_evals = n_x if symmetric else (n_x + n_y)
            self.last_billed_shots = 0
            self.last_execution_mode = "EXACT_STATEVECTOR"
            return gram

        eff_shots = self._effective_shots() or 256
        req_wires = 2 * self.n_qubits if self.use_bell_overlap else self.n_qubits
        if self.device is not None:
            exec_dev = self.device
            if exec_dev.wires < req_wires:
                raise ValueError(
                    f"Device {exec_dev.name!r} has {exec_dev.wires} wires, but FidelityKernel("
                    f"n_qubits={self.n_qubits}, use_bell_overlap={self.use_bell_overlap}) requires {req_wires} wires."
                )
        else:
            exec_dev = StatevectorDevice(wires=req_wires, shots=eff_shots, seed=self.seed)

        # Build tapes for unique pairs (upper triangle when symmetric)
        pairs: list[tuple[int, int]] = []
        tapes: list[CircuitTape] = []
        for i in range(n_x):
            j_start = i + 1 if symmetric else 0
            for j in range(j_start, n_y):
                pairs.append((i, j))
                if self.use_bell_overlap:
                    tapes.append(self._build_bell_pair_tape(X_arr[i], Y_arr[j], exec_dev))
                else:
                    tapes.append(self._build_compute_uncompute_tape(X_arr[i], Y_arr[j], exec_dev))

        gram = np.eye(n_x, dtype=np.float64) if symmetric else np.zeros((n_x, n_y), dtype=np.float64)
        if tapes:
            prev_shots = exec_dev.shots
            if self.shots is not None:
                exec_dev.shots = eff_shots
            try:
                raw_results = exec_dev.batch_execute(tapes)
            finally:
                exec_dev.shots = prev_shots

            for (i, j), val in zip(pairs, raw_results):
                if self.use_bell_overlap:
                    k_val = float(np.clip(float(val), 0.0, 1.0))
                else:
                    p_vec = np.asarray(val, dtype=np.float64).reshape(-1)
                    k_val = float(np.clip(p_vec[0], 0.0, 1.0))
                gram[i, j] = k_val
                if symmetric:
                    gram[j, i] = k_val

        self.last_circuit_evals = len(tapes)
        if isinstance(exec_dev, OjanvuDevice) and exec_dev.last_receipt:
            self.last_execution_mode = str(exec_dev.last_receipt.get("execution_mode", "HYBRID_CIRCUIT_CUTTING"))
            self.last_billed_shots = len(tapes) * eff_shots
        else:
            self.last_execution_mode = "BELL_OVERLAP_FINITE_SHOT" if self.use_bell_overlap else "COMPUTE_UNCOMPUTE_FINITE_SHOT"
            self.last_billed_shots = len(tapes) * eff_shots
        return gram

    def __call__(
        self,
        X: np.ndarray | Sequence[Sequence[float]],
        Y: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        return self.compute_matrix(X, Y)


class ProjectedQuantumKernel:
    """Huang et al. (Nature Communications 2021) Reduced-Density-Matrix Projected Quantum Kernel.

    Maps each sample ``x`` to its exact 1-qubit reduced density matrices ``{rho_k(x)}_{k=0}^{n-1}``
    (equivalently 1-qubit Bloch vectors ``r_k(x) = (<X_k>, <Y_k>, <Z_k>)``) and evaluates:
    ``K_PQK(x, x') = exp(-gamma * sum_k ||rho_k(x) - rho_k(x')||_F^2)``
    where ``||rho_k(x) - rho_k(x')||_F^2 = 0.5 * ||r_k(x) - r_k(x')||_2^2`` identically.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        gamma: float = 1.0,
        n_layers: int = 1,
        device: QuantumDevice | None = None,
        *,
        feature_map: Callable[..., Any] | None = None,
        seed: int = 0,
    ) -> None:
        nq = int(n_qubits)
        if nq < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        g = float(gamma)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {gamma}")
        nl = int(n_layers)
        if nl < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        self.n_qubits: int = nq
        self.gamma: float = g
        self.n_layers: int = nl
        self.device: QuantumDevice | None = device
        self.feature_map = feature_map
        self.seed: int = int(seed)
        rng = np.random.default_rng(self.seed)
        # Fixed Hamiltonian evolution couplings (Huang et al. 2021 randomized Heisenberg-like entangler)
        self._layer_angles: np.ndarray = rng.uniform(-0.6, 0.6, size=(nl, max(1, nq))).astype(np.float64)
        self._zz_angles: np.ndarray = rng.uniform(0.3, 1.1, size=(nl, max(1, nq - 1))).astype(np.float64)
        self.last_circuit_evals: int = 0
        self.last_billed_shots: int = 0
        self.last_execution_mode: str = "EXACT_STATEVECTOR"

    def _apply_pqk_circuit(self, x: np.ndarray, wires: Sequence[int], dev: QuantumDevice | None) -> None:
        if self.feature_map is not None:
            _invoke_feature_map(self.feature_map, x, wires)
            return

        w = tuple(int(q) for q in wires)
        n = len(w)
        vec = np.asarray(x, dtype=np.float64).reshape(-1)
        d = vec.size
        max_cuts = int(getattr(dev, "max_cuts", 10**6)) if (dev is not None and hasattr(dev, "max_cuts")) else 10**6
        cuts_used = 0

        for l in range(self.n_layers):
            for q in range(n):
                x_q = float(vec[(q + l * n) % d])
                x_q2 = float(vec[(q + l * n + 1) % d])
                RY(x_q + float(self._layer_angles[l, q]), w[q])
                RZ(0.5 * x_q2 + 0.5 * x_q, w[q])
                RX(0.35 * x_q, w[q])
            for q in range(n - 1):
                if cuts_used < max_cuts:
                    IsingZZ(float(self._zz_angles[l, q]), [w[q], w[q + 1]])
                    cuts_used += 1

    def _build_bloch_tape(self, x: np.ndarray, dev: QuantumDevice | None) -> CircuitTape:
        n = self.n_qubits
        tape = CircuitTape(num_wires=n, name="pqk_bloch_readout")
        with tape:
            self._apply_pqk_circuit(x, tuple(range(n)), dev)
        meas: list[MeasurementProcess] = []
        with pause_recording():
            for q in range(n):
                meas.append(expval(PauliX(q, record=False)))
                meas.append(expval(PauliY(q, record=False)))
                meas.append(expval(PauliZ(q, record=False)))
        tape.measurements = meas
        tape._single_return = False  # type: ignore[attr-defined]
        return tape

    def bloch_features(self, X: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Compute exact or hardware-estimated 1-qubit Bloch vectors of shape ``(N, 3 * n_qubits)``."""
        X_arr = _as_2d_float(X)
        n_samples = X_arr.shape[0]
        exec_dev: QuantumDevice = (
            self.device
            if self.device is not None
            else StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
        )
        if exec_dev.wires < self.n_qubits:
            raise ValueError(f"Device has {exec_dev.wires} wires < ProjectedQuantumKernel n_qubits={self.n_qubits}")

        # Fast exact statevector path: 1 statevector -> O(n * 2^n) exact 1-qubit RDMs -> exact Bloch vectors
        if isinstance(exec_dev, StatevectorDevice) and exec_dev.shots is None:
            feats = np.zeros((n_samples, 3 * self.n_qubits), dtype=np.float64)
            n = self.n_qubits
            for i in range(n_samples):
                tape = CircuitTape(num_wires=n, name="pqk_sv")
                with tape:
                    self._apply_pqk_circuit(X_arr[i], tuple(range(n)), exec_dev)
                sv, _ = exec_dev.statevector_and_tape(tape)
                tensor = sv.reshape((2,) * n)
                for q in range(n):
                    mat = np.moveaxis(tensor, q, 0).reshape(2, -1)
                    rho_q = mat @ mat.conj().T
                    # Exact Bloch coordinates: rx = 2 Re(rho_01), ry = -2 Im(rho_01), rz = rho_00 - rho_11
                    feats[i, 3 * q + 0] = float(2.0 * np.real(rho_q[0, 1]))
                    feats[i, 3 * q + 1] = float(-2.0 * np.imag(rho_q[0, 1]))
                    feats[i, 3 * q + 2] = float(np.real(rho_q[0, 0] - rho_q[1, 1]))
            self.last_circuit_evals = n_samples
            self.last_billed_shots = 0
            self.last_execution_mode = "EXACT_STATEVECTOR"
            return feats

        tapes = [self._build_bloch_tape(X_arr[i], exec_dev) for i in range(n_samples)]
        raw = exec_dev.batch_execute(tapes)
        feats = np.asarray(raw, dtype=np.float64).reshape(n_samples, 3 * self.n_qubits)
        self.last_circuit_evals = n_samples * 3  # X, Y, Z measurement bases
        shots_per = int(exec_dev.shots or 0)
        self.last_billed_shots = n_samples * 3 * shots_per
        if isinstance(exec_dev, OjanvuDevice) and exec_dev.last_receipt:
            self.last_execution_mode = str(exec_dev.last_receipt.get("execution_mode", "HYBRID_CIRCUIT_CUTTING"))
        elif isinstance(exec_dev, MixedStateDevice):
            self.last_execution_mode = "MIXED_CHANNEL_SIMULATOR"
        else:
            self.last_execution_mode = "FINITE_SHOT_SIMULATOR"
        return feats

    def reduced_density_matrices(self, x: np.ndarray | Sequence[float]) -> list[np.ndarray]:
        """Return exact 1-qubit reduced density matrices ``[rho_0(x), ..., rho_{n-1}(x)]``."""
        bloch = self.bloch_features(np.asarray(x, dtype=np.float64).reshape(1, -1))[0]
        rdms: list[np.ndarray] = []
        for q in range(self.n_qubits):
            rx, ry, rz = bloch[3 * q], bloch[3 * q + 1], bloch[3 * q + 2]
            rho_q = 0.5 * np.array(
                [[1.0 + rz, rx - 1.0j * ry], [rx + 1.0j * ry, 1.0 - rz]],
                dtype=np.complex128,
            )
            rdms.append(rho_q)
        return rdms

    def compute_matrix(
        self,
        X: np.ndarray | Sequence[Sequence[float]],
        Y: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        """Compute ``K_PQK(x, x') = exp(-gamma * sum_k ||rho_k(x) - rho_k(x')||_F^2)``."""
        bx = self.bloch_features(X)
        symmetric = Y is None
        by = bx if symmetric else self.bloch_features(Y)
        # sum_k ||rho_k(x) - rho_k(x')||_F^2 == 0.5 * ||b(x) - b(x')||_2^2
        diff_sq = (
            np.sum(bx * bx, axis=1, keepdims=True)
            + np.sum(by * by, axis=1, keepdims=True).T
            - 2.0 * (bx @ by.T)
        )
        diff_sq = np.maximum(diff_sq, 0.0)
        frob_sq_sum = 0.5 * diff_sq
        gram = np.exp(-self.gamma * frob_sq_sum)
        if symmetric:
            gram = 0.5 * (gram + gram.T)
            np.fill_diagonal(gram, 1.0)
        return gram

    def __call__(
        self,
        X: np.ndarray | Sequence[Sequence[float]],
        Y: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        return self.compute_matrix(X, Y)


class StabilizerKernel:
    """Wide 16Q-336Q pure-Clifford Stabilizer Feature Kernel (``k_eff = 0``, ``NATIVE_CLIFFORD_MBQC``).

    Maps classical vectors through data-reuploading pure-Clifford hyperplane encodings
    interleaved with ``CNOT`` / ``CZ`` brickwork stabilizer entanglers, then reads out exact
    Pauli stabilizer expectations natively on ``default.clifford`` (Aaronson-Gottesman CHP
    tableau up to 336+ qubits) or ``ojanvu.planck2`` / ``ojanvu.replay`` at zero non-Clifford cuts.
    """

    def __init__(
        self,
        n_qubits: int = 16,
        depth: int = 2,
        gamma: float = 0.5,
        seed: int = 0,
        device: QuantumDevice | None = None,
    ) -> None:
        nq = int(n_qubits)
        if nq < 2:
            raise ValueError(f"StabilizerKernel requires n_qubits >= 2, got {n_qubits}")
        d = int(depth)
        if d < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        g = float(gamma)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {gamma}")

        self.n_qubits: int = nq
        self.depth: int = d
        self.gamma: float = g
        self.seed: int = int(seed)
        self.device: QuantumDevice | None = device

        # Leakage-free optional standardization state (only populated if .fit() is called)
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._proj_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.last_tape: CircuitTape | None = None
        self.last_cut_analysis: CutAnalysis | None = None
        self.last_circuit_evals: int = 0
        self.last_billed_shots: int = 0
        self.last_execution_mode: str = "NATIVE_CLIFFORD_MBQC"

    def fit(self, X: np.ndarray | Sequence[Sequence[float]], y: Any = None) -> StabilizerKernel:
        """Fit per-feature mean and std strictly on training data (zero test leakage)."""
        _ = y
        X_arr = _as_2d_float(X)
        self._mean = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self._scale = np.where(std > 1e-12, std, 1.0)
        return self

    def _normalize_inputs(self, X: np.ndarray) -> np.ndarray:
        if self._mean is not None and self._scale is not None and X.shape[1] == self._mean.size:
            z = (X - self._mean[None, :]) / self._scale[None, :]
            return np.tanh(z / 2.0)
        # Per-sample scale-invariant normalization (zero cross-sample leakage when unfitted)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        unit = X / np.where(norms > 1e-12, norms, 1.0)
        return unit

    def _get_projections(self, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if dim not in self._proj_cache:
            rng = np.random.default_rng(self.seed + 997 * dim + 31 * self.n_qubits)
            # Random Gaussian hyperplanes + mild thresholds for non-collapsing Clifford encoding
            w_bit = rng.normal(0.0, 1.0 / math.sqrt(float(dim)), size=(self.depth, self.n_qubits, dim))
            b_bit = rng.uniform(-0.35, 0.35, size=(self.depth, self.n_qubits))
            w_basis = rng.normal(0.0, 1.0 / math.sqrt(float(dim)), size=(self.depth, self.n_qubits, dim))
            b_basis = rng.uniform(-0.35, 0.35, size=(self.depth, self.n_qubits))
            self._proj_cache[dim] = (w_bit, b_bit, w_basis, b_basis)
        return self._proj_cache[dim]

    def _partition_wires(self) -> tuple[list[int], list[int]]:
        """Split wires into Pairwise-CNOT Parity register A and 1D Cluster-State MBQC register B."""
        n = self.n_qubits
        n_a = (n // 2) - ((n // 2) % 2)  # Largest even integer <= n // 2
        if n_a == 0 and n >= 2:
            n_a = 2 if n == 2 else 0
        wires_a = list(range(n_a))
        wires_b = list(range(n_a, n))
        return wires_a, wires_b

    def _observables(self) -> list[PauliWord]:
        """Exact non-collapsing stabilizer observable bank (<= 5 QWC bases even at 336 qubits!)."""
        wires_a, wires_b = self._partition_wires()
        obs: list[PauliWord] = []

        # Block A (Pairwise CNOT parity register): Z_q and pair Z_{2j} Z_{2j+1} (all 1 QWC Z-basis!)
        for q in wires_a:
            obs.append(PauliWord({q: "Z"}, 1.0))
        for idx in range(0, len(wires_a) - 1, 2):
            u, v = wires_a[idx], wires_a[idx + 1]
            obs.append(PauliWord({u: "Z", v: "Z"}, 1.0))

        # Block B (1D Cluster-State MBQC register): exact local cluster stabilizers
        # K_q^(X) = Z_{q-1} X_q Z_{q+1} and S-rotated partner K_q^(Y) = Z_{q-1} Y_q Z_{q+1}.
        # Even-q and odd-q groups each Qubit-Wise Commute -> only 4 hardware bases for arbitrary n!
        nb = len(wires_b)
        for idx, q in enumerate(wires_b):
            pmap_x: dict[int, str] = {q: "X"}
            pmap_y: dict[int, str] = {q: "Y"}
            if idx > 0:
                pmap_x[wires_b[idx - 1]] = "Z"
                pmap_y[wires_b[idx - 1]] = "Z"
            if idx + 1 < nb:
                pmap_x[wires_b[idx + 1]] = "Z"
                pmap_y[wires_b[idx + 1]] = "Z"
            obs.append(PauliWord(pmap_x, 1.0))
            if self.depth >= 2:
                obs.append(PauliWord(pmap_y, 1.0))

        return obs

    def build_tape(self, x_norm: np.ndarray) -> CircuitTape:
        """Construct a guaranteed pure-Clifford (``k_eff = 0``) CircuitTape for normalized input ``x_norm``."""
        d = int(x_norm.size)
        n = self.n_qubits
        w_bit, b_bit, w_basis, b_basis = self._get_projections(d)
        wires_a, wires_b = self._partition_wires()

        proj_bit0 = w_bit[0] @ x_norm + b_bit[0]
        proj_bas0 = w_basis[0] @ x_norm + b_basis[0]
        proj_bit1 = w_bit[min(1, self.depth - 1)] @ x_norm + b_bit[min(1, self.depth - 1)]

        tape = CircuitTape(num_wires=n, name=f"stabilizer_kernel_{n}q")
        with tape:
            # Block A: Data-encoded Pairwise CNOT Parity Cortex (preserves linear + 2nd-order XOR parities)
            for q in wires_a:
                if proj_bit0[q] > 0.0:
                    PauliX(q)
            for idx in range(0, len(wires_a) - 1, 2):
                CNOT([wires_a[idx], wires_a[idx + 1]])

            # Block B: Genuine 1D Cluster-State MBQC Resource + Data-Dependent Clifford Z/S Encoding
            for q in wires_b:
                Hadamard(q)
            for idx in range(len(wires_b) - 1):
                CZ([wires_b[idx], wires_b[idx + 1]])
            for q in wires_b:
                # Z commutes with CZ and flips the exact cluster stabilizer eigenvalue (+1 <-> -1)
                if proj_bit0[q] > 0.0:
                    PauliZ(q)
                if self.depth >= 2:
                    # S commutes with CZ and rotates K_q^(X) <-> K_q^(Y) cleanly
                    if proj_bas0[q] > 0.0:
                        S(q)
                    if proj_bit1[q] > 0.35:
                        PauliZ(q)

        obs_list = self._observables()
        tape.measurements = [expval(o) for o in obs_list]
        tape._single_return = False  # type: ignore[attr-defined]
        return tape

    def stabilizer_features(self, X: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Evaluate pure-Clifford stabilizer expectation feature matrix of shape ``(N, 5*n - 2)``."""
        X_arr = _as_2d_float(X)
        X_norm = self._normalize_inputs(X_arr)
        n_samples = X_norm.shape[0]
        exec_dev: QuantumDevice = (
            self.device
            if self.device is not None
            else CliffordTableauDevice(wires=self.n_qubits, shots=None, seed=self.seed)
        )
        if exec_dev.wires < self.n_qubits:
            raise ValueError(f"Device has {exec_dev.wires} wires < StabilizerKernel n_qubits={self.n_qubits}")

        tapes = [self.build_tape(X_norm[i]) for i in range(n_samples)]
        self.last_tape = tapes[-1]
        self.last_cut_analysis = count_effective_zz_cuts(tapes[-1].to_circuit_ir())

        results = exec_dev.batch_execute(tapes)
        feats = np.asarray(results, dtype=np.float64)
        if feats.ndim == 1:
            feats = feats.reshape(n_samples, -1)

        self.last_circuit_evals = n_samples
        if isinstance(exec_dev, OjanvuDevice):
            self.last_execution_mode = "NATIVE_CLIFFORD_MBQC"
            self.last_billed_shots = n_samples * 3 * int(exec_dev.shots or 256)
        elif isinstance(exec_dev, CliffordTableauDevice):
            self.last_execution_mode = "NATIVE_CLIFFORD_MBQC"
            self.last_billed_shots = 0 if exec_dev.shots is None else n_samples * int(exec_dev.shots)
        else:
            self.last_execution_mode = "EXACT_CLIFFORD_SIMULATOR"
            self.last_billed_shots = 0 if exec_dev.shots is None else n_samples * int(exec_dev.shots)
        return feats

    def compute_matrix(
        self,
        X: np.ndarray | Sequence[Sequence[float]],
        Y: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        """Compute PSD stabilizer RBF Gram matrix ``exp(-(gamma / M) ||Phi(x) - Phi(x')||_2^2)``."""
        fx = self.stabilizer_features(X)
        symmetric = Y is None
        fy = fx if symmetric else self.stabilizer_features(Y)
        m_dim = max(1, fx.shape[1])
        dist_sq = (
            np.sum(fx * fx, axis=1, keepdims=True)
            + np.sum(fy * fy, axis=1, keepdims=True).T
            - 2.0 * (fx @ fy.T)
        )
        dist_sq = np.maximum(dist_sq, 0.0)
        gram = np.exp(-(self.gamma / float(m_dim)) * dist_sq)
        if symmetric:
            gram = 0.5 * (gram + gram.T)
            np.fill_diagonal(gram, 1.0)
        return gram

    def __call__(
        self,
        X: np.ndarray | Sequence[Sequence[float]],
        Y: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        return self.compute_matrix(X, Y)


__all__ = [
    "FidelityKernel",
    "ProjectedQuantumKernel",
    "StabilizerKernel",
    "kernel_target_alignment",
    "project_psd_gram",
]
