"""Pure-Quantum Generative & Compression Models: QCBM, PureQuantumStateAutoencoder, QBM, and QDM."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..backends.base import QuantumDevice
from ..backends.mixed import _apply_left_matrix_to_density, apply_kraus_to_density
from ..backends.statevector import (
    StatevectorDevice,
    apply_matrix_to_state,
    apply_op_to_state,
)
from ..core.state import StatePrepSpec
from ..measurements import MeasurementProcess, probs as meas_probs
from ..ops import CNOT, IsingXX, IsingZZ, RY, RZ, pause_recording
from ..qnode import CircuitTape
from ..transforms.dag_zz_fuser import dag_zz_fuse
from .containers import queue_input_on_tape, resolve_native_device, tape_unitary_matrix
from .losses import BuresDistanceLoss, MMDLoss, PureStateFidelityLoss, QuantumRelativeEntropyLoss
from .state_tensor import QuantumStateTensor, coerce_state_tensor


# ---------------------------------------------------------------------------
# 1. QuantumBornMachine (QCBM) — Liu & Wang Phys. Rev. A 2018
# ---------------------------------------------------------------------------


class QuantumBornMachine:
    """Pure-quantum Born Machine generating ``p_theta(x) = |<x|psi(theta)>|^2`` (0 classical generator params).

    Supports hardware/replay/Qiskit sampling AND exact analytic Liu-Wang (2018) parameter-shift
    gradients of ``MMDLoss``:
        ``d L_MMD / d theta_j = E_{p+,p}[K] - E_{p-,p}[K] - E_{p+,q}[K] + E_{p-,q}[K]``.
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        n_layers: int = 2,
        ansatz: str = "zz_brickwork",
        device: QuantumDevice | str | None = None,
        apply_dag_fuse: bool = True,
    ) -> None:
        n = int(n_qubits)
        nl = int(n_layers)
        if n < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        if nl < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        mode = str(ansatz).strip().lower()
        if mode not in ("zz_brickwork", "hardware_efficient"):
            raise ValueError(f"ansatz must be 'zz_brickwork' or 'hardware_efficient', got {ansatz!r}")

        self.n_qubits: int = n
        self.n_layers: int = nl
        self.ansatz: str = mode
        self.apply_dag_fuse: bool = bool(apply_dag_fuse)
        self.device: QuantumDevice = resolve_native_device(device, n)

        even_pairs = [(q, q + 1) for q in range(0, n - 1, 2)]
        odd_pairs = [(q, q + 1) for q in range(1, n - 1, 2)]
        self._pairs: tuple[tuple[int, int], ...] = tuple(even_pairs + odd_pairs)

        if self.ansatz == "zz_brickwork":
            per_layer = 2 * n + len(self._pairs)
        else:
            per_layer = 2 * n
        # Final RY layer (trailing RZ is diagonal in Z-basis and leaves Born probs invariant)
        self._num_params: int = self.n_layers * per_layer + n

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return self.n_qubits

    @property
    def out_qubits(self) -> int:
        return self.n_qubits

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.5) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def build_tape(
        self,
        params: Sequence[Any] | np.ndarray,
        *,
        measurement: MeasurementProcess | None = None,
        apply_dag_fuse: bool | None = None,
    ) -> CircuitTape:
        """Build the Born machine ``CircuitTape`` (all single-parameter Pauli rotations)."""
        theta = self._check_params(params)
        n = self.n_qubits
        tape = CircuitTape(num_wires=n, name=f"qcbm_{n}q")
        idx = 0
        with tape:
            for _ in range(self.n_layers):
                for q in range(n):
                    RY(float(theta[idx]), q)
                    RZ(float(theta[idx + 1]), q)
                    idx += 2
                if self.ansatz == "zz_brickwork":
                    for u, v in self._pairs:
                        IsingZZ(float(theta[idx]), [u, v])
                        idx += 1
                else:
                    for u, v in self._pairs:
                        CNOT([u, v])
            for q in range(n):
                RY(float(theta[idx]), q)
                idx += 1

        tape.measurements = [meas_probs(tuple(range(n))) if measurement is None else measurement]
        tape._single_return = True  # type: ignore[attr-defined]
        do_fuse = self.apply_dag_fuse if apply_dag_fuse is None else bool(apply_dag_fuse)
        if do_fuse:
            tape = dag_zz_fuse(tape)
            tape._single_return = True  # type: ignore[attr-defined]
        return tape

    def probabilities(
        self,
        params: Sequence[Any] | np.ndarray,
        *,
        device: QuantumDevice | str | None = None,
    ) -> np.ndarray:
        """Return Born probability distribution ``p_theta(x)`` of length ``2^n``."""
        dev = self.device if device is None else resolve_native_device(device, self.n_qubits)
        tape = self.build_tape(params, measurement=meas_probs(tuple(range(self.n_qubits))))
        p = np.asarray(dev.execute(tape), dtype=np.float64).reshape(-1)
        p = np.clip(p, 0.0, None)
        s = float(p.sum())
        return p / s if s > 0.0 else p

    def sample(
        self,
        params: Sequence[Any] | np.ndarray,
        n_samples: int = 256,
        *,
        seed: int | None = None,
        device: QuantumDevice | str | None = None,
    ) -> np.ndarray:
        """Draw ``n_samples`` binary bitstrings of shape ``(n_samples, n_qubits)`` via Born's rule."""
        ns = int(n_samples)
        if ns < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        dev = self.device if device is None else resolve_native_device(device, self.n_qubits)

        # On shot-based hardware/replay/Qiskit backends, execute native counts/probs directly
        p = self.probabilities(params, device=dev)
        rng = np.random.default_rng(seed)
        draws = rng.choice(p.size, size=ns, p=p)
        n = self.n_qubits
        bits = np.zeros((ns, n), dtype=np.int64)
        for j in range(n):
            bits[:, j] = (draws >> (n - 1 - j)) & 1
        return bits

    def mmd_gradient(
        self,
        params: Sequence[Any] | np.ndarray,
        target_probs: Sequence[float] | np.ndarray,
        loss_fn: MMDLoss | None = None,
        *,
        device: QuantumDevice | str | None = None,
    ) -> np.ndarray:
        """Exact analytic Liu & Wang (Phys. Rev. A 2018) parameter-shift gradient of ``MMDLoss``.

        ``d L_MMD / d theta_j = E_{p+, p}[K] - E_{p-, p}[K] - E_{p+, q}[K] + E_{p-, q}[K]``
        where ``p+ = p(theta + pi/2 e_j)`` and ``p- = p(theta - pi/2 e_j)``.
        """
        theta = self._check_params(params)
        q = np.asarray(target_probs, dtype=np.float64).reshape(-1)
        dim = 1 << self.n_qubits
        if q.size != dim:
            raise ValueError(f"target_probs must have length 2^{self.n_qubits}={dim}, got {q.size}")
        mmd = MMDLoss() if loss_fn is None else loss_fn
        k_mat = mmd.kernel_matrix(dim)
        dev = self.device if device is None else resolve_native_device(device, self.n_qubits)

        # Build base tape + all 2*P shifted tapes and batch execute
        half_pi = 0.5 * math.pi
        all_tapes: list[CircuitTape] = [self.build_tape(theta, apply_dag_fuse=False)]
        for j in range(self._num_params):
            tp = theta.copy()
            tm = theta.copy()
            tp[j] += half_pi
            tm[j] -= half_pi
            all_tapes.append(self.build_tape(tp, apply_dag_fuse=False))
            all_tapes.append(self.build_tape(tm, apply_dag_fuse=False))

        results = dev.batch_execute(all_tapes)
        p_base = np.asarray(results[0], dtype=np.float64).reshape(-1)
        kp = k_mat @ p_base
        kq = k_mat @ q

        grad = np.zeros(self._num_params, dtype=np.float64)
        for j in range(self._num_params):
            p_plus = np.asarray(results[1 + 2 * j], dtype=np.float64).reshape(-1)
            p_minus = np.asarray(results[2 + 2 * j], dtype=np.float64).reshape(-1)
            # Exact Liu-Wang 4-expectation formula: E_{p+,p}[K] - E_{p-,p}[K] - E_{p+,q}[K] + E_{p-,q}[K]
            grad[j] = float(
                np.dot(p_plus, kp)
                - np.dot(p_minus, kp)
                - np.dot(p_plus, kq)
                + np.dot(p_minus, kq)
            )
        return grad


# ---------------------------------------------------------------------------
# 2. PureQuantumStateAutoencoder — Romero-Olson-Aspuru-Guzik QST 2017
# ---------------------------------------------------------------------------


class PureQuantumStateAutoencoder:
    """Exact unitary Quantum State Autoencoder (0 classical parameters).

    - Encoder: ``rho_latent = Tr_trash[ U_theta rho_in U_theta^dag ]``
    - Exact Decoder: ``rho_rec = U_theta^dag (rho_latent (x) |0><0|^{trash}) U_theta``
    - Trash fidelity: ``F_trash(rho) = <0..0| Tr_latent[U_theta rho U_theta^dag] |0..0>``
    - Anomaly score: ``1.0 - trash_fidelity(rho, params)`` in ``[0, 1]``.
    """

    def __init__(
        self,
        in_qubits: int,
        latent_qubits: int,
        *,
        n_layers: int = 2,
        ansatz: str = "zz_brickwork",
        device: QuantumDevice | str | None = None,
        apply_dag_fuse: bool = True,
    ) -> None:
        nin = int(in_qubits)
        nlat = int(latent_qubits)
        nl = int(n_layers)
        if nin < 2 or not (1 <= nlat < nin):
            raise ValueError(f"Require 1 <= latent_qubits < in_qubits, got in={in_qubits}, latent={latent_qubits}")
        if nl < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        mode = str(ansatz).strip().lower()
        if mode not in ("zz_brickwork", "hardware_efficient"):
            raise ValueError(f"ansatz must be 'zz_brickwork' or 'hardware_efficient', got {ansatz!r}")

        self.in_qubits: int = nin
        self.latent_qubits: int = nlat
        self.trash_qubits: int = nin - nlat
        self.latent_wires: tuple[int, ...] = tuple(range(nlat))
        self.trash_wires: tuple[int, ...] = tuple(range(nlat, nin))
        self.n_layers: int = nl
        self.ansatz: str = mode
        self.apply_dag_fuse: bool = bool(apply_dag_fuse)
        self.device: QuantumDevice = resolve_native_device(device, nin)

        # Entangling topology connecting latent & trash wires cleanly
        adj_even = [(q, q + 1) for q in range(0, nin - 1, 2)]
        adj_odd = [(q, q + 1) for q in range(1, nin - 1, 2)]
        cross = [(l, t) for l in self.latent_wires for t in self.trash_wires if (l, t) not in adj_even and (l, t) not in adj_odd]
        self._pairs: tuple[tuple[int, int], ...] = tuple(adj_even + adj_odd + cross)

        per_layer = (2 * nin + len(self._pairs)) if self.ansatz == "zz_brickwork" else (2 * nin)
        self._num_params: int = self.n_layers * per_layer + 2 * nin

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def out_qubits(self) -> int:
        return self.latent_qubits

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def encoder_tape(
        self,
        params: Sequence[Any] | np.ndarray,
        *,
        input_prep: Any = None,
        measurement: MeasurementProcess | None = None,
        apply_dag_fuse: bool | None = None,
    ) -> CircuitTape:
        """Build the encoder unitary ``CircuitTape`` (optionally prepending ``input_prep``)."""
        theta = self._check_params(params)
        n = self.in_qubits
        tape = CircuitTape(num_wires=n, name=f"qae_{n}to{self.latent_qubits}")
        idx = 0
        with tape:
            if input_prep is not None:
                queue_input_on_tape(input_prep, tuple(range(n)))
            for _ in range(self.n_layers):
                for q in range(n):
                    RY(float(theta[idx]), q)
                    RZ(float(theta[idx + 1]), q)
                    idx += 2
                if self.ansatz == "zz_brickwork":
                    for u, v in self._pairs:
                        IsingZZ(float(theta[idx]), [u, v])
                        idx += 1
                else:
                    for u, v in self._pairs:
                        CNOT([u, v])
            for q in range(n):
                RY(float(theta[idx]), q)
                RZ(float(theta[idx + 1]), q)
                idx += 2

        if measurement is None:
            tape.measurements = [meas_probs(self.trash_wires)]
        else:
            tape.measurements = [measurement]
        tape._single_return = True  # type: ignore[attr-defined]
        do_fuse = self.apply_dag_fuse if apply_dag_fuse is None else bool(apply_dag_fuse)
        if do_fuse and not any(op.is_channel for op in tape.operations):
            tape = dag_zz_fuse(tape)
            tape._single_return = True  # type: ignore[attr-defined]
        return tape

    def encoder_unitary(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Exact ``2^n x 2^n`` encoder unitary matrix ``U_theta``."""
        tape = self.encoder_tape(params, apply_dag_fuse=False)
        return tape_unitary_matrix(tape, num_wires=self.in_qubits)

    def encode(
        self,
        rho: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        """Compress ``rho`` onto latent register: ``rho_latent = Tr_trash[U_theta rho U_theta^dag]``."""
        st = coerce_state_tensor(rho, num_qubits=self.in_qubits)
        u_mat = self.encoder_unitary(params)
        evolved = st.evolve_unitary(u_mat)
        return evolved.partial_trace(self.latent_wires)

    def decode(
        self,
        rho_latent: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        """Exact unitary decoder ``rho_rec = U_theta^dag (rho_latent (x) |0><0|^{trash}) U_theta``."""
        lat = coerce_state_tensor(rho_latent, num_qubits=self.latent_qubits)
        trash_zero = QuantumStateTensor.zero_state(self.trash_qubits)
        joint = lat.tensor(trash_zero)
        u_dag = self.encoder_unitary(params).conj().T
        return joint.evolve_unitary(u_dag)

    def reconstruct(
        self,
        rho: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        """Full encode -> trace trash -> fresh |0> trash -> exact unitary decode reconstruction."""
        return self.decode(self.encode(rho, params), params)

    def trash_fidelity(
        self,
        rho: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
        *,
        device: QuantumDevice | str | None = None,
    ) -> float:
        """Probability that trash qubits map cleanly to ``|0...0>`` (executable on hardware/replay/Qiskit via probs!)."""
        dev = self.device if device is None else resolve_native_device(device, self.in_qubits)
        st = coerce_state_tensor(rho, num_qubits=self.in_qubits)

        # Hardware / Qiskit / Replay / finite-shot path executes directly via probs(trash_wires)
        if not (isinstance(dev, StatevectorDevice) and getattr(dev, "shots", None) is None):
            if st.is_pure:
                tape = self.encoder_tape(params, input_prep=st, measurement=meas_probs(self.trash_wires))
                p_trash = np.asarray(dev.execute(tape), dtype=np.float64).reshape(-1)
                return float(np.clip(p_trash[0], 0.0, 1.0))

        # Exact analytic path
        u_mat = self.encoder_unitary(params)
        evolved = st.evolve_unitary(u_mat)
        p_trash = evolved.probabilities(self.trash_wires)
        return float(np.clip(p_trash[0], 0.0, 1.0))

    def anomaly_score(
        self,
        rho: QuantumStateTensor | StatePrepSpec | np.ndarray,
        params: Sequence[Any] | np.ndarray,
        *,
        device: QuantumDevice | str | None = None,
    ) -> float:
        """Zero-day quantum anomaly score ``1.0 - trash_fidelity(rho, params)`` in ``[0, 1]``."""
        return float(np.clip(1.0 - self.trash_fidelity(rho, params, device=device), 0.0, 1.0))

    def loss_and_gradient(
        self,
        states: Sequence[Any],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Exact mean trash infidelity ``1 - mean F_trash`` and exact reverse-mode adjoint gradient."""
        if not states:
            raise ValueError("states must be non-empty")
        theta = self._check_params(params)
        tape = self.encoder_tape(theta, apply_dag_fuse=False)
        n = self.in_qubits
        d_lat = 1 << self.latent_qubits
        d_tr = 1 << self.trash_qubits

        # Projector Pi_trash = I_latent (x) |0><0|^{trash}
        proj_tr = np.zeros((d_tr, d_tr), dtype=np.complex128)
        proj_tr[0, 0] = 1.0 + 0.0j
        pi_full = np.kron(np.eye(d_lat, dtype=np.complex128), proj_tr)

        t_params = tape.trainable_params
        op_to_pidx: dict[int, int] = {op_idx: col for col, (op_idx, _) in enumerate(t_params)}

        inv_n = 1.0 / float(len(states))
        total_fid = 0.0
        grad = np.zeros(self._num_params, dtype=np.float64)

        for raw in states:
            st = coerce_state_tensor(raw, num_qubits=n)
            if st.is_pure:
                psi = st.statevector()
                for op in tape.operations:
                    psi = apply_op_to_state(psi, op, n)
                # Pi_trash |psi>: zero out all indices where trash bits != 0
                psi_2d = psi.reshape(d_lat, d_tr)
                bra_2d = np.zeros_like(psi_2d)
                bra_2d[:, 0] = psi_2d[:, 0]
                bra = bra_2d.reshape(-1)
                fid = float(np.real(np.vdot(psi, bra)))
                total_fid += fid

                # Reverse-mode adjoint for loss = -inv_n * <psi| Pi_trash |psi>
                ket = psi.copy()
                lam = -inv_n * bra
                for op_idx in range(len(tape.operations) - 1, -1, -1):
                    op = tape.operations[op_idx]
                    inv_op = op.adjoint()
                    ket = apply_op_to_state(ket, inv_op, n)
                    lam = apply_op_to_state(lam, inv_op, n)
                    if op_idx in op_to_pidx:
                        col = op_to_pidx[op_idx]
                        gen = op.generator()
                        assert gen is not None
                        g_mat, s = gen
                        g_ket = apply_matrix_to_state(ket, (-1.0j * float(s)) * g_mat, op.wires, n)
                        grad[col] += 2.0 * float(np.real(np.vdot(lam, g_ket)))
            else:
                r_mat = st.density_matrix()
                for op in tape.operations:
                    r_mat = apply_kraus_to_density(r_mat, [op.matrix()], op.wires, n)
                fid = float(np.real(np.sum(pi_full.conj() * r_mat)))
                total_fid += fid

                m_mat = -inv_n * pi_full
                for op_idx in range(len(tape.operations) - 1, -1, -1):
                    op = tape.operations[op_idx]
                    if op_idx in op_to_pidx:
                        col = op_to_pidx[op_idx]
                        gen = op.generator()
                        assert gen is not None
                        g_mat, s = gen
                        g_r = _apply_left_matrix_to_density(r_mat, g_mat, op.wires, n)
                        grad[col] += 2.0 * float(s) * float(np.imag(np.sum(m_mat.conj() * g_r)))
                    inv_mat = op.matrix().conj().T
                    r_mat = apply_kraus_to_density(r_mat, [inv_mat], op.wires, n)
                    m_mat = apply_kraus_to_density(m_mat, [inv_mat], op.wires, n)

        loss = float(np.clip(1.0 - inv_n * total_fid, 0.0, 1.0))
        return loss, grad


# ---------------------------------------------------------------------------
# 3. QuantumBoltzmannMachine (QBM) — Exact Gibbs State & Duhamel Gradient
# ---------------------------------------------------------------------------


def _pauli_term_matrix(n_qubits: int, paulis: dict[int, str]) -> np.ndarray:
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }
    acc = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for q in range(n_qubits):
        acc = np.kron(acc, mats[paulis.get(q, "I")])
    return acc


class QuantumBoltzmannMachine:
    """Exact Quantum Boltzmann Machine ``rho_theta = exp(-H_theta) / Tr[exp(-H_theta)]`` (0 classical linear weights).

    Hamiltonian: ``H_theta = sum_i b_i Z_i + sum_{(i,j)} w_{ij} Z_i Z_j + (sum_i Gamma_i X_i)``.
    Provides exact Duhamel spectral gradients for diagonal-distribution KL divergence AND exact
    quantum relative entropy gradients ``d S(eta || rho_theta) / d theta_k = <O_k>_eta - <O_k>_{rho_theta}``.
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        edges: Sequence[tuple[int, int]] | None = None,
        transverse_field: bool = True,
    ) -> None:
        n = int(n_qubits)
        if n < 1 or n > 8:
            raise ValueError(f"QuantumBoltzmannMachine supports 1 <= n_qubits <= 8, got {n_qubits}")
        self.n_qubits: int = n
        self.transverse_field: bool = bool(transverse_field)

        if edges is None:
            if n <= 4:
                edge_list = [(i, j) for i in range(n) for j in range(i + 1, n)]
            else:
                edge_list = [(i, i + 1) for i in range(n - 1)]
        else:
            edge_list = []
            for a, b in edges:
                u, v = int(a), int(b)
                if u == v or not (0 <= u < n and 0 <= v < n):
                    raise ValueError(f"Invalid edge {(a, b)} for {n} qubits")
                edge_list.append((min(u, v), max(u, v)))
            edge_list = list(dict.fromkeys(edge_list))
        self.edges: tuple[tuple[int, int], ...] = tuple(edge_list)

        ops: list[np.ndarray] = []
        labels: list[str] = []
        for i in range(n):
            ops.append(_pauli_term_matrix(n, {i: "Z"}))
            labels.append(f"Z_{i}")
        for u, v in self.edges:
            ops.append(_pauli_term_matrix(n, {u: "Z", v: "Z"}))
            labels.append(f"Z_{u}Z_{v}")
        if self.transverse_field:
            for i in range(n):
                ops.append(_pauli_term_matrix(n, {i: "X"}))
                labels.append(f"X_{i}")

        self._operators: tuple[np.ndarray, ...] = tuple(ops)
        self.param_labels: tuple[str, ...] = tuple(labels)
        self._num_params: int = len(ops)

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return self.n_qubits

    @property
    def out_qubits(self) -> int:
        return self.n_qubits

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        return rng.normal(0.0, float(scale), size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def hamiltonian(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Construct the exact Hermitian Hamiltonian matrix ``H_theta``."""
        theta = self._check_params(params)
        dim = 1 << self.n_qubits
        h_mat = np.zeros((dim, dim), dtype=np.complex128)
        for val, op in zip(theta, self._operators):
            h_mat = h_mat + float(val) * op
        return 0.5 * (h_mat + h_mat.conj().T)

    def _gibbs_eigensystem(
        self,
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return ``(eigvals, eigvecs, exp_shifted, rho, Z_shifted)``."""
        h_mat = self.hamiltonian(params)
        eigvals, eigvecs = np.linalg.eigh(h_mat)
        e_min = float(np.min(eigvals))
        exp_s = np.exp(-(eigvals - e_min))
        z_s = float(np.sum(exp_s))
        weights = exp_s / z_s
        rho = (eigvecs * weights[None, :]) @ eigvecs.conj().T
        rho = 0.5 * (rho + rho.conj().T)
        return eigvals, eigvecs, exp_s, rho, z_s

    def gibbs_state(self, params: Sequence[Any] | np.ndarray) -> QuantumStateTensor:
        """Exact quantum Gibbs state ``rho_theta = exp(-H_theta) / Tr[exp(-H_theta)]``."""
        _, _, _, rho, _ = self._gibbs_eigensystem(params)
        return QuantumStateTensor.from_density(rho, tol=1e-10)

    def probabilities(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Exact computational-basis diagonal distribution ``p_theta(x) = <x| rho_theta |x>``."""
        _, _, _, rho, _ = self._gibbs_eigensystem(params)
        p = np.clip(np.real(np.diag(rho)), 1e-15, None)
        return p / float(np.sum(p))

    def kl_loss(
        self,
        target_probs: Sequence[float] | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> float:
        """Classical KL divergence ``D_KL(q || diag(rho_theta))``."""
        q = np.asarray(target_probs, dtype=np.float64).reshape(-1)
        dim = 1 << self.n_qubits
        if q.size != dim:
            raise ValueError(f"target_probs length {q.size} != 2^{self.n_qubits}={dim}")
        p = self.probabilities(params)
        nz = q > 1e-15
        return max(0.0, float(np.sum(q[nz] * np.log(q[nz] / np.maximum(p[nz], 1e-15)))))

    def kl_gradient(
        self,
        target_probs: Sequence[float] | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> np.ndarray:
        """Exact Duhamel / Daleckii-Krein spectral gradient of ``D_KL(q || diag(rho_theta))``."""
        q = np.asarray(target_probs, dtype=np.float64).reshape(-1)
        dim = 1 << self.n_qubits
        if q.size != dim:
            raise ValueError(f"target_probs length {q.size} != 2^{self.n_qubits}={dim}")

        eigvals, eigvecs, exp_s, rho, z_s = self._gibbs_eigensystem(params)
        p = np.clip(np.real(np.diag(rho)), 1e-15, None)

        # Divided-difference matrix for f(E) = exp(-(E - e_min)): f'(E) = -exp(-(E - e_min))
        diff_e = eigvals[:, None] - eigvals[None, :]
        diff_f = exp_s[:, None] - exp_s[None, :]
        same = np.abs(diff_e) < 1e-10
        d_mat = np.where(same, -0.5 * (exp_s[:, None] + exp_s[None, :]), diff_f / np.where(same, 1.0, diff_e))

        w_diag = -q / p  # d L / d p_x = -q_x / p_x
        # Backprop diagonal weights into eigenbasis once: M_eig = V^dag diag(w_diag) V
        m_eig = (eigvecs.conj().T * w_diag[None, :]) @ eigvecs
        # Hadamard product with divided-difference matrix D
        weighted_d = (d_mat * m_eig.T) / z_s  # Tr[M_eig (D * O_eig)] = sum_{ab} (M_eig)_{ba} D_{ab} (O_eig)_{ab}
        # Map back to computational basis: G_comp = V weighted_d V^dag
        g_comp = eigvecs @ weighted_d @ eigvecs.conj().T
        base_dot = float(np.dot(w_diag, p))  # equals -sum(q) = -1.0

        grad = np.zeros(self._num_params, dtype=np.float64)
        for k, op in enumerate(self._operators):
            exp_op = float(np.real(np.sum(rho.conj() * op)))
            # d L / d theta_k = Tr[diag(w_diag) d(rho)/dtheta_k]
            # = Tr[g_comp @ op] + exp_op * sum_x w_diag[x] * p[x]
            term1 = float(np.real(np.sum(g_comp.T * op)))
            grad[k] = term1 + exp_op * base_dot
        return grad

    def relative_entropy_loss(
        self,
        target_state: QuantumStateTensor | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> float:
        """Exact Umegaki quantum relative entropy ``S(eta || rho_theta)``."""
        eta = coerce_state_tensor(target_state, num_qubits=self.n_qubits)
        rho = self.gibbs_state(params)
        return float(QuantumRelativeEntropyLoss(base=math.e)(eta, rho))

    def relative_entropy_gradient(
        self,
        target_state: QuantumStateTensor | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> np.ndarray:
        """Exact analytical gradient ``d S(eta || rho_theta) / d theta_k = Tr[eta O_k] - Tr[rho_theta O_k]``."""
        eta_dm = coerce_state_tensor(target_state, num_qubits=self.n_qubits).density_matrix()
        _, _, _, rho_dm, _ = self._gibbs_eigensystem(params)
        diff = eta_dm - rho_dm
        grad = np.zeros(self._num_params, dtype=np.float64)
        for k, op in enumerate(self._operators):
            grad[k] = float(np.real(np.sum(diff.conj() * op)))
        return grad


# ---------------------------------------------------------------------------
# 4. QuantumDiffusionModel (QDM) — Forward Depolarizing + CPTP Reverse Denoising
# ---------------------------------------------------------------------------


class QuantumDiffusionModel:
    """Quantum Denoising Diffusion Model (0 classical linear weights).

    - Forward process ``rho_0 -> rho_1 -> ... -> rho_T ~ I / 2^n`` via depolarizing schedule ``beta_1..beta_T``.
    - Reverse process ``t = T -> 1`` via parameterized ancilla-assisted CPTP denoising channels
      ``rho_{t-1} = Tr_A[ U_{theta_t} (rho_t (x) |0><0|_A) U_{theta_t}^dag ]`` capable of genuinely
      purifying mixed noise states back to high-fidelity target quantum states, minimizing
      ``PureStateFidelityLoss`` or ``BuresDistanceLoss`` with exact analytical adjoint-channel gradients.
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        n_steps: int = 4,
        noise_schedule: Sequence[float] | None = None,
        n_layers: int = 2,
    ) -> None:
        n = int(n_qubits)
        ns = int(n_steps)
        nl = int(n_layers)
        if n < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        if ns < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        if nl < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")

        if noise_schedule is None:
            betas = np.linspace(0.2, 0.7, ns, dtype=np.float64)
        else:
            betas = np.asarray(noise_schedule, dtype=np.float64).reshape(-1)
            if betas.size != ns:
                raise ValueError(f"noise_schedule length {betas.size} != n_steps={ns}")
            if np.any((betas <= 0.0) | (betas >= 1.0)):
                raise ValueError("All noise_schedule beta entries must lie strictly in (0, 1)")

        self.n_qubits: int = n
        self.n_steps: int = ns
        self.n_layers: int = nl
        self.noise_schedule: tuple[float, ...] = tuple(float(b) for b in betas)
        self.total_step_qubits: int = n + 1  # n system wires + 1 fresh |0> entropy-sink ancilla

        # Pairs on n+1 wires: system-ancilla couplings + adjacent system pairs
        sys_anc = [(q, n) for q in range(n)]
        sys_adj = [(q, q + 1) for q in range(n - 1)]
        self._step_pairs: tuple[tuple[int, int], ...] = tuple(sys_anc + sys_adj)
        # Each layer has RY, RZ on all m wires + IsingZZ + mid RY + IsingXX on all pairs
        # (non-commuting ZZ + XX breaks Z-invariance of I/2^n so fresh |0> ancilla genuinely purifies!)
        per_layer = 3 * self.total_step_qubits + 2 * len(self._step_pairs)
        self._params_per_step: int = self.n_layers * per_layer + 2 * n
        self._num_params: int = self.n_steps * self._params_per_step

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return self.n_qubits

    @property
    def out_qubits(self) -> int:
        return self.n_qubits

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-float(scale) * math.pi, float(scale) * math.pi, size=self._num_params).astype(np.float64)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64).reshape(-1)
        if arr.size != self._num_params:
            raise ValueError(f"Expected {self._num_params} parameters, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameters must be finite")
        return arr

    def forward_diffuse(
        self,
        rho_0: QuantumStateTensor | StatePrepSpec | np.ndarray,
    ) -> list[QuantumStateTensor]:
        """Run forward depolarizing quantum diffusion ``rho_0 -> rho_1 -> ... -> rho_T``."""
        cur = coerce_state_tensor(rho_0, num_qubits=self.n_qubits).density_matrix()
        dim = 1 << self.n_qubits
        max_mix = np.eye(dim, dtype=np.complex128) / float(dim)
        traj = [QuantumStateTensor.from_density(cur, tol=1e-10)]
        for beta in self.noise_schedule:
            cur = (1.0 - beta) * cur + beta * max_mix
            cur = 0.5 * (cur + cur.conj().T)
            traj.append(QuantumStateTensor.from_density(cur, tol=1e-10))
        return traj

    def _build_step_tape(self, step_params: np.ndarray) -> CircuitTape:
        m = self.total_step_qubits
        tape = CircuitTape(num_wires=m, name="qdm_denoise_step")
        idx = 0
        with tape:
            for _ in range(self.n_layers):
                for q in range(m):
                    RY(float(step_params[idx]), q)
                    RZ(float(step_params[idx + 1]), q)
                    idx += 2
                for u, v in self._step_pairs:
                    IsingZZ(float(step_params[idx]), [u, v])
                    idx += 1
                for q in range(m):
                    RY(float(step_params[idx]), q)
                    idx += 1
                for u, v in self._step_pairs:
                    IsingXX(float(step_params[idx]), [u, v])
                    idx += 1
            for q in range(self.n_qubits):
                RY(float(step_params[idx]), q)
                RZ(float(step_params[idx + 1]), q)
                idx += 2
        return tape

    def _step_forward_dm(
        self,
        rho_in: np.ndarray,
        step_params: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, CircuitTape]:
        tape = self._build_step_tape(step_params)
        zero_anc = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        joint = np.kron(rho_in, zero_anc)
        m = self.total_step_qubits
        for op in tape.operations:
            joint = apply_kraus_to_density(joint, [op.matrix()], op.wires, m)
        joint = 0.5 * (joint + joint.conj().T)
        d_sys = 1 << self.n_qubits
        # System wires are 0..n-1, ancilla is wire n -> trace out ancilla
        rho_out = np.einsum("iaja->ij", joint.reshape(d_sys, 2, d_sys, 2))
        rho_out = 0.5 * (rho_out + rho_out.conj().T)
        return rho_out, joint, tape

    def _step_backward_dm(
        self,
        joint_after: np.ndarray,
        tape: CircuitTape,
        co_out: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        d_sys = 1 << self.n_qubits
        m = self.total_step_qubits
        m_mat = np.kron(co_out, np.eye(2, dtype=np.complex128))
        r_mat = joint_after.copy()

        t_params = tape.trainable_params
        op_to_pidx: dict[int, int] = {op_idx: col for col, (op_idx, _) in enumerate(t_params)}
        grad = np.zeros(self._params_per_step, dtype=np.float64)

        for op_idx in range(len(tape.operations) - 1, -1, -1):
            op = tape.operations[op_idx]
            if op_idx in op_to_pidx:
                col = op_to_pidx[op_idx]
                gen = op.generator()
                assert gen is not None
                g_mat, s = gen
                g_r = _apply_left_matrix_to_density(r_mat, g_mat, op.wires, m)
                grad[col] = 2.0 * float(s) * float(np.imag(np.sum(m_mat.conj() * g_r)))
            inv_mat = op.matrix().conj().T
            r_mat = apply_kraus_to_density(r_mat, [inv_mat], op.wires, m)
            m_mat = apply_kraus_to_density(m_mat, [inv_mat], op.wires, m)

        # Project onto |0_anc>: M_prev = <0_anc| U^dag (co_out (x) I_anc) U |0_anc>
        co_prev = m_mat.reshape(d_sys, 2, d_sys, 2)[:, 0, :, 0].copy()
        co_prev = 0.5 * (co_prev + co_prev.conj().T)
        return grad, co_prev

    def denoise_step(
        self,
        rho_t: QuantumStateTensor | np.ndarray,
        step_idx: int,
        params: Sequence[Any] | np.ndarray,
    ) -> QuantumStateTensor:
        """Apply reverse denoising CPTP channel ``step_idx`` in ``0 .. n_steps-1``."""
        s = int(step_idx)
        if not (0 <= s < self.n_steps):
            raise ValueError(f"step_idx must lie in [0, {self.n_steps - 1}], got {step_idx}")
        theta = self._check_params(params)
        rho_dm = coerce_state_tensor(rho_t, num_qubits=self.n_qubits).density_matrix()
        sl = slice(s * self._params_per_step, (s + 1) * self._params_per_step)
        rho_next, _, _ = self._step_forward_dm(rho_dm, theta[sl])
        return QuantumStateTensor.from_density(rho_next, tol=1e-10)

    def reverse_denoise(
        self,
        rho_T: QuantumStateTensor | np.ndarray,
        params: Sequence[Any] | np.ndarray,
    ) -> list[QuantumStateTensor]:
        """Run full reverse denoising trajectory ``[rho_hat_T, rho_hat_{T-1}, ..., rho_hat_0]``."""
        theta = self._check_params(params)
        cur = coerce_state_tensor(rho_T, num_qubits=self.n_qubits).density_matrix()
        traj = [QuantumStateTensor.from_density(cur, tol=1e-10)]
        for s in range(self.n_steps):
            sl = slice(s * self._params_per_step, (s + 1) * self._params_per_step)
            cur, _, _ = self._step_forward_dm(cur, theta[sl])
            traj.append(QuantumStateTensor.from_density(cur, tol=1e-10))
        return traj

    def generate(
        self,
        params: Sequence[Any] | np.ndarray,
        *,
        initial_state: QuantumStateTensor | np.ndarray | None = None,
    ) -> QuantumStateTensor:
        """Denoise from ``I / 2^n`` (or ``initial_state``) through all reverse steps to ``rho_hat_0``."""
        init = QuantumStateTensor.maximally_mixed(self.n_qubits) if initial_state is None else initial_state
        return self.reverse_denoise(init, params)[-1]

    def loss_and_gradient(
        self,
        target_states: QuantumStateTensor | np.ndarray | Sequence[Any],
        params: Sequence[Any] | np.ndarray,
        *,
        loss_fn: PureStateFidelityLoss | BuresDistanceLoss | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute exact reverse-denoising loss & analytical adjoint-channel gradient on target state(s)."""
        theta = self._check_params(params)
        lf = PureStateFidelityLoss() if loss_fn is None else loss_fn
        if isinstance(target_states, (QuantumStateTensor, StatePrepSpec, np.ndarray)):
            targets = [coerce_state_tensor(target_states, num_qubits=self.n_qubits)]
        else:
            targets = [coerce_state_tensor(t, num_qubits=self.n_qubits) for t in target_states]
            if not targets:
                raise ValueError("target_states must be non-empty")

        inv_n = 1.0 / float(len(targets))
        total_loss = 0.0
        grad = np.zeros(self._num_params, dtype=np.float64)

        for tgt in targets:
            diff_traj = self.forward_diffuse(tgt)
            cur = diff_traj[-1].density_matrix()
            joints: list[np.ndarray] = []
            tapes: list[CircuitTape] = []
            for s in range(self.n_steps):
                sl = slice(s * self._params_per_step, (s + 1) * self._params_per_step)
                cur, j_mat, tape = self._step_forward_dm(cur, theta[sl])
                joints.append(j_mat)
                tapes.append(tape)

            pred_st = QuantumStateTensor.from_density(cur, tol=1e-10)
            loss_val = float(lf(pred_st, tgt))
            total_loss += inv_n * loss_val

            if tgt.is_pure and isinstance(lf, (PureStateFidelityLoss, BuresDistanceLoss)):
                tgt_dm = tgt.density_matrix()
                fid = float(np.clip(np.real(np.sum(tgt_dm.conj() * cur)), 1e-12, 1.0))
                if isinstance(lf, PureStateFidelityLoss):
                    d_l_d_f = -1.0
                else:
                    # D_B^2 = 2*(1 - sqrt(F)); D_B = sqrt(D_B^2)
                    if lf.squared:
                        d_l_d_f = -1.0 / math.sqrt(fid)
                    else:
                        db = math.sqrt(max(1e-12, 2.0 * (1.0 - math.sqrt(fid))))
                        d_l_d_f = -1.0 / (2.0 * math.sqrt(fid) * db)
                co_op = (inv_n * d_l_d_f) * tgt_dm
                for s in range(self.n_steps - 1, -1, -1):
                    sl = slice(s * self._params_per_step, (s + 1) * self._params_per_step)
                    g_s, co_op = self._step_backward_dm(joints[s], tapes[s], co_op)
                    grad[sl] += g_s
            else:
                # Finite-difference fallback for arbitrary mixed targets or custom loss_fn
                eps = 1e-6
                for k in range(self._num_params):
                    tp = theta.copy()
                    tm = theta.copy()
                    tp[k] += eps
                    tm[k] -= eps
                    lp = float(lf(self.reverse_denoise(diff_traj[-1], tp)[-1], tgt))
                    lm = float(lf(self.reverse_denoise(diff_traj[-1], tm)[-1], tgt))
                    grad[k] += inv_n * (lp - lm) / (2.0 * eps)

        return float(total_loss), grad


__all__ = [
    "PureQuantumStateAutoencoder",
    "QuantumBoltzmannMachine",
    "QuantumBornMachine",
    "QuantumDiffusionModel",
]
