"""Variational quantum algorithms: VQE, Excited-State VQD, QAOA, RQAOA, QITE, and VQLS."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from ..backends.ojanvu_device import OjanvuDevice
from ..backends.statevector import (
    StatevectorDevice,
    apply_matrix_to_state,
    apply_observable_to_state,
    apply_op_to_state,
)
from ..core.observables import Observable, pauli_string
from ..core.resources import ShotBudgetGuard
from ..gradients.adjoint import adjoint_diff, op_param_derivative_matrices
from ..gradients.metric_tensor import qng_metric_tensor
from ..gradients.parameter_shift import parameter_shift_diff
from ..measurements import (
    BellFrameGroup,
    Hamiltonian,
    PauliWord,
    bell_overlap,
    expval,
    probs,
    state,
)
from ..ojanvu.backend import OjanvuBackend, RecordedReplayBackend
from ..ojanvu.runtime import BellFrameEstimatorV2
from ..ops import (
    CNOT,
    Hadamard,
    Operation,
    RX,
    RY,
    RZ,
    S,
    Sdg,
    pause_recording,
)
from ..optim.optimizers import BatchedSPSAOptimizer, QNGOptimizer, count_device_shots
from ..qnode import CircuitTape, QNode, qnode
from ..templates.layers import HardwareEfficientAnsatz, ZZBrickworkLayer
from ..templates.subroutines import QAOALayer
from ..transforms.bell_frame import bell_frame_diagonalize


# ---------------------------------------------------------------------------
# Shared Hamiltonian, QUBO, and Variational Ansatz Helpers
# ---------------------------------------------------------------------------


def _pauli_decompose_matrix(mat: np.ndarray, *, tol: float = 1e-12) -> dict[str, complex]:
    """Exact Pauli basis expansion ``M = sum_P c_P P`` for a ``2^n x 2^n`` matrix."""
    arr = np.asarray(mat, dtype=np.complex128)
    dim = arr.shape[0]
    if arr.ndim != 2 or arr.shape[1] != dim or dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Expected square power-of-2 matrix, got shape {arr.shape}")
    nq = int(round(math.log2(dim)))
    scale = 1.0 / float(dim)
    terms: dict[str, complex] = {}
    for combo in itertools.product(("I", "X", "Y", "Z"), repeat=nq):
        lbl = "".join(combo)
        p_mat = pauli_string(lbl)
        coeff = complex(np.trace(p_mat @ arr) * scale)
        if abs(coeff) > tol:
            terms[lbl] = coeff
    return terms


def _coerce_hamiltonian(
    hamiltonian: Hamiltonian | PauliWord | Observable | Mapping[str, float] | np.ndarray,
    n_qubits: int | None = None,
) -> tuple[Hamiltonian, int, np.ndarray | None]:
    """Normalize any supported Hamiltonian representation into ``(Hamiltonian, n_qubits, dense_matrix_or_None)``."""
    dense: np.ndarray | None = None
    if isinstance(hamiltonian, Hamiltonian):
        ham = hamiltonian
        min_n = (max(ham.wires) + 1) if ham.wires else 1
        nq = min_n if n_qubits is None else int(n_qubits)
        if nq < min_n:
            raise ValueError(f"n_qubits={nq} is smaller than Hamiltonian wire span {min_n}")
    elif isinstance(hamiltonian, PauliWord):
        ham = Hamiltonian([hamiltonian.coeff], [PauliWord(hamiltonian.paulis, 1.0)])
        min_n = (max(ham.wires) + 1) if ham.wires else 1
        nq = min_n if n_qubits is None else int(n_qubits)
        if nq < min_n:
            raise ValueError(f"n_qubits={nq} is smaller than PauliWord wire span {min_n}")
    elif isinstance(hamiltonian, Observable):
        nq = hamiltonian.qubits if n_qubits is None else int(n_qubits)
        if nq != hamiltonian.qubits:
            raise ValueError(f"n_qubits={nq} != Observable.qubits={hamiltonian.qubits}")
        ham = Hamiltonian.from_pauli_dict(hamiltonian.decompose_pauli())
        dense = hamiltonian.matrix.copy()
    elif isinstance(hamiltonian, Mapping):
        if not hamiltonian:
            raise ValueError("Hamiltonian Pauli dictionary must not be empty")
        ham = Hamiltonian.from_pauli_dict({str(k): float(v) for k, v in hamiltonian.items()})
        lengths = {len(str(k).strip()) for k in hamiltonian}
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent Pauli string lengths in dictionary: {sorted(lengths)}")
        inferred = next(iter(lengths))
        nq = inferred if n_qubits is None else int(n_qubits)
        if nq < inferred:
            raise ValueError(f"n_qubits={nq} < Pauli string length {inferred}")
    elif isinstance(hamiltonian, np.ndarray):
        arr = np.asarray(hamiltonian, dtype=np.complex128)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"Dense Hamiltonian must be square 2D, got shape {arr.shape}")
        dim = arr.shape[0]
        if dim < 2 or (dim & (dim - 1)) != 0:
            raise ValueError(f"Dense Hamiltonian dimension must be a power of 2, got {dim}")
        if not np.allclose(arr, arr.conj().T, atol=1e-10):
            raise ValueError("Dense Hamiltonian matrix must be Hermitian")
        inferred = int(round(math.log2(dim)))
        nq = inferred if n_qubits is None else int(n_qubits)
        if nq != inferred:
            raise ValueError(f"n_qubits={nq} != matrix qubit dimension {inferred}")
        dense = arr.copy()
        if nq <= 6:
            pdict = {k: float(np.real(v)) for k, v in _pauli_decompose_matrix(arr).items()}
            ham = Hamiltonian.from_pauli_dict(pdict)
        else:
            ham = Hamiltonian([], [])
    else:
        raise TypeError(
            f"Unsupported hamiltonian type {type(hamiltonian).__name__}; expected Hamiltonian, PauliWord, "
            f"Observable, dict[str, float], or Hermitian np.ndarray"
        )

    if dense is None and nq <= 10:
        dense = ham.matrix(range(nq))
    return ham, nq, dense


def qubo_to_hamiltonian(qubo_matrix: np.ndarray | Sequence[Sequence[float]]) -> tuple[Hamiltonian, float]:
    """Convert QUBO ``E(x) = x^T Q x`` (``x in {0, 1}^n``) to an exact diagonal Pauli-Z Hamiltonian.

    Uses ``x_i = (1 - Z_i) / 2`` so that ``<x| H_C |x> == x^T Q x`` identically for all ``x in {0, 1}^n``.
    Returns ``(hamiltonian, constant_offset)`` where ``hamiltonian`` already includes the identity term.
    """
    q_mat = np.asarray(qubo_matrix, dtype=np.float64)
    if q_mat.ndim != 2 or q_mat.shape[0] != q_mat.shape[1] or q_mat.shape[0] < 1:
        raise ValueError(f"QUBO matrix must be non-empty square 2D, got shape {q_mat.shape}")
    n = q_mat.shape[0]
    const_term = 0.0
    z_coeffs = np.zeros(n, dtype=np.float64)
    zz_coeffs: dict[tuple[int, int], float] = {}

    for i in range(n):
        qii = float(q_mat[i, i])
        if abs(qii) > 1e-15:
            const_term += 0.5 * qii
            z_coeffs[i] -= 0.5 * qii
        for j in range(i + 1, n):
            wij = float(q_mat[i, j] + q_mat[j, i])
            if abs(wij) > 1e-15:
                const_term += 0.25 * wij
                z_coeffs[i] -= 0.25 * wij
                z_coeffs[j] -= 0.25 * wij
                zz_coeffs[(i, j)] = 0.25 * wij

    coeffs: list[float] = []
    ops: list[PauliWord] = []
    if abs(const_term) > 1e-15:
        coeffs.append(const_term)
        ops.append(PauliWord({}, 1.0))
    for i in range(n):
        if abs(z_coeffs[i]) > 1e-15:
            coeffs.append(float(z_coeffs[i]))
            ops.append(PauliWord({i: "Z"}, 1.0))
    for (i, j), val in zz_coeffs.items():
        if abs(val) > 1e-15:
            coeffs.append(float(val))
            ops.append(PauliWord({i: "Z", j: "Z"}, 1.0))

    return Hamiltonian(coeffs, ops), const_term


def maxcut_qubo(adjacency: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Build exact QUBO matrix ``Q`` such that ``x^T Q x == -Cut(x)`` for undirected graph ``adjacency``."""
    adj = np.asarray(adjacency, dtype=np.float64)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] < 2:
        raise ValueError(f"Adjacency matrix must be square with n >= 2, got shape {adj.shape}")
    w = 0.5 * (adj + adj.T)
    np.fill_diagonal(w, 0.0)
    deg = np.sum(w, axis=1)
    q = w.copy()
    np.fill_diagonal(q, -deg)
    return q


def maxcut_hamiltonian(adjacency: np.ndarray | Sequence[Sequence[float]]) -> Hamiltonian:
    """Build exact Ising Hamiltonian ``H_C = 0.5 * sum_{i<j} w_{ij} (Z_i Z_j - I)`` whose min is ``-MaxCut``."""
    adj = np.asarray(adjacency, dtype=np.float64)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] < 2:
        raise ValueError(f"Adjacency matrix must be square with n >= 2, got shape {adj.shape}")
    w = 0.5 * (adj + adj.T)
    n = w.shape[0]
    coeffs: list[float] = []
    ops: list[PauliWord] = []
    const = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            wij = float(w[i, j])
            if abs(wij) > 1e-15:
                const -= 0.5 * wij
                coeffs.append(0.5 * wij)
                ops.append(PauliWord({i: "Z", j: "Z"}, 1.0))
    if abs(const) > 1e-15:
        coeffs.append(const)
        ops.append(PauliWord({}, 1.0))
    return Hamiltonian(coeffs, ops)


def _ansatz_param_count(n_qubits: int, ansatz: str, n_layers: int) -> int:
    name = str(ansatz).strip().lower()
    L = int(n_layers)
    if L < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if name == "zz_brickwork":
        n_pairs = max(0, n_qubits - 1)
        return L * (2 * n_qubits + n_pairs) + 2 * n_qubits
    if name == "hardware_efficient":
        return (L + 1) * 2 * n_qubits
    if name == "uccsd_2q":
        if n_qubits != 2:
            raise ValueError(f"ansatz='uccsd_2q' requires n_qubits == 2, got {n_qubits}")
        return 6 * L
    raise ValueError(
        f"Unsupported ansatz {ansatz!r}; expected 'zz_brickwork', 'hardware_efficient', or 'uccsd_2q'"
    )


def _apply_ansatz_on_wires(
    params: Sequence[Any] | np.ndarray,
    wires: Sequence[int],
    ansatz: str,
    n_layers: int,
) -> list[Operation]:
    """Emit variational ansatz operations on ``wires`` using QMemNet v2.0 template primitives."""
    w = tuple(int(x) for x in wires)
    n = len(w)
    name = str(ansatz).strip().lower()
    p = np.asarray(params, dtype=np.float64).reshape(-1)
    expected = _ansatz_param_count(n, name, n_layers)
    if p.size != expected:
        raise ValueError(f"Ansatz {name!r} expects {expected} parameters, got {p.size}")

    ops: list[Operation] = []
    cursor = 0

    if name == "zz_brickwork":
        n_pairs = max(0, n - 1)
        for _ in range(n_layers):
            for i in range(n):
                ops.append(RY(p[cursor], w[i]))
                cursor += 1
            for i in range(n):
                ops.append(RZ(p[cursor], w[i]))
                cursor += 1
            if n_pairs > 0:
                zz_w = p[cursor : cursor + n_pairs]
                cursor += n_pairs
                ops.extend(ZZBrickworkLayer(zz_w, w, include_ry=False))
        for i in range(n):
            ops.append(RY(p[cursor], w[i]))
            cursor += 1
        for i in range(n):
            ops.append(RZ(p[cursor], w[i]))
            cursor += 1
        return ops

    if name == "hardware_efficient":
        body_count = n_layers * 2 * n
        layer_w = p[:body_count].reshape(n_layers, n, 2)
        ops.extend(HardwareEfficientAnsatz(layer_w, w, entangler="cz", topology="linear"))
        cursor = body_count
        for i in range(n):
            ops.append(RY(p[cursor], w[i]))
            cursor += 1
        for i in range(n):
            ops.append(RZ(p[cursor], w[i]))
            cursor += 1
        return ops

    if name == "uccsd_2q":
        u, v = w[0], w[1]
        for _ in range(n_layers):
            a0, a1, th_yx, th_xy, z0, z1 = p[cursor : cursor + 6]
            cursor += 6
            ops.append(RY(a0, u))
            ops.append(RY(a1, v))
            # Exact exp(-i * th_yx / 2 * Y_u X_v)
            ops.append(Sdg(u))
            ops.append(Hadamard(u))
            ops.append(Hadamard(v))
            ops.append(CNOT([u, v]))
            ops.append(RZ(th_yx, v))
            ops.append(CNOT([u, v]))
            ops.append(Hadamard(u))
            ops.append(S(u))
            ops.append(Hadamard(v))
            # Exact exp(-i * th_xy / 2 * X_u Y_v)
            ops.append(Hadamard(u))
            ops.append(Sdg(v))
            ops.append(Hadamard(v))
            ops.append(CNOT([u, v]))
            ops.append(RZ(th_xy, v))
            ops.append(CNOT([u, v]))
            ops.append(Hadamard(u))
            ops.append(Hadamard(v))
            ops.append(S(v))
            # Local phase alignment
            ops.append(RZ(z0, u))
            ops.append(RZ(z1, v))
        return ops

    raise ValueError(f"Unsupported ansatz {ansatz!r}")


def _state_and_tangents(
    tape: CircuitTape,
    n_wires: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute final statevector ``|psi>`` and exact tangent states ``|d_k psi>`` for every trainable param."""
    t_params = tape.trainable_params
    n_params = len(t_params)
    op_to_cols: dict[int, list[tuple[int, int]]] = {}
    for col, (op_idx, p_idx) in enumerate(t_params):
        op_to_cols.setdefault(op_idx, []).append((p_idx, col))

    states_before: list[np.ndarray] = []
    psi = np.zeros(1 << n_wires, dtype=np.complex128)
    psi[0] = 1.0 + 0.0j
    for op in tape.operations:
        states_before.append(psi)
        psi = apply_op_to_state(psi, op, n_wires)

    tangents: list[np.ndarray] = [np.zeros_like(psi) for _ in range(n_params)]
    for op_idx, cols_for_op in op_to_cols.items():
        op = tape.operations[op_idx]
        deriv_mats = op_param_derivative_matrices(op)
        if deriv_mats is None:
            raise ValueError(f"No analytic derivative matrix for operation {op.name!r}")
        pre_state = states_before[op_idx]
        for p_idx, col in cols_for_op:
            vec = apply_matrix_to_state(pre_state, deriv_mats[p_idx], op.wires, n_wires)
            for tail_op in tape.operations[op_idx + 1 :]:
                vec = apply_op_to_state(vec, tail_op, n_wires)
            tangents[col] = vec
    return psi, tangents


# ---------------------------------------------------------------------------
# 1. Variational Quantum Eigensolver (VQE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQEResult:
    """Result container for :class:`VQE` ground-state energy optimization."""

    energy: float
    optimal_params: np.ndarray
    history: list[float]
    exact_ground_energy: float | None
    energy_error: float | None
    billed_shots: int
    bell_frame_groups: list[BellFrameGroup]
    num_qwc_groups: int
    circuit_reduction_ratio: float
    optimal_state: np.ndarray | None
    n_evals: int
    converged: bool


class VQE:
    """Variational Quantum Eigensolver with Bell-frame grouping and multiple optimizers.

    Supports ``ansatz in {"zz_brickwork", "hardware_efficient", "uccsd_2q"}`` and
    ``optimizer in {"cobyla", "adam", "qng", "spsa"}``.
    """

    def __init__(
        self,
        hamiltonian: Hamiltonian | PauliWord | Observable | Mapping[str, float] | np.ndarray,
        n_qubits: int | None = None,
        ansatz: str = "zz_brickwork",
        n_layers: int = 2,
        optimizer: str = "cobyla",
        device: Any = None,
        use_bell_frame: bool = True,
        *,
        max_iter: int = 400,
        lr: float = 0.08,
        tol: float = 1e-7,
        budget_guard: ShotBudgetGuard | None = None,
        seed: int = 2026,
    ) -> None:
        self.hamiltonian, self.n_qubits, self._dense_hamiltonian = _coerce_hamiltonian(
            hamiltonian, n_qubits
        )
        self.ansatz = str(ansatz).strip().lower()
        self.n_layers = int(n_layers)
        self.optimizer_name = str(optimizer).strip().lower()
        if self.optimizer_name not in ("cobyla", "adam", "qng", "spsa"):
            raise ValueError(
                f"Unsupported optimizer {optimizer!r}; expected 'cobyla', 'adam', 'qng', or 'spsa'"
            )
        self.num_params = _ansatz_param_count(self.n_qubits, self.ansatz, self.n_layers)
        self.use_bell_frame = bool(use_bell_frame)
        self.max_iter = max(1, int(max_iter))
        self.lr = float(lr)
        self.tol = float(tol)
        self.budget_guard: ShotBudgetGuard | None = budget_guard
        self.seed = int(seed)

        # Resolve execution backend / QuantumDevice
        self._bell_estimator: BellFrameEstimatorV2 | None = None
        if device is None:
            self.device: Any = StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
        elif isinstance(device, (OjanvuBackend, RecordedReplayBackend)):
            self._bell_estimator = BellFrameEstimatorV2(
                backend=device,
                default_shots=256,
                bell_frame_grouping=self.use_bell_frame,
            )
            self.device = OjanvuDevice(
                wires=self.n_qubits,
                shots=256,
                backend=device,
                use_bell_frame=self.use_bell_frame,
                seed=self.seed,
            )
        else:
            self.device = device
            if isinstance(self.device, OjanvuDevice):
                self.device.use_bell_frame = self.use_bell_frame

        # Precompute Bell-frame vs QWC measurement group analysis
        if len(self.hamiltonian) > 0:
            self._bf_groups = self.hamiltonian.bell_frame_groups(num_qubits=self.n_qubits)
            self._qwc_groups = self.hamiltonian.qwc_groups(num_qubits=self.n_qubits)
        else:
            self._bf_groups = []
            self._qwc_groups = []

        self._observable: Any = (
            self.hamiltonian
            if len(self.hamiltonian) > 0
            else Observable(
                matrix=self._dense_hamiltonian,  # type: ignore[arg-type]
                bound=max(float(np.max(np.abs(np.linalg.eigvalsh(self._dense_hamiltonian)))), 1e-12),  # type: ignore[arg-type]
            )
        )

        # Build QNode (applying zero-magic-overhead Bell-frame diagonalization when appropriate)
        transforms: tuple[Any, ...] = ()
        if (
            self.use_bell_frame
            and len(self.hamiltonian) > 0
            and getattr(self.device, "shots", None) is not None
            and not isinstance(self.device, OjanvuDevice)
        ):
            transforms = (bell_frame_diagonalize,)

        obs_ref = self._observable
        wires_ref = tuple(range(self.n_qubits))
        ansatz_ref = self.ansatz
        layers_ref = self.n_layers

        @qnode(self.device, diff_method="auto", transforms=transforms, cache=False)
        def _energy_qnode(theta: np.ndarray) -> Any:
            _apply_ansatz_on_wires(theta, wires_ref, ansatz_ref, layers_ref)
            return expval(obs_ref)

        self.qnode: QNode = _energy_qnode

    def energy(self, params: np.ndarray | Sequence[float]) -> float:
        """Evaluate ``<psi(params) | H | psi(params)>`` on the bound device."""
        theta = np.asarray(params, dtype=np.float64).reshape(-1)
        if self._bell_estimator is not None and len(self.hamiltonian) > 0:
            tape = self.qnode.construct_tape(theta)
            ir = tape.to_circuit_ir()
            pdict = self.hamiltonian.pauli_dict(self.n_qubits)
            job = self._bell_estimator.run([(ir, pdict)])
            res = job.result()[0]
            return float(np.asarray(res.data.evs).reshape(-1)[0])
        return float(self.qnode(theta))

    def _gradient(self, theta: np.ndarray) -> np.ndarray:
        tape = self.qnode.construct_tape(theta)
        if getattr(self.device, "supports_adjoint", False) and getattr(self.device, "shots", None) is None:
            try:
                return adjoint_diff(tape, self.device).reshape(-1)
            except ValueError:
                pass
        return parameter_shift_diff(tape, self.device).reshape(-1)

    def run(
        self,
        initial_params: np.ndarray | Sequence[float] | None = None,
        *,
        max_iter: int | None = None,
    ) -> VQEResult:
        """Run VQE minimization and return a complete :class:`VQEResult`."""
        rng = np.random.default_rng(self.seed)
        if initial_params is None:
            theta0 = rng.uniform(-1.2, 1.2, size=self.num_params).astype(np.float64)
        else:
            theta0 = np.asarray(initial_params, dtype=np.float64).reshape(-1).copy()
            if theta0.size != self.num_params:
                raise ValueError(f"Expected {self.num_params} initial_params, got {theta0.size}")

        budget_iter = self.max_iter if max_iter is None else max(1, int(max_iter))
        shots_before = count_device_shots([self.device])
        est_shots_acc = 0
        shots_per_circ = getattr(self.device, "shots", None)
        n_meas_circuits = (
            max(1, len(self._bf_groups))
            if self.use_bell_frame
            else max(1, len(self._qwc_groups))
        )

        history: list[float] = []
        n_evals = 0
        best_e = float("inf")
        best_theta = theta0.copy()

        def _tracked_eval(vec: np.ndarray) -> float:
            nonlocal n_evals, best_e, best_theta, est_shots_acc
            if shots_per_circ is not None:
                step_shots = int(shots_per_circ) * n_meas_circuits
                if self.budget_guard is not None:
                    self.budget_guard.check_available(step_shots, endpoint="vqe.energy")
            val = self.energy(vec)
            n_evals += 1
            if shots_per_circ is not None:
                step_shots = int(shots_per_circ) * n_meas_circuits
                est_shots_acc += step_shots
                if self.budget_guard is not None:
                    self.budget_guard.record(step_shots, endpoint="vqe.energy", job_id=f"vqe_eval_{n_evals}")
            history.append(val)
            if val < best_e:
                best_e = val
                best_theta = vec.copy()
            return val

        converged = False
        if self.optimizer_name == "cobyla":
            res = minimize(
                _tracked_eval,
                theta0,
                method="COBYLA",
                options={"maxiter": budget_iter, "rhobeg": 0.6, "tol": self.tol},
            )
            converged = bool(res.success)
        elif self.optimizer_name == "adam":
            theta = theta0.copy()
            m_vec = np.zeros_like(theta)
            v_vec = np.zeros_like(theta)
            b1, b2, eps = 0.9, 0.999, 1e-8
            prev_e = float("inf")
            stall_count = 0
            for step in range(1, budget_iter + 1):
                cur_e = _tracked_eval(theta)
                grad = self._gradient(theta)
                if shots_per_circ is not None:
                    est_shots_acc += 2 * self.num_params * int(shots_per_circ) * n_meas_circuits
                grad_norm = float(np.linalg.norm(grad))
                if step > 10 and abs(prev_e - cur_e) < self.tol and grad_norm < 1e-4:
                    stall_count += 1
                    if stall_count >= 3:
                        converged = True
                        break
                else:
                    stall_count = 0
                prev_e = cur_e
                m_vec = b1 * m_vec + (1.0 - b1) * grad
                v_vec = b2 * v_vec + (1.0 - b2) * (grad * grad)
                m_hat = m_vec / (1.0 - b1**step)
                v_hat = v_vec / (1.0 - b2**step)
                lr_t = self.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / budget_iter)))
                theta = theta - lr_t * m_hat / (np.sqrt(v_hat) + eps)
            _tracked_eval(theta)
        elif self.optimizer_name == "qng":
            is_analytic = isinstance(self.device, StatevectorDevice) and shots_per_circ is None
            opt = QNGOptimizer(
                stepsize=self.lr,
                lam=1e-3,
                approx="full" if is_analytic else "block-diag",
            )
            theta = theta0.copy()
            prev_e = float("inf")
            stall_count = 0
            for step in range(1, budget_iter + 1):
                theta, cur_e = opt.step_and_cost(self.qnode, theta)
                theta = np.asarray(theta, dtype=np.float64).reshape(-1)
                n_evals += 1
                history.append(float(cur_e))
                if cur_e < best_e:
                    best_e = float(cur_e)
                    best_theta = theta.copy()
                if shots_per_circ is not None:
                    est_shots_acc += (1 + 2 * self.num_params) * int(shots_per_circ) * n_meas_circuits
                grad_norm = float(np.linalg.norm(opt.last_grad)) if opt.last_grad is not None else 1.0
                if step > 10 and abs(prev_e - cur_e) < self.tol and grad_norm < 1e-4:
                    stall_count += 1
                    if stall_count >= 3:
                        converged = True
                        break
                else:
                    stall_count = 0
                prev_e = cur_e
            _tracked_eval(theta)
        elif self.optimizer_name == "spsa":
            opt_spsa = BatchedSPSAOptimizer(lr=max(self.lr, 0.12), c=0.08, seed=self.seed)
            theta = theta0.copy()
            for _ in range(budget_iter):
                theta, _ = opt_spsa.step_and_cost(_tracked_eval, theta)
                theta = np.asarray(theta, dtype=np.float64).reshape(-1)
            _tracked_eval(theta)
            converged = True

        # Exact ground energy benchmark when n_qubits <= 10
        exact_e0: float | None = None
        err: float | None = None
        if self._dense_hamiltonian is not None and self.n_qubits <= 10:
            exact_e0 = float(np.min(np.linalg.eigvalsh(self._dense_hamiltonian)))
            err = abs(best_e - exact_e0)

        # Compute optimal statevector if analytic statevector device
        opt_state: np.ndarray | None = None
        if isinstance(self.device, StatevectorDevice):
            tape = CircuitTape(num_wires=self.n_qubits)
            with tape:
                _apply_ansatz_on_wires(best_theta, range(self.n_qubits), self.ansatz, self.n_layers)
            opt_state, _ = self.device.statevector_and_tape(tape)

        shots_after = count_device_shots([self.device])
        device_delta = max(0, shots_after - shots_before)
        if self._bell_estimator is not None and hasattr(self._bell_estimator, "_backend"):
            guard = getattr(self._bell_estimator._backend, "budget_guard", None)
            if guard is not None:
                device_delta = max(device_delta, int(guard.consumed_shots))
        billed_shots = device_delta if device_delta > 0 else (est_shots_acc if shots_per_circ is not None else 0)

        n_qwc = len(self._qwc_groups)
        n_bf = len(self._bf_groups)
        ratio = (float(n_qwc) / float(n_bf)) if (n_bf > 0 and n_qwc > 0) else 1.0

        return VQEResult(
            energy=float(best_e),
            optimal_params=best_theta,
            history=history,
            exact_ground_energy=exact_e0,
            energy_error=err,
            billed_shots=int(billed_shots),
            bell_frame_groups=list(self._bf_groups),
            num_qwc_groups=n_qwc,
            circuit_reduction_ratio=ratio,
            optimal_state=opt_state,
            n_evals=n_evals,
            converged=converged,
        )

    solve = run


# ---------------------------------------------------------------------------
# 2. Excited-State Variational Quantum Deflation (VQD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQDResult:
    """Result container for :class:`ExcitedStateVQD` (Higgott et al. *Quantum* 2019)."""

    energies: list[float]
    deflated_costs: list[float]
    optimal_params: list[np.ndarray]
    overlaps: np.ndarray
    exact_energies: list[float] | None
    energy_errors: list[float] | None
    histories: list[list[float]]
    billed_shots: int


class ExcitedStateVQD:
    """Variational Quantum Deflation (Higgott et al. *Quantum* 2019).

    Sequentially finds ground state ``E_0`` and excited states ``E_1, ..., E_{k-1}`` by minimizing
    ``<psi(theta_k)| H |psi(theta_k)> + sum_{j < k} beta_j |<psi(theta_j)|psi(theta_k)>|^2``
    using exact statevector overlap or two-copy Destructive-Bell SWAP overlap.
    """

    def __init__(
        self,
        hamiltonian: Hamiltonian | PauliWord | Observable | Mapping[str, float] | np.ndarray,
        n_qubits: int | None = None,
        n_states: int = 2,
        beta: float | Sequence[float] = 5.0,
        n_layers: int = 2,
        device: Any = None,
        *,
        ansatz: str = "zz_brickwork",
        overlap_method: str = "auto",
        max_iter: int = 350,
        n_restarts: int = 3,
        seed: int = 2026,
    ) -> None:
        self.hamiltonian, self.n_qubits, self._dense_hamiltonian = _coerce_hamiltonian(
            hamiltonian, n_qubits
        )
        self.n_states = int(n_states)
        if self.n_states < 1 or self.n_states > (1 << self.n_qubits):
            raise ValueError(f"n_states must lie in [1, {1 << self.n_qubits}], got {n_states}")
        if isinstance(beta, (int, float, np.floating, np.integer)):
            self.betas = [float(beta)] * max(1, self.n_states - 1)
        else:
            self.betas = [float(b) for b in beta]
            if len(self.betas) < self.n_states - 1:
                raise ValueError(f"beta sequence length {len(self.betas)} < n_states - 1 ({self.n_states - 1})")
        self.n_layers = int(n_layers)
        self.ansatz = str(ansatz).strip().lower()
        self.num_params = _ansatz_param_count(self.n_qubits, self.ansatz, self.n_layers)
        self.overlap_method = str(overlap_method).strip().lower()
        if self.overlap_method not in ("auto", "exact", "destructive_bell"):
            raise ValueError(f"overlap_method must be 'auto', 'exact', or 'destructive_bell', got {overlap_method!r}")
        self.max_iter = max(1, int(max_iter))
        self.n_restarts = max(1, int(n_restarts))
        self.seed = int(seed)
        self.device: Any = (
            StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
            if device is None
            else device
        )

    def _statevector(self, theta: np.ndarray) -> np.ndarray:
        sim = (
            self.device
            if isinstance(self.device, StatevectorDevice)
            else StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
        )
        tape = CircuitTape(num_wires=self.n_qubits)
        with tape:
            _apply_ansatz_on_wires(theta, range(self.n_qubits), self.ansatz, self.n_layers)
        sv, _ = sim.statevector_and_tape(tape)
        return sv

    def _destructive_bell_overlap(self, theta_a: np.ndarray, theta_b: np.ndarray) -> float:
        """Evaluate ``|<psi(theta_a)|psi(theta_b)>|^2`` via 2-register Destructive-Bell SWAP measurement."""
        n = self.n_qubits
        shots = getattr(self.device, "shots", None)
        dev2 = StatevectorDevice(wires=2 * n, shots=shots, seed=self.seed)
        wa = tuple(range(n))
        wb = tuple(range(n, 2 * n))
        tape = CircuitTape(num_wires=2 * n)
        with tape:
            _apply_ansatz_on_wires(theta_a, wa, self.ansatz, self.n_layers)
            _apply_ansatz_on_wires(theta_b, wb, self.ansatz, self.n_layers)
            tape.measurements = [bell_overlap(wa, wb)]
        tape._single_return = True  # type: ignore[attr-defined]
        val = float(dev2.execute(tape))
        return float(np.clip(val, 0.0, 1.0))

    def _state_energy_and_grad(
        self,
        theta: np.ndarray,
        prev_states: Sequence[np.ndarray],
        betas: Sequence[float],
    ) -> tuple[float, np.ndarray]:
        """Exact statevector cost and analytic gradient for VQD objective."""
        tape = CircuitTape(num_wires=self.n_qubits)
        with tape:
            _apply_ansatz_on_wires(theta, range(self.n_qubits), self.ansatz, self.n_layers)
        psi, tangents = _state_and_tangents(tape, self.n_qubits)
        if self._dense_hamiltonian is not None:
            h_psi = self._dense_hamiltonian @ psi
        else:
            h_psi = apply_observable_to_state(psi, self.hamiltonian, self.n_qubits)

        energy = float(np.real(np.vdot(psi, h_psi)))
        cost = energy
        grad = np.zeros(self.num_params, dtype=np.float64)

        for k in range(self.num_params):
            grad[k] = 2.0 * float(np.real(np.vdot(tangents[k], h_psi)))

        for j, phi_j in enumerate(prev_states):
            ov = complex(np.vdot(phi_j, psi))
            ov_sq = float(np.real(ov * np.conj(ov)))
            bj = float(betas[j])
            cost += bj * ov_sq
            ov_conj = np.conj(ov)
            for k in range(self.num_params):
                d_ov = complex(np.vdot(phi_j, tangents[k]))
                grad[k] += bj * 2.0 * float(np.real(ov_conj * d_ov))

        return cost, grad

    def run(self) -> VQDResult:
        """Sequentially optimize ground and excited states using Variational Quantum Deflation."""
        rng = np.random.default_rng(self.seed)
        shots_before = count_device_shots([self.device])
        shots_per_circ = getattr(self.device, "shots", None)
        use_analytic = (
            isinstance(self.device, StatevectorDevice)
            and shots_per_circ is None
            and self.overlap_method != "destructive_bell"
        )

        found_params: list[np.ndarray] = []
        found_states: list[np.ndarray] = []
        energies: list[float] = []
        deflated_costs: list[float] = []
        histories: list[list[float]] = []

        for k in range(self.n_states):
            best_cost = float("inf")
            best_theta = np.zeros(self.num_params, dtype=np.float64)
            best_hist: list[float] = []

            restarts = 1 if k == 0 else self.n_restarts
            for r_idx in range(restarts):
                # Diversify initialization so excited states never start on the overlap stationary point
                scale = 0.5 if r_idx == 0 else math.pi * 0.5
                theta0 = rng.uniform(-scale, scale, size=self.num_params).astype(np.float64)
                hist_r: list[float] = []

                if use_analytic:
                    def _obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
                        c, g = self._state_energy_and_grad(x, found_states, self.betas)
                        hist_r.append(c)
                        return c, g

                    res = minimize(
                        _obj_and_grad,
                        theta0,
                        method="L-BFGS-B",
                        jac=True,
                        options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-9},
                    )
                    cand_theta = np.asarray(res.x, dtype=np.float64)
                    cand_cost = float(res.fun)
                else:
                    # Finite-shot or explicit Destructive-Bell overlap path
                    obs_ref = self.hamiltonian
                    wires_ref = tuple(range(self.n_qubits))
                    ansatz_ref = self.ansatz
                    layers_ref = self.n_layers

                    @qnode(self.device, cache=False)
                    def _en_qn(th: np.ndarray) -> Any:
                        _apply_ansatz_on_wires(th, wires_ref, ansatz_ref, layers_ref)
                        return expval(obs_ref)

                    def _cost_bell(x: np.ndarray) -> float:
                        val = float(_en_qn(x))
                        for j, prev_th in enumerate(found_params):
                            val += self.betas[j] * self._destructive_bell_overlap(prev_th, x)
                        hist_r.append(val)
                        return val

                    res = minimize(
                        _cost_bell,
                        theta0,
                        method="COBYLA",
                        options={"maxiter": self.max_iter, "rhobeg": 0.6},
                    )
                    cand_theta = np.asarray(res.x, dtype=np.float64)
                    cand_cost = float(res.fun)

                if cand_cost < best_cost:
                    best_cost = cand_cost
                    best_theta = cand_theta.copy()
                    best_hist = hist_r

            sv_k = self._statevector(best_theta)
            if self._dense_hamiltonian is not None:
                e_k = float(np.real(np.vdot(sv_k, self._dense_hamiltonian @ sv_k)))
            else:
                e_k = float(np.real(np.vdot(sv_k, apply_observable_to_state(sv_k, self.hamiltonian, self.n_qubits))))

            found_params.append(best_theta)
            found_states.append(sv_k)
            energies.append(e_k)
            deflated_costs.append(best_cost)
            histories.append(best_hist)

        # Pairwise overlap matrix |<psi_i | psi_j>|^2
        ov_mat = np.zeros((self.n_states, self.n_states), dtype=np.float64)
        for i in range(self.n_states):
            for j in range(self.n_states):
                ov_mat[i, j] = float(abs(np.vdot(found_states[i], found_states[j])) ** 2)

        exact_e: list[float] | None = None
        errs: list[float] | None = None
        if self._dense_hamiltonian is not None and self.n_qubits <= 10:
            evals = np.linalg.eigvalsh(self._dense_hamiltonian)
            exact_e = [float(evals[i]) for i in range(self.n_states)]
            errs = [abs(energies[i] - exact_e[i]) for i in range(self.n_states)]

        billed = max(0, count_device_shots([self.device]) - shots_before)
        return VQDResult(
            energies=energies,
            deflated_costs=deflated_costs,
            optimal_params=found_params,
            overlaps=ov_mat,
            exact_energies=exact_e,
            energy_errors=errs,
            histories=histories,
            billed_shots=int(billed),
        )

    solve = run


# ---------------------------------------------------------------------------
# 3. QAOA & Recursive QAOA (RQAOA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QAOAResult:
    """Result container for :class:`QAOA` combinatorial optimization."""

    best_bitstring: str
    best_solution: np.ndarray
    best_cost: float
    expected_cost: float
    optimal_gammas: np.ndarray
    optimal_betas: np.ndarray
    probabilities: np.ndarray
    correlations: np.ndarray
    single_z: np.ndarray
    exact_min_cost: float | None
    approximation_ratio: float | None
    history: list[float]
    billed_shots: int


class QAOA:
    """Quantum Approximate Optimization Algorithm over arbitrary QUBO or Ising Hamiltonians.

    Constructs exact depth-``p`` circuits with :func:`qmemnet.templates.subroutines.QAOALayer`.
    """

    def __init__(
        self,
        cost_qubo_or_hamiltonian: Hamiltonian | PauliWord | Mapping[str, float] | np.ndarray,
        p_layers: int = 2,
        device: Any = None,
        *,
        n_qubits: int | None = None,
        max_iter: int = 200,
        n_restarts: int = 3,
        seed: int = 2026,
    ) -> None:
        if int(p_layers) < 1:
            raise ValueError(f"p_layers must be >= 1, got {p_layers}")
        self.p_layers = int(p_layers)
        self.max_iter = max(1, int(max_iter))
        self.n_restarts = max(1, int(n_restarts))
        self.seed = int(seed)

        self._qubo_matrix: np.ndarray | None = None
        if isinstance(cost_qubo_or_hamiltonian, np.ndarray):
            arr = np.asarray(cost_qubo_or_hamiltonian, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"QUBO matrix must be square 2D, got shape {arr.shape}")
            self._qubo_matrix = arr.copy()
            self.cost_hamiltonian, _ = qubo_to_hamiltonian(arr)
            self.n_qubits = arr.shape[0] if n_qubits is None else int(n_qubits)
        else:
            self.cost_hamiltonian, self.n_qubits, _ = _coerce_hamiltonian(
                cost_qubo_or_hamiltonian, n_qubits
            )

        self.device: Any = (
            StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
            if device is None
            else device
        )

        # Precompute exact diagonal bitstring costs for fast post-selection and correlation readout
        self._diag_costs: np.ndarray | None = None
        if self.n_qubits <= 14:
            self._diag_costs = self._compute_diagonal_costs()

        ham_ref = self.cost_hamiltonian
        wires_ref = tuple(range(self.n_qubits))
        p_ref = self.p_layers

        @qnode(self.device, cache=False)
        def _cost_qn(params: np.ndarray) -> Any:
            gammas = params[:p_ref]
            betas = params[p_ref:]
            for w in wires_ref:
                Hadamard(w)
            for l_idx in range(p_ref):
                QAOALayer(gammas[l_idx], betas[l_idx], ham_ref, wires=wires_ref)
            return expval(ham_ref)

        @qnode(self.device, cache=False)
        def _probs_qn(params: np.ndarray) -> Any:
            gammas = params[:p_ref]
            betas = params[p_ref:]
            for w in wires_ref:
                Hadamard(w)
            for l_idx in range(p_ref):
                QAOALayer(gammas[l_idx], betas[l_idx], ham_ref, wires=wires_ref)
            return probs(wires_ref)

        self.cost_qnode: QNode = _cost_qn
        self.probs_qnode: QNode = _probs_qn

    def _compute_diagonal_costs(self) -> np.ndarray:
        n = self.n_qubits
        dim = 1 << n
        indices = np.arange(dim, dtype=np.int64)
        costs = np.zeros(dim, dtype=np.float64)
        for coeff, pw in zip(self.cost_hamiltonian.coeffs, self.cost_hamiltonian.ops):
            if not pw.paulis:
                costs += float(coeff)
                continue
            if all(sym == "Z" for sym in pw.paulis.values()):
                par = np.zeros(dim, dtype=np.int64)
                for w in pw.paulis:
                    par ^= (indices >> (n - 1 - w)) & 1
                costs += float(coeff) * np.where(par == 0, 1.0, -1.0)
            else:
                # Non-diagonal Hamiltonian: fall back to matrix diagonal
                return np.real(np.diag(self.cost_hamiltonian.matrix(range(n))))
        return costs

    @staticmethod
    def _correlations_from_probs(p_vec: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact ``<Z_i>`` and ``M_{ij} = <Z_i Z_j>`` from computational-basis probabilities."""
        dim = 1 << n
        indices = np.arange(dim, dtype=np.int64)
        # z_bits[i, x] in {+1, -1}
        z_bits = np.empty((n, dim), dtype=np.float64)
        for i in range(n):
            bits_i = (indices >> (n - 1 - i)) & 1
            z_bits[i] = np.where(bits_i == 0, 1.0, -1.0)
        single_z = z_bits @ p_vec
        corr = (z_bits * p_vec[None, :]) @ z_bits.T
        np.fill_diagonal(corr, 1.0)
        return single_z, 0.5 * (corr + corr.T)

    def run(
        self,
        initial_params: np.ndarray | Sequence[float] | None = None,
    ) -> QAOAResult:
        """Optimize QAOA angles ``(gammas, betas)`` and extract best solution & ``<Z_i Z_j>`` correlations."""
        rng = np.random.default_rng(self.seed)
        shots_before = count_device_shots([self.device])
        p = self.p_layers

        starts: list[np.ndarray] = []
        if initial_params is not None:
            arr = np.asarray(initial_params, dtype=np.float64).reshape(-1)
            if arr.size != 2 * p:
                raise ValueError(f"Expected {2 * p} QAOA parameters, got {arr.size}")
            starts.append(arr)
        else:
            # Linear adiabatic ramp initialization + seeded random restarts
            ramp_g = np.linspace(0.25, 0.85, p)
            ramp_b = np.linspace(0.55, 0.15, p)
            starts.append(np.concatenate([ramp_g, ramp_b]))
            for _ in range(self.n_restarts - 1):
                g_r = rng.uniform(0.05, math.pi, size=p)
                b_r = rng.uniform(0.05, 0.5 * math.pi, size=p)
                starts.append(np.concatenate([g_r, b_r]))

        best_exp = float("inf")
        best_params = starts[0].copy()
        best_hist: list[float] = []

        for s0 in starts:
            hist_s: list[float] = []

            def _eval(vec: np.ndarray) -> float:
                val = float(self.cost_qnode(vec))
                hist_s.append(val)
                return val

            res = minimize(
                _eval,
                s0,
                method="COBYLA",
                options={"maxiter": self.max_iter, "rhobeg": 0.4, "tol": 1e-6},
            )
            if float(res.fun) < best_exp:
                best_exp = float(res.fun)
                best_params = np.asarray(res.x, dtype=np.float64).copy()
                best_hist = hist_s

        p_vec = np.asarray(self.probs_qnode(best_params), dtype=np.float64).reshape(-1)
        p_sum = float(np.sum(p_vec))
        if p_sum > 0.0:
            p_vec = p_vec / p_sum

        single_z, corr = self._correlations_from_probs(p_vec, self.n_qubits)

        # Pick best bitstring among meaningfully supported QAOA samples (prob >= 0.01 * max_prob)
        max_p = float(np.max(p_vec))
        if self._diag_costs is not None:
            top_indices = np.flatnonzero(p_vec >= max(1e-6, 0.05 * max_p))
            if top_indices.size == 0:
                best_idx = int(np.argmax(p_vec))
            else:
                best_idx = int(top_indices[int(np.argmin(self._diag_costs[top_indices]))])
            best_cost = float(self._diag_costs[best_idx])
            exact_min = float(np.min(self._diag_costs))
            exact_max = float(np.max(self._diag_costs))
            if abs(exact_min) > 1e-12 and exact_min < 0.0:
                approx_ratio: float | None = float(best_cost / exact_min)
            elif abs(exact_max - exact_min) > 1e-12:
                approx_ratio = float((exact_max - best_cost) / (exact_max - exact_min))
            else:
                approx_ratio = 1.0
        else:
            best_idx = int(np.argmax(p_vec))
            best_cost = best_exp
            exact_min = None
            approx_ratio = None

        bstr = format(best_idx, f"0{self.n_qubits}b")
        sol_vec = np.array([1 if ch == "1" else 0 for ch in bstr], dtype=np.int64)
        billed = max(0, count_device_shots([self.device]) - shots_before)

        return QAOAResult(
            best_bitstring=bstr,
            best_solution=sol_vec,
            best_cost=best_cost,
            expected_cost=best_exp,
            optimal_gammas=best_params[:p].copy(),
            optimal_betas=best_params[p:].copy(),
            probabilities=p_vec,
            correlations=corr,
            single_z=single_z,
            exact_min_cost=exact_min,
            approximation_ratio=approx_ratio,
            history=best_hist,
            billed_shots=int(billed),
        )

    solve = run


@dataclass(frozen=True)
class RQAOAResult:
    """Result container for :class:`RecursiveQAOA` (Bravyi et al. *PRL* 2020)."""

    spins: np.ndarray
    bitstring: str
    solution: np.ndarray
    cost: float
    eliminations: list[tuple[int, int, int]]
    exact_min_cost: float | None
    approximation_ratio: float | None
    cut_value: float | None
    billed_shots: int


class RecursiveQAOA:
    """Recursive QAOA (Bravyi et al. *PRL* 2020).

    Iteratively runs depth-``p`` QAOA to compute ``M_{ij} = <Z_i Z_j>``, selects the strongest
    correlated edge ``(u, v) = argmax |M_{ij}|``, enforces ``z_u = sgn(M_{uv}) z_v`` to eliminate
    variable ``u`` until ``n <= n_cutoff``, solves the reduced instance exactly, and back-substitutes.
    """

    def __init__(
        self,
        cost_matrix: np.ndarray | Sequence[Sequence[float]],
        p_layers: int = 1,
        n_cutoff: int = 4,
        device: Any = None,
        *,
        matrix_type: str = "auto",
        seed: int = 2026,
    ) -> None:
        mat = np.asarray(cost_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
            raise ValueError(f"cost_matrix must be square with n >= 2, got shape {mat.shape}")
        self.cost_matrix = mat.copy()
        self.n_vars = mat.shape[0]
        self.p_layers = max(1, int(p_layers))
        self.n_cutoff = max(1, int(n_cutoff))
        self.device = device
        self.seed = int(seed)

        mtype = str(matrix_type).strip().lower()
        if mtype not in ("auto", "ising", "qubo", "maxcut"):
            raise ValueError(f"matrix_type must be 'auto', 'ising', 'qubo', or 'maxcut', got {matrix_type!r}")
        if mtype == "auto":
            self.matrix_type = "maxcut" if np.allclose(np.diag(mat), 0.0, atol=1e-12) else "qubo"
        else:
            self.matrix_type = mtype

    def _to_ising_params(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Convert ``cost_matrix`` to canonical Ising ``H(z) = sum_{i<j} J_{ij} z_i z_j + sum_i h_i z_i + c0``."""
        n = self.n_vars
        M = self.cost_matrix
        J = np.zeros((n, n), dtype=np.float64)
        h = np.zeros(n, dtype=np.float64)
        c0 = 0.0

        if self.matrix_type == "maxcut":
            W = 0.5 * (M + M.T)
            np.fill_diagonal(W, 0.0)
            for i in range(n):
                for j in range(i + 1, n):
                    wij = float(W[i, j])
                    if abs(wij) > 1e-15:
                        J[i, j] = 0.5 * wij
                        J[j, i] = 0.5 * wij
                        c0 -= 0.5 * wij
            return J, h, c0

        if self.matrix_type == "ising":
            W = 0.5 * (M + M.T)
            h = np.diag(M).copy()
            np.fill_diagonal(W, 0.0)
            return W, h, 0.0

        # QUBO: x_i = (1 - z_i)/2
        for i in range(n):
            qii = float(M[i, i])
            c0 += 0.5 * qii
            h[i] -= 0.5 * qii
            for j in range(i + 1, n):
                wij = float(M[i, j] + M[j, i])
                if abs(wij) > 1e-15:
                    c0 += 0.25 * wij
                    h[i] -= 0.25 * wij
                    h[j] -= 0.25 * wij
                    J[i, j] = 0.25 * wij
                    J[j, i] = 0.25 * wij
        return J, h, c0

    @staticmethod
    def _ising_to_hamiltonian(J: np.ndarray, h: np.ndarray, c0: float) -> Hamiltonian:
        m = h.size
        coeffs: list[float] = []
        ops: list[PauliWord] = []
        if abs(c0) > 1e-15:
            coeffs.append(float(c0))
            ops.append(PauliWord({}, 1.0))
        for i in range(m):
            if abs(h[i]) > 1e-15:
                coeffs.append(float(h[i]))
                ops.append(PauliWord({i: "Z"}, 1.0))
        for i in range(m):
            for j in range(i + 1, m):
                if abs(J[i, j]) > 1e-15:
                    coeffs.append(float(J[i, j]))
                    ops.append(PauliWord({i: "Z", j: "Z"}, 1.0))
        return Hamiltonian(coeffs, ops)

    @staticmethod
    def _eval_ising(z: np.ndarray, J: np.ndarray, h: np.ndarray, c0: float) -> float:
        zf = z.astype(np.float64)
        return float(0.5 * (zf @ J @ zf) + np.dot(h, zf) + c0)

    def _solve_exact_ising(self, J: np.ndarray, h: np.ndarray, c0: float) -> tuple[np.ndarray, float]:
        m = h.size
        dim = 1 << m
        best_e = float("inf")
        best_z = np.ones(m, dtype=np.int64)
        for idx in range(dim):
            z = np.array([1 if ((idx >> (m - 1 - k)) & 1) == 0 else -1 for k in range(m)], dtype=np.int64)
            e = self._eval_ising(z, J, h, c0)
            if e < best_e:
                best_e = e
                best_z = z
        return best_z, best_e

    def run(self) -> RQAOAResult:
        """Execute recursive variable elimination and exact back-substitution."""
        J_orig, h_orig, c0_orig = self._to_ising_params()
        J = J_orig.copy()
        h = h_orig.copy()
        c0 = float(c0_orig)
        active = list(range(self.n_vars))
        eliminations: list[tuple[int, int, int]] = []
        total_shots = 0

        step_idx = 0
        while len(active) > self.n_cutoff:
            m = len(active)
            ham = self._ising_to_hamiltonian(J, h, c0)
            sub_dev = (
                StatevectorDevice(wires=m, shots=None, seed=self.seed + step_idx)
                if self.device is None
                else self.device
            )
            qaoa_res = QAOA(
                ham,
                p_layers=self.p_layers,
                device=sub_dev,
                n_qubits=m,
                max_iter=150,
                n_restarts=2,
                seed=self.seed + step_idx,
            ).run()
            total_shots += qaoa_res.billed_shots
            corr = qaoa_res.correlations

            # Pick edge (u, v) with largest |M_{uv}| among active coupled edges
            best_pair: tuple[int, int] | None = None
            best_abs = -1.0
            for i in range(m):
                for j in range(i + 1, m):
                    if abs(J[i, j]) > 1e-12:
                        val = abs(float(corr[i, j]))
                        if val > best_abs:
                            best_abs = val
                            best_pair = (i, j)
            if best_pair is None:
                best_pair = (0, 1)

            u, v = best_pair
            sign = 1 if float(corr[u, v]) >= 0.0 else -1
            eliminations.append((active[u], active[v], sign))

            # Substitute z_u = sign * z_v into H(z)
            c0 += sign * float(J[u, v])
            h[v] += sign * float(h[u])
            for w in range(m):
                if w != u and w != v:
                    delta = sign * float(J[u, w])
                    J[v, w] += delta
                    J[w, v] += delta

            keep = [idx for idx in range(m) if idx != u]
            J = J[np.ix_(keep, keep)]
            h = h[keep]
            active = [active[idx] for idx in keep]
            step_idx += 1

        # Exact base-case solve on <= n_cutoff variables
        z_base, _ = self._solve_exact_ising(J, h, c0)
        spin_map: dict[int, int] = {orig: int(val) for orig, val in zip(active, z_base)}

        # Back-substitute in reverse elimination order
        for orig_u, orig_v, sign in reversed(eliminations):
            spin_map[orig_u] = int(sign * spin_map[orig_v])

        spins = np.array([spin_map[i] for i in range(self.n_vars)], dtype=np.int64)
        sol_bin = ((1 - spins) // 2).astype(np.int64)
        bstr = "".join("1" if b == 1 else "0" for b in sol_bin)
        cost = self._eval_ising(spins, J_orig, h_orig, c0_orig)

        exact_min: float | None = None
        approx_ratio: float | None = None
        if self.n_vars <= 12:
            _, exact_min = self._solve_exact_ising(J_orig, h_orig, c0_orig)
            if abs(exact_min) > 1e-12 and exact_min < 0.0:
                approx_ratio = float(cost / exact_min)
            else:
                approx_ratio = 1.0 if abs(cost - exact_min) < 1e-9 else None

        cut_val: float | None = None
        if self.matrix_type == "maxcut":
            cut_val = float(-cost)

        return RQAOAResult(
            spins=spins,
            bitstring=bstr,
            solution=sol_bin,
            cost=cost,
            eliminations=eliminations,
            exact_min_cost=exact_min,
            approximation_ratio=approx_ratio,
            cut_value=cut_val,
            billed_shots=int(total_shots),
        )

    solve = run


RQAOA = RecursiveQAOA


# ---------------------------------------------------------------------------
# 4. Quantum Imaginary Time Evolution (QITE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QITEResult:
    """Result container for :class:`QITE` (Motta et al. *Nature Physics* 2020)."""

    energy: float
    energies: list[float]
    times: list[float]
    final_state: np.ndarray
    optimal_params: np.ndarray | None
    exact_ground_energy: float | None
    energy_error: float | None
    step_method: str
    monotonic: bool


class QITE:
    """Quantum Imaginary Time Evolution (Motta et al. *Nature Physics* 2020).

    Propagates ``|psi(tau + dtau)> propto exp(-dtau * H) |psi(tau)>`` either via:
    - ``step_method="exact_normalized"``: exact imaginary-time step ``expm(-dtau * H)`` + normalization.
    - ``step_method="variational_mclachlan"``: McLachlan variational principle ``A(theta) dtheta/dtau = C(theta)``
      using the exact Fubini-Study metric tensor ``A = g(theta)`` and ``C = -0.5 * grad E(theta)``.
    """

    def __init__(
        self,
        hamiltonian: Hamiltonian | PauliWord | Observable | Mapping[str, float] | np.ndarray,
        n_qubits: int | None = None,
        beta_total: float = 1.5,
        n_steps: int = 15,
        step_method: str = "exact_normalized",
        *,
        ansatz: str = "zz_brickwork",
        n_layers: int = 2,
        reg: float = 1e-4,
        initial_state: np.ndarray | None = None,
        initial_params: np.ndarray | Sequence[float] | None = None,
        seed: int = 2026,
    ) -> None:
        self.hamiltonian, self.n_qubits, self._dense_hamiltonian = _coerce_hamiltonian(
            hamiltonian, n_qubits
        )
        if float(beta_total) <= 0.0:
            raise ValueError(f"beta_total must be > 0, got {beta_total}")
        if int(n_steps) < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        method = str(step_method).strip().lower()
        if method not in ("exact_normalized", "variational_mclachlan"):
            raise ValueError(
                f"step_method must be 'exact_normalized' or 'variational_mclachlan', got {step_method!r}"
            )
        self.beta_total = float(beta_total)
        self.n_steps = int(n_steps)
        self.step_method = method
        self.ansatz = str(ansatz).strip().lower()
        self.n_layers = int(n_layers)
        self.reg = float(reg)
        self.initial_state = None if initial_state is None else np.asarray(initial_state, dtype=np.complex128).copy()
        self.initial_params = None if initial_params is None else np.asarray(initial_params, dtype=np.float64).reshape(-1).copy()
        self.seed = int(seed)
        self.num_params = _ansatz_param_count(self.n_qubits, self.ansatz, self.n_layers)

    def _eval_state_energy(self, psi: np.ndarray) -> float:
        if self._dense_hamiltonian is not None:
            return float(np.real(np.vdot(psi, self._dense_hamiltonian @ psi)))
        return float(np.real(np.vdot(psi, apply_observable_to_state(psi, self.hamiltonian, self.n_qubits))))

    def _mclachlan_velocity(self, theta: np.ndarray, dev: StatevectorDevice) -> tuple[np.ndarray, float]:
        """Solve exact McLachlan variational equation ``(g(theta) + reg * I) theta_dot = -0.5 * grad E(theta)``."""
        tape = CircuitTape(num_wires=self.n_qubits)
        with tape:
            _apply_ansatz_on_wires(theta, range(self.n_qubits), self.ansatz, self.n_layers)
            tape.measurements = [expval(self.hamiltonian if len(self.hamiltonian) > 0 else Observable(
                matrix=self._dense_hamiltonian,  # type: ignore[arg-type]
                bound=max(float(np.max(np.abs(np.linalg.eigvalsh(self._dense_hamiltonian)))), 1e-12),  # type: ignore[arg-type]
            ))]
        tape._single_return = True  # type: ignore[attr-defined]

        # Exact A(theta) = Fubini-Study metric tensor g_full(theta)
        a_mat = qng_metric_tensor(tape, dev, approx="full", reg=self.reg)
        # Exact C(theta) = -0.5 * grad E(theta)
        grad_e = adjoint_diff(tape, dev).reshape(-1)
        c_vec = -0.5 * grad_e
        try:
            theta_dot = np.linalg.solve(a_mat, c_vec)
        except np.linalg.LinAlgError:
            theta_dot, _, _, _ = np.linalg.lstsq(a_mat, c_vec, rcond=None)

        sv, _ = dev.statevector_and_tape(tape)
        energy = self._eval_state_energy(sv)
        return theta_dot, energy

    def run(self) -> QITEResult:
        """Execute QITE imaginary-time propagation from ``tau = 0`` to ``beta_total``."""
        dt = self.beta_total / float(self.n_steps)
        times = [k * dt for k in range(self.n_steps + 1)]
        exact_e0: float | None = None
        if self._dense_hamiltonian is not None and self.n_qubits <= 10:
            exact_e0 = float(np.min(np.linalg.eigvalsh(self._dense_hamiltonian)))

        if self.step_method == "exact_normalized":
            if self._dense_hamiltonian is None:
                raise ValueError("exact_normalized QITE requires n_qubits <= 10 (dense propagator)")
            dim = 1 << self.n_qubits
            if self.initial_state is not None:
                psi = self.initial_state.reshape(-1)
                if psi.size != dim:
                    raise ValueError(f"initial_state length {psi.size} != 2^n = {dim}")
                psi = psi / np.linalg.norm(psi)
            else:
                # Uniform superposition |+>^{x n} overlaps all symmetry sectors generically
                psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)

            prop = expm(-dt * self._dense_hamiltonian)
            energies = [self._eval_state_energy(psi)]
            for _ in range(self.n_steps):
                psi = prop @ psi
                norm = float(np.linalg.norm(psi))
                if norm <= 1e-30:
                    raise RuntimeError("QITE state norm vanished during imaginary-time propagation")
                psi = psi / norm
                energies.append(self._eval_state_energy(psi))

            mono = all(energies[i + 1] <= energies[i] + 1e-10 for i in range(len(energies) - 1))
            err = None if exact_e0 is None else abs(energies[-1] - exact_e0)
            return QITEResult(
                energy=energies[-1],
                energies=energies,
                times=times,
                final_state=psi,
                optimal_params=None,
                exact_ground_energy=exact_e0,
                energy_error=err,
                step_method=self.step_method,
                monotonic=mono,
            )

        # Variational McLachlan QITE: RK2 midpoint integration with monotonic energy safeguard
        dev = StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
        rng = np.random.default_rng(self.seed)
        if self.initial_params is not None:
            theta = self.initial_params.copy()
        else:
            # Start near |+>^{x n} with small symmetry-breaking perturbations so A(theta) is well-conditioned
            theta = rng.uniform(-0.25, 0.25, size=self.num_params).astype(np.float64)
            theta[: self.n_qubits] += 0.5 * math.pi

        def _state_of(th: np.ndarray) -> np.ndarray:
            tp = CircuitTape(num_wires=self.n_qubits)
            with tp:
                _apply_ansatz_on_wires(th, range(self.n_qubits), self.ansatz, self.n_layers)
            sv, _ = dev.statevector_and_tape(tp)
            return sv

        cur_sv = _state_of(theta)
        cur_e = self._eval_state_energy(cur_sv)
        energies = [cur_e]

        sub_steps = 2
        sub_dt = dt / float(sub_steps)
        for _ in range(self.n_steps):
            for _ in range(sub_steps):
                k1, e0 = self._mclachlan_velocity(theta, dev)
                # Cap extreme parameter velocity near metric singularities
                v_norm = float(np.linalg.norm(k1))
                if v_norm > 20.0:
                    k1 = k1 * (20.0 / v_norm)
                mid = theta + 0.5 * sub_dt * k1
                k2, _ = self._mclachlan_velocity(mid, dev)
                v2_norm = float(np.linalg.norm(k2))
                if v2_norm > 20.0:
                    k2 = k2 * (20.0 / v2_norm)

                step_scale = 1.0
                accepted = False
                for _bt in range(6):
                    cand = theta + (step_scale * sub_dt) * k2
                    cand_sv = _state_of(cand)
                    cand_e = self._eval_state_energy(cand_sv)
                    if cand_e <= e0 + 1e-11:
                        theta = cand
                        cur_sv = cand_sv
                        cur_e = cand_e
                        accepted = True
                        break
                    step_scale *= 0.5
                if not accepted:
                    # Fallback Euler descent along k1
                    cand = theta + (0.25 * sub_dt) * k1
                    cand_sv = _state_of(cand)
                    cand_e = self._eval_state_energy(cand_sv)
                    if cand_e <= e0 + 1e-11:
                        theta = cand
                        cur_sv = cand_sv
                        cur_e = cand_e
            energies.append(cur_e)

        mono = all(energies[i + 1] <= energies[i] + 1e-10 for i in range(len(energies) - 1))
        err = None if exact_e0 is None else abs(energies[-1] - exact_e0)
        return QITEResult(
            energy=energies[-1],
            energies=energies,
            times=times,
            final_state=cur_sv,
            optimal_params=theta.copy(),
            exact_ground_energy=exact_e0,
            energy_error=err,
            step_method=self.step_method,
            monotonic=mono,
        )

    solve = run


# ---------------------------------------------------------------------------
# 5. Variational Quantum Linear Solver (VQLS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQLSResult:
    """Result container for :class:`VQLS` (Bravo-Prieto et al. *Quantum* 2023)."""

    solution_state: np.ndarray
    solution_vector: np.ndarray
    cost: float
    fidelity: float
    relative_residual: float
    optimal_params: np.ndarray
    history: list[float]
    lcu_terms: dict[str, complex]
    billed_shots: int


class VQLS:
    """Variational Quantum Linear Solver (Bravo-Prieto et al. *Quantum* 2023).

    Minimizes the normalized global projection cost:
        ``C_G(theta) = 1 - |<b| A |psi(theta)>|^2 / <psi(theta)| A^dag A |psi(theta)>``
    so that ``|psi(theta*)> propto A^{-1} |b>``.
    """

    def __init__(
        self,
        A: np.ndarray | Sequence[Sequence[complex]],
        b: np.ndarray | Sequence[complex],
        n_layers: int = 2,
        device: Any = None,
        *,
        ansatz: str = "hardware_efficient",
        max_iter: int = 350,
        n_restarts: int = 3,
        seed: int = 2026,
    ) -> None:
        a_raw = np.asarray(A, dtype=np.complex128)
        b_raw = np.asarray(b, dtype=np.complex128).reshape(-1)
        if a_raw.ndim != 2 or a_raw.shape[0] != a_raw.shape[1]:
            raise ValueError(f"A must be a square 2D matrix, got shape {a_raw.shape}")
        d = a_raw.shape[0]
        if b_raw.size != d:
            raise ValueError(f"Dimension mismatch: A is {a_raw.shape}, b has length {b_raw.size}")
        b_norm = float(np.linalg.norm(b_raw))
        if b_norm < 1e-15:
            raise ValueError("Right-hand side vector b must be non-zero")

        self.orig_dim = d
        self.n_qubits = max(1, int(math.ceil(math.log2(max(2, d)))))
        pad_dim = 1 << self.n_qubits

        if pad_dim == d:
            self.A_pad = a_raw.copy()
            self.b_pad = b_raw.copy()
        else:
            self.A_pad = np.eye(pad_dim, dtype=np.complex128)
            self.A_pad[:d, :d] = a_raw
            self.b_pad = np.zeros(pad_dim, dtype=np.complex128)
            self.b_pad[:d] = b_raw

        self.A_orig = a_raw.copy()
        self.b_orig = b_raw.copy()
        self.b_norm = b_norm
        self.b_state = self.b_pad / float(np.linalg.norm(self.b_pad))
        self.Adag_A = self.A_pad.conj().T @ self.A_pad
        self.Adag_b = self.A_pad.conj().T @ self.b_state

        self.n_layers = max(1, int(n_layers))
        self.ansatz = str(ansatz).strip().lower()
        self.num_params = _ansatz_param_count(self.n_qubits, self.ansatz, self.n_layers)
        self.max_iter = max(1, int(max_iter))
        self.n_restarts = max(1, int(n_restarts))
        self.seed = int(seed)
        self.device: Any = (
            StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
            if device is None
            else device
        )

        # Pauli LCU decomposition A = sum_l c_l P_l (for n_qubits <= 6)
        self.lcu_terms: dict[str, complex] = (
            _pauli_decompose_matrix(self.A_pad) if self.n_qubits <= 6 else {}
        )

    def _cost_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        tape = CircuitTape(num_wires=self.n_qubits)
        with tape:
            _apply_ansatz_on_wires(theta, range(self.n_qubits), self.ansatz, self.n_layers)
        psi, tangents = _state_and_tangents(tape, self.n_qubits)

        a_psi = self.A_pad @ psi
        u = complex(np.vdot(self.b_state, a_psi))
        num = float(np.real(u * np.conj(u)))
        den = float(np.real(np.vdot(a_psi, a_psi)))
        if den < 1e-18:
            return 1.0, np.zeros(self.num_params, dtype=np.float64)

        cost = float(max(0.0, 1.0 - num / den))
        grad = np.zeros(self.num_params, dtype=np.float64)
        u_conj = np.conj(u)
        adag_a_psi = self.Adag_A @ psi
        for k in range(self.num_params):
            dpsi = tangents[k]
            d_u = complex(np.vdot(self.Adag_b, dpsi))
            d_num = 2.0 * float(np.real(u_conj * d_u))
            d_den = 2.0 * float(np.real(np.vdot(adag_a_psi, dpsi)))
            grad[k] = -(d_num * den - num * d_den) / (den * den)
        return cost, grad

    def run(
        self,
        initial_params: np.ndarray | Sequence[float] | None = None,
    ) -> VQLSResult:
        """Optimize variational circuit so ``|psi(theta*)> propto A^{-1}|b>``."""
        rng = np.random.default_rng(self.seed)
        shots_before = count_device_shots([self.device])

        starts: list[np.ndarray] = []
        if initial_params is not None:
            arr = np.asarray(initial_params, dtype=np.float64).reshape(-1)
            if arr.size != self.num_params:
                raise ValueError(f"Expected {self.num_params} parameters, got {arr.size}")
            starts.append(arr)
        else:
            for _ in range(self.n_restarts):
                starts.append(rng.uniform(-math.pi, math.pi, size=self.num_params).astype(np.float64))

        best_cost = float("inf")
        best_theta = starts[0].copy()
        best_hist: list[float] = []

        for s0 in starts:
            hist_s: list[float] = []

            def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
                c, g = self._cost_and_grad(x)
                hist_s.append(c)
                return c, g

            res = minimize(
                _obj,
                s0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.max_iter, "ftol": 1e-14, "gtol": 1e-10},
            )
            if float(res.fun) < best_cost:
                best_cost = float(res.fun)
                best_theta = np.asarray(res.x, dtype=np.float64).copy()
                best_hist = hist_s
            if best_cost < 1e-10:
                break

        sim = StatevectorDevice(wires=self.n_qubits, shots=None, seed=self.seed)
        tape = CircuitTape(num_wires=self.n_qubits)
        with tape:
            _apply_ansatz_on_wires(best_theta, range(self.n_qubits), self.ansatz, self.n_layers)
        psi_pad, _ = sim.statevector_and_tape(tape)

        psi_orig = psi_pad[: self.orig_dim].copy()
        nrm = float(np.linalg.norm(psi_orig))
        if nrm > 1e-15:
            psi_orig /= nrm

        # Optimal complex scalar alpha minimizing ||A (alpha |psi>) - b||_2
        a_psi = self.A_orig @ psi_orig
        denom = complex(np.vdot(a_psi, a_psi))
        alpha = complex(np.vdot(a_psi, self.b_orig) / denom) if abs(denom) > 1e-18 else 0.0 + 0.0j
        x_est = alpha * psi_orig
        rel_res = float(np.linalg.norm(self.A_orig @ x_est - self.b_orig) / self.b_norm)

        # Exact reference fidelity |<x_true | psi*>|^2
        try:
            x_true = np.linalg.solve(self.A_orig, self.b_orig)
        except np.linalg.LinAlgError:
            x_true, _, _, _ = np.linalg.lstsq(self.A_orig, self.b_orig, rcond=None)
        x_true_norm = float(np.linalg.norm(x_true))
        if x_true_norm > 1e-15:
            x_true_state = x_true / x_true_norm
            fidelity = float(abs(np.vdot(x_true_state, psi_orig)) ** 2)
        else:
            fidelity = 0.0

        if np.allclose(np.imag(self.A_orig), 0.0) and np.allclose(np.imag(self.b_orig), 0.0):
            x_est = np.real(x_est)

        billed = max(0, count_device_shots([self.device]) - shots_before)
        return VQLSResult(
            solution_state=psi_orig,
            solution_vector=x_est,
            cost=float(best_cost),
            fidelity=fidelity,
            relative_residual=rel_res,
            optimal_params=best_theta,
            history=best_hist,
            lcu_terms=self.lcu_terms,
            billed_shots=int(billed),
        )

    solve = run


__all__ = [
    "ExcitedStateVQD",
    "QAOA",
    "QAOAResult",
    "QITE",
    "QITEResult",
    "RQAOA",
    "RQAOAResult",
    "RecursiveQAOA",
    "VQDResult",
    "VQE",
    "VQEResult",
    "VQLS",
    "VQLSResult",
    "maxcut_hamiltonian",
    "maxcut_qubo",
    "qubo_to_hamiltonian",
]
