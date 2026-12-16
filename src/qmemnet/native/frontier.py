"""Frontier Native QDL: Exact Symmetry-Equivariant Layers (Z2/SU2/Sn), Quantum Reservoir Computing & MPS/TTN/MERA."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..backends.base import QuantumDevice
from ..ops import IsingXX, IsingYY, IsingZZ, RX, RY, RZ, _normalize_wires
from .containers import NativeQuantumLayer
from .state_tensor import QuantumStateTensor, coerce_state_tensor


def _pauli_kron(n: int, paulis: dict[int, str]) -> np.ndarray:
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }
    acc = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for q in range(n):
        acc = np.kron(acc, mats[paulis.get(q, "I")])
    return acc


def _random_haar_su2(rng: np.random.Generator) -> np.ndarray:
    """Sample an exact Haar-uniform ``V in SU(2)`` via Mezzadri QR decomposition."""
    z = rng.normal(size=(2, 2)) + 1.0j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.where(np.abs(d) > 1e-15, np.abs(d), 1.0)
    u = q * ph[None, :]
    det = np.linalg.det(u)
    return (u / np.sqrt(det)).astype(np.complex128)


def _tensor_power(u: np.ndarray, n: int) -> np.ndarray:
    acc = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for _ in range(n):
        acc = np.kron(acc, u)
    return acc


def _qubit_permutation_matrix(perm: Sequence[int]) -> np.ndarray:
    """Build exact ``2^n x 2^n`` unitary ``P_perm`` permuting qubit wire ``i -> perm[i]``."""
    n = len(perm)
    dim = 1 << n
    p_mat = np.zeros((dim, dim), dtype=np.complex128)
    for idx in range(dim):
        bits = [(idx >> (n - 1 - q)) & 1 for q in range(n)]
        new_bits = [0] * n
        for src_q, dst_q in enumerate(perm):
            new_bits[dst_q] = bits[src_q]
        out_idx = 0
        for b in new_bits:
            out_idx = (out_idx << 1) | b
        p_mat[out_idx, idx] = 1.0 + 0.0j
    return p_mat


# ---------------------------------------------------------------------------
# 1. QuantumEquivariantLayer — Exact Z2, SU(2), and S_n Symmetry Preservation
# ---------------------------------------------------------------------------


class QuantumEquivariantLayer(NativeQuantumLayer):
    """Exact symmetry-preserving native quantum layer satisfying ``||[U(theta), S_g]||_F < 1e-12``.

    Supported exact symmetry groups:
    - ``"Z2"``: Bit-flip symmetry ``S = X^{tensor n}`` via generators ``{X_i, X_i X_j, Y_i Y_j + Z_i Z_j}``.
    - ``"SU2"``: Global ``SU(2)`` rotation invariance ``S_V = V^{tensor n}`` via isotropic Heisenberg
      exchange ``exp(-i theta/2 (X_i X_j + Y_i Y_j + Z_i Z_j))`` (exact zero-Trotter-error product!).
    - ``"permutation"``: Full ``S_n`` permutation equivariance ``[U(theta), P_pi] = 0`` via tied global
      single-qubit rotations and all-to-all tied ``IsingZZ`` & ``IsingXX`` couplings.
    """

    def __init__(
        self,
        wires: int | Sequence[int],
        *,
        symmetry: str = "Z2",
        n_layers: int = 1,
    ) -> None:
        if isinstance(wires, (int, np.integer)) and not isinstance(wires, bool):
            n = int(wires)
            if n < 2:
                raise ValueError(f"QuantumEquivariantLayer requires >= 2 wires, got {n}")
            w = tuple(range(n))
        else:
            w = _normalize_wires(wires)
            if len(w) < 2:
                raise ValueError(f"QuantumEquivariantLayer requires >= 2 wires, got {w}")

        sym_raw = str(symmetry).strip()
        sym_norm = sym_raw.upper()
        if sym_norm == "Z2":
            sym = "Z2"
        elif sym_norm == "SU2":
            sym = "SU2"
        elif sym_norm in ("PERMUTATION", "SN", "S_N"):
            sym = "permutation"
        else:
            raise ValueError(f"symmetry must be 'Z2', 'SU2', or 'permutation', got {symmetry!r}")

        nl = int(n_layers)
        if nl < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")

        self.wires: tuple[int, ...] = w
        self.symmetry: str = sym
        self.n_layers: int = nl
        n = len(w)

        even_pos = [(i, i + 1) for i in range(0, n - 1, 2)]
        odd_pos = [(i, i + 1) for i in range(1, n - 1, 2)]
        ring_pos = [(n - 1, 0)] if n >= 3 else []
        self._adj_pos: tuple[tuple[int, int], ...] = tuple(even_pos + odd_pos)
        self._su2_pos: tuple[tuple[int, int], ...] = tuple(even_pos + odd_pos + ring_pos)
        self._all_pos: tuple[tuple[int, int], ...] = tuple((i, j) for i in range(n) for j in range(i + 1, n))

        if self.symmetry == "Z2":
            # Per layer: n RX angles + 2 angles per adjacent pair (XX and tied YY+ZZ)
            self._params_per_layer: int = n + 2 * len(self._adj_pos)
        elif self.symmetry == "SU2":
            # Per layer: 1 isotropic Heisenberg exchange angle per bond
            self._params_per_layer = len(self._su2_pos)
        else:
            # Permutation S_n: tied global RX, RY, RZ + tied all-to-all ZZ + tied all-to-all XX
            self._params_per_layer = 5

        self._num_params: int = self.n_layers * self._params_per_layer

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return len(self.wires)

    @property
    def out_qubits(self) -> int:
        return len(self.wires)

    def apply_to_tape(
        self,
        wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        w = _normalize_wires(wires, expected=len(self.wires))
        theta = self._validate_params(params)
        idx = 0

        for _ in range(self.n_layers):
            if self.symmetry == "Z2":
                for q in w:
                    RX(float(theta[idx]), q)
                    idx += 1
                for a, b in self._adj_pos:
                    xx_ang = float(theta[idx])
                    yz_ang = float(theta[idx + 1])
                    idx += 2
                    IsingXX(xx_ang, [w[a], w[b]])
                    # [Y_a Y_b, Z_a Z_b] = 0 => exact exp(-i * yz/2 * (YY + ZZ)) = IsingYY(yz) @ IsingZZ(yz)
                    IsingYY(yz_ang, [w[a], w[b]])
                    IsingZZ(yz_ang, [w[a], w[b]])
            elif self.symmetry == "SU2":
                for a, b in self._su2_pos:
                    ang = float(theta[idx])
                    idx += 1
                    # [XX, YY] = [XX, ZZ] = [YY, ZZ] = 0 => exact exp(-i * ang/2 * (XX + YY + ZZ))
                    IsingXX(ang, [w[a], w[b]])
                    IsingYY(ang, [w[a], w[b]])
                    IsingZZ(ang, [w[a], w[b]])
            else:
                rx_ang = float(theta[idx])
                ry_ang = float(theta[idx + 1])
                rz_ang = float(theta[idx + 2])
                zz_ang = float(theta[idx + 3])
                xx_ang = float(theta[idx + 4])
                idx += 5
                for q in w:
                    RX(rx_ang, q)
                    RY(ry_ang, q)
                    RZ(rz_ang, q)
                for a, b in self._all_pos:
                    IsingZZ(zz_ang, [w[a], w[b]])
                for a, b in self._all_pos:
                    IsingXX(xx_ang, [w[a], w[b]])
        return w

    def verify_equivariance(
        self,
        params: Sequence[Any] | np.ndarray,
        *,
        n_samples: int = 5,
        seed: int = 0,
    ) -> float:
        """Return exact max Frobenius commutator norm ``max_g ||[U(theta), S_g]||_F`` (exact ``< 1e-12``)."""
        u_mat = self.unitary_matrix(params)
        n = len(self.wires)
        rng = np.random.default_rng(int(seed))
        max_err = 0.0

        if self.symmetry == "Z2":
            s_z2 = _pauli_kron(n, {q: "X" for q in range(n)})
            comm = u_mat @ s_z2 - s_z2 @ u_mat
            max_err = float(np.linalg.norm(comm, ord="fro"))
        elif self.symmetry == "SU2":
            for _ in range(max(1, int(n_samples))):
                v = _random_haar_su2(rng)
                s_v = _tensor_power(v, n)
                comm = u_mat @ s_v - s_v @ u_mat
                max_err = max(max_err, float(np.linalg.norm(comm, ord="fro")))
        else:
            # Verify all adjacent transpositions (generating S_n) plus random permutations
            perms: list[list[int]] = []
            for i in range(n - 1):
                p = list(range(n))
                p[i], p[i + 1] = p[i + 1], p[i]
                perms.append(p)
            for _ in range(max(1, int(n_samples))):
                perms.append([int(x) for x in rng.permutation(n)])
            for p in perms:
                s_p = _qubit_permutation_matrix(p)
                comm = u_mat @ s_p - s_p @ u_mat
                max_err = max(max_err, float(np.linalg.norm(comm, ord="fro")))

        return float(max_err)


# ---------------------------------------------------------------------------
# 2. QuantumReservoirComputer (QRC) — Fixed TFIM Dynamics + Closed-Form Readout
# ---------------------------------------------------------------------------


class QuantumReservoirComputer:
    """Quantum Reservoir Computer (Fujii-Nakajima Phys. Rev. Appl. 2017) with ZERO quantum circuit backprop.

    Evolves an ``n``-qubit reservoir under a fixed random Transverse-Field Ising Hamiltonian
    ``U_res = exp(-i H_TFIM tau)`` while injecting temporal sequence inputs via CPTP partial reset
    on wire 0 and extracting rich nonlinear multi-qubit Pauli observable features for closed-form
    ridge or Ojanvu optical linear readout (0 quantum gradient shots!).
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        evolution_time: float = 1.0,
        n_steps: int = 4,
        seed: int = 0,
        device: QuantumDevice | str | None = None,
    ) -> None:
        n = int(n_qubits)
        if n < 2 or n > 8:
            raise ValueError(f"QuantumReservoirComputer supports 2 <= n_qubits <= 8, got {n_qubits}")
        tau = float(evolution_time)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"evolution_time must be finite and > 0, got {evolution_time}")
        ns = int(n_steps)
        if ns < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")

        self.n_qubits: int = n
        self.evolution_time: float = tau
        self.n_steps: int = ns
        self.seed: int = int(seed)
        self.device: Any = device

        rng = np.random.default_rng(self.seed)
        dim = 1 << n
        h_mat = np.zeros((dim, dim), dtype=np.complex128)

        # Random transverse-field Ising couplings J_ij Z_i Z_j + h_i X_i + g_i Z_i
        self._j_couplings: dict[tuple[int, int], float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                j_val = float(rng.uniform(-1.0, 1.0))
                self._j_couplings[(i, j)] = j_val
                h_mat = h_mat + j_val * _pauli_kron(n, {i: "Z", j: "Z"})
        self._h_fields: np.ndarray = rng.uniform(0.4, 1.2, size=n).astype(np.float64)
        self._g_fields: np.ndarray = rng.uniform(-0.5, 0.5, size=n).astype(np.float64)
        for i in range(n):
            h_mat = h_mat + float(self._h_fields[i]) * _pauli_kron(n, {i: "X"})
            h_mat = h_mat + float(self._g_fields[i]) * _pauli_kron(n, {i: "Z"})

        self.hamiltonian: np.ndarray = 0.5 * (h_mat + h_mat.conj().T)
        eigvals, eigvecs = np.linalg.eigh(self.hamiltonian)
        dt = tau / float(ns)
        self.unitary_substep: np.ndarray = (eigvecs * np.exp(-1.0j * eigvals * dt)[None, :]) @ eigvecs.conj().T
        self.unitary_full: np.ndarray = (eigvecs * np.exp(-1.0j * eigvals * tau)[None, :]) @ eigvecs.conj().T

        # Precompute observable matrices: <Z_i>, <X_i>, <Y_i>, <Z_i Z_j>
        obs: list[np.ndarray] = []
        for i in range(n):
            obs.append(_pauli_kron(n, {i: "Z"}))
            obs.append(_pauli_kron(n, {i: "X"}))
            obs.append(_pauli_kron(n, {i: "Y"}))
        for i in range(n):
            for j in range(i + 1, n):
                obs.append(_pauli_kron(n, {i: "Z", j: "Z"}))
        self._observables: tuple[np.ndarray, ...] = tuple(obs)
        self._readout_weights: np.ndarray | None = None
        self.gradient_shots_used: int = 0

    @property
    def num_params(self) -> int:
        return 0

    @property
    def in_qubits(self) -> int:
        return self.n_qubits

    @property
    def out_qubits(self) -> int:
        return self.n_qubits

    @property
    def classical_linear_params(self) -> int:
        return 0

    @property
    def num_features(self) -> int:
        return len(self._observables) * self.n_steps

    @staticmethod
    def _encode_scalar_input(val: float) -> np.ndarray:
        """Map real scalar ``u`` smoothly onto Bloch hemisphere pure density matrix ``|psi(u)><psi(u)|``."""
        s = float(np.tanh(float(val)))
        theta = 0.5 * math.pi * (1.0 - s)  # u -> +inf gives |0>, u -> -inf gives |1>, u=0 gives |+>
        phi = 0.5 * math.pi * s
        sv = np.array(
            [math.cos(0.5 * theta), np.exp(1.0j * phi) * math.sin(0.5 * theta)],
            dtype=np.complex128,
        )
        return np.outer(sv, sv.conj())

    def _inject_wire0(self, rho: np.ndarray, input_item: Any) -> np.ndarray:
        """CPTP partial-trace reset of wire 0 followed by fresh input state injection."""
        d_rem = 1 << (self.n_qubits - 1)
        rho_rem = np.einsum("aiaj->ij", rho.reshape(2, d_rem, 2, d_rem))
        rho_rem = 0.5 * (rho_rem + rho_rem.conj().T)
        if isinstance(input_item, QuantumStateTensor):
            sig0 = input_item.density_matrix()
            if sig0.shape != (2, 2):
                raise ValueError(f"QRC wire-0 injection expects 1-qubit QuantumStateTensor, got shape {sig0.shape}")
        else:
            sig0 = self._encode_scalar_input(float(input_item))
        return np.kron(sig0, rho_rem)

    def _measure_observables(self, rho: np.ndarray) -> np.ndarray:
        return np.array(
            [float(np.real(np.sum(obs.conj() * rho))) for obs in self._observables],
            dtype=np.float64,
        )

    def extract_features(
        self,
        sequence: Sequence[Any],
        *,
        return_trajectory: bool = False,
    ) -> np.ndarray:
        """Run reservoir over ``sequence`` and return multiplexed observable features (final step or full ``(T, F)``)."""
        if len(sequence) == 0:
            raise ValueError("Input temporal sequence must be non-empty")
        dim = 1 << self.n_qubits
        rho = np.zeros((dim, dim), dtype=np.complex128)
        rho[0, 0] = 1.0 + 0.0j
        u_sub = self.unitary_substep
        u_sub_dag = u_sub.conj().T

        traj_feats: list[np.ndarray] = []
        for item in sequence:
            rho = self._inject_wire0(rho, item)
            step_obs: list[np.ndarray] = []
            for _ in range(self.n_steps):
                rho = u_sub @ rho @ u_sub_dag
                rho = 0.5 * (rho + rho.conj().T)
                step_obs.append(self._measure_observables(rho))
            traj_feats.append(np.concatenate(step_obs))

        arr = np.stack(traj_feats, axis=0)
        return arr if return_trajectory else arr[-1]

    def fit_readout(
        self,
        sequences: Sequence[Sequence[Any]],
        targets: Sequence[float] | np.ndarray,
        *,
        ridge_alpha: float = 1e-3,
        use_optical_solver: bool = False,
    ) -> dict[str, Any]:
        """Fit closed-form ridge (or Ojanvu optical linear) readout with ZERO quantum backprop shots."""
        if len(sequences) == 0:
            raise ValueError("sequences must be non-empty")
        y = np.asarray(targets, dtype=np.float64)
        if y.ndim == 1:
            y_2d = y[:, None]
            squeeze_y = True
        elif y.ndim == 2:
            y_2d = y
            squeeze_y = False
        else:
            raise ValueError(f"targets must be 1D or 2D, got shape {y.shape}")
        if y_2d.shape[0] != len(sequences):
            raise ValueError(f"Number of sequences ({len(sequences)}) != targets ({y_2d.shape[0]})")

        feats = np.stack([self.extract_features(seq) for seq in sequences], axis=0)
        design = np.concatenate([feats, np.ones((feats.shape[0], 1), dtype=np.float64)], axis=1)
        d = design.shape[1]
        a_mat = design.T @ design + float(ridge_alpha) * np.eye(d, dtype=np.float64)
        b_mat = design.T @ y_2d

        if use_optical_solver and d <= 26 and y_2d.shape[1] == 1:
            from ..ojanvu.backend import RecordedReplayBackend

            backend = RecordedReplayBackend(seed=self.seed)
            res = backend.solve_linear(a_mat, b_mat[:, 0], refine=True)
            w = np.asarray(res.x, dtype=np.float64).reshape(d, 1)
        else:
            w = np.linalg.solve(a_mat, b_mat)

        self._readout_weights = w[:, 0] if squeeze_y else w
        preds = design @ self._readout_weights
        mse = float(np.mean((preds - y) ** 2))
        return {
            "train_mse": mse,
            "num_features": int(feats.shape[1]),
            "gradient_shots": 0,
            "weights_shape": tuple(self._readout_weights.shape),
        }

    def predict(self, sequences: Sequence[Sequence[Any]]) -> np.ndarray:
        """Predict target values from reservoir features using the fitted readout."""
        if self._readout_weights is None:
            raise RuntimeError("Call fit_readout(sequences, targets) before predict()")
        feats = np.stack([self.extract_features(seq) for seq in sequences], axis=0)
        design = np.concatenate([feats, np.ones((feats.shape[0], 1), dtype=np.float64)], axis=1)
        return design @ self._readout_weights


# ---------------------------------------------------------------------------
# 3. TensorNetworkNativeLayer — Pure-Quantum MPS / TTN / MERA Circuit Layer
# ---------------------------------------------------------------------------


class TensorNetworkNativeLayer(NativeQuantumLayer):
    """Pure-quantum circuit layer implementing stair-step ``MPS``, hierarchical ``TTN``, or ``MERA`` topology.

    Every 2-qubit tensor block uses the cut-optimal 6-angle ``RY, RZ (x) RY, RZ + IsingZZ + RY`` block
    (1 Planck 2 cut per tensor bond, 0 classical ``nn.Linear`` weights).
    """

    def __init__(
        self,
        wires: int | Sequence[int],
        *,
        architecture: str = "mps",
        n_layers: int = 1,
    ) -> None:
        if isinstance(wires, (int, np.integer)) and not isinstance(wires, bool):
            n = int(wires)
            if n < 2:
                raise ValueError(f"TensorNetworkNativeLayer requires >= 2 wires, got {n}")
            w = tuple(range(n))
        else:
            w = _normalize_wires(wires)
            if len(w) < 2:
                raise ValueError(f"TensorNetworkNativeLayer requires >= 2 wires, got {w}")

        arch = str(architecture).strip().lower()
        if arch not in ("mps", "ttn", "mera"):
            raise ValueError(f"architecture must be 'mps', 'ttn', or 'mera', got {architecture!r}")
        nl = int(n_layers)
        if nl < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")

        self.wires: tuple[int, ...] = w
        self.architecture: str = arch
        self.n_layers: int = nl
        self._block_params: int = 6

        n = len(w)
        bonds: list[tuple[int, int]] = []
        disentanglers: list[tuple[int, int]] = []
        isometries: list[tuple[int, int]] = []

        if self.architecture == "mps":
            for i in range(n - 1):
                bonds.append((i, i + 1))
                isometries.append((i, i + 1))
        elif self.architecture == "ttn":
            active = list(range(n))
            while len(active) >= 2:
                next_active: list[int] = []
                for k in range(0, len(active) - 1, 2):
                    pair = (active[k], active[k + 1])
                    bonds.append(pair)
                    isometries.append(pair)
                    next_active.append(active[k + 1])
                if len(active) % 2 == 1:
                    next_active.append(active[-1])
                active = next_active
        else:
            # MERA: alternating odd disentanglers + even isometries across hierarchical coarse-graining scales
            active = list(range(n))
            while len(active) >= 2:
                # Disentangler layer across odd bonds
                for k in range(1, len(active) - 1, 2):
                    pair = (active[k], active[k + 1])
                    bonds.append(pair)
                    disentanglers.append(pair)
                # Isometry layer across even bonds
                next_active = []
                for k in range(0, len(active) - 1, 2):
                    pair = (active[k], active[k + 1])
                    bonds.append(pair)
                    isometries.append(pair)
                    next_active.append(active[k + 1])
                if len(active) % 2 == 1:
                    next_active.append(active[-1])
                active = next_active

        self._bond_positions: tuple[tuple[int, int], ...] = tuple(bonds)
        self._disentangler_positions: tuple[tuple[int, int], ...] = tuple(disentanglers)
        self._isometry_positions: tuple[tuple[int, int], ...] = tuple(isometries)
        self._num_params: int = self.n_layers * len(self._bond_positions) * self._block_params

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return len(self.wires)

    @property
    def out_qubits(self) -> int:
        return len(self.wires)

    @property
    def bond_pairs(self) -> tuple[tuple[int, int], ...]:
        """Physical wire pairs ``(u, v)`` connected per layer in execution order."""
        return tuple((self.wires[a], self.wires[b]) for a, b in self._bond_positions)

    def topology_summary(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "num_qubits": len(self.wires),
            "n_layers": self.n_layers,
            "bonds_per_layer": len(self._bond_positions),
            "disentanglers_per_layer": len(self._disentangler_positions),
            "isometries_per_layer": len(self._isometry_positions),
            "num_params": self._num_params,
            "classical_linear_params": 0,
            "bond_pairs": self.bond_pairs,
        }

    def apply_to_tape(
        self,
        wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        w = _normalize_wires(wires, expected=len(self.wires))
        theta = self._validate_params(params)
        idx = 0
        for _ in range(self.n_layers):
            for a, b in self._bond_positions:
                u, v = w[a], w[b]
                RY(float(theta[idx]), u)
                RZ(float(theta[idx + 1]), u)
                RY(float(theta[idx + 2]), v)
                RZ(float(theta[idx + 3]), v)
                IsingZZ(float(theta[idx + 4]), [u, v])
                RY(float(theta[idx + 5]), v)
                idx += 6
        return w


__all__ = [
    "QuantumEquivariantLayer",
    "QuantumReservoirComputer",
    "TensorNetworkNativeLayer",
]
