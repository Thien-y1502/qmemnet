"""Canonical quantum state representation (QuantumStateTensor) for native quantum-to-quantum deep learning."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..backends.mixed import apply_kraus_to_density
from ..backends.statevector import (
    _marginal_probs_from_state,
    apply_matrix_to_state,
    apply_observable_to_state,
)
from ..circuits.compiler import QuantumCircuitIR
from ..core.state import StatePrepSpec, num_qubits_from_dim
from ..qinfo.metrics import state_fidelity as _qinfo_state_fidelity


def _normalize_wire_sequence(wires: int | Sequence[int], num_qubits: int) -> tuple[int, ...]:
    if isinstance(wires, (int, np.integer)) and not isinstance(wires, bool):
        out = (int(wires),)
    elif isinstance(wires, Sequence) and not isinstance(wires, (str, bytes)):
        out = tuple(int(w) for w in wires)
    else:
        raise TypeError(f"wires must be an int or sequence of ints, got {type(wires).__name__}")
    if not out:
        raise ValueError("keep_wires must be non-empty")
    if len(set(out)) != len(out):
        raise ValueError(f"Wire indices must be unique, got {out}")
    if any(w < 0 or w >= num_qubits for w in out):
        raise ValueError(f"Wire indices {out} out of bounds for {num_qubits} qubits")
    return out


def _partial_trace_density(rho: np.ndarray, keep: tuple[int, ...], num_qubits: int) -> np.ndarray:
    if keep == tuple(range(num_qubits)):
        return rho.copy()
    tensor = rho.reshape((2,) * (2 * num_qubits))
    traced = [q for q in range(num_qubits) if q not in keep]
    cur_n = num_qubits
    for q in sorted(traced, reverse=True):
        tensor = np.trace(tensor, axis1=q, axis2=q + cur_n)
        cur_n -= 1
    kept_sorted = sorted(keep)
    if list(keep) != kept_sorted:
        k = len(keep)
        perm_k = [kept_sorted.index(wire) for wire in keep]
        perm = perm_k + [k + p for p in perm_k]
        tensor = np.transpose(tensor, perm)
    dim_w = 1 << len(keep)
    out = np.asarray(tensor, dtype=np.complex128).reshape(dim_w, dim_w)
    return 0.5 * (out + out.conj().T)


def _partial_trace_statevector(sv: np.ndarray, keep: tuple[int, ...], num_qubits: int) -> np.ndarray:
    comp = tuple(q for q in range(num_qubits) if q not in keep)
    tensor = sv.reshape((2,) * num_qubits)
    mat = np.transpose(tensor, keep + comp).reshape(1 << len(keep), 1 << len(comp))
    out = mat @ mat.conj().T
    return 0.5 * (out + out.conj().T)


class QuantumStateTensor:
    """Canonical state-passing object carrying pure statevector, density matrix, or ``StatePrepSpec``.

    All operations preserve exact big-endian Kronecker wire order (wire 0 = MSB tensor axis)
    and enforce strict CPTP physical validity (unit trace, Hermiticity, PSD ``lambda_min >= -1e-10``).
    """

    def __init__(
        self,
        *,
        statevector: np.ndarray | None = None,
        density: np.ndarray | None = None,
        prep_spec: StatePrepSpec | None = None,
        label: str = "",
        validate_now: bool = True,
        tol: float = 1e-10,
    ) -> None:
        supplied = sum(x is not None for x in (statevector, density, prep_spec))
        if supplied != 1:
            raise ValueError(
                "Provide exactly one of statevector, density, or prep_spec (prefer classmethod constructors)"
            )
        self.label: str = str(label)
        self._statevector: np.ndarray | None = None
        self._density: np.ndarray | None = None
        self._prep_spec: StatePrepSpec | None = None

        if statevector is not None:
            vec = np.asarray(statevector, dtype=np.complex128).reshape(-1)
            self._num_qubits: int = num_qubits_from_dim(vec.size)
            self._statevector = vec.copy()
        elif density is not None:
            mat = np.asarray(density, dtype=np.complex128)
            if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
                raise ValueError(f"Density matrix must be square 2D array, got shape {mat.shape}")
            self._num_qubits = num_qubits_from_dim(mat.shape[0])
            self._density = mat.copy()
        else:
            assert prep_spec is not None
            if not isinstance(prep_spec, StatePrepSpec):
                raise TypeError(f"prep_spec must be a StatePrepSpec, got {type(prep_spec).__name__}")
            self._num_qubits = int(prep_spec.num_qubits)
            self._prep_spec = prep_spec
            if not self.label:
                self.label = prep_spec.label

        if validate_now:
            self.validate(tol=tol)

    # ------------------------------------------------------------------
    # Classmethod constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_basis(
        cls,
        bitstring: str | int | Sequence[int],
        *,
        num_qubits: int | None = None,
        label: str = "",
    ) -> QuantumStateTensor:
        """Construct computational basis state ``|b_0 b_1 ... b_{n-1}>`` (wire 0 = MSB)."""
        if isinstance(bitstring, str):
            s = bitstring.strip()
            if not s or any(ch not in ("0", "1") for ch in s):
                raise ValueError(f"Bitstring must be a non-empty binary string, got {bitstring!r}")
            n = len(s)
            if num_qubits is not None and int(num_qubits) != n:
                raise ValueError(f"bitstring length {n} != num_qubits={num_qubits}")
            idx = int(s, 2)
        elif isinstance(bitstring, (int, np.integer)) and not isinstance(bitstring, bool):
            val = int(bitstring)
            if num_qubits is None:
                raise ValueError("num_qubits must be provided when constructing from an integer index")
            n = int(num_qubits)
            if n < 1 or val < 0 or val >= (1 << n):
                raise ValueError(f"Basis index {val} out of range for {n} qubits")
            idx = val
            s = format(idx, f"0{n}b")
        else:
            bits = [int(b) for b in bitstring]
            if not bits or any(b not in (0, 1) for b in bits):
                raise ValueError(f"Basis sequence must contain entries in {{0, 1}}, got {bits}")
            n = len(bits)
            if num_qubits is not None and int(num_qubits) != n:
                raise ValueError(f"bit sequence length {n} != num_qubits={num_qubits}")
            idx = 0
            for b in bits:
                idx = (idx << 1) | b
            s = "".join(str(b) for b in bits)

        sv = np.zeros(1 << n, dtype=np.complex128)
        sv[idx] = 1.0 + 0.0j
        return cls(statevector=sv, label=label or f"|{s}>")

    @classmethod
    def zero_state(cls, num_qubits: int, *, label: str = "") -> QuantumStateTensor:
        """Construct computational zero state ``|0...0>`` on ``num_qubits`` wires."""
        n = int(num_qubits)
        if n < 1:
            raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")
        return cls.from_basis("0" * n, label=label or f"|{'0' * n}>")

    @classmethod
    def maximally_mixed(cls, num_qubits: int, *, label: str = "") -> QuantumStateTensor:
        """Construct maximally mixed state ``I / 2^n`` on ``num_qubits`` wires."""
        n = int(num_qubits)
        if n < 1:
            raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")
        dim = 1 << n
        return cls(density=np.eye(dim, dtype=np.complex128) / float(dim), label=label or f"I/2^{n}")

    @classmethod
    def from_statevector(
        cls,
        sv: Sequence[complex] | np.ndarray,
        *,
        normalize: bool = False,
        label: str = "",
        tol: float = 1e-10,
    ) -> QuantumStateTensor:
        """Construct a pure ``QuantumStateTensor`` from a 1D complex amplitude vector."""
        vec = np.asarray(sv, dtype=np.complex128).reshape(-1)
        num_qubits_from_dim(vec.size)
        if not np.all(np.isfinite(vec)):
            raise ValueError("Statevector contains non-finite entries")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-15:
            raise ValueError("Statevector has zero norm")
        if normalize:
            vec = vec / norm
        return cls(statevector=vec, label=label, validate_now=True, tol=tol)

    @classmethod
    def from_density(
        cls,
        rho: np.ndarray | Sequence[Sequence[complex]],
        *,
        label: str = "",
        tol: float = 1e-10,
    ) -> QuantumStateTensor:
        """Construct a validated ``QuantumStateTensor`` from a ``2^n x 2^n`` density matrix."""
        mat = np.asarray(rho, dtype=np.complex128)
        obj = cls(density=mat, label=label, validate_now=True, tol=tol)
        # Symmetrize floating-point Hermiticity noise (< tol) after passing strict validation
        assert obj._density is not None
        obj._density = 0.5 * (obj._density + obj._density.conj().T)
        return obj

    @classmethod
    def from_prep_spec(cls, spec: StatePrepSpec, *, label: str = "") -> QuantumStateTensor:
        """Construct a ``QuantumStateTensor`` backed by a gate-level ``StatePrepSpec``."""
        return cls(prep_spec=spec, label=label or spec.label, validate_now=True)

    # ------------------------------------------------------------------
    # Properties & extraction
    # ------------------------------------------------------------------

    @property
    def num_qubits(self) -> int:
        return self._num_qubits

    @property
    def dim(self) -> int:
        return 1 << self._num_qubits

    @property
    def prep_spec(self) -> StatePrepSpec | None:
        return self._prep_spec

    @property
    def is_pure(self) -> bool:
        if self._statevector is not None:
            return True
        if self._prep_spec is not None:
            if (
                self._prep_spec.purified_total_qubits is None
                and self._prep_spec.ensemble_branches is None
            ):
                return True
            return self.purity() >= 1.0 - 1e-8
        return self.purity() >= 1.0 - 1e-8

    def statevector(self) -> np.ndarray:
        """Return the normalized ``2^n`` statevector ``|psi>`` (raises ``ValueError`` if mixed)."""
        if self._statevector is not None:
            return self._statevector.copy()
        if self._prep_spec is not None:
            if (
                self._prep_spec.purified_total_qubits is None
                and self._prep_spec.ensemble_branches is None
            ):
                ir = QuantumCircuitIR(self._num_qubits, self._prep_spec.gates)
                return ir.statevector()
            rho = self._prep_spec.to_density()
        else:
            assert self._density is not None
            rho = self._density

        eigvals, eigvecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
        max_eig = float(eigvals[-1])
        if max_eig < 1.0 - 1e-7:
            raise ValueError(
                f"Cannot extract a pure statevector from a mixed QuantumStateTensor "
                f"(largest eigenvalue={max_eig:.6f}); use density_matrix() instead"
            )
        sv = eigvecs[:, -1].astype(np.complex128)
        return sv / float(np.linalg.norm(sv))

    def density_matrix(self) -> np.ndarray:
        """Return the exact ``2^n x 2^n`` complex128 density matrix ``rho``."""
        if self._density is not None:
            return self._density.copy()
        if self._statevector is not None:
            return np.outer(self._statevector, self._statevector.conj())
        assert self._prep_spec is not None
        return self._prep_spec.to_density()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, *, tol: float = 1e-10) -> QuantumStateTensor:
        """Verify physical quantum state invariants: unit trace, Hermiticity, PSD (``lambda_min >= -tol``)."""
        t = float(tol)
        if t < 0.0:
            raise ValueError(f"tol must be non-negative, got {tol}")

        if self._statevector is not None:
            vec = self._statevector
            if vec.ndim != 1:
                raise ValueError(f"Statevector must be 1D, got shape {vec.shape}")
            num_qubits_from_dim(vec.size)
            if not np.all(np.isfinite(vec)):
                raise ValueError("Statevector contains non-finite entries")
            norm_sq = float(np.real(np.vdot(vec, vec)))
            if abs(norm_sq - 1.0) > max(t, 1e-8):
                raise ValueError(f"Statevector must be normalized (||psi||^2 = {norm_sq:.12g})")
            return self

        rho = self.density_matrix()
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
            raise ValueError(f"Density matrix must be square 2D, got shape {rho.shape}")
        num_qubits_from_dim(rho.shape[0])
        if not np.all(np.isfinite(rho)):
            raise ValueError("Density matrix contains non-finite entries")
        herm_err = float(np.max(np.abs(rho - rho.conj().T)))
        if herm_err > t:
            raise ValueError(f"Density matrix is not Hermitian (max |rho - rho^dag| = {herm_err:.3e} > {t:.3e})")
        tr = complex(np.trace(rho))
        if abs(tr - 1.0) > t:
            raise ValueError(f"Density matrix must have Tr(rho) = 1 (got {tr!r}, tol={t:.3e})")
        sym = 0.5 * (rho + rho.conj().T)
        min_eig = float(np.linalg.eigvalsh(sym)[0])
        if min_eig < -t:
            raise ValueError(
                f"Density matrix is not positive semidefinite (min eigenvalue = {min_eig:.3e} < -{t:.3e})"
            )
        return self

    # ------------------------------------------------------------------
    # Quantum state operations
    # ------------------------------------------------------------------

    def partial_trace(self, keep_wires: int | Sequence[int]) -> QuantumStateTensor:
        """Trace out all qubits not in ``keep_wires``, returning a validated ``QuantumStateTensor``."""
        keep = _normalize_wire_sequence(keep_wires, self._num_qubits)
        if keep == tuple(range(self._num_qubits)):
            if self._statevector is not None:
                return QuantumStateTensor(statevector=self._statevector.copy(), label=self.label)
            if self._prep_spec is not None:
                return QuantumStateTensor(prep_spec=self._prep_spec, label=self.label)
            assert self._density is not None
            return QuantumStateTensor(density=self._density.copy(), label=self.label)

        if self._statevector is not None:
            sub_rho = _partial_trace_statevector(self._statevector, keep, self._num_qubits)
        else:
            sub_rho = _partial_trace_density(self.density_matrix(), keep, self._num_qubits)
        return QuantumStateTensor.from_density(sub_rho, label=f"Tr({self.label})" if self.label else "")

    def tensor(self, other: QuantumStateTensor) -> QuantumStateTensor:
        """Exact tensor product ``self (x) other`` preserving purity when both states are pure."""
        if not isinstance(other, QuantumStateTensor):
            raise TypeError(f"tensor() expects a QuantumStateTensor, got {type(other).__name__}")
        if self._statevector is not None and other._statevector is not None:
            sv = np.kron(self._statevector, other._statevector)
            return QuantumStateTensor(statevector=sv, validate_now=True)
        if self.is_pure and other.is_pure and self._density is None and other._density is None:
            sv = np.kron(self.statevector(), other.statevector())
            return QuantumStateTensor(statevector=sv, validate_now=True)
        rho = np.kron(self.density_matrix(), other.density_matrix())
        return QuantumStateTensor.from_density(rho)

    def evolve_unitary(
        self,
        U: np.ndarray | Sequence[Sequence[complex]],
        wires: Sequence[int] | None = None,
        *,
        atol: float = 1e-8,
    ) -> QuantumStateTensor:
        """Evolve state under unitary ``U`` (full ``2^n x 2^n`` or local ``2^k x 2^k`` on ``wires``)."""
        u_mat = np.asarray(U, dtype=np.complex128)
        if wires is None:
            target_wires = tuple(range(self._num_qubits))
            expected_dim = self.dim
        else:
            target_wires = _normalize_wire_sequence(wires, self._num_qubits)
            expected_dim = 1 << len(target_wires)

        if u_mat.ndim != 2 or u_mat.shape != (expected_dim, expected_dim):
            raise ValueError(
                f"Unitary shape {u_mat.shape} does not match target wires {target_wires} "
                f"(expected {(expected_dim, expected_dim)})"
            )
        if not np.all(np.isfinite(u_mat)):
            raise ValueError("Unitary matrix contains non-finite entries")
        if not np.allclose(u_mat.conj().T @ u_mat, np.eye(expected_dim), atol=atol, rtol=atol):
            raise ValueError("Matrix U is not unitary (U^dagger U != I)")

        if self._statevector is not None or (
            self._prep_spec is not None
            and self._prep_spec.purified_total_qubits is None
            and self._prep_spec.ensemble_branches is None
        ):
            sv = self.statevector()
            if wires is None:
                out_sv = u_mat @ sv
            else:
                out_sv = apply_matrix_to_state(sv, u_mat, target_wires, self._num_qubits)
            return QuantumStateTensor(statevector=out_sv, label=self.label, validate_now=True)

        rho = self.density_matrix()
        if wires is None:
            out_rho = u_mat @ rho @ u_mat.conj().T
        else:
            out_rho = apply_kraus_to_density(rho, [u_mat], target_wires, self._num_qubits)
        out_rho = 0.5 * (out_rho + out_rho.conj().T)
        return QuantumStateTensor.from_density(out_rho, label=self.label)

    def apply_kraus(
        self,
        kraus_ops: Sequence[np.ndarray],
        wires: Sequence[int] | None = None,
        *,
        atol: float = 1e-8,
    ) -> QuantumStateTensor:
        """Apply validated CPTP Kraus channel ``rho -> sum_k K_k rho K_k^dagger``."""
        if not kraus_ops:
            raise ValueError("kraus_ops must be non-empty")
        if wires is None:
            target_wires = tuple(range(self._num_qubits))
            expected_dim = self.dim
        else:
            target_wires = _normalize_wire_sequence(wires, self._num_qubits)
            expected_dim = 1 << len(target_wires)

        mats = [np.asarray(k, dtype=np.complex128) for k in kraus_ops]
        acc = np.zeros((expected_dim, expected_dim), dtype=np.complex128)
        for k_mat in mats:
            if k_mat.ndim != 2 or k_mat.shape != (expected_dim, expected_dim):
                raise ValueError(f"Kraus operator shape {k_mat.shape} != {(expected_dim, expected_dim)}")
            acc = acc + k_mat.conj().T @ k_mat
        if not np.allclose(acc, np.eye(expected_dim), atol=atol, rtol=atol):
            raise ValueError("Kraus operators violate trace preservation: sum_k K_k^dag K_k != I")

        rho = self.density_matrix()
        if wires is None:
            out_rho = np.zeros_like(rho)
            for k_mat in mats:
                out_rho = out_rho + k_mat @ rho @ k_mat.conj().T
        else:
            out_rho = apply_kraus_to_density(rho, mats, target_wires, self._num_qubits)
        out_rho = 0.5 * (out_rho + out_rho.conj().T)
        return QuantumStateTensor.from_density(out_rho, label=self.label)

    # ------------------------------------------------------------------
    # Quantum information diagnostics & expectations
    # ------------------------------------------------------------------

    def fidelity(self, other: QuantumStateTensor) -> float:
        """Exact Uhlmann-Jozsa fidelity ``F(self, other)`` in ``[0, 1]``."""
        if not isinstance(other, QuantumStateTensor):
            raise TypeError(f"fidelity() expects a QuantumStateTensor, got {type(other).__name__}")
        if self._num_qubits != other._num_qubits:
            raise ValueError(f"Qubit count mismatch: {self._num_qubits} vs {other._num_qubits}")
        a = self._statevector if self._statevector is not None else self.density_matrix()
        b = other._statevector if other._statevector is not None else other.density_matrix()
        return float(_qinfo_state_fidelity(a, b))

    def purity(self) -> float:
        """Exact quantum state purity ``Tr(rho^2)`` in ``[1/2^n, 1]``."""
        if self._statevector is not None:
            return 1.0
        rho = self.density_matrix()
        val = float(np.real(np.sum(rho * rho.conj())))
        return float(np.clip(val, 0.0, 1.0))

    def von_neumann_entropy(self, *, base: float = 2.0) -> float:
        """Exact von Neumann entropy ``S(rho) = -Tr(rho log_base(rho))``."""
        b = float(base)
        if not math.isfinite(b) or b <= 0.0 or math.isclose(b, 1.0, abs_tol=1e-12):
            raise ValueError(f"Logarithm base must be finite, > 0, and != 1, got {base}")
        if self._statevector is not None:
            return 0.0
        rho = self.density_matrix()
        eigs = np.clip(np.real(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))), 0.0, None)
        pos = eigs[eigs > 1e-15]
        if pos.size == 0:
            return 0.0
        return max(0.0, float(-np.sum(pos * np.log(pos))) / math.log(b))

    def probabilities(self, wires: Sequence[int] | None = None) -> np.ndarray:
        """Exact computational-basis probability vector over ``wires`` (or all wires)."""
        w = tuple(range(self._num_qubits)) if wires is None else _normalize_wire_sequence(wires, self._num_qubits)
        if self._statevector is not None:
            return _marginal_probs_from_state(self._statevector, w, self._num_qubits)
        sub = self.partial_trace(w).density_matrix()
        p = np.clip(np.real(np.diag(sub)), 0.0, None)
        s = float(p.sum())
        return p / s if s > 0.0 else p

    def expectation(self, observable: Any) -> float:
        """Evaluate exact ``<psi| O |psi>`` or ``Tr(O rho)`` for an observable or dense Hermitian matrix."""
        if isinstance(observable, np.ndarray):
            mat = np.asarray(observable, dtype=np.complex128)
            if mat.shape != (self.dim, self.dim):
                raise ValueError(f"Observable matrix shape {mat.shape} != {(self.dim, self.dim)}")
            if self._statevector is not None:
                return float(np.real(np.vdot(self._statevector, mat @ self._statevector)))
            rho = self.density_matrix()
            return float(np.real(np.trace(mat @ rho)))

        if self._statevector is not None:
            o_psi = apply_observable_to_state(self._statevector, observable, self._num_qubits)
            return float(np.real(np.vdot(self._statevector, o_psi)))

        from ..backends.mixed import _apply_observable_left

        rho = self.density_matrix()
        return float(np.real(np.trace(_apply_observable_left(rho, observable, self._num_qubits))))

    # ------------------------------------------------------------------
    # Optional lazy PyTorch complex128 conversion (never required at import)
    # ------------------------------------------------------------------

    def to_torch_density(self, *, requires_grad: bool = False) -> Any:
        import torch

        return torch.tensor(self.density_matrix(), dtype=torch.complex128, requires_grad=requires_grad)

    def to_torch_statevector(self, *, requires_grad: bool = False) -> Any:
        import torch

        return torch.tensor(self.statevector(), dtype=torch.complex128, requires_grad=requires_grad)

    def __repr__(self) -> str:
        kind = (
            "pure:sv"
            if self._statevector is not None
            else ("prep_spec" if self._prep_spec is not None else "density")
        )
        lbl = f", label={self.label!r}" if self.label else ""
        return f"QuantumStateTensor(num_qubits={self._num_qubits}, repr={kind}{lbl})"


def coerce_state_tensor(
    obj: QuantumStateTensor | StatePrepSpec | np.ndarray | Sequence[Any],
    *,
    num_qubits: int | None = None,
    normalize: bool = True,
) -> QuantumStateTensor:
    """Coerce a ``QuantumStateTensor``, ``StatePrepSpec``, statevector, or density matrix into ``QuantumStateTensor``."""
    if isinstance(obj, QuantumStateTensor):
        st = obj
    elif isinstance(obj, StatePrepSpec):
        st = QuantumStateTensor.from_prep_spec(obj)
    else:
        arr = np.asarray(obj, dtype=np.complex128)
        if arr.ndim == 1:
            st = QuantumStateTensor.from_statevector(arr, normalize=normalize)
        elif arr.ndim == 2:
            st = QuantumStateTensor.from_density(arr)
        else:
            raise ValueError(f"Expected 1D statevector or 2D density matrix, got shape {arr.shape}")
    if num_qubits is not None and st.num_qubits != int(num_qubits):
        raise ValueError(f"Expected {num_qubits}-qubit state, got {st.num_qubits} qubits")
    return st


__all__ = [
    "QuantumStateTensor",
    "coerce_state_tensor",
]
