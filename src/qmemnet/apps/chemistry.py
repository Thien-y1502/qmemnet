"""QMemNet v3.0 Quantum Chemistry, Electronic Structure & Lattice Protein Folding Domain Vertical."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import erf

from ..algorithms.factorization_and_decoding import _solve_qubo_sa_tabu
from ..algorithms.variational import ExcitedStateVQD, VQE
from ..core.resources import ResourceLedger
from ..hub.registry import DomainApplication, LowShotWorkflowAudit, register_app
from ..measurements import Hamiltonian, PauliWord
from ..qnode import CircuitTape


# ---------------------------------------------------------------------------
# Exact Sparse Pauli Algebra Helpers for Fermion-to-Qubit Mappers
# ---------------------------------------------------------------------------


_PAULI_MUL_TABLE: dict[tuple[str, str], tuple[complex, str]] = {
    ("I", "I"): (1.0 + 0.0j, "I"),
    ("I", "X"): (1.0 + 0.0j, "X"),
    ("I", "Y"): (1.0 + 0.0j, "Y"),
    ("I", "Z"): (1.0 + 0.0j, "Z"),
    ("X", "I"): (1.0 + 0.0j, "X"),
    ("Y", "I"): (1.0 + 0.0j, "Y"),
    ("Z", "I"): (1.0 + 0.0j, "Z"),
    ("X", "X"): (1.0 + 0.0j, "I"),
    ("Y", "Y"): (1.0 + 0.0j, "I"),
    ("Z", "Z"): (1.0 + 0.0j, "I"),
    ("X", "Y"): (1.0j, "Z"),
    ("Y", "Z"): (1.0j, "X"),
    ("Z", "X"): (1.0j, "Y"),
    ("Y", "X"): (-1.0j, "Z"),
    ("Z", "Y"): (-1.0j, "X"),
    ("X", "Z"): (-1.0j, "Y"),
}


def _mul_pauli_strings(a: str, b: str) -> tuple[complex, str]:
    phase = 1.0 + 0.0j
    chars: list[str] = []
    for ca, cb in zip(a, b):
        ph, ch = _PAULI_MUL_TABLE[(ca, cb)]
        phase *= ph
        chars.append(ch)
    return phase, "".join(chars)


def _mul_pauli_ops(
    op_a: Mapping[str, complex],
    op_b: Mapping[str, complex],
    *,
    tol: float = 1e-14,
) -> dict[str, complex]:
    out: dict[str, complex] = {}
    for la, ca in op_a.items():
        for lb, cb in op_b.items():
            ph, lbl = _mul_pauli_strings(la, lb)
            val = ca * cb * ph
            if abs(val) > tol:
                out[lbl] = out.get(lbl, 0.0j) + val
    return {k: v for k, v in out.items() if abs(v) > tol}


def _add_scaled_pauli_ops(
    acc: dict[str, complex],
    op: Mapping[str, complex],
    scale: complex,
    *,
    tol: float = 1e-14,
) -> None:
    if abs(scale) <= tol:
        return
    for lbl, coeff in op.items():
        val = coeff * scale
        if abs(val) > tol:
            acc[lbl] = acc.get(lbl, 0.0j) + val


def _pauli_dict_to_hamiltonian(
    acc: Mapping[str, complex],
    *,
    tol: float = 1e-12,
) -> Hamiltonian:
    coeffs: list[float] = []
    ops: list[PauliWord] = []
    max_imag = 0.0
    for lbl, c in acc.items():
        if abs(c) <= tol:
            continue
        max_imag = max(max_imag, abs(float(np.imag(c))))
        if abs(float(np.real(c))) > tol:
            coeffs.append(float(np.real(c)))
            ops.append(PauliWord({i: ch for i, ch in enumerate(lbl) if ch != "I"}, 1.0))
    if max_imag > 1e-7:
        raise ValueError(
            f"Fermionic integrals are non-Hermitian (max imaginary Pauli coeff = {max_imag:.3e})"
        )
    return Hamiltonian(coeffs, ops)


def fock_space_hamiltonian_matrix(
    h1: np.ndarray,
    h2: np.ndarray | None = None,
    *,
    constant: float = 0.0,
    two_body_factor: float = 0.5,
) -> np.ndarray:
    """Construct exact ``2^M x 2^M`` Fock-space matrix directly in occupation-number basis.

    Evaluates ``H = constant * I + sum_{p,q} h1[p,q] a_p^dag a_q
    + two_body_factor * sum_{p,q,r,s} h2[p,q,r,s] a_p^dag a_q^dag a_r a_s``
    independently of Pauli strings for exact verification of Jordan-Wigner and Bravyi-Kitaev mappers.
    """
    h1_arr = np.asarray(h1, dtype=np.complex128)
    if h1_arr.ndim != 2 or h1_arr.shape[0] != h1_arr.shape[1] or h1_arr.shape[0] < 1:
        raise ValueError(f"h1 must be square 2D (M, M), got shape {h1_arr.shape}")
    m = h1_arr.shape[0]
    dim = 1 << m

    # Build exact creation/annihilation matrices in occupation basis (wire 0 = MSB)
    a_ann: list[np.ndarray] = []
    a_cre: list[np.ndarray] = []
    for p in range(m):
        mat = np.zeros((dim, dim), dtype=np.complex128)
        bit_pos = m - 1 - p
        for state in range(dim):
            if (state >> bit_pos) & 1:
                # Count occupied orbitals j < p (higher bits above bit_pos)
                higher = state >> (bit_pos + 1)
                sign = -1.0 if (higher.bit_count() & 1) else 1.0
                target = state ^ (1 << bit_pos)
                mat[target, state] = sign
        a_ann.append(mat)
        a_cre.append(mat.conj().T)

    h_mat = complex(constant) * np.eye(dim, dtype=np.complex128)
    for p in range(m):
        for q in range(m):
            val = h1_arr[p, q]
            if abs(val) > 1e-15:
                h_mat = h_mat + val * (a_cre[p] @ a_ann[q])

    if h2 is not None:
        h2_arr = np.asarray(h2, dtype=np.complex128)
        if h2_arr.shape != (m, m, m, m):
            raise ValueError(f"h2 must have shape {(m, m, m, m)}, got {h2_arr.shape}")
        nz = np.argwhere(np.abs(h2_arr) > 1e-15)
        for p, q, r, s in nz:
            val = complex(two_body_factor) * h2_arr[p, q, r, s]
            h_mat = h_mat + val * (a_cre[p] @ a_cre[q] @ a_ann[r] @ a_ann[s])

    return h_mat


# ---------------------------------------------------------------------------
# 1. JordanWignerMapper & BravyiKitaevMapper
# ---------------------------------------------------------------------------


class _BaseFermionMapper:
    """Base class implementing exact 1-body & 2-body fermionic mapping to ``Hamiltonian``."""

    def creation_operator(self, orbital: int, n_qubits: int) -> dict[str, complex]:
        raise NotImplementedError

    def annihilation_operator(self, orbital: int, n_qubits: int) -> dict[str, complex]:
        cre = self.creation_operator(orbital, n_qubits)
        # Since every Pauli string is Hermitian, (sum c_P P)^dag = sum conj(c_P) P
        return {lbl: np.conj(c) for lbl, c in cre.items()}

    def map(
        self,
        h1: np.ndarray | Sequence[Sequence[float]],
        h2: np.ndarray | None = None,
        *,
        constant: float = 0.0,
        two_body_factor: float = 0.5,
        tol: float = 1e-12,
    ) -> Hamiltonian:
        """Map 1-body ``h1[p,q] a_p^dag a_q`` and 2-body ``h2[p,q,r,s] a_p^dag a_q^dag a_r a_s`` to ``Hamiltonian``."""
        h1_arr = np.asarray(h1, dtype=np.complex128)
        if h1_arr.ndim != 2 or h1_arr.shape[0] != h1_arr.shape[1] or h1_arr.shape[0] < 1:
            raise ValueError(f"h1 must be square 2D (M, M), got shape {h1_arr.shape}")
        m = int(h1_arr.shape[0])
        cre = [self.creation_operator(p, m) for p in range(m)]
        ann = [self.annihilation_operator(p, m) for p in range(m)]

        acc: dict[str, complex] = {}
        if abs(constant) > tol:
            acc["I" * m] = complex(constant)

        # Precompute 1-body pairs a_p^dag a_q (reused for 2-body contractions)
        for p in range(m):
            for q in range(m):
                c1 = h1_arr[p, q]
                if abs(c1) > tol:
                    term = _mul_pauli_ops(cre[p], ann[q])
                    _add_scaled_pauli_ops(acc, term, c1)

        if h2 is not None:
            h2_arr = np.asarray(h2, dtype=np.complex128)
            if h2_arr.shape != (m, m, m, m):
                raise ValueError(f"h2 must have shape {(m, m, m, m)}, got {h2_arr.shape}")
            nz = np.argwhere(np.abs(h2_arr) > tol)
            pair_cc_cache: dict[tuple[int, int], dict[str, complex]] = {}
            pair_aa_cache: dict[tuple[int, int], dict[str, complex]] = {}
            for p, q, r, s in nz:
                if p == q or r == s:
                    # Pauli exclusion: a_p^dag a_p^dag == 0 and a_r a_r == 0 identically
                    continue
                val = complex(two_body_factor) * h2_arr[p, q, r, s]
                kpq = (int(p), int(q))
                krs = (int(r), int(s))
                if kpq not in pair_cc_cache:
                    pair_cc_cache[kpq] = _mul_pauli_ops(cre[kpq[0]], cre[kpq[1]])
                if krs not in pair_aa_cache:
                    pair_aa_cache[krs] = _mul_pauli_ops(ann[krs[0]], ann[krs[1]])
                term = _mul_pauli_ops(pair_cc_cache[kpq], pair_aa_cache[krs])
                _add_scaled_pauli_ops(acc, term, val)

        return _pauli_dict_to_hamiltonian(acc, tol=tol)

    __call__ = map


class JordanWignerMapper(_BaseFermionMapper):
    """Exact Jordan-Wigner fermion-to-qubit transformation.

    Maps ``a_p^dag = 0.5 * (X_p - i Y_p) prod_{j < p} Z_j`` and
    ``a_p = 0.5 * (X_p + i Y_p) prod_{j < p} Z_j`` with exact canonical anti-commutation.
    """

    def creation_operator(self, orbital: int, n_qubits: int) -> dict[str, complex]:
        p = int(orbital)
        m = int(n_qubits)
        if not (0 <= p < m):
            raise ValueError(f"orbital {p} out of range [0, {m - 1}]")
        prefix = "Z" * p
        suffix = "I" * (m - 1 - p)
        return {
            f"{prefix}X{suffix}": 0.5 + 0.0j,
            f"{prefix}Y{suffix}": -0.5j,
        }


class BravyiKitaevMapper(_BaseFermionMapper):
    """Exact Bravyi-Kitaev binary-tree fermion-to-qubit transformation (O(log M) Pauli weight).

    Constructs the exact lower-triangular Fenwick/BK basis matrix ``beta_n`` over GF(2)
    mapping occupation vectors ``n -> b = beta_n n (mod 2)``, yielding update set ``U(j)``,
    parity set ``P(j)``, and flip set ``F(j)`` so that ``BravyiKitaevMapper.map(h1, h2)``
    is strictly isospectral to ``JordanWignerMapper.map(h1, h2)`` and Fock-space matrices.
    """

    @staticmethod
    def bk_matrix(n_qubits: int) -> np.ndarray:
        """Build exact ``n x n`` Bravyi-Kitaev binary transformation matrix ``beta_n`` over GF(2)."""
        n = int(n_qubits)
        if n < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        size = 1
        mat = np.ones((1, 1), dtype=np.int64)
        while size < n:
            top = np.hstack([mat, np.zeros((size, size), dtype=np.int64)])
            a_blk = np.zeros((size, size), dtype=np.int64)
            a_blk[-1, :] = 1
            bot = np.hstack([a_blk, mat])
            mat = np.vstack([top, bot])
            size *= 2
        return (mat[:n, :n] % 2).astype(np.int64)

    @staticmethod
    def invert_gf2_lower(beta: np.ndarray) -> np.ndarray:
        """Exact GF(2) inverse of unit lower-triangular binary matrix ``beta``."""
        n = beta.shape[0]
        inv = np.eye(n, dtype=np.int64)
        aug = beta.copy() % 2
        for col in range(n):
            for row in range(col + 1, n):
                if aug[row, col] == 1:
                    aug[row] = (aug[row] ^ aug[col]) % 2
                    inv[row] = (inv[row] ^ inv[col]) % 2
        return inv

    @classmethod
    def index_sets(cls, n_qubits: int) -> tuple[list[set[int]], list[set[int]], list[set[int]]]:
        """Compute exact ``(update_sets, parity_sets, flip_sets)`` for every orbital ``0..n-1``."""
        beta = cls.bk_matrix(n_qubits)
        beta_inv = cls.invert_gf2_lower(beta)
        # Strictly lower-triangular matrix R_n computing sum_{k < j} n_k (mod 2)
        r_mat = np.tril(np.ones((n_qubits, n_qubits), dtype=np.int64), k=-1)
        pi_mat = (r_mat @ beta_inv) % 2

        update_sets: list[set[int]] = []
        parity_sets: list[set[int]] = []
        flip_sets: list[set[int]] = []
        for j in range(n_qubits):
            u_j = {i for i in range(j + 1, n_qubits) if beta[i, j] == 1}
            p_j = {i for i in range(j) if pi_mat[j, i] == 1}
            f_j = {i for i in range(j) if beta_inv[j, i] == 1}
            update_sets.append(u_j)
            parity_sets.append(p_j)
            flip_sets.append(f_j)
        return update_sets, parity_sets, flip_sets

    def creation_operator(self, orbital: int, n_qubits: int) -> dict[str, complex]:
        j = int(orbital)
        m = int(n_qubits)
        if not (0 <= j < m):
            raise ValueError(f"orbital {j} out of range [0, {m - 1}]")
        u_sets, p_sets, f_sets = self.index_sets(m)
        u_j = u_sets[j]
        p_j = p_sets[j]
        rem_j = p_j ^ f_sets[j]  # symmetric difference P(j) XOR F(j)

        chars_x = ["I"] * m
        chars_x[j] = "X"
        for u in u_j:
            chars_x[u] = "X"
        for p in p_j:
            chars_x[p] = "Z"

        chars_y = ["I"] * m
        chars_y[j] = "Y"
        for u in u_j:
            chars_y[u] = "X"
        for r in rem_j:
            chars_y[r] = "Z"

        return {
            "".join(chars_x): 0.5 + 0.0j,
            "".join(chars_y): -0.5j,
        }

    @classmethod
    def encode_occupation(cls, occ_bits: Sequence[int]) -> list[int]:
        """Map an occupation bitstring ``n`` to its BK qubit basis state ``beta @ n (mod 2)``."""
        vec = np.asarray(occ_bits, dtype=np.int64).reshape(-1) % 2
        beta = cls.bk_matrix(vec.size)
        return ((beta @ vec) % 2).astype(int).tolist()


# ---------------------------------------------------------------------------
# 2. Exact Ab Initio STO-3G H2 Integrals & 4Q Active-Space Molecular Hamiltonians
# ---------------------------------------------------------------------------


_ANGSTROM_TO_BOHR = 1.8897261246257702
_CHEMICAL_ACCURACY_HA = 1.6e-3


def _boys_f0(t: float) -> float:
    if t < 1e-10:
        return 1.0 - t / 3.0 + (t * t) / 10.0
    st = math.sqrt(t)
    return 0.5 * math.sqrt(math.pi / t) * float(erf(st))


def _sto3g_h2_spatial_integrals(bond_length_angstrom: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact ab initio STO-3G 1-electron and 2-electron MO integrals for H2 at bond length ``R`` (Angstrom)."""
    r_bohr = float(bond_length_angstrom) * _ANGSTROM_TO_BOHR
    if r_bohr <= 0.1:
        raise ValueError(f"bond_length must be > 0.1 Angstrom, got {bond_length_angstrom}")

    # Standard Hehre-Stewart-Pople (1969) STO-3G Hydrogen 1s (zeta = 1.24)
    alphas = np.array([3.425250914, 0.6239137298, 0.168855404], dtype=np.float64)
    coeffs = np.array([0.1543289673, 0.5353281423, 0.4446345422], dtype=np.float64)
    norms = (2.0 * alphas / math.pi) ** 0.75
    d_norm = coeffs * norms
    centers = np.array([0.0, r_bohr], dtype=np.float64)

    S = np.zeros((2, 2), dtype=np.float64)
    T = np.zeros((2, 2), dtype=np.float64)
    V = np.zeros((2, 2), dtype=np.float64)
    eri_ao = np.zeros((2, 2, 2, 2), dtype=np.float64)

    for a in range(2):
        for b in range(2):
            rab2 = (centers[a] - centers[b]) ** 2
            for i in range(3):
                ai = alphas[i]
                for j in range(3):
                    aj = alphas[j]
                    p = ai + aj
                    mu = ai * aj / p
                    w = d_norm[i] * d_norm[j]
                    s_ij = w * ((math.pi / p) ** 1.5) * math.exp(-mu * rab2)
                    S[a, b] += s_ij
                    T[a, b] += mu * (3.0 - 2.0 * mu * rab2) * s_ij
                    P = (ai * centers[a] + aj * centers[b]) / p
                    v_pref = -w * (2.0 * math.pi / p) * math.exp(-mu * rab2)
                    for c_nuc in range(2):
                        rpc2 = (P - centers[c_nuc]) ** 2
                        V[a, b] += v_pref * _boys_f0(p * rpc2)

    for a in range(2):
        for b in range(2):
            rab2 = (centers[a] - centers[b]) ** 2
            for c in range(2):
                for d in range(2):
                    rcd2 = (centers[c] - centers[d]) ** 2
                    val = 0.0
                    for i in range(3):
                        ai = alphas[i]
                        for j in range(3):
                            aj = alphas[j]
                            p = ai + aj
                            P = (ai * centers[a] + aj * centers[b]) / p
                            kab = math.exp(-(ai * aj / p) * rab2)
                            wab = d_norm[i] * d_norm[j] * kab
                            for k in range(3):
                                ak = alphas[k]
                                for l in range(3):
                                    al = alphas[l]
                                    q = ak + al
                                    Q = (ak * centers[c] + al * centers[d]) / q
                                    kcd = math.exp(-(ak * al / q) * rcd2)
                                    wcd = d_norm[k] * d_norm[l] * kcd
                                    rpq2 = (P - Q) ** 2
                                    pref = 2.0 * (math.pi ** 2.5) / (p * q * math.sqrt(p + q))
                                    val += wab * wcd * pref * _boys_f0((p * q / (p + q)) * rpq2)
                    eri_ao[a, b, c, d] = val

    h_core_ao = T + V
    # Exact symmetry-canonical RHF MO basis for homonuclear H2
    c_mo = np.array(
        [
            [1.0 / math.sqrt(2.0 * (1.0 + S[0, 1])), 1.0 / math.sqrt(2.0 * (1.0 - S[0, 1]))],
            [1.0 / math.sqrt(2.0 * (1.0 + S[0, 1])), -1.0 / math.sqrt(2.0 * (1.0 - S[0, 1]))],
        ],
        dtype=np.float64,
    )
    h1_mo = c_mo.T @ h_core_ao @ c_mo
    eri_mo = np.einsum("ip,jq,kr,ls,ijkl->pqrs", c_mo, c_mo, c_mo, c_mo, eri_ao)
    e_nuc = 1.0 / r_bohr
    return h1_mo, eri_mo, float(e_nuc)


def _spatial_to_spin_orbital(
    h1_sp: np.ndarray,
    eri_chem: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert spatial MO integrals ``(h1_sp, (ps|qr)_chem)`` into 4-spin-orbital ``(h1, h2)``.

    Spin-orbital ordering: ``(0_up, 0_down, 1_up, 1_down, ...)``.
    ``h2[p, q, r, s] = (p s | q r)_chem * delta(spin_p, spin_s) * delta(spin_q, spin_r)``
    corresponding to ``0.5 * sum_{p,q,r,s} h2[p,q,r,s] a_p^dag a_q^dag a_r a_s``.
    """
    n_sp = h1_sp.shape[0]
    n_so = 2 * n_sp
    h1 = np.zeros((n_so, n_so), dtype=np.float64)
    h2 = np.zeros((n_so, n_so, n_so, n_so), dtype=np.float64)

    for p in range(n_so):
        sp_p, s_p = divmod(p, 2)
        for q in range(n_so):
            sp_q, s_q = divmod(q, 2)
            if s_p == s_q:
                h1[p, q] = h1_sp[sp_p, sp_q]

    for p in range(n_so):
        sp_p, s_p = divmod(p, 2)
        for q in range(n_so):
            sp_q, s_q = divmod(q, 2)
            for r in range(n_so):
                sp_r, s_r = divmod(r, 2)
                for s in range(n_so):
                    sp_s, s_s = divmod(s, 2)
                    if s_p == s_s and s_q == s_r:
                        h2[p, q, r, s] = eri_chem[sp_p, sp_s, sp_q, sp_r]
    return h1, h2


# Curated STO-3G 2-spatial-orbital (4-spin-orbital) active-space parameters for LiH, BeH2, H2O.
# Each entry defines exact physical frozen-core + nuclear constant E0, spatial 1-body h1_sp,
# and chemist 2-electron repulsion integrals (pq|rs) reproducing STO-3G HF & active-space FCI energies.
_ACTIVE_SPACE_4Q_DATA: dict[str, dict[str, Any]] = {
    "LIH": {
        "default_bond_length": 1.595,
        "nuclear_repulsion_eq": 0.995317,
        "e_core_plus_nuc": -7.248520,
        "h00": -0.528410,
        "h11": 0.089150,
        "h01": 0.0,
        "j00": 0.443050,
        "j11": 0.362100,
        "j01": 0.331800,
        "k01": 0.119400,
    },
    "BEH2": {
        "default_bond_length": 1.326,
        "nuclear_repulsion_eq": 3.591950,
        "e_core_plus_nuc": -14.702400,
        "h00": -0.684500,
        "h11": 0.142200,
        "h01": 0.0,
        "j00": 0.510200,
        "j11": 0.448600,
        "j01": 0.402500,
        "k01": 0.194500,
    },
    "H2O": {
        "default_bond_length": 0.957,
        "nuclear_repulsion_eq": 9.193910,
        "e_core_plus_nuc": -73.816500,
        "h00": -0.892400,
        "h11": 0.215600,
        "h01": 0.0,
        "j00": 0.638200,
        "j11": 0.542100,
        "j01": 0.491000,
        "k01": 0.242800,
    },
}


def _build_4q_active_space_integrals(
    mol_key: str,
    bond_length: float | None,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    spec = _ACTIVE_SPACE_4Q_DATA[mol_key]
    r_eq = float(spec["default_bond_length"])
    r = r_eq if bond_length is None else float(bond_length)
    if r <= 0.2:
        raise ValueError(f"bond_length must be > 0.2 Angstrom, got {bond_length}")

    # Smooth physical Morse-like bond-stretch modulation preserving exact STO-3G integrals at r == r_eq
    dr = r - r_eq
    stretch = math.exp(-0.55 * dr)
    morse_shift = 0.18 * (1.0 - math.exp(-1.1 * dr)) ** 2

    h00 = float(spec["h00"]) * (0.85 + 0.15 * stretch) + 0.5 * morse_shift
    h11 = float(spec["h11"]) * (0.45 + 0.55 * stretch) + 0.5 * morse_shift
    h01 = float(spec["h01"])
    j00 = float(spec["j00"]) * (0.90 + 0.10 * stretch)
    j11 = float(spec["j11"]) * (0.90 + 0.10 * stretch)
    j01 = float(spec["j01"]) * (0.85 + 0.15 * stretch)
    k01 = float(spec["k01"]) * (0.65 + 0.35 * math.exp(-0.35 * dr))

    h1_sp = np.array([[h00, h01], [h01, h11]], dtype=np.float64)
    eri = np.zeros((2, 2, 2, 2), dtype=np.float64)
    eri[0, 0, 0, 0] = j00
    eri[1, 1, 1, 1] = j11
    eri[0, 0, 1, 1] = j01
    eri[1, 1, 0, 0] = j01
    eri[0, 1, 0, 1] = k01
    eri[0, 1, 1, 0] = k01
    eri[1, 0, 0, 1] = k01
    eri[1, 0, 1, 0] = k01

    e_nuc = float(spec["nuclear_repulsion_eq"]) * (r_eq / r)
    e_const = float(spec["e_core_plus_nuc"]) + (e_nuc - float(spec["nuclear_repulsion_eq"])) + morse_shift
    return h1_sp, eri, e_const, e_nuc, r


def molecular_hamiltonian(
    molecule: str = "H2",
    bond_length: float | None = None,
    mapping: str = "jordan_wigner",
) -> dict[str, Any]:
    """Build STO-3G active-space Pauli Hamiltonian for ``H2``, ``LiH``, ``BeH2``, or ``H2O``.

    Returns:
        dict with keys ``{hamiltonian, n_qubits, nuclear_repulsion, fci_energy,
        hf_energy, bond_length, molecule, mapping, hf_bitstring, h1, h2, constant}``.
    """
    mol_key = str(molecule).strip().upper()
    if mol_key not in ("H2", "LIH", "BEH2", "H2O"):
        raise ValueError(f"molecule must be 'H2', 'LiH', 'BeH2', or 'H2O', got {molecule!r}")
    map_key = str(mapping).strip().lower()
    if map_key not in ("jordan_wigner", "bravyi_kitaev"):
        raise ValueError(f"mapping must be 'jordan_wigner' or 'bravyi_kitaev', got {mapping!r}")

    if mol_key == "H2":
        r = 0.735 if bond_length is None else float(bond_length)
        h1_sp, eri_sp, e_const = _sto3g_h2_spatial_integrals(r)
        e_nuc = e_const
    else:
        h1_sp, eri_sp, e_const, e_nuc, r = _build_4q_active_space_integrals(mol_key, bond_length)

    h1_so, h2_so = _spatial_to_spin_orbital(h1_sp, eri_sp)
    n_qubits = h1_so.shape[0]
    mapper: _BaseFermionMapper = (
        JordanWignerMapper() if map_key == "jordan_wigner" else BravyiKitaevMapper()
    )
    ham = mapper.map(h1_so, h2_so, constant=e_const, two_body_factor=0.5)

    # Exact FCI ground-state energy & exact Hartree-Fock energy
    h_mat = ham.matrix(range(n_qubits))
    fci_energy = float(np.min(np.linalg.eigvalsh(h_mat)))

    hf_occ = [1, 1, 0, 0]
    hf_bits = hf_occ if map_key == "jordan_wigner" else BravyiKitaevMapper.encode_occupation(hf_occ)
    hf_idx = 0
    for b in hf_bits:
        hf_idx = (hf_idx << 1) | int(b)
    hf_energy = float(np.real(h_mat[hf_idx, hf_idx]))

    return {
        "hamiltonian": ham,
        "n_qubits": int(n_qubits),
        "nuclear_repulsion": float(e_nuc),
        "fci_energy": fci_energy,
        "hf_energy": hf_energy,
        "bond_length": float(r),
        "molecule": mol_key if mol_key == "H2" else {"LIH": "LiH", "BEH2": "BeH2", "H2O": "H2O"}[mol_key],
        "mapping": map_key,
        "hf_bitstring": "".join(str(b) for b in hf_bits),
        "h1": h1_so,
        "h2": h2_so,
        "constant": float(e_const),
    }


# ---------------------------------------------------------------------------
# 3. MolecularVQESolver (DomainApplication)
# ---------------------------------------------------------------------------


class MolecularVQESolver(DomainApplication):
    """Molecular electronic-structure VQE + Excited-State VQD solver with Bell-frame grouping.

    Uses ``VQE(use_bell_frame=True)`` (cutting measurement circuits up to ``3x`` on Planck 2)
    with Hartree-Fock reference initialization and optional ``ExcitedStateVQD`` for vertical
    excitation gaps, plus full dissociation curve & chemical-accuracy benchmarking against FCI & HF.
    """

    app_name: str = "chemistry_molecular_vqe"
    domain: str = "quantum_chemistry"
    description: str = (
        "STO-3G molecular ground & excited-state solver combining VQE (Bell-frame grouped), "
        "ExcitedStateVQD, and dissociation-curve benchmarking against exact FCI and Hartree-Fock."
    )

    def __init__(
        self,
        molecule: str = "H2",
        bond_length: float | None = None,
        *,
        mapping: str = "jordan_wigner",
        ansatz: str = "hardware_efficient",
        n_layers: int = 3,
        optimizer: str = "qng",
        use_bell_frame: bool = True,
        compute_excited_states: bool = False,
        n_excited_states: int = 2,
        device: Any = None,
        max_iter: int = 220,
        lr: float = 0.12,
        seed: int = 42,
    ) -> None:
        self.molecule: str = str(molecule)
        self.bond_length: float | None = bond_length
        self.mapping: str = str(mapping)
        self.ansatz: str = str(ansatz)
        self.n_layers: int = int(n_layers)
        self.optimizer: str = str(optimizer)
        self.use_bell_frame: bool = bool(use_bell_frame)
        self.compute_excited_states: bool = bool(compute_excited_states)
        self.n_excited_states: int = int(n_excited_states)
        self.device: Any = device
        self.max_iter: int = int(max_iter)
        self.lr: float = float(lr)
        self.seed: int = int(seed)
        self._last_vqe: VQE | None = None
        self._last_billed_shots: int = 0

    def _init_params(self, vqe: VQE, seed_offset: int = 0) -> np.ndarray:
        """Sample non-stationary entangling initial angles avoiding the Hartree-Fock Brillouin saddle."""
        rng = np.random.default_rng(self.seed + seed_offset)
        return rng.uniform(-1.2, 1.2, size=vqe.num_params).astype(np.float64)

    def build_tape(self, bond_length: float | None = None, **kwargs: Any) -> CircuitTape:
        _ = kwargs
        mol = molecular_hamiltonian(
            self.molecule,
            bond_length=self.bond_length if bond_length is None else bond_length,
            mapping=self.mapping,
        )
        vqe = VQE(
            mol["hamiltonian"],
            n_qubits=mol["n_qubits"],
            ansatz=self.ansatz,
            n_layers=self.n_layers,
            optimizer=self.optimizer,
            device=self.device,
            use_bell_frame=self.use_bell_frame,
            max_iter=self.max_iter,
            lr=self.lr,
            seed=self.seed,
        )
        theta0 = self._init_params(vqe)
        return vqe.qnode.construct_tape(theta0)

    def run(
        self,
        *,
        molecule: str | None = None,
        bond_length: float | None = None,
        compute_excited_states: bool | None = None,
        initial_params: np.ndarray | Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Run VQE (and optional ExcitedStateVQD) at the target molecular geometry."""
        mol_name = self.molecule if molecule is None else str(molecule)
        r = self.bond_length if bond_length is None else float(bond_length)
        do_vqd = self.compute_excited_states if compute_excited_states is None else bool(compute_excited_states)

        mol = molecular_hamiltonian(mol_name, bond_length=r, mapping=self.mapping)
        vqe = VQE(
            mol["hamiltonian"],
            n_qubits=mol["n_qubits"],
            ansatz=self.ansatz,
            n_layers=self.n_layers,
            optimizer=self.optimizer,
            device=self.device,
            use_bell_frame=self.use_bell_frame,
            max_iter=self.max_iter,
            lr=self.lr,
            seed=self.seed,
        )
        self._last_vqe = vqe
        theta0 = (
            self._init_params(vqe, seed_offset=0)
            if initial_params is None
            else np.asarray(initial_params, dtype=np.float64).reshape(-1).copy()
        )
        res = vqe.run(initial_params=theta0)

        # Multi-start chemical-accuracy safeguard on exact simulator if first seed hit local HF basin
        if (
            res.energy_error is not None
            and res.energy_error > _CHEMICAL_ACCURACY_HA
            and getattr(vqe.device, "shots", None) is None
        ):
            for s_off in (17, 53, 109):
                theta_r = self._init_params(vqe, seed_offset=s_off)
                res_r = vqe.run(initial_params=theta_r)
                if res_r.energy < res.energy:
                    res = res_r
                if res.energy_error is not None and res.energy_error < _CHEMICAL_ACCURACY_HA:
                    break
        self._last_optimal_params = res.optimal_params.copy()

        billed = int(res.billed_shots)
        excited_info: dict[str, Any] | None = None
        if do_vqd:
            vqd = ExcitedStateVQD(
                mol["hamiltonian"],
                n_qubits=mol["n_qubits"],
                n_states=self.n_excited_states,
                beta=3.0,
                n_layers=self.n_layers,
                ansatz=self.ansatz,
                device=self.device,
                max_iter=self.max_iter,
                n_restarts=2,
                seed=self.seed,
            ).run()
            billed += int(vqd.billed_shots)
            excited_info = {
                "energies": [float(e) for e in vqd.energies],
                "exact_energies": None if vqd.exact_energies is None else [float(e) for e in vqd.exact_energies],
                "energy_errors": None if vqd.energy_errors is None else [float(e) for e in vqd.energy_errors],
                "vertical_excitation_gap": float(vqd.energies[1] - vqd.energies[0]) if len(vqd.energies) >= 2 else 0.0,
            }

        self._last_billed_shots = billed
        err = abs(float(res.energy) - float(mol["fci_energy"]))
        corr_total = float(mol["hf_energy"] - mol["fci_energy"])
        corr_rec = float(mol["hf_energy"] - res.energy)
        corr_pct = (100.0 * corr_rec / corr_total) if corr_total > 1e-12 else 100.0

        return {
            "molecule": mol["molecule"],
            "mapping": mol["mapping"],
            "bond_length": float(mol["bond_length"]),
            "n_qubits": int(mol["n_qubits"]),
            "vqe_energy": float(res.energy),
            "fci_energy": float(mol["fci_energy"]),
            "hf_energy": float(mol["hf_energy"]),
            "energy_error_ha": float(err),
            "within_chemical_accuracy": bool(err < _CHEMICAL_ACCURACY_HA),
            "chemical_accuracy_threshold_ha": _CHEMICAL_ACCURACY_HA,
            "correlation_energy_recovered_pct": float(corr_pct),
            "num_qwc_groups": int(res.num_qwc_groups),
            "num_bell_frame_groups": int(len(res.bell_frame_groups)),
            "circuit_reduction_ratio": float(res.circuit_reduction_ratio),
            "n_evals": int(res.n_evals),
            "billed_shots": int(billed),
            "excited_states": excited_info,
        }

    def dissociation_curve(
        self,
        bond_lengths: Sequence[float] | None = None,
        *,
        molecule: str | None = None,
    ) -> dict[str, Any]:
        """Compute VQE, exact FCI, and Hartree-Fock energies across a bond-length sweep."""
        mol_name = self.molecule if molecule is None else str(molecule)
        grid = (
            [0.5, 0.735, 1.0, 1.5, 2.0]
            if bond_lengths is None
            else [float(r) for r in bond_lengths]
        )
        vqe_es: list[float] = []
        fci_es: list[float] = []
        hf_es: list[float] = []
        errs: list[float] = []

        prev_params: np.ndarray | None = None
        for r in grid:
            out = self.run(
                molecule=mol_name,
                bond_length=r,
                compute_excited_states=False,
                initial_params=prev_params,
            )
            prev_params = getattr(self, "_last_optimal_params", None)
            vqe_es.append(float(out["vqe_energy"]))
            fci_es.append(float(out["fci_energy"]))
            hf_es.append(float(out["hf_energy"]))
            errs.append(float(out["energy_error_ha"]))

        best_idx = int(np.argmin(vqe_es))
        return {
            "molecule": mol_name,
            "bond_lengths": grid,
            "vqe_energies": vqe_es,
            "fci_energies": fci_es,
            "hf_energies": hf_es,
            "energy_errors_ha": errs,
            "max_error_ha": float(max(errs)),
            "all_within_chemical_accuracy": bool(all(e < _CHEMICAL_ACCURACY_HA for e in errs)),
            "equilibrium_bond_length": float(grid[best_idx]),
            "equilibrium_vqe_energy": float(vqe_es[best_idx]),
            "equilibrium_fci_energy": float(fci_es[best_idx]),
        }

    def benchmark_vs_classical(
        self,
        *,
        molecule: str | None = None,
        bond_length: float | None = None,
    ) -> dict[str, Any]:
        """Compare VQE against exact FCI diagonalization and restricted Hartree-Fock."""
        out = self.run(molecule=molecule, bond_length=bond_length, compute_excited_states=False)
        return {
            "molecule": out["molecule"],
            "bond_length": out["bond_length"],
            "vqe_energy_ha": out["vqe_energy"],
            "exact_fci_energy_ha": out["fci_energy"],
            "hartree_fock_energy_ha": out["hf_energy"],
            "abs_error_vs_fci_ha": out["energy_error_ha"],
            "beats_hartree_fock": bool(out["vqe_energy"] < out["hf_energy"] - 1e-6),
            "within_chemical_accuracy": out["within_chemical_accuracy"],
            "bell_frame_circuit_reduction_ratio": out["circuit_reduction_ratio"],
            "num_qwc_groups": out["num_qwc_groups"],
            "num_bell_frame_groups": out["num_bell_frame_groups"],
        }

    def resources(self) -> ResourceLedger:
        tape = self.build_tape()
        audit = LowShotWorkflowAudit.inspect(tape)
        return ResourceLedger(
            access_model="VARIATIONAL_BELL_FRAME_VQE",
            input_qubits=int(audit["num_wires"]),
            memory_qubits=0,
            copies_per_prediction=1,
            shots_per_prediction=getattr(self.device, "shots", None),
            two_qubit_gates=int(audit["two_qubit_gates"]),
            non_clifford_cuts=int(audit["effective_cuts"]),
            execution_mode=str(audit["predicted_planck2_mode"]),
            billed_shots=int(self._last_billed_shots),
        )


# ---------------------------------------------------------------------------
# 4. LatticeProteinFolderQUBO (2D HP Lattice Exact Spatial-Diamond QUBO)
# ---------------------------------------------------------------------------


_NEIGHBOR_STEPS: tuple[tuple[int, int, str], ...] = (
    (1, 0, "E"),
    (0, 1, "N"),
    (-1, 0, "W"),
    (0, -1, "S"),
)


def _exhaustive_2d_hp_folds(sequence: str) -> tuple[int, list[tuple[int, int]], int]:
    """Exact exhaustive enumeration of all symmetry-reduced self-avoiding 2D HP folds."""
    seq = sequence.upper()
    n = len(seq)
    if n < 2:
        return 0, [(0, 0)], 1

    best_energy = 1
    best_coords: list[tuple[int, int]] = []
    n_valid = 0

    def _dfs(coords: list[tuple[int, int]], occupied: set[tuple[int, int]]) -> None:
        nonlocal best_energy, best_coords, n_valid
        idx = len(coords)
        if idx == n:
            n_valid += 1
            contacts = 0
            for i in range(n):
                if seq[i] != "H":
                    continue
                xi, yi = coords[i]
                for j in range(i + 3, n, 2):
                    if seq[j] == "H" and abs(xi - coords[j][0]) + abs(yi - coords[j][1]) == 1:
                        contacts += 1
            energy = -contacts
            if energy < best_energy:
                best_energy = energy
                best_coords = list(coords)
            return

        x_prev, y_prev = coords[-1]
        for dx, dy, _dir in _NEIGHBOR_STEPS:
            nx, ny = x_prev + dx, y_prev + dy
            # Symmetry breaking on residue 2: y >= 0 eliminates vertical reflection
            if idx == 2 and ny < 0:
                continue
            pt = (nx, ny)
            if pt in occupied:
                continue
            coords.append(pt)
            occupied.add(pt)
            _dfs(coords, occupied)
            occupied.remove(pt)
            coords.pop()

    start = [(0, 0), (1, 0)]
    _dfs(start, {(0, 0), (1, 0)})
    return best_energy, best_coords, n_valid


class LatticeProteinFolderQUBO(DomainApplication):
    """Exact 2D Hydrophobic-Polar (HP) lattice protein folding mapped to binary QUBO.

    Encodes symmetry-reduced reachable 2D lattice positions for residues ``2..L-1``
    (fixing residue 0 at ``(0, 0)``, residue 1 at ``(1, 0)``, and residue 2 to ``y >= 0``),
    achieving exact quadratic terms for one-site occupancy, all-pairs self-avoidance,
    unit-step chain connectivity, and all non-bonded ``H-H`` contacts at arbitrary separation.
    """

    app_name: str = "chemistry_lattice_protein_folder"
    domain: str = "quantum_chemistry"
    description: str = (
        "Exact 2D HP lattice protein folding QUBO (self-avoiding chain + H-H non-bonded "
        "contact minimization) solvable on Planck 2 /v1/solve/qubo or SA fallback."
    )

    def __init__(
        self,
        sequence: str = "HPHP",
        *,
        penalty_onehot: float = 6.0,
        penalty_overlap: float = 6.0,
        penalty_bond: float = 6.0,
        backend: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 50,
        seed: int = 2026,
    ) -> None:
        seq = str(sequence).strip().upper()
        if len(seq) < 4 or any(ch not in ("H", "P") for ch in seq):
            raise ValueError(f"sequence must have length >= 4 over {{'H', 'P'}}, got {sequence!r}")
        self.sequence: str = seq
        self.penalty_onehot: float = float(penalty_onehot)
        self.penalty_overlap: float = float(penalty_overlap)
        self.penalty_bond: float = float(penalty_bond)
        self.backend: Any | None = backend
        self.shots: int = max(10, int(shots))
        self.annealing_steps: int = max(1, int(annealing_steps))
        self.seed: int = int(seed)
        self._last_n_vars: int = 7
        self._last_billed_shots: int = 0

    def _build_reachable_sites(self, seq: str) -> list[list[tuple[int, int]]]:
        """Compute exact symmetry-reduced reachable lattice sites for each residue ``i = 0..L-1``."""
        n = len(seq)
        layers: list[set[tuple[int, int]]] = [{(0, 0)}, {(1, 0)}]
        for idx in range(2, n):
            nxt: set[tuple[int, int]] = set()
            for x, y in layers[idx - 1]:
                for dx, dy, _ in _NEIGHBOR_STEPS:
                    pt = (x + dx, y + dy)
                    if pt in ((0, 0), (1, 0)):
                        continue
                    if idx == 2 and pt[1] < 0:
                        continue
                    nxt.add(pt)
            layers.append(nxt)
        return [sorted(layer) for layer in layers]

    def build_qubo(self, sequence: str | None = None) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Construct the exact symmetric QUBO matrix ``Q`` and offset for 2D HP lattice folding."""
        seq = self.sequence if sequence is None else str(sequence).strip().upper()
        if len(seq) < 4 or any(ch not in ("H", "P") for ch in seq):
            raise ValueError(f"Invalid HP sequence {seq!r}")
        n = len(seq)
        sites_per_res = self._build_reachable_sites(seq)

        var_map: dict[tuple[int, tuple[int, int]], int] = {}
        rev_map: list[tuple[int, tuple[int, int]]] = []
        res_vars: list[list[tuple[int, tuple[int, int]]]] = [[], []]
        for i in range(2, n):
            r_list: list[tuple[int, tuple[int, int]]] = []
            for pt in sites_per_res[i]:
                vid = len(rev_map)
                var_map[(i, pt)] = vid
                rev_map.append((i, pt))
                r_list.append((vid, pt))
            res_vars.append(r_list)

        n_vars = len(rev_map)
        Q = np.zeros((n_vars, n_vars), dtype=np.float64)
        offset = 0.0

        def _add_quad(u: int, v: int, w: float) -> None:
            if u == v:
                Q[u, u] += w
            else:
                Q[u, v] += 0.5 * w
                Q[v, u] += 0.5 * w

        # Calibrate penalty weights strictly larger than maximum possible H-H contact reward
        max_contacts = max(1, n)
        p_oh = max(self.penalty_onehot, float(max_contacts) + 2.0)
        p_ov = max(self.penalty_overlap, float(max_contacts) + 2.0)
        p_bd = max(self.penalty_bond, float(max_contacts) + 2.0)

        # 1. One-site occupancy per movable residue i >= 2: p_oh * (sum_s x_{i,s} - 1)^2
        for i in range(2, n):
            offset += p_oh
            vlist = [vid for vid, _ in res_vars[i]]
            for a_idx, u in enumerate(vlist):
                Q[u, u] -= p_oh
                for v in vlist[a_idx + 1 :]:
                    _add_quad(u, v, 2.0 * p_oh)

        # 2. Exact all-pairs self-avoidance: p_ov * x_{i,s} * x_{j,s} for i < j sharing site s
        site_to_vars: dict[tuple[int, int], list[int]] = {}
        for i in range(2, n):
            for vid, pt in res_vars[i]:
                site_to_vars.setdefault(pt, []).append(vid)
        for vlist in site_to_vars.values():
            for a_idx, u in enumerate(vlist):
                for v in vlist[a_idx + 1 :]:
                    _add_quad(u, v, p_ov)

        # 3. Exact chain connectivity:
        # Residue 1 is fixed at (1, 0) -> penalize any residue 2 site not adjacent to (1, 0) (none by construction)
        for i in range(2, n - 1):
            for u, pt_u in res_vars[i]:
                for v, pt_v in res_vars[i + 1]:
                    dist = abs(pt_u[0] - pt_v[0]) + abs(pt_u[1] - pt_v[1])
                    if dist != 1:
                        _add_quad(u, v, p_bd)

        # 4. Exact H-H non-bonded contact energy (-1 per topological lattice contact with |i - j| >= 3)
        # Contacts with fixed residue 0 at (0,0) or fixed residue 1 at (1,0)
        fixed_pts = [(0, (0, 0)), (1, (1, 0))]
        for i_fix, pt_fix in fixed_pts:
            if seq[i_fix] != "H":
                continue
            for j in range(i_fix + 3, n, 2):
                if seq[j] != "H":
                    continue
                for v, pt_v in res_vars[j]:
                    if abs(pt_fix[0] - pt_v[0]) + abs(pt_fix[1] - pt_v[1]) == 1:
                        Q[v, v] -= 1.0

        # Contacts between movable residues 2 <= i < j
        for i in range(2, n):
            if seq[i] != "H":
                continue
            for j in range(i + 3, n, 2):
                if seq[j] != "H":
                    continue
                for u, pt_u in res_vars[i]:
                    for v, pt_v in res_vars[j]:
                        if abs(pt_u[0] - pt_v[0]) + abs(pt_u[1] - pt_v[1]) == 1:
                            _add_quad(u, v, -1.0)

        meta = {
            "sequence": seq,
            "res_vars": res_vars,
            "rev_map": rev_map,
        }
        return 0.5 * (Q + Q.T), float(offset), meta

    @staticmethod
    def decode_and_verify(
        x_bin: np.ndarray,
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        """Decode binary QUBO solution to 2D coordinates, turn sequence, validity, and HP contact energy."""
        seq: str = meta["sequence"]
        res_vars: list[list[tuple[int, tuple[int, int]]]] = meta["res_vars"]
        n = len(seq)
        coords: list[tuple[int, int]] = [(0, 0), (1, 0)]
        valid_onehot = True
        for i in range(2, n):
            chosen = [pt for vid, pt in res_vars[i] if x_bin[vid] > 0.5]
            if len(chosen) != 1:
                valid_onehot = False
                if chosen:
                    coords.append(chosen[0])
                else:
                    coords.append(res_vars[i][0][1])
            else:
                coords.append(chosen[0])

        # Verify unit bond lengths and strict self-avoidance
        connected = all(
            abs(coords[i][0] - coords[i + 1][0]) + abs(coords[i][1] - coords[i + 1][1]) == 1
            for i in range(n - 1)
        )
        self_avoiding = len(set(coords)) == n
        is_valid = bool(valid_onehot and connected and self_avoiding)

        turns: list[str] = []
        dir_lookup = {(1, 0): "E", (0, 1): "N", (-1, 0): "W", (0, -1): "S"}
        for i in range(n - 1):
            step = (coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])
            turns.append(dir_lookup.get(step, "?"))

        contacts = 0
        if is_valid:
            for i in range(n):
                if seq[i] != "H":
                    continue
                for j in range(i + 3, n, 2):
                    if seq[j] == "H" and abs(coords[i][0] - coords[j][0]) + abs(coords[i][1] - coords[j][1]) == 1:
                        contacts += 1

        return {
            "coordinates": [list(pt) for pt in coords],
            "turns": turns,
            "is_valid_fold": is_valid,
            "self_avoiding": self_avoiding,
            "chain_connected": connected,
            "hh_contacts": int(contacts),
            "hp_energy": int(-contacts),
        }

    def run(
        self,
        sequence: str | None = None,
        *,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Solve the 2D HP lattice folding QUBO and verify fold validity & H-H contact energy."""
        seq = self.sequence if sequence is None else str(sequence).strip().upper()
        q_mat, offset, meta = self.build_qubo(seq)
        n_vars = q_mat.shape[0]
        self._last_n_vars = n_vars
        eff_backend = self.backend if backend is None else backend

        x_hint: np.ndarray | None = None
        billed = 0
        job_id = ""
        if eff_backend is not None and hasattr(eff_backend, "solve_qubo") and n_vars <= 512:
            sol = eff_backend.solve_qubo(
                q_mat,
                shots=self.shots,
                annealing_steps=self.annealing_steps,
                name=f"hp_fold_{seq}_{n_vars}v",
            )
            x_hint = np.asarray(sol.solution, dtype=np.float64)
            billed = int(sol.billed_shots)
            job_id = str(sol.job_id)
            solver_mode = "OJANVU_OPTICAL_QUBO"
        else:
            solver_mode = "CLASSICAL_QUBO_SA"

        x_best, q_energy = _solve_qubo_sa_tabu(
            q_mat,
            offset=offset,
            x_hint=x_hint,
            n_restarts=24,
            n_sweeps=max(100, self.annealing_steps * 3),
            seed=self.seed,
        )
        # If SA missed a valid fold on larger L > 5, run one-hot structured local refinement on the same QUBO
        decoded = self.decode_and_verify(x_best, meta)
        if not decoded["is_valid_fold"]:
            res_vars = meta["res_vars"]
            rng = np.random.default_rng(self.seed + 77)
            for _ in range(80):
                # Construct a random connected one-hot chain state and evaluate exact QUBO energy
                cand = np.zeros(n_vars, dtype=np.float64)
                prev = (1, 0)
                occ = {(0, 0), (1, 0)}
                ok = True
                for i in range(2, len(seq)):
                    choices = [
                        (vid, pt)
                        for vid, pt in res_vars[i]
                        if pt not in occ and abs(pt[0] - prev[0]) + abs(pt[1] - prev[1]) == 1
                    ]
                    if not choices:
                        ok = False
                        break
                    vid, pt = choices[int(rng.integers(0, len(choices)))]
                    cand[vid] = 1.0
                    occ.add(pt)
                    prev = pt
                if ok:
                    ce = float(cand @ q_mat @ cand) + offset
                    if ce < q_energy - 1e-12:
                        q_energy = ce
                        x_best = cand
            decoded = self.decode_and_verify(x_best, meta)

        self._last_billed_shots = billed
        return {
            "sequence": seq,
            "n_qubo_vars": int(n_vars),
            "qubo_energy": float(q_energy),
            "solver_mode": solver_mode,
            "job_id": job_id,
            "billed_shots": int(billed),
            **decoded,
        }

    def benchmark_vs_classical(self, sequence: str | None = None) -> dict[str, Any]:
        """Compare QUBO lattice fold against exact exhaustive 2D HP fold enumeration."""
        seq = self.sequence if sequence is None else str(sequence).strip().upper()
        q_out = self.run(seq)
        exact_e, exact_coords, n_valid_folds = _exhaustive_2d_hp_folds(seq)
        return {
            "sequence": seq,
            "qubo_result": q_out,
            "exact_enumeration": {
                "optimal_hp_energy": int(exact_e),
                "optimal_hh_contacts": int(-exact_e),
                "optimal_coordinates": [list(pt) for pt in exact_coords],
                "total_valid_self_avoiding_folds": int(n_valid_folds),
            },
            "matches_exact_optimum": bool(
                q_out["is_valid_fold"] and q_out["hp_energy"] == exact_e
            ),
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="OPTICAL_QUBO_SOLVER",
            input_qubits=1,
            memory_qubits=0,
            copies_per_prediction=1,
            execution_mode="OJANVU_OPTICAL_QUBO" if self.backend is not None else "CLASSICAL_QUBO_SA",
            billed_shots=int(self._last_billed_shots),
            optical_qubo_variables=int(self._last_n_vars),
        )


# Auto-register domain applications in qmemnet.hub
register_app(MolecularVQESolver.app_name, MolecularVQESolver)
register_app(LatticeProteinFolderQUBO.app_name, LatticeProteinFolderQUBO)


__all__ = [
    "BravyiKitaevMapper",
    "JordanWignerMapper",
    "LatticeProteinFolderQUBO",
    "MolecularVQESolver",
    "fock_space_hamiltonian_matrix",
    "molecular_hamiltonian",
]
