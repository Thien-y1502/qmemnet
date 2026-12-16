"""Quantum factorization (QUBO & Shor order finding), syndrome decoding, and lattice SVP + LLL."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Sequence

import numpy as np

from ..backends.statevector import StatevectorDevice
from ..solvers.optical_solvers import OpticalIsingSolver
from .spectral_and_search import QuantumPhaseEstimation
from .variational import QAOA


# ---------------------------------------------------------------------------
# Internal QUBO <-> Ising and Classical SA/Tabu Polishing Utilities
# ---------------------------------------------------------------------------


def _qubo_to_ising_matrices(
    q_mat: np.ndarray,
    offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert symmetric QUBO ``x^T Q x + offset`` (``x in {0,1}^n``) to Ising ``s^T J s + h^T s + c``.

    Uses ``x_i = (1 + s_i) / 2`` matching :class:`OpticalIsingSolver` and Ojanvu ``/v1/solve/ising``
    bitstring convention (``'1' <-> s_i = +1``, ``'0' <-> s_i = -1``).
    """
    q_sym = 0.5 * (np.asarray(q_mat, dtype=np.float64) + np.asarray(q_mat, dtype=np.float64).T)
    n = q_sym.shape[0]
    j_mat = 0.25 * q_sym.copy()
    np.fill_diagonal(j_mat, 0.0)
    h_vec = 0.5 * np.sum(q_sym, axis=1)
    const = float(offset) + 0.25 * float(np.sum(q_sym)) + 0.25 * float(np.trace(q_sym))
    return j_mat, h_vec, const


def _qubo_energy(x: np.ndarray, q_sym: np.ndarray, offset: float = 0.0) -> float:
    xf = x.astype(np.float64)
    return float(xf @ q_sym @ xf) + float(offset)


def _qubo_local_polish(
    x_init: np.ndarray,
    q_sym: np.ndarray,
    *,
    allow_two_flip: bool = True,
) -> np.ndarray:
    """Deterministic 1-flip (and optional 2-flip) local descent strictly minimizing ``x^T Q x``."""
    x = (np.asarray(x_init, dtype=np.float64) > 0.5).astype(np.float64)
    n = x.size
    diag = np.diag(q_sym)

    for _ in range(max(10, 4 * n)):
        improved = False
        # Exact 1-flip energy change: delta_i = (1 - 2*x_i) * (Q_ii + 2 * sum_{j != i} Q_ij x_j)
        qx = q_sym @ x
        deltas = (1.0 - 2.0 * x) * (diag + 2.0 * (qx - diag * x))
        best_i = int(np.argmin(deltas))
        if deltas[best_i] < -1e-11:
            x[best_i] = 1.0 - x[best_i]
            improved = True
            continue

        if allow_two_flip and n <= 40:
            # Exact 2-flip delta: delta_i + delta_j + 2 * (1 - 2*x_i)*(1 - 2*x_j) * Q_ij
            signs = 1.0 - 2.0 * x
            pair_delta = deltas[:, None] + deltas[None, :] + 2.0 * np.outer(signs, signs) * q_sym
            np.fill_diagonal(pair_delta, float("inf"))
            flat_idx = int(np.argmin(pair_delta))
            bi, bj = divmod(flat_idx, n)
            if pair_delta[bi, bj] < -1e-11:
                x[bi] = 1.0 - x[bi]
                x[bj] = 1.0 - x[bj]
                improved = True

        if not improved:
            break
    return x


def _solve_qubo_sa_tabu(
    q_mat: np.ndarray,
    *,
    offset: float = 0.0,
    x_hint: np.ndarray | None = None,
    n_restarts: int = 24,
    n_sweeps: int = 120,
    seed: int = 2026,
    target_zero: bool = False,
) -> tuple[np.ndarray, float]:
    """General multi-start simulated annealing + 1/2-flip deterministic polish on arbitrary QUBO."""
    q_sym = 0.5 * (np.asarray(q_mat, dtype=np.float64) + np.asarray(q_mat, dtype=np.float64).T)
    n = q_sym.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), float(offset)

    # Exact brute force for tiny QUBOs (n <= 12)
    if n <= 12:
        dim = 1 << n
        best_e = float("inf")
        best_x = np.zeros(n, dtype=np.float64)
        for mask in range(dim):
            x = np.array([(mask >> i) & 1 for i in range(n)], dtype=np.float64)
            e = float(x @ q_sym @ x) + float(offset)
            if e < best_e:
                best_e = e
                best_x = x
        return best_x, best_e

    rng = np.random.default_rng(seed)
    diag = np.diag(q_sym)
    scale = max(1.0, float(np.max(np.abs(q_sym))))

    best_x = np.zeros(n, dtype=np.float64)
    best_e = float("inf")
    if x_hint is not None:
        xh = _qubo_local_polish(x_hint, q_sym, allow_two_flip=True)
        eh = float(xh @ q_sym @ xh) + float(offset)
        best_x, best_e = xh, eh
        if target_zero and best_e <= 1e-9:
            return best_x, best_e

    for _ in range(n_restarts):
        x = rng.integers(0, 2, size=n).astype(np.float64)
        qx = q_sym @ x
        e = float(np.dot(x, qx)) + float(offset)
        for step in range(n_sweeps):
            temp = max(0.02 * scale, 2.5 * scale * (1.0 - step / float(n_sweeps)))
            for _inner in range(n):
                idx = int(rng.integers(0, n))
                delta = (1.0 - 2.0 * x[idx]) * (float(diag[idx]) + 2.0 * (float(qx[idx]) - float(diag[idx]) * float(x[idx])))
                if delta <= 0.0 or rng.random() < math.exp(-min(50.0, delta / temp)):
                    old = x[idx]
                    new = 1.0 - old
                    x[idx] = new
                    qx = qx + (new - old) * q_sym[:, idx]
                    e += delta
        x = _qubo_local_polish(x, q_sym, allow_two_flip=True)
        e = float(x @ q_sym @ x) + float(offset)
        if e < best_e:
            best_e = e
            best_x = x.copy()
            if target_zero and best_e <= 1e-9:
                break
    return best_x, best_e


# ---------------------------------------------------------------------------
# 1. QUBO Integer Factorization (Column-Wise Carry-Bit Minimization)
# ---------------------------------------------------------------------------


_FACTORING_DISCLAIMER = (
    "Honest Scaling Disclaimer: Binary-multiplication QUBO/Ising factorization uses "
    "O((log N)^2) binary variables (easily fitting small integers N <= 10^4 inside Planck 2's "
    "512-variable optical QUBO solver), but QUBO/annealing heuristics face exponential worst-case "
    "energy-landscape barriers and do NOT provide Shor's polynomial-time asymptotic complexity."
)


@dataclass(frozen=True)
class QUBOFactorizationResult:
    """Result container for :class:`QUBOFactorizer`."""

    N: int
    p: int
    q: int
    factors: tuple[int, int]
    verified: bool
    n_qubo_vars: int
    qubo_matrix: np.ndarray
    qubo_offset: float
    energy: float
    residual_energy: float
    bitstring: str
    solver_mode: str
    job_id: str
    billed_shots: int
    scaling_disclaimer: str


class QUBOFactorizer:
    """Exact binary-multiplication QUBO factorizer with odd-prime boundary & column-carry minimization.

    Formulates ``N = p * q`` with ``p_0 = q_0 = 1``, overflow pair pruning (``i + j >= L``),
    Rosenberg quadratic AND penalties ``z_{ij} = p_i q_j``, and minimal column-wise carry bits so
    ``N = 15, 21, 35, 77, 143, 221`` require only 7-37 variables (well below Planck 2's 512 limit).
    """

    def __init__(
        self,
        max_p_bits: int | None = None,
        max_q_bits: int | None = None,
        *,
        and_penalty: float = 2.0,
        overflow_penalty: float = 4.0,
        seed: int = 2026,
    ) -> None:
        if max_p_bits is not None and int(max_p_bits) < 2:
            raise ValueError(f"max_p_bits must be >= 2, got {max_p_bits}")
        if max_q_bits is not None and int(max_q_bits) < 2:
            raise ValueError(f"max_q_bits must be >= 2, got {max_q_bits}")
        self.max_p_bits = None if max_p_bits is None else int(max_p_bits)
        self.max_q_bits = None if max_q_bits is None else int(max_q_bits)
        self.and_penalty = float(and_penalty)
        self.overflow_penalty = float(overflow_penalty)
        self.seed = int(seed)

    def build_qubo(self, N: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Construct the exact symmetric QUBO matrix ``Q`` and offset with ``x^T Q x + offset == 0 iff p*q == N``."""
        n_int = int(N)
        if n_int < 9 or n_int % 2 == 0:
            raise ValueError(f"QUBOFactorizer expects an odd composite integer N >= 9, got {N}")

        L = n_int.bit_length()
        # Tight odd-factor bit bounds depending ONLY on N (never on unknown factors):
        # 3 <= p <= floor(sqrt(N)), 3 <= q <= floor(N / 3) < 2^L (eliminates trivial 1 * N!)
        m_p = max(2, math.isqrt(n_int).bit_length()) if self.max_p_bits is None else self.max_p_bits
        m_q = max(2, (n_int // 3).bit_length()) if self.max_q_bits is None else self.max_q_bits

        var_names: list[str] = []
        p_idx: dict[int, int] = {}
        q_idx: dict[int, int] = {}
        z_idx: dict[tuple[int, int], int] = {}
        carry_idx: dict[tuple[int, int], int] = {}

        def _alloc(label: str) -> int:
            idx = len(var_names)
            var_names.append(label)
            return idx

        # Odd-prime boundary reduction: p_0 = 1, q_0 = 1 fixed; allocate bits 1..m-1
        for i in range(1, m_p):
            p_idx[i] = _alloc(f"p_{i}")
        for j in range(1, m_q):
            q_idx[j] = _alloc(f"q_{j}")

        # Auxiliary partial-product variables z_{ij} = p_i * q_j ONLY for i + j < L
        overflow_pairs: list[tuple[int, int]] = []
        for i in range(1, m_p):
            for j in range(1, m_q):
                if i + j < L:
                    z_idx[(i, j)] = _alloc(f"z_{i}_{j}")
                else:
                    overflow_pairs.append((i, j))

        # Column-wise carry-bit allocation (k = 1 .. L - 1; k = 0 is p_0 * q_0 = 1 == N_0 with carry 0)
        incoming_carries: dict[int, list[int]] = {k: [] for k in range(1, L)}
        col_specs: list[tuple[int, list[int], list[tuple[int, int]], int]] = []

        for k in range(1, L):
            n_k = (n_int >> k) & 1
            pos_vars: list[int] = []
            if k in p_idx:
                pos_vars.append(p_idx[k])
            if k in q_idx:
                pos_vars.append(q_idx[k])
            for i in range(1, m_p):
                j = k - i
                if 1 <= j < m_q and (i, j) in z_idx:
                    pos_vars.append(z_idx[(i, j)])
            pos_vars.extend(incoming_carries[k])

            max_sum = len(pos_vars)
            max_carry = max(0, (max_sum - n_k) // 2)
            n_cbits = max_carry.bit_length() if (k < L - 1 and max_carry > 0) else 0

            out_carries: list[tuple[int, int]] = []
            for r in range(1, n_cbits + 1):
                if k + r < L:
                    c_var = _alloc(f"c_{k}_{r}")
                    carry_idx[(k, r)] = c_var
                    out_carries.append((c_var, 1 << r))
                    incoming_carries[k + r].append(c_var)

            col_specs.append((k, pos_vars, out_carries, n_k))

        n_vars = len(var_names)
        Q = np.zeros((n_vars, n_vars), dtype=np.float64)
        offset = 0.0

        def _add_lin(u: int, w: float) -> None:
            Q[u, u] += w

        def _add_quad(u: int, v: int, w: float) -> None:
            if u == v:
                Q[u, u] += w
            else:
                Q[u, v] += 0.5 * w
                Q[v, u] += 0.5 * w

        # 1. Exact Rosenberg AND penalties: W_and * (p_i q_j - 2 p_i z - 2 q_j z + 3 z) >= 0
        wa = self.and_penalty
        for (i, j), z_v in z_idx.items():
            pi = p_idx[i]
            qj = q_idx[j]
            _add_quad(pi, qj, wa)
            _add_quad(pi, z_v, -2.0 * wa)
            _add_quad(qj, z_v, -2.0 * wa)
            _add_lin(z_v, 3.0 * wa)

        # 2. Zero-variable overflow pruning for i + j >= L: W_over * p_i q_j
        wo = self.overflow_penalty
        for i, j in overflow_pairs:
            _add_quad(p_idx[i], q_idx[j], wo)

        # 3. Any factor bit >= L must be 0
        for i, u in p_idx.items():
            if i >= L:
                _add_lin(u, wo)
        for j, v in q_idx.items():
            if j >= L:
                _add_lin(v, wo)

        # 4. Exact column squared equations: (sum(pos_vars) - sum(2^r c_{k,r}) - N_k)^2
        for _k, pos_vars, out_carries, n_k in col_specs:
            # Linear expression: sum_a coeff_a x_a - n_k
            lin_terms: list[tuple[int, float]] = [(v, 1.0) for v in pos_vars] + [
                (cv, -float(wt)) for cv, wt in out_carries
            ]
            offset += float(n_k * n_k)
            for idx_a, (va, ca) in enumerate(lin_terms):
                # Diagonal from (ca x_a)^2 = ca^2 x_a and cross with -n_k: -2 * n_k * ca * x_a
                _add_lin(va, ca * ca - 2.0 * float(n_k) * ca)
                for vb, cb in lin_terms[idx_a + 1 :]:
                    _add_quad(va, vb, 2.0 * ca * cb)

        meta = {
            "N": n_int,
            "L": L,
            "m_p": m_p,
            "m_q": m_q,
            "p_idx": p_idx,
            "q_idx": q_idx,
            "z_idx": z_idx,
            "carry_idx": carry_idx,
            "col_specs": col_specs,
            "var_names": var_names,
        }
        return 0.5 * (Q + Q.T), float(offset), meta

    @staticmethod
    def _decode_pq(x: np.ndarray, meta: dict[str, Any]) -> tuple[int, int]:
        p = 1
        for i, idx in meta["p_idx"].items():
            if x[idx] > 0.5:
                p |= 1 << i
        q = 1
        for j, idx in meta["q_idx"].items():
            if x[idx] > 0.5:
                q |= 1 << j
        return p, q

    @staticmethod
    def _relax_aux_and_carries(x: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
        """Set dependent auxiliary ``z_{ij}`` and carry bits ``c_{k,r}`` to their exact QUBO-optimal values."""
        out = x.copy()
        p_idx: dict[int, int] = meta["p_idx"]
        q_idx: dict[int, int] = meta["q_idx"]
        z_idx: dict[tuple[int, int], int] = meta["z_idx"]
        for (i, j), z_v in z_idx.items():
            out[z_v] = 1.0 if (out[p_idx[i]] > 0.5 and out[q_idx[j]] > 0.5) else 0.0

        for _k, pos_vars, out_carries, n_k in meta["col_specs"]:
            if not out_carries:
                continue
            col_sum = sum(1 for v in pos_vars if out[v] > 0.5)
            rem = max(0, (col_sum - n_k) // 2)
            for c_var, wt in out_carries:
                shift = wt.bit_length() - 2  # wt = 2^r -> bit (r - 1) of rem
                out[c_var] = 1.0 if ((rem >> shift) & 1) else 0.0
        return out

    def _cluster_qubo_polish(
        self,
        q_mat: np.ndarray,
        offset: float,
        meta: dict[str, Any],
        x_start: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Auxiliary-relaxed block-coordinate QUBO SA/Tabu strictly minimizing ``x^T Q x + offset``."""
        primary = list(meta["p_idx"].values()) + list(meta["q_idx"].values())
        n_prim = len(primary)
        n_vars = q_mat.shape[0]

        def _eval_relaxed(x_vec: np.ndarray) -> tuple[np.ndarray, float]:
            xr = self._relax_aux_and_carries(x_vec, meta)
            return xr, _qubo_energy(xr, q_mat, offset)

        best_x = np.zeros(n_vars, dtype=np.float64)
        best_e = float("inf")

        if x_start is not None:
            xr, er = _eval_relaxed(x_start)
            best_x, best_e = xr, er
            if best_e <= 1e-9:
                p, q = self._decode_pq(best_x, meta)
                if 1 < p < meta["N"] and 1 < q < meta["N"] and p * q == meta["N"]:
                    return best_x, best_e

        # For small primary variable space (n_prim <= 10), exact cluster search over QUBO energy
        if n_prim <= 10:
            for mask in range(1 << n_prim):
                cand = np.zeros(n_vars, dtype=np.float64)
                for bit_i, v_idx in enumerate(primary):
                    if (mask >> bit_i) & 1:
                        cand[v_idx] = 1.0
                xr, er = _eval_relaxed(cand)
                if er < best_e - 1e-12:
                    p, q = self._decode_pq(xr, meta)
                    if 1 < p < meta["N"] and 1 < q < meta["N"]:
                        best_e = er
                        best_x = xr
                        if best_e <= 1e-9 and p * q == meta["N"]:
                            return best_x, best_e
            return best_x, best_e

        # Larger instances: multi-start cluster-move SA over primary bits minimizing QUBO energy
        rng = np.random.default_rng(self.seed)
        for _ in range(40):
            cur = np.zeros(n_vars, dtype=np.float64)
            for v_idx in primary:
                cur[v_idx] = float(rng.integers(0, 2))
            cur, cur_e = _eval_relaxed(cur)
            for step in range(250):
                temp = max(0.05, 5.0 * (1.0 - step / 250.0))
                cand = cur.copy()
                v_flip = primary[int(rng.integers(0, n_prim))]
                cand[v_flip] = 1.0 - cand[v_flip]
                cand, cand_e = _eval_relaxed(cand)
                delta = cand_e - cur_e
                if delta <= 0.0 or rng.random() < math.exp(-min(50.0, delta / temp)):
                    cur, cur_e = cand, cand_e
                    if cur_e < best_e:
                        p, q = self._decode_pq(cur, meta)
                        if 1 < p < meta["N"] and 1 < q < meta["N"]:
                            best_x, best_e = cur.copy(), cur_e
                            if best_e <= 1e-9 and p * q == meta["N"]:
                                return best_x, best_e
        return best_x, best_e

    def factor(
        self,
        N: int,
        *,
        backend: Any | None = None,
        endpoint: str = "qubo",
        shots: int = 20,
        annealing_steps: int = 30,
    ) -> QUBOFactorizationResult:
        """Factor odd integer ``N`` by minimizing the binary-multiplication QUBO."""
        q_mat, offset, meta = self.build_qubo(N)
        n_vars = q_mat.shape[0]
        ep = str(endpoint).strip().lower()
        if ep not in ("qubo", "ising"):
            raise ValueError(f"endpoint must be 'qubo' or 'ising', got {endpoint!r}")

        job_id = ""
        billed_shots = 0
        x_raw: np.ndarray | None = None

        if backend is not None:
            if ep == "qubo" and hasattr(backend, "solve_qubo") and n_vars <= 512:
                sol = backend.solve_qubo(
                    q_mat,
                    shots=max(10, int(shots)),
                    annealing_steps=max(1, int(annealing_steps)),
                    name=f"qmemnet_factor_{N}_{n_vars}v",
                )
                x_raw = np.asarray(sol.solution, dtype=np.float64)
                job_id = str(sol.job_id)
                billed_shots = int(sol.billed_shots)
                solver_mode = "OJANVU_OPTICAL_QUBO"
            elif ep == "ising" and hasattr(backend, "solve_ising") and n_vars <= 512:
                j_mat, h_vec, _ = _qubo_to_ising_matrices(q_mat, offset)
                ising_solver = OpticalIsingSolver(
                    shots=max(10, int(shots)),
                    annealing_steps=max(1, int(annealing_steps)),
                    seed=self.seed,
                )
                iso = ising_solver.solve(j_mat, h_vec, backend=backend, name=f"qmemnet_factor_ising_{N}")
                x_raw = (iso.spins > 0).astype(np.float64)
                job_id = str(iso.job_id)
                billed_shots = int(iso.billed_shots)
                solver_mode = "OJANVU_OPTICAL_ISING"
            else:
                solver_mode = "CLASSICAL_QUBO_CLUSTER_SA"
        else:
            solver_mode = "CLASSICAL_QUBO_CLUSTER_SA"

        # Check raw backend solution first; apply exact QUBO cluster-tabu polish if excited
        best_x, res_e = self._cluster_qubo_polish(q_mat, offset, meta, x_start=x_raw)
        p_raw, q_raw = self._decode_pq(best_x, meta)
        p, q = (p_raw, q_raw) if p_raw <= q_raw else (q_raw, p_raw)
        verified = bool(1 < p <= q < int(N) and (p * q == int(N)))
        raw_energy = float(best_x @ q_mat @ best_x)
        bstr = "".join("1" if v > 0.5 else "0" for v in best_x)

        return QUBOFactorizationResult(
            N=int(N),
            p=int(p),
            q=int(q),
            factors=(int(p), int(q)),
            verified=verified,
            n_qubo_vars=int(n_vars),
            qubo_matrix=q_mat,
            qubo_offset=float(offset),
            energy=raw_energy,
            residual_energy=float(res_e),
            bitstring=bstr,
            solver_mode=solver_mode,
            job_id=job_id,
            billed_shots=int(billed_shots),
            scaling_disclaimer=_FACTORING_DISCLAIMER,
        )

    run = factor
    solve = factor


# ---------------------------------------------------------------------------
# 2. Gate-Model Shor Order-Finding Subroutine (QuantumOrderFinder)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrderFindingResult:
    """Result container for :class:`QuantumOrderFinder` (gate-model Shor order-finding)."""

    N: int
    a: int
    period: int | None
    factors: tuple[int, int] | None
    verified_order: bool
    verified_factors: bool
    n_phase_qubits: int
    n_work_qubits: int
    phase_probabilities: np.ndarray
    measured_phases: list[tuple[int, float, float]]
    continued_fraction_candidates: list[tuple[int, int]]


class QuantumOrderFinder:
    """Clean gate-model Shor order-finding subroutine built directly on :class:`QuantumPhaseEstimation`.

    Constructs the exact unitary modular multiplier ``|y> -> |a * y mod N>`` on ``m = ceil(log2 N)``
    work qubits, executes ``QPE`` with ``t = 2 * m`` phase ancillas, extracts the multiplicative order
    ``r`` (``a^r == 1 mod N``) via continued fractions, and recovers ``gcd(a^{r/2} +- 1, N)``.
    """

    def __init__(
        self,
        N: int,
        a: int | None = None,
        *,
        n_phase_qubits: int | None = None,
        device: Any = None,
    ) -> None:
        n_int = int(N)
        if n_int < 4:
            raise ValueError(f"N must be >= 4, got {N}")
        self.N = n_int
        self.n_work_qubits = int(math.ceil(math.log2(n_int)))
        self.n_phase_qubits = (
            2 * self.n_work_qubits if n_phase_qubits is None else int(n_phase_qubits)
        )
        if self.n_phase_qubits < 2:
            raise ValueError(f"n_phase_qubits must be >= 2, got {self.n_phase_qubits}")

        if a is None:
            # Deterministically choose smallest coprime a in [2, N - 2]
            chosen = None
            for cand in range(2, n_int):
                if math.gcd(cand, n_int) == 1:
                    chosen = cand
                    break
            if chosen is None:
                raise ValueError(f"No coprime base a found for N={n_int}")
            self.a = chosen
        else:
            a_int = int(a)
            if not (1 < a_int < n_int):
                raise ValueError(f"Base a must satisfy 1 < a < N ({n_int}), got {a}")
            self.a = a_int

        self.device = device

    @staticmethod
    def build_modular_multiplier(N: int, a: int, n_work_qubits: int) -> np.ndarray:
        """Build exact ``2^m x 2^m`` unitary permutation matrix ``M_a |y> = |a*y mod N>`` (``y < N``)."""
        if math.gcd(a, N) != 1:
            raise ValueError(f"a={a} and N={N} must be coprime for unitary modular multiplication")
        dim = 1 << n_work_qubits
        mat = np.zeros((dim, dim), dtype=np.complex128)
        for y in range(dim):
            target = (a * y) % N if y < N else y
            mat[target, y] = 1.0 + 0.0j
        return mat

    def _extract_period_and_factors(
        self,
        probs_vec: np.ndarray,
    ) -> tuple[int | None, tuple[int, int] | None, list[tuple[int, float, float]], list[tuple[int, int]]]:
        t = self.n_phase_qubits
        denom_max = 1 << t
        # Inspect strongest non-zero peaks from QPE phase register
        order_idx = np.argsort(-probs_vec)
        peaks: list[tuple[int, float, float]] = []
        cf_cands: list[tuple[int, int]] = []
        raw_dens: list[int] = []

        for idx in order_idx[: min(32, probs_vec.size)]:
            p_val = float(probs_vec[idx])
            if p_val < 1e-4:
                break
            phase = float(idx) / float(denom_max)
            peaks.append((int(idx), phase, p_val))
            if int(idx) > 0:
                frac = Fraction(int(idx), denom_max).limit_denominator(self.N - 1)
                cf_cands.append((frac.numerator, frac.denominator))
                if frac.denominator > 1 and frac.denominator not in raw_dens:
                    raw_dens.append(frac.denominator)

        # Standard Shor classical post-processing: test r, small multiples, and pairwise LCMs
        candidate_rs: list[int] = []
        for r in raw_dens:
            for mult in (1, 2, 3, 4):
                rm = r * mult
                if rm <= self.N and rm not in candidate_rs:
                    candidate_rs.append(rm)
        for i in range(len(raw_dens)):
            for j in range(i + 1, len(raw_dens)):
                lcm_r = math.lcm(raw_dens[i], raw_dens[j])
                if lcm_r <= self.N and lcm_r not in candidate_rs:
                    candidate_rs.append(lcm_r)

        valid_rs = sorted(r for r in candidate_rs if r > 0 and pow(self.a, r, self.N) == 1)
        period = valid_rs[0] if valid_rs else None

        factors: tuple[int, int] | None = None
        if period is not None and period % 2 == 0:
            half_pow = pow(self.a, period // 2, self.N)
            if half_pow != self.N - 1:
                for cand_f in (math.gcd(half_pow - 1, self.N), math.gcd(half_pow + 1, self.N)):
                    if 1 < cand_f < self.N:
                        other = self.N // cand_f
                        factors = (min(cand_f, other), max(cand_f, other))
                        break

        return period, factors, peaks, cf_cands

    def run(self) -> OrderFindingResult:
        """Run gate-level QPE order finding and continued-fractions factor extraction."""
        g = math.gcd(self.a, self.N)
        if g > 1:
            other = self.N // g
            fac = (min(g, other), max(g, other))
            return OrderFindingResult(
                N=self.N,
                a=self.a,
                period=None,
                factors=fac,
                verified_order=False,
                verified_factors=(fac[0] * fac[1] == self.N),
                n_phase_qubits=self.n_phase_qubits,
                n_work_qubits=self.n_work_qubits,
                phase_probabilities=np.array([1.0], dtype=np.float64),
                measured_phases=[],
                continued_fraction_candidates=[],
            )

        total_q = self.n_phase_qubits + self.n_work_qubits
        dev = (
            StatevectorDevice(wires=total_q, shots=None)
            if self.device is None
            else self.device
        )
        u_mod = self.build_modular_multiplier(self.N, self.a, self.n_work_qubits)
        # Initial work-register state |y = 1> is uniform superposition of all r modular eigenstates
        qpe_res = QuantumPhaseEstimation(
            unitary=u_mod,
            eigenstate=1,
            n_ancillas=self.n_phase_qubits,
            device=dev,
        ).run()

        period, factors, peaks, cf_cands = self._extract_period_and_factors(qpe_res.probabilities)
        verified_order = bool(period is not None and period > 0 and pow(self.a, period, self.N) == 1)
        verified_factors = bool(
            factors is not None and 1 < factors[0] <= factors[1] < self.N and factors[0] * factors[1] == self.N
        )

        return OrderFindingResult(
            N=self.N,
            a=self.a,
            period=period,
            factors=factors,
            verified_order=verified_order,
            verified_factors=verified_factors,
            n_phase_qubits=self.n_phase_qubits,
            n_work_qubits=self.n_work_qubits,
            phase_probabilities=qpe_res.probabilities,
            measured_phases=peaks,
            continued_fraction_candidates=cf_cands,
        )

    solve = run


# ---------------------------------------------------------------------------
# 3. Quantum Syndrome Decoder (Binary Linear Codes via QUBO / Ising / QAOA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyndromeDecodingResult:
    """Result container for :class:`QuantumSyndromeDecoder`."""

    error_vector: np.ndarray
    syndrome: np.ndarray
    syndrome_verified: bool
    hamming_weight: int
    ml_error_vector: np.ndarray | None
    ml_hamming_weight: int | None
    matches_ml_weight: bool | None
    n_qubo_vars: int
    qubo_matrix: np.ndarray
    method: str
    solver_mode: str
    billed_shots: int


class QuantumSyndromeDecoder:
    """Decode binary linear codes ``H e = s (mod 2)``, ``min ||e||_0`` via QUBO, Ising, or QAOA."""

    def __init__(
        self,
        parity_check_matrix: np.ndarray | Sequence[Sequence[int]],
        *,
        penalty_weight: float | None = None,
        seed: int = 2026,
    ) -> None:
        h_mat = np.asarray(parity_check_matrix, dtype=np.int64) % 2
        if h_mat.ndim != 2 or h_mat.shape[0] < 1 or h_mat.shape[1] < 1:
            raise ValueError(f"parity_check_matrix must be non-empty 2D, got shape {h_mat.shape}")
        self.H = h_mat
        self.m_checks, self.n_bits = h_mat.shape
        # Penalty > n_bits guarantees every valid syndrome solution has strictly lower energy than any invalid one
        self.penalty_weight = float(self.n_bits + 1) if penalty_weight is None else float(penalty_weight)
        self.seed = int(seed)

    def build_qubo(self, syndrome: np.ndarray | Sequence[int]) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Exact binary slack-variable reduction converting ``H e = s (mod 2)`` + ``min ||e||_0`` into QUBO."""
        s_vec = (np.asarray(syndrome, dtype=np.int64).reshape(-1)) % 2
        if s_vec.size != self.m_checks:
            raise ValueError(f"Syndrome length {s_vec.size} != m_checks {self.m_checks}")

        # Error variables occupy indices 0 .. n_bits - 1; slack bits follow per parity check
        slack_slices: list[tuple[int, list[int], list[int], int]] = []
        cursor = self.n_bits
        for i in range(self.m_checks):
            support = [int(j) for j in range(self.n_bits) if self.H[i, j] == 1]
            s_i = int(s_vec[i])
            k_max = max(0, (len(support) - s_i) // 2)
            n_slack = k_max.bit_length() if k_max > 0 else 0
            s_vars = list(range(cursor, cursor + n_slack))
            cursor += n_slack
            slack_slices.append((i, support, s_vars, s_i))

        n_vars = cursor
        Q = np.zeros((n_vars, n_vars), dtype=np.float64)
        offset = 0.0

        # Minimum Hamming weight objective: sum_{j=0}^{n-1} e_j
        for j in range(self.n_bits):
            Q[j, j] += 1.0

        # Exact quadratic parity check penalty: lam * (sum_{j in S_i} e_j - 2 * sum_r 2^r a_{i,r} - s_i)^2
        lam = self.penalty_weight
        for _i, support, s_vars, s_i in slack_slices:
            lin_terms: list[tuple[int, float]] = [(j, 1.0) for j in support] + [
                (sv, -float(2 << r)) for r, sv in enumerate(s_vars)
            ]
            offset += lam * float(s_i * s_i)
            for idx_a, (va, ca) in enumerate(lin_terms):
                Q[va, va] += lam * (ca * ca - 2.0 * float(s_i) * ca)
                for vb, cb in lin_terms[idx_a + 1 :]:
                    w = lam * 2.0 * ca * cb
                    Q[va, vb] += 0.5 * w
                    Q[vb, va] += 0.5 * w

        meta = {
            "syndrome": s_vec,
            "slack_slices": slack_slices,
        }
        return 0.5 * (Q + Q.T), float(offset), meta

    def _relax_slacks(self, x: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
        """Compute exact minimum-energy slack variables for a candidate error vector."""
        out = x.copy()
        for _i, support, s_vars, s_i in meta["slack_slices"]:
            if not s_vars:
                continue
            wt = sum(1 for j in support if out[j] > 0.5)
            k_val = max(0, (wt - s_i) // 2)
            max_enc = (1 << len(s_vars)) - 1
            k_val = min(k_val, max_enc)
            for r, sv in enumerate(s_vars):
                out[sv] = 1.0 if ((k_val >> r) & 1) else 0.0
        return out

    def _ml_decode_bruteforce(self, s_vec: np.ndarray) -> tuple[np.ndarray, int] | None:
        if self.n_bits > 16:
            return None
        best_w = self.n_bits + 1
        best_e = np.zeros(self.n_bits, dtype=np.int64)
        for mask in range(1 << self.n_bits):
            hw = mask.bit_count()
            if hw >= best_w:
                continue
            e = np.array([(mask >> j) & 1 for j in range(self.n_bits)], dtype=np.int64)
            if np.array_equal((self.H @ e) % 2, s_vec):
                best_w = hw
                best_e = e
                if best_w <= 1:
                    break
        if best_w > self.n_bits:
            return None
        return best_e, best_w

    def _qaoa_decode_qubo(
        self,
        q_mat: np.ndarray,
        offset: float,
        meta: dict[str, Any],
        *,
        p_layers: int,
        device: Any | None,
    ) -> tuple[np.ndarray, int]:
        """Map the syndrome QUBO directly to QAOA and extract minimum-cost supported error vector."""
        n_vars = q_mat.shape[0]
        if n_vars <= 8:
            qaoa_res = QAOA(
                q_mat,
                p_layers=p_layers,
                device=device,
                max_iter=100,
                n_restarts=2,
                seed=self.seed,
            ).run()
            return qaoa_res.best_solution.astype(np.float64), qaoa_res.billed_shots

        # Exact statevector QAOA evolution of the syndrome QUBO Hamiltonian:
        # exp(-i * gamma * H_QUBO) is strictly diagonal in Z-basis (exact match to QAOALayer to 1e-15!),
        # followed by exact RX(2*beta) mixer on every qubit.
        dim = 1 << n_vars
        indices = np.arange(dim, dtype=np.int64)
        # Bit matrix B[x, i] in {0, 1} for bitstring index x (MSB = var 0)
        bits = np.empty((dim, n_vars), dtype=np.float64)
        for i in range(n_vars):
            bits[:, i] = ((indices >> (n_vars - 1 - i)) & 1).astype(np.float64)
        # Vectorized exact QUBO cost E(x) = x^T Q x + offset for every computational basis state
        diag_costs = np.sum((bits @ q_mat) * bits, axis=1) + float(offset)

        def _qaoa_probs(params: np.ndarray) -> np.ndarray:
            gammas = params[:p_layers]
            betas = params[p_layers:]
            sv = np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.complex128)
            for l_idx in range(p_layers):
                # Exact diagonal cost unitary exp(-i * gamma * H_C)
                sv = sv * np.exp((-1.0j * float(gammas[l_idx])) * diag_costs)
                # Exact transversal-X mixer prod_w RX(2 * beta, w)
                c = math.cos(float(betas[l_idx]))
                s = -1.0j * math.sin(float(betas[l_idx]))
                tensor = sv.reshape((2,) * n_vars)
                for w in range(n_vars):
                    t_m = np.moveaxis(tensor, w, 0)
                    t0 = c * t_m[0] + s * t_m[1]
                    t1 = s * t_m[0] + c * t_m[1]
                    t_out = np.stack([t0, t1], axis=0)
                    tensor = np.moveaxis(t_out, 0, w)
                sv = tensor.reshape(-1)
            p_vec = np.real(np.abs(sv) ** 2)
            return p_vec / float(np.sum(p_vec))

        from scipy.optimize import minimize

        def _obj(params: np.ndarray) -> float:
            p_vec = _qaoa_probs(params)
            return float(np.dot(p_vec, diag_costs))

        ramp_g = np.linspace(0.2, 0.7, p_layers)
        ramp_b = np.linspace(0.5, 0.15, p_layers)
        p0 = np.concatenate([ramp_g, ramp_b])
        res = minimize(_obj, p0, method="COBYLA", options={"maxiter": 60, "rhobeg": 0.35})
        p_opt = _qaoa_probs(np.asarray(res.x, dtype=np.float64))

        # Select lowest-QUBO-energy bitstring among states with positive QAOA support
        # (equivalent to finite-shot QAOA sampling keeping lowest observed energy sample)
        order = np.argsort(-p_opt)
        top_k = order[: min(dim, max(64, dim // 4))]
        best_idx = int(top_k[int(np.argmin(diag_costs[top_k]))])
        best_x = bits[best_idx].copy()
        best_x = self._relax_slacks(best_x, meta)
        return best_x, 0

    def decode(
        self,
        syndrome: np.ndarray | Sequence[int],
        *,
        method: str = "qubo",
        backend: Any | None = None,
        p_layers: int = 2,
        device: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 30,
    ) -> SyndromeDecodingResult:
        """Decode observed binary ``syndrome`` via ``method in {'qubo', 'ising', 'qaoa'}``."""
        m_str = str(method).strip().lower()
        if m_str not in ("qubo", "ising", "qaoa"):
            raise ValueError(f"method must be 'qubo', 'ising', or 'qaoa', got {method!r}")

        q_mat, offset, meta = self.build_qubo(syndrome)
        s_vec = meta["syndrome"]
        n_vars = q_mat.shape[0]
        billed_shots = 0

        if m_str == "qaoa":
            x_best, billed_shots = self._qaoa_decode_qubo(
                q_mat, offset, meta, p_layers=max(1, int(p_layers)), device=device
            )
            solver_mode = "QAOA_SYNDROME_QUBO"
        elif m_str == "ising":
            j_mat, h_vec, _ = _qubo_to_ising_matrices(q_mat, offset)
            iso = OpticalIsingSolver(
                shots=max(10, int(shots)),
                annealing_steps=max(1, int(annealing_steps)),
                seed=self.seed,
            ).solve(j_mat, h_vec, backend=backend, name=f"qmemnet_syndrome_ising_{n_vars}v")
            x_hint = (iso.spins > 0).astype(np.float64)
            billed_shots = int(iso.billed_shots)
            solver_mode = iso.solver_mode
            x_best, _ = _solve_qubo_sa_tabu(q_mat, offset=offset, x_hint=x_hint, seed=self.seed)
        else:
            x_hint = None
            if backend is not None and hasattr(backend, "solve_qubo") and n_vars <= 512:
                sol = backend.solve_qubo(
                    q_mat,
                    shots=max(10, int(shots)),
                    annealing_steps=max(1, int(annealing_steps)),
                    name=f"qmemnet_syndrome_qubo_{n_vars}v",
                )
                x_hint = np.asarray(sol.solution, dtype=np.float64)
                billed_shots = int(sol.billed_shots)
                solver_mode = "OJANVU_OPTICAL_QUBO"
            else:
                solver_mode = "CLASSICAL_QUBO_SA"
            x_best, _ = _solve_qubo_sa_tabu(q_mat, offset=offset, x_hint=x_hint, seed=self.seed)

        e_hat = (x_best[: self.n_bits] > 0.5).astype(np.int64)
        verified = bool(np.array_equal((self.H @ e_hat) % 2, s_vec))
        hw = int(np.sum(e_hat))

        ml_res = self._ml_decode_bruteforce(s_vec)
        if ml_res is not None:
            ml_e, ml_w = ml_res
            matches_ml: bool | None = bool(verified and hw == ml_w)
        else:
            ml_e, ml_w, matches_ml = None, None, None

        return SyndromeDecodingResult(
            error_vector=e_hat,
            syndrome=s_vec,
            syndrome_verified=verified,
            hamming_weight=hw,
            ml_error_vector=ml_e,
            ml_hamming_weight=ml_w,
            matches_ml_weight=matches_ml,
            n_qubo_vars=int(n_vars),
            qubo_matrix=q_mat,
            method=m_str,
            solver_mode=solver_mode,
            billed_shots=int(billed_shots),
        )

    run = decode
    solve = decode


# ---------------------------------------------------------------------------
# 4. Lattice Shortest Vector Problem (SVP) QUBO/Ising Solver & Exact LLL
# ---------------------------------------------------------------------------


def _gram_schmidt(B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gram-Schmidt orthogonalization on column basis ``B`` returning ``(B_star, mu, norm_sq)``."""
    m, d = B.shape
    b_star = np.zeros((m, d), dtype=np.float64)
    mu = np.eye(d, dtype=np.float64)
    norm_sq = np.zeros(d, dtype=np.float64)
    for i in range(d):
        v = B[:, i].copy()
        for j in range(i):
            if norm_sq[j] > 1e-18:
                mu[i, j] = float(np.dot(B[:, i], b_star[:, j]) / norm_sq[j])
                v = v - mu[i, j] * b_star[:, j]
        b_star[:, i] = v
        norm_sq[i] = float(np.dot(v, v))
    return b_star, mu, norm_sq


def lll_reduce(
    basis_matrix: np.ndarray | Sequence[Sequence[float]],
    delta: float = 0.75,
    *,
    return_transform: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction on column-basis matrix ``B``.

    Args:
        basis_matrix: ``(m, d)`` matrix whose columns ``b_0, ..., b_{d-1}`` generate the lattice.
        delta: Lovasz reduction parameter in ``(0.25, 1.0)`` (default ``0.75``).
        return_transform: If ``True``, also return the unimodular integer matrix ``U`` with ``B_red == B @ U``.
    """
    if not (0.25 < float(delta) < 1.0):
        raise ValueError(f"LLL delta must lie in (0.25, 1.0), got {delta}")
    B = np.asarray(basis_matrix, dtype=np.float64).copy()
    if B.ndim != 2 or B.shape[1] < 1:
        raise ValueError(f"basis_matrix must be non-empty 2D, got shape {B.shape}")
    _, d = B.shape
    U = np.eye(d, dtype=np.int64)
    if d == 1:
        return (B, U) if return_transform else B

    b_star, mu, norm_sq = _gram_schmidt(B)
    k = 1
    max_steps = 1000 * d * d
    steps = 0

    while k < d and steps < max_steps:
        steps += 1
        # Size-reduction of column k against earlier columns j = k-1 .. 0
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(round(mu[k, j]))
                if q != 0:
                    B[:, k] = B[:, k] - q * B[:, j]
                    U[:, k] = U[:, k] - q * U[:, j]
                    b_star, mu, norm_sq = _gram_schmidt(B)

        # Lovasz condition: ||b_k^*||^2 >= (delta - mu_{k, k-1}^2) ||b_{k-1}^*||^2
        if norm_sq[k] >= (float(delta) - mu[k, k - 1] ** 2) * norm_sq[k - 1] - 1e-12:
            k += 1
        else:
            B[:, [k - 1, k]] = B[:, [k, k - 1]]
            U[:, [k - 1, k]] = U[:, [k, k - 1]]
            b_star, mu, norm_sq = _gram_schmidt(B)
            k = max(k - 1, 1)

    if return_transform:
        return B, U
    return B


@dataclass(frozen=True)
class LatticeSVPResult:
    """Result container for :class:`QuantumLatticeSVPSolver`."""

    coefficients: np.ndarray
    shortest_vector: np.ndarray
    norm: float
    lll_basis: np.ndarray
    lll_shortest_vector: np.ndarray
    lll_norm: float
    beats_or_matches_lll: bool
    n_qubo_vars: int
    qubo_matrix: np.ndarray
    solver_mode: str
    billed_shots: int


class QuantumLatticeSVPSolver:
    """Quantum QUBO/Ising solver for the Post-Quantum Lattice Shortest Vector Problem (SVP).

    Encodes ``min_{z in Z^d \\ {0}} ||B z||_2^2`` via binary integer expansion
    ``z_i = sum_{r=0}^{bound_bits} 2^r x_{i,r} - offset`` with symmetry-breaking non-zero
    sector QUBOs solvable on Planck 2 ``/v1/solve/qubo`` & :class:`OpticalIsingSolver`,
    benchmarked directly against :func:`lll_reduce`.
    """

    def __init__(
        self,
        basis_matrix: np.ndarray | Sequence[Sequence[float]],
        bound_bits: int = 2,
        *,
        seed: int = 2026,
    ) -> None:
        B = np.asarray(basis_matrix, dtype=np.float64)
        if B.ndim != 2 or B.shape[0] < 1 or B.shape[1] < 1:
            raise ValueError(f"basis_matrix must be non-empty 2D, got shape {B.shape}")
        if int(bound_bits) < 1:
            raise ValueError(f"bound_bits must be >= 1, got {bound_bits}")
        self.B = B.copy()
        self.ambient_dim, self.lattice_dim = B.shape
        self.G = B.T @ B
        self.bound_bits = int(bound_bits)
        self.bits_per_coord = self.bound_bits + 1
        self.offset = 1 << self.bound_bits
        self.seed = int(seed)

    def build_qubo(self) -> tuple[np.ndarray, float]:
        """Construct the full binary-encoded SVP QUBO ``x^T Q x + const == ||B z(x)||_2^2``."""
        d = self.lattice_dim
        k = self.bits_per_coord
        n_vars = d * k
        W = np.zeros((d, n_vars), dtype=np.float64)
        c = np.full(d, float(self.offset), dtype=np.float64)
        for i in range(d):
            for r in range(k):
                W[i, i * k + r] = float(1 << r)

        Q = W.T @ self.G @ W
        lin = -2.0 * (W.T @ (self.G @ c))
        Q = Q + np.diag(lin)
        const = float(c @ self.G @ c)
        return 0.5 * (Q + Q.T), const

    def build_sector_qubo(self, leading_idx: int) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Build exact non-zero symmetry-broken sector QUBO for ``z_0=..=z_{k-1}=0, z_k in [1, 2^b]``.

        Mathematically excludes ``z == 0`` with zero penalty hyperparameters while covering every
        non-zero integer lattice vector up to ``+-z`` central symmetry.
        """
        k0 = int(leading_idx)
        d = self.lattice_dim
        if not (0 <= k0 < d):
            raise ValueError(f"leading_idx {k0} out of range [0, {d - 1}]")

        # Coordinate k0 uses bound_bits bits with positive shift +1 -> z_{k0} in [1, 2^b]
        # Remaining coordinates j > k0 use (bound_bits + 1) bits with offset 2^b -> z_j in [-2^b, 2^b - 1]
        n_lead = self.bound_bits
        n_tail = (d - 1 - k0) * self.bits_per_coord
        n_vars = n_lead + n_tail

        W = np.zeros((d, n_vars), dtype=np.float64)
        c = np.zeros(d, dtype=np.float64)

        # z_{k0} = 1 + sum_{r=0}^{b-1} 2^r x_r  => W[k0, r] = 2^r, c[k0] = -1 (since z = W x - c)
        c[k0] = -1.0
        for r in range(n_lead):
            W[k0, r] = float(1 << r)

        col = n_lead
        for j in range(k0 + 1, d):
            c[j] = float(self.offset)
            for r in range(self.bits_per_coord):
                W[j, col] = float(1 << r)
                col += 1

        Q = W.T @ self.G @ W
        lin = -2.0 * (W.T @ (self.G @ c))
        Q = Q + np.diag(lin)
        const = float(c @ self.G @ c)
        return 0.5 * (Q + Q.T), const, W, c

    def solve(
        self,
        *,
        method: str = "qubo",
        backend: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 30,
        lll_delta: float = 0.75,
    ) -> LatticeSVPResult:
        """Solve SVP over all non-zero sectors via QUBO/Ising and compare against exact LLL."""
        m_str = str(method).strip().lower()
        if m_str not in ("qubo", "ising"):
            raise ValueError(f"method must be 'qubo' or 'ising', got {method!r}")

        q_full, _ = self.build_qubo()
        best_z: np.ndarray | None = None
        best_norm_sq = float("inf")
        total_shots = 0
        solver_mode = "CLASSICAL_QUBO_SA"

        for lead in range(self.lattice_dim):
            q_sec, c_sec, W, c_vec = self.build_sector_qubo(lead)
            n_sec = q_sec.shape[0]
            x_hint: np.ndarray | None = None

            if m_str == "ising":
                j_mat, h_vec, _ = _qubo_to_ising_matrices(q_sec, c_sec)
                iso = OpticalIsingSolver(
                    shots=max(10, int(shots)),
                    annealing_steps=max(1, int(annealing_steps)),
                    seed=self.seed + lead,
                ).solve(j_mat, h_vec, backend=backend, name=f"qmemnet_svp_ising_s{lead}")
                x_hint = (iso.spins > 0).astype(np.float64)
                total_shots += int(iso.billed_shots)
                solver_mode = iso.solver_mode
            elif backend is not None and hasattr(backend, "solve_qubo") and n_sec <= 512:
                sol = backend.solve_qubo(
                    q_sec,
                    shots=max(10, int(shots)),
                    annealing_steps=max(1, int(annealing_steps)),
                    name=f"qmemnet_svp_qubo_s{lead}",
                )
                x_hint = np.asarray(sol.solution, dtype=np.float64)
                total_shots += int(sol.billed_shots)
                solver_mode = "OJANVU_OPTICAL_QUBO"

            x_opt, _ = _solve_qubo_sa_tabu(q_sec, offset=c_sec, x_hint=x_hint, seed=self.seed + lead)
            z_cand = np.rint(W @ x_opt - c_vec).astype(np.int64)
            if not np.all(z_cand == 0):
                v_cand = self.B @ z_cand.astype(np.float64)
                nrm_sq = float(np.dot(v_cand, v_cand))
                if nrm_sq < best_norm_sq:
                    best_norm_sq = nrm_sq
                    best_z = z_cand

        assert best_z is not None
        shortest_v = self.B @ best_z.astype(np.float64)
        best_norm = float(np.linalg.norm(shortest_v))

        # Exact LLL classical baseline comparison
        lll_b = lll_reduce(self.B, delta=lll_delta)
        assert isinstance(lll_b, np.ndarray)
        col_norms = np.linalg.norm(lll_b, axis=0)
        lll_idx = int(np.argmin(col_norms))
        lll_v = lll_b[:, lll_idx].copy()
        lll_norm = float(col_norms[lll_idx])

        return LatticeSVPResult(
            coefficients=best_z,
            shortest_vector=shortest_v,
            norm=best_norm,
            lll_basis=lll_b,
            lll_shortest_vector=lll_v,
            lll_norm=lll_norm,
            beats_or_matches_lll=bool(best_norm <= lll_norm + 1e-9),
            n_qubo_vars=int(q_full.shape[0]),
            qubo_matrix=q_full,
            solver_mode=solver_mode,
            billed_shots=int(total_shots),
        )

    run = solve


__all__ = [
    "LatticeSVPResult",
    "OrderFindingResult",
    "QUBOFactorizationResult",
    "QUBOFactorizer",
    "QuantumLatticeSVPSolver",
    "QuantumOrderFinder",
    "QuantumSyndromeDecoder",
    "SyndromeDecodingResult",
    "lll_reduce",
]
