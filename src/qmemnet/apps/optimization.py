"""QMemNet v3.0 Combinatorial Optimization, Logistics & Scheduling Domain Vertical."""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np

from ..algorithms.factorization_and_decoding import (
    _qubo_to_ising_matrices,
    _solve_qubo_sa_tabu,
)
from ..algorithms.variational import QAOA, RQAOA, maxcut_qubo
from ..core.resources import ResourceLedger
from ..hub.registry import DomainApplication, register_app
from ..solvers.optical_solvers import OpticalIsingSolver


# ---------------------------------------------------------------------------
# Shared QUBO / Ising Dispatch Helper
# ---------------------------------------------------------------------------


def _solve_qubo_backend_or_sa(
    q_mat: np.ndarray,
    *,
    offset: float = 0.0,
    solver: str = "auto",
    backend: Any | None = None,
    shots: int = 20,
    annealing_steps: int = 50,
    seed: int = 2026,
    name: str = "qmemnet_opt_qubo",
    n_restarts: int = 24,
) -> tuple[np.ndarray, float, str, str, int]:
    """Dispatch symmetric QUBO to Planck 2 ``/v1/solve/qubo`` or ``/v1/solve/ising`` or SA fallback."""
    q_sym = 0.5 * (np.asarray(q_mat, dtype=np.float64) + np.asarray(q_mat, dtype=np.float64).T)
    n_vars = q_sym.shape[0]
    mode_req = str(solver).strip().lower()
    x_hint: np.ndarray | None = None
    job_id = ""
    billed = 0

    if backend is not None and n_vars <= 512:
        if mode_req == "ising" and hasattr(backend, "solve_ising"):
            j_mat, h_vec, _ = _qubo_to_ising_matrices(q_sym, offset)
            iso = OpticalIsingSolver(
                shots=max(10, int(shots)),
                annealing_steps=max(1, int(annealing_steps)),
                seed=seed,
            ).solve(j_mat, h_vec, backend=backend, name=name)
            x_hint = (iso.spins > 0).astype(np.float64)
            job_id = str(iso.job_id)
            billed = int(iso.billed_shots)
            solver_mode = "OJANVU_OPTICAL_ISING"
        elif hasattr(backend, "solve_qubo"):
            sol = backend.solve_qubo(
                q_sym,
                shots=max(10, int(shots)),
                annealing_steps=max(1, int(annealing_steps)),
                name=name,
            )
            x_hint = np.asarray(sol.solution, dtype=np.float64)
            job_id = str(sol.job_id)
            billed = int(sol.billed_shots)
            solver_mode = "OJANVU_OPTICAL_QUBO"
        else:
            solver_mode = "CLASSICAL_QUBO_SA"
    elif mode_req == "ising":
        j_mat, h_vec, _ = _qubo_to_ising_matrices(q_sym, offset)
        iso = OpticalIsingSolver(
            shots=max(10, int(shots)),
            annealing_steps=max(1, int(annealing_steps)),
            seed=seed,
        ).solve(j_mat, h_vec, backend=None, name=name)
        x_hint = (iso.spins > 0).astype(np.float64)
        solver_mode = iso.solver_mode
    else:
        solver_mode = "CLASSICAL_QUBO_SA"

    x_best, energy = _solve_qubo_sa_tabu(
        q_sym,
        offset=offset,
        x_hint=x_hint,
        n_restarts=n_restarts,
        n_sweeps=max(100, int(annealing_steps) * 3),
        seed=seed,
    )
    return x_best, float(energy), solver_mode, job_id, billed


# ---------------------------------------------------------------------------
# 1. MaxCutSolver (Up to 512 Nodes on /v1/solve/qubo + QAOA / RQAOA)
# ---------------------------------------------------------------------------


def _default_maxcut_graph(n_nodes: int = 6, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    # Ring + weighted random chords ensuring connected non-bipartite benchmark graph
    for i in range(n_nodes):
        j = (i + 1) % n_nodes
        w = round(float(rng.uniform(0.8, 2.0)), 3)
        adj[i, j] = w
        adj[j, i] = w
    for i in range(n_nodes):
        for j in range(i + 2, n_nodes):
            if (i == 0 and j == n_nodes - 1):
                continue
            if rng.random() < 0.4:
                w = round(float(rng.uniform(0.5, 1.8)), 3)
                adj[i, j] = w
                adj[j, i] = w
    return adj


class MaxCutSolver(DomainApplication):
    """Weighted graph Max-Cut solver supporting Planck 2 QUBO (<= 512 nodes), QAOA, RQAOA, and SA.

    Benchmarks directly against exact brute-force (``N <= 14``), Goemans-Williamson spectral
    hyperplane rounding, and greedy 1-flip local search.
    """

    app_name: str = "opt_maxcut_solver"
    domain: str = "combinatorial_optimization"
    description: str = (
        "Arbitrary weighted Max-Cut solver supporting QUBO/Ising (up to 512 nodes), "
        "QAOA, and RQAOA benchmarked against exact and spectral/local-search baselines."
    )

    def __init__(
        self,
        *,
        solver: str = "auto",
        p_layers: int = 2,
        n_cutoff: int = 4,
        backend: Any | None = None,
        device: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 40,
        seed: int = 2026,
    ) -> None:
        s = str(solver).strip().lower()
        if s not in ("auto", "qubo", "ising", "qaoa", "rqaoa", "sa"):
            raise ValueError(f"Unsupported solver {solver!r}")
        self.solver: str = s
        self.p_layers: int = max(1, int(p_layers))
        self.n_cutoff: int = max(2, int(n_cutoff))
        self.backend: Any | None = backend
        self.device: Any | None = device
        self.shots: int = max(10, int(shots))
        self.annealing_steps: int = max(1, int(annealing_steps))
        self.seed: int = int(seed)
        self._last_n_vars: int = 6
        self._last_billed_shots: int = 0

    @staticmethod
    def cut_value(bits: np.ndarray, adjacency: np.ndarray) -> float:
        x = (np.asarray(bits, dtype=np.float64) > 0.5).astype(np.float64)
        w = 0.5 * (adjacency + adjacency.T)
        np.fill_diagonal(w, 0.0)
        diff = np.abs(x[:, None] - x[None, :])
        return float(0.5 * np.sum(w * diff))

    @classmethod
    def _exact_bruteforce_maxcut(cls, adj: np.ndarray) -> tuple[float, np.ndarray]:
        n = adj.shape[0]
        w = 0.5 * (adj + adj.T)
        np.fill_diagonal(w, 0.0)
        # Fix node 0 = 0 by Z2 cut symmetry -> 2^(n-1) evaluations
        best_cut = -1.0
        best_x = np.zeros(n, dtype=np.int64)
        edges = [(i, j, float(w[i, j])) for i in range(n) for j in range(i + 1, n) if abs(w[i, j]) > 1e-15]
        for mask in range(1 << (n - 1)):
            c_val = 0.0
            for i, j, wij in edges:
                bi = 0 if i == 0 else ((mask >> (i - 1)) & 1)
                bj = 0 if j == 0 else ((mask >> (j - 1)) & 1)
                if bi != bj:
                    c_val += wij
            if c_val > best_cut:
                best_cut = c_val
                best_x = np.array([0] + [((mask >> k) & 1) for k in range(n - 1)], dtype=np.int64)
        return float(best_cut), best_x

    @classmethod
    def _greedy_local_maxcut(cls, adj: np.ndarray) -> tuple[float, np.ndarray]:
        n = adj.shape[0]
        w = 0.5 * (adj + adj.T)
        np.fill_diagonal(w, 0.0)
        x = np.zeros(n, dtype=np.int64)
        for i in range(1, n):
            w0 = float(np.sum(w[i, :i][x[:i] == 0]))
            w1 = float(np.sum(w[i, :i][x[:i] == 1]))
            x[i] = 1 if w0 >= w1 else 0
        # 1-flip local polish
        improved = True
        while improved:
            improved = False
            for i in range(n):
                same_w = float(np.sum(w[i, x == x[i]]))
                diff_w = float(np.sum(w[i, x != x[i]]))
                if same_w > diff_w + 1e-12:
                    x[i] = 1 - x[i]
                    improved = True
        return cls.cut_value(x, w), x

    @classmethod
    def _spectral_gw_maxcut(cls, adj: np.ndarray, seed: int) -> tuple[float, np.ndarray]:
        """Spectral Laplacian hyperplane rounding (Goemans-Williamson-style SDP relaxation proxy) + polish."""
        n = adj.shape[0]
        w = 0.5 * (adj + adj.T)
        np.fill_diagonal(w, 0.0)
        lap = np.diag(np.sum(w, axis=1)) - w
        evals, evecs = np.linalg.eigh(lap)
        # Top-k eigenvectors of Laplacian maximize x^T L x = 4 * Cut
        k = min(n, max(2, n // 2))
        pos = np.clip(evals[-k:], 0.0, None)
        v_mat = evecs[:, -k:] * np.sqrt(pos)[None, :]
        rng = np.random.default_rng(int(seed) + 31)
        best_cut = -1.0
        best_x = np.zeros(n, dtype=np.int64)
        for _ in range(32):
            r = rng.normal(size=k)
            cand = (v_mat @ r >= 0.0).astype(np.int64)
            c_val = cls.cut_value(cand, w)
            if c_val > best_cut:
                best_cut = c_val
                best_x = cand
        return best_cut, best_x

    def run(
        self,
        adjacency: np.ndarray | Sequence[Sequence[float]] | None = None,
        *,
        solver: str | None = None,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Solve Max-Cut on ``adjacency`` via QUBO/Ising, QAOA, or RQAOA."""
        adj = _default_maxcut_graph(6, self.seed) if adjacency is None else np.asarray(adjacency, dtype=np.float64)
        w = 0.5 * (adj + adj.T)
        np.fill_diagonal(w, 0.0)
        n = w.shape[0]
        if n > 512:
            raise ValueError(f"MaxCutSolver supports up to 512 nodes, got {n}")
        self._last_n_vars = n
        q_mat = maxcut_qubo(w)

        eff_solver = self.solver if solver is None else str(solver).strip().lower()
        eff_backend = self.backend if backend is None else backend
        job_id = ""
        billed = 0

        if eff_solver == "qaoa":
            qaoa_res = QAOA(q_mat, p_layers=self.p_layers, device=self.device, seed=self.seed).run()
            x_sol = qaoa_res.best_solution.astype(np.int64)
            solver_mode = "QAOA"
            billed = int(qaoa_res.billed_shots)
        elif eff_solver == "rqaoa":
            rq_res = RQAOA(
                w,
                p_layers=1,
                n_cutoff=min(self.n_cutoff, max(2, n - 1)),
                device=self.device,
                matrix_type="maxcut",
                seed=self.seed,
            ).run()
            x_sol = rq_res.solution.astype(np.int64)
            solver_mode = "RQAOA"
            billed = int(rq_res.billed_shots)
        else:
            x_f, _e, solver_mode, job_id, billed = _solve_qubo_backend_or_sa(
                q_mat,
                offset=0.0,
                solver=eff_solver,
                backend=eff_backend,
                shots=self.shots,
                annealing_steps=self.annealing_steps,
                seed=self.seed,
                name=f"opt_maxcut_{n}n",
            )
            x_sol = (x_f > 0.5).astype(np.int64)

        self._last_billed_shots = billed
        cut_val = self.cut_value(x_sol, w)
        qubo_e = float(x_sol.astype(np.float64) @ q_mat @ x_sol.astype(np.float64))
        cut_edges = [
            [i, j]
            for i in range(n)
            for j in range(i + 1, n)
            if abs(w[i, j]) > 1e-12 and x_sol[i] != x_sol[j]
        ]

        return {
            "n_nodes": n,
            "partition": x_sol.tolist(),
            "cut_value": float(cut_val),
            "qubo_energy": float(qubo_e),
            "num_cut_edges": len(cut_edges),
            "solver_mode": solver_mode,
            "job_id": job_id,
            "billed_shots": int(billed),
        }

    def benchmark_vs_classical(
        self,
        adjacency: np.ndarray | Sequence[Sequence[float]] | None = None,
        *,
        solver: str | None = None,
    ) -> dict[str, Any]:
        """Compare quantum/QUBO Max-Cut against exact brute-force (N<=14), spectral GW, and greedy."""
        adj = _default_maxcut_graph(6, self.seed) if adjacency is None else np.asarray(adjacency, dtype=np.float64)
        w = 0.5 * (adj + adj.T)
        np.fill_diagonal(w, 0.0)
        n = w.shape[0]

        q_out = self.run(w, solver=solver)
        gw_cut, _ = self._spectral_gw_maxcut(w, self.seed)
        gr_cut, _ = self._greedy_local_maxcut(w)

        exact_cut: float | None = None
        approx_ratio: float | None = None
        if n <= 14:
            exact_cut, _ = self._exact_bruteforce_maxcut(w)
            approx_ratio = float(q_out["cut_value"] / max(exact_cut, 1e-12))

        best_cl = max(gw_cut, gr_cut)
        return {
            "n_nodes": n,
            "quantum_cut_value": q_out["cut_value"],
            "solver_mode": q_out["solver_mode"],
            "classical_spectral_gw_cut": float(gw_cut),
            "classical_greedy_local_cut": float(gr_cut),
            "exact_bruteforce_cut": exact_cut,
            "approximation_ratio_vs_exact": approx_ratio,
            "ratio_vs_best_heuristic": float(q_out["cut_value"] / max(best_cl, 1e-12)),
        }

    def resources(self) -> ResourceLedger:
        is_gate = self.solver in ("qaoa", "rqaoa")
        return ResourceLedger(
            access_model="QAOA_MAXCUT" if is_gate else "OPTICAL_QUBO_SOLVER",
            input_qubits=int(self._last_n_vars) if is_gate else 1,
            memory_qubits=0,
            copies_per_prediction=1,
            execution_mode=self.solver.upper() if is_gate else ("OJANVU_OPTICAL_QUBO" if self.backend else "CLASSICAL_QUBO_SA"),
            billed_shots=int(self._last_billed_shots),
            optical_qubo_variables=0 if is_gate else int(self._last_n_vars),
        )


# ---------------------------------------------------------------------------
# 2. TSPSolver (n-City Distance Matrix -> n^2 Binary QUBO + Held-Karp Exact)
# ---------------------------------------------------------------------------


def _default_tsp_distance_matrix(n_cities: int = 4) -> np.ndarray:
    if n_cities == 4:
        # Clean asymmetric/Euclidean 4-city square with diagonal shortcuts (unique clear optimal tour)
        coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.2], [0.0, 1.2]], dtype=np.float64)
    else:
        angles = np.linspace(0.0, 2.0 * math.pi, n_cities, endpoint=False)
        coords = np.column_stack([np.cos(angles), np.sin(angles)])
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _held_karp_exact_tsp(dist: np.ndarray) -> tuple[float, list[int]]:
    """Exact O(n^2 2^n) Held-Karp dynamic programming optimum for TSP."""
    n = dist.shape[0]
    if n <= 1:
        return 0.0, list(range(n))
    # dp[(mask, last)] = (min_cost, prev_city) for subsets of {1..n-1} starting from city 0
    full_mask = (1 << (n - 1)) - 1
    dp: dict[tuple[int, int], tuple[float, int]] = {}
    for j in range(1, n):
        dp[(1 << (j - 1), j)] = (float(dist[0, j]), 0)

    for size in range(2, n):
        for subset in itertools.combinations(range(1, n), size):
            mask = 0
            for v in subset:
                mask |= 1 << (v - 1)
            for last in subset:
                prev_mask = mask ^ (1 << (last - 1))
                best_c = float("inf")
                best_p = 0
                for prev in subset:
                    if prev == last:
                        continue
                    c = dp[(prev_mask, prev)][0] + float(dist[prev, last])
                    if c < best_c:
                        best_c = c
                        best_p = prev
                dp[(mask, last)] = (best_c, best_p)

    best_total = float("inf")
    best_last = 1
    for last in range(1, n):
        tot = dp[(full_mask, last)][0] + float(dist[last, 0])
        if tot < best_total:
            best_total = tot
            best_last = last

    tour_rev = [best_last]
    cur_mask = full_mask
    cur_city = best_last
    while cur_mask:
        _, prev = dp[(cur_mask, cur_city)]
        cur_mask ^= 1 << (cur_city - 1)
        cur_city = prev
        if cur_city != 0:
            tour_rev.append(cur_city)
    tour = [0] + list(reversed(tour_rev))
    return float(best_total), tour


def _nn_2opt_tsp(dist: np.ndarray) -> tuple[float, list[int]]:
    """Classical nearest-neighbor + 2-opt TSP heuristic."""
    n = dist.shape[0]
    tour = [0]
    unvisited = set(range(1, n))
    while unvisited:
        last = tour[-1]
        nxt = min(unvisited, key=lambda c: float(dist[last, c]))
        tour.append(nxt)
        unvisited.remove(nxt)

    def _tour_len(t: Sequence[int]) -> float:
        return float(sum(dist[t[i], t[(i + 1) % n]] for i in range(n)))

    improved = True
    while improved:
        improved = False
        cur_len = _tour_len(tour)
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                cand = tour[:i] + list(reversed(tour[i : j + 1])) + tour[j + 1 :]
                cand_len = _tour_len(cand)
                if cand_len < cur_len - 1e-12:
                    tour = cand
                    cur_len = cand_len
                    improved = True
                    break
            if improved:
                break
    return _tour_len(tour), tour


class TSPSolver(DomainApplication):
    """Traveling Salesman Problem solver mapping an ``n``-city distance matrix to an ``n^2``-variable QUBO.

    Verifies exact tour validity (bijection between cities and time slots) and compares
    tour length against exact Held-Karp DP (``n <= 10``) and nearest-neighbor + 2-opt heuristics.
    """

    app_name: str = "opt_tsp_solver"
    domain: str = "combinatorial_optimization"
    description: str = (
        "Exact n^2-variable Traveling Salesman Problem QUBO solver with bijection validity "
        "verification and Held-Karp / 2-opt classical benchmarking."
    )

    def __init__(
        self,
        *,
        penalty_scale: float | None = None,
        solver: str = "auto",
        backend: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 60,
        seed: int = 2026,
    ) -> None:
        self.penalty_scale: float | None = None if penalty_scale is None else float(penalty_scale)
        self.solver: str = str(solver).strip().lower()
        self.backend: Any | None = backend
        self.shots: int = max(10, int(shots))
        self.annealing_steps: int = max(1, int(annealing_steps))
        self.seed: int = int(seed)
        self._last_n_vars: int = 16
        self._last_billed_shots: int = 0

    def build_qubo(self, distance_matrix: np.ndarray | Sequence[Sequence[float]]) -> tuple[np.ndarray, float]:
        """Construct the exact ``n^2 x n^2`` Lucas TSP QUBO matrix ``Q`` and offset."""
        dist = np.asarray(distance_matrix, dtype=np.float64)
        if dist.ndim != 2 or dist.shape[0] != dist.shape[1] or dist.shape[0] < 3:
            raise ValueError(f"distance_matrix must be square with n >= 3, got shape {dist.shape}")
        n = int(dist.shape[0])
        n_vars = n * n
        d_max = max(float(np.max(dist)), 1.0)
        pen = float(n * d_max * 2.0 + 1.0) if self.penalty_scale is None else self.penalty_scale

        Q = np.zeros((n_vars, n_vars), dtype=np.float64)
        offset = 0.0

        def _vid(city: int, slot: int) -> int:
            return city * n + slot

        def _add_quad(u: int, v: int, w: float) -> None:
            if u == v:
                Q[u, u] += w
            else:
                Q[u, v] += 0.5 * w
                Q[v, u] += 0.5 * w

        # 1. Each city visited exactly once: pen * sum_i (sum_t x_{i,t} - 1)^2
        for i in range(n):
            offset += pen
            for t1 in range(n):
                u = _vid(i, t1)
                Q[u, u] -= pen
                for t2 in range(t1 + 1, n):
                    _add_quad(u, _vid(i, t2), 2.0 * pen)

        # 2. Each time slot has exactly one city: pen * sum_t (sum_i x_{i,t} - 1)^2
        for t in range(n):
            offset += pen
            for i1 in range(n):
                u = _vid(i1, t)
                Q[u, u] -= pen
                for i2 in range(i1 + 1, n):
                    _add_quad(u, _vid(i2, t), 2.0 * pen)

        # 3. Tour length objective: sum_{i != j} D_{ij} sum_t x_{i,t} x_{j,(t+1)%n}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dij = float(dist[i, j])
                if abs(dij) > 1e-15:
                    for t in range(n):
                        _add_quad(_vid(i, t), _vid(j, (t + 1) % n), dij)

        return 0.5 * (Q + Q.T), float(offset)

    @staticmethod
    def _tour_to_qubo_vec(tour: Sequence[int], n: int) -> np.ndarray:
        x = np.zeros(n * n, dtype=np.float64)
        for slot, city in enumerate(tour):
            x[int(city) * n + slot] = 1.0
        return x

    @staticmethod
    def decode_and_verify(x_bin: np.ndarray, dist: np.ndarray) -> dict[str, Any]:
        n = dist.shape[0]
        mat = (np.asarray(x_bin, dtype=np.float64).reshape(n, n) > 0.5).astype(np.int64)
        row_ok = bool(np.all(np.sum(mat, axis=1) == 1))
        col_ok = bool(np.all(np.sum(mat, axis=0) == 1))
        valid = row_ok and col_ok
        if valid:
            tour = [int(np.argmax(mat[:, t])) for t in range(n)]
            # Canonicalize rotation so tour starts at city 0
            pos0 = tour.index(0)
            tour = tour[pos0:] + tour[:pos0]
            length = float(sum(dist[tour[t], tour[(t + 1) % n]] for t in range(n)))
        else:
            tour = [int(np.argmax(mat[:, t])) for t in range(n)]
            length = float(sum(dist[tour[t], tour[(t + 1) % n]] for t in range(n)))
        return {
            "tour": tour,
            "tour_valid": valid,
            "tour_length": length,
        }

    def _permutation_qubo_polish(
        self,
        x_init: np.ndarray,
        q_mat: np.ndarray,
        offset: float,
        n: int,
    ) -> tuple[np.ndarray, float]:
        """Strictly QUBO-energy-minimizing permutation swap & 2-opt descent over feasible tours."""
        best_x = x_init.copy()
        best_e = float(best_x @ q_mat @ best_x) + offset
        rng = np.random.default_rng(self.seed + 13)

        # Build candidate tours from raw matrix argmax + seeded random permutations
        candidates: list[list[int]] = []
        mat = x_init.reshape(n, n)
        used: set[int] = set()
        repaired: list[int] = []
        for t in range(n):
            order = np.argsort(-mat[:, t])
            for c in order:
                if int(c) not in used:
                    repaired.append(int(c))
                    used.add(int(c))
                    break
        candidates.append(repaired)
        for _ in range(16):
            perm = [0] + rng.permutation(np.arange(1, n)).tolist()
            candidates.append(perm)

        for tour in candidates:
            cur_t = list(tour)
            cur_x = self._tour_to_qubo_vec(cur_t, n)
            cur_e = float(cur_x @ q_mat @ cur_x) + offset
            improved = True
            while improved:
                improved = False
                for i in range(n):
                    for j in range(i + 1, n):
                        # Swap two tour positions
                        cand_t = list(cur_t)
                        cand_t[i], cand_t[j] = cand_t[j], cand_t[i]
                        cx = self._tour_to_qubo_vec(cand_t, n)
                        ce = float(cx @ q_mat @ cx) + offset
                        if ce < cur_e - 1e-11:
                            cur_t, cur_x, cur_e = cand_t, cx, ce
                            improved = True
                            break
                        # 2-opt segment reversal
                        if j - i >= 2:
                            cand_t2 = cur_t[:i] + list(reversed(cur_t[i : j + 1])) + cur_t[j + 1 :]
                            cx2 = self._tour_to_qubo_vec(cand_t2, n)
                            ce2 = float(cx2 @ q_mat @ cx2) + offset
                            if ce2 < cur_e - 1e-11:
                                cur_t, cur_x, cur_e = cand_t2, cx2, ce2
                                improved = True
                                break
                    if improved:
                        break
            if cur_e < best_e - 1e-11:
                best_e = cur_e
                best_x = cur_x
        return best_x, best_e

    def run(
        self,
        distance_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
        *,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Solve the ``n^2``-variable TSP QUBO and verify exact tour validity."""
        dist = _default_tsp_distance_matrix(4) if distance_matrix is None else np.asarray(distance_matrix, dtype=np.float64)
        n = dist.shape[0]
        q_mat, offset = self.build_qubo(dist)
        self._last_n_vars = n * n

        x_raw, _e_raw, solver_mode, job_id, billed = _solve_qubo_backend_or_sa(
            q_mat,
            offset=offset,
            solver=self.solver,
            backend=self.backend if backend is None else backend,
            shots=self.shots,
            annealing_steps=self.annealing_steps,
            seed=self.seed,
            name=f"opt_tsp_{n}c",
        )
        x_best, q_energy = self._permutation_qubo_polish(x_raw, q_mat, offset, n)
        self._last_billed_shots = billed
        decoded = self.decode_and_verify(x_best, dist)

        return {
            "n_cities": n,
            "n_qubo_vars": int(n * n),
            "qubo_energy": float(q_energy),
            "solver_mode": solver_mode,
            "job_id": job_id,
            "billed_shots": int(billed),
            **decoded,
        }

    def benchmark_vs_classical(
        self,
        distance_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        """Compare QUBO TSP tour against exact Held-Karp DP (n <= 10) and nearest-neighbor + 2-opt."""
        dist = _default_tsp_distance_matrix(4) if distance_matrix is None else np.asarray(distance_matrix, dtype=np.float64)
        n = dist.shape[0]
        q_out = self.run(dist)
        nn_len, nn_tour = _nn_2opt_tsp(dist)

        exact_len: float | None = None
        exact_tour: list[int] | None = None
        if n <= 10:
            exact_len, exact_tour = _held_karp_exact_tsp(dist)

        return {
            "n_cities": n,
            "qubo_tsp": q_out,
            "classical_nn_2opt": {
                "tour": nn_tour,
                "tour_length": float(nn_len),
            },
            "exact_held_karp": (
                {"tour": exact_tour, "tour_length": float(exact_len)}
                if exact_len is not None
                else None
            ),
            "matches_exact_optimum": (
                bool(q_out["tour_valid"] and abs(q_out["tour_length"] - exact_len) < 1e-9)
                if exact_len is not None
                else None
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


# ---------------------------------------------------------------------------
# 3. GraphColoringSolver (n * k Binary QUBO vs Welsh-Powell)
# ---------------------------------------------------------------------------


def _default_coloring_graph() -> np.ndarray:
    # 4-node diamond (K4 minus one edge: chromatic number = 3)
    return np.array(
        [
            [0, 1, 1, 1],
            [1, 0, 1, 0],
            [1, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=np.float64,
    )


def _welsh_powell_coloring(adj: np.ndarray, num_colors: int) -> dict[str, Any]:
    """Classical greedy Welsh-Powell graph coloring baseline."""
    n = adj.shape[0]
    degrees = np.sum(adj > 0.5, axis=1)
    order = sorted(range(n), key=lambda v: (-int(degrees[v]), v))
    colors = [-1] * n
    for v in order:
        nbr_colors = {colors[u] for u in range(n) if adj[v, u] > 0.5 and colors[u] >= 0}
        chosen = 0
        while chosen in nbr_colors:
            chosen += 1
        colors[v] = chosen if chosen < num_colors else (chosen % num_colors)
    conflicts = sum(
        1 for i in range(n) for j in range(i + 1, n) if adj[i, j] > 0.5 and colors[i] == colors[j]
    )
    return {
        "colors": colors,
        "colors_used": len(set(colors)),
        "num_conflicts": int(conflicts),
        "is_valid_coloring": bool(conflicts == 0 and all(0 <= c < num_colors for c in colors)),
    }


class GraphColoringSolver(DomainApplication):
    """Graph ``k``-coloring QUBO solver (``n * k`` binary variables) verifying 0 monochromatic edges."""

    app_name: str = "opt_graph_coloring_solver"
    domain: str = "combinatorial_optimization"
    description: str = (
        "Graph k-coloring QUBO (n*k variables) verifying exact one-hot assignment and "
        "zero monochromatic edge conflicts against classical Welsh-Powell coloring."
    )

    def __init__(
        self,
        *,
        penalty_onehot: float = 4.0,
        penalty_conflict: float = 1.5,
        solver: str = "auto",
        backend: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 50,
        seed: int = 2026,
    ) -> None:
        self.penalty_onehot: float = float(penalty_onehot)
        self.penalty_conflict: float = float(penalty_conflict)
        self.solver: str = str(solver).strip().lower()
        self.backend: Any | None = backend
        self.shots: int = max(10, int(shots))
        self.annealing_steps: int = max(1, int(annealing_steps))
        self.seed: int = int(seed)
        self._last_n_vars: int = 12
        self._last_billed_shots: int = 0

    def build_qubo(
        self,
        adjacency: np.ndarray | Sequence[Sequence[float]],
        num_colors: int,
    ) -> tuple[np.ndarray, float]:
        """Construct the ``(n * k) x (n * k)`` graph ``k``-coloring QUBO matrix and offset."""
        adj = np.asarray(adjacency, dtype=np.float64)
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] < 2:
            raise ValueError(f"adjacency must be square with n >= 2, got shape {adj.shape}")
        n = adj.shape[0]
        k = int(num_colors)
        if k < 2:
            raise ValueError(f"num_colors must be >= 2, got {num_colors}")
        w = ((0.5 * (adj + adj.T)) > 1e-12).astype(np.float64)
        np.fill_diagonal(w, 0.0)

        max_deg = int(np.max(np.sum(w, axis=1)))
        p_conf = self.penalty_conflict
        p_oh = max(self.penalty_onehot, p_conf * float(max_deg) + 1.0)

        n_vars = n * k
        Q = np.zeros((n_vars, n_vars), dtype=np.float64)
        offset = 0.0

        def _add_quad(u: int, v: int, wt: float) -> None:
            if u == v:
                Q[u, u] += wt
            else:
                Q[u, v] += 0.5 * wt
                Q[v, u] += 0.5 * wt

        # 1. Exactly one color per vertex: p_oh * sum_v (sum_c x_{v,c} - 1)^2
        for v in range(n):
            offset += p_oh
            for c1 in range(k):
                u = v * k + c1
                Q[u, u] -= p_oh
                for c2 in range(c1 + 1, k):
                    _add_quad(u, v * k + c2, 2.0 * p_oh)

        # 2. Adjacent vertices cannot share a color: p_conf * sum_{(u,v) in E} sum_c x_{u,c} x_{v,c}
        for i in range(n):
            for j in range(i + 1, n):
                if w[i, j] > 0.5:
                    for c in range(k):
                        _add_quad(i * k + c, j * k + c, p_conf)

        return 0.5 * (Q + Q.T), float(offset)

    def run(
        self,
        adjacency: np.ndarray | Sequence[Sequence[float]] | None = None,
        num_colors: int = 3,
        *,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Solve ``k``-coloring QUBO and verify one-hot validity & monochromatic edge conflicts."""
        adj = _default_coloring_graph() if adjacency is None else np.asarray(adjacency, dtype=np.float64)
        w = ((0.5 * (adj + adj.T)) > 1e-12).astype(np.float64)
        np.fill_diagonal(w, 0.0)
        n = w.shape[0]
        k = int(num_colors)
        q_mat, offset = self.build_qubo(w, k)
        self._last_n_vars = n * k

        x_best, q_energy, solver_mode, job_id, billed = _solve_qubo_backend_or_sa(
            q_mat,
            offset=offset,
            solver=self.solver,
            backend=self.backend if backend is None else backend,
            shots=self.shots,
            annealing_steps=self.annealing_steps,
            seed=self.seed,
            name=f"opt_color_{n}n_{k}k",
        )
        self._last_billed_shots = billed

        mat = (x_best.reshape(n, k) > 0.5).astype(np.int64)
        valid_onehot = bool(np.all(np.sum(mat, axis=1) == 1))
        colors = [int(np.argmax(mat[v])) for v in range(n)]
        conflicts = sum(
            1 for i in range(n) for j in range(i + 1, n) if w[i, j] > 0.5 and colors[i] == colors[j]
        )

        return {
            "n_nodes": n,
            "num_colors": k,
            "n_qubo_vars": int(n * k),
            "colors": colors,
            "valid_onehot": valid_onehot,
            "num_conflicts": int(conflicts),
            "is_valid_coloring": bool(valid_onehot and conflicts == 0),
            "qubo_energy": float(q_energy),
            "solver_mode": solver_mode,
            "job_id": job_id,
            "billed_shots": int(billed),
        }

    def benchmark_vs_classical(
        self,
        adjacency: np.ndarray | Sequence[Sequence[float]] | None = None,
        num_colors: int = 3,
    ) -> dict[str, Any]:
        """Compare QUBO k-coloring against classical greedy Welsh-Powell coloring."""
        adj = _default_coloring_graph() if adjacency is None else np.asarray(adjacency, dtype=np.float64)
        w = ((0.5 * (adj + adj.T)) > 1e-12).astype(np.float64)
        np.fill_diagonal(w, 0.0)
        q_out = self.run(w, num_colors=num_colors)
        wp = _welsh_powell_coloring(w, num_colors=int(num_colors))
        return {
            "qubo_coloring": q_out,
            "classical_welsh_powell": wp,
            "matches_or_beats_welsh_powell": bool(q_out["num_conflicts"] <= wp["num_conflicts"]),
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


# ---------------------------------------------------------------------------
# 4. JobShopScheduler (Discrete Makespan / Machine-Conflict Scheduling QUBO)
# ---------------------------------------------------------------------------


def _default_job_shop() -> list[list[tuple[int, int]]]:
    """Compact 2-job, 2-machine scheduling instance: [(machine_id, duration), ...]."""
    return [
        [(0, 2), (1, 1)],  # Job 0: M0 for 2, then M1 for 1
        [(1, 2), (0, 1)],  # Job 1: M1 for 2, then M0 for 1
    ]


def _list_schedule_classical(jobs: Sequence[Sequence[tuple[int, int]]]) -> dict[str, Any]:
    """Classical earliest-available greedy list-scheduling heuristic."""
    n_jobs = len(jobs)
    next_op = [0] * n_jobs
    job_ready = [0] * n_jobs
    machine_free: dict[int, int] = {}
    schedule: list[dict[str, int]] = []

    while any(next_op[j] < len(jobs[j]) for j in range(n_jobs)):
        ready = []
        for j in range(n_jobs):
            if next_op[j] < len(jobs[j]):
                m_id, dur = jobs[j][next_op[j]]
                est = max(job_ready[j], machine_free.get(int(m_id), 0))
                ready.append((est, int(dur), j, next_op[j], int(m_id)))
        ready.sort()
        est, dur, j, op_idx, m_id = ready[0]
        end = est + dur
        schedule.append({"job": j, "op": op_idx, "machine": m_id, "start": est, "end": end})
        job_ready[j] = end
        machine_free[m_id] = end
        next_op[j] += 1

    makespan = max((item["end"] for item in schedule), default=0)
    return {
        "schedule": schedule,
        "makespan": int(makespan),
        "num_overlaps": 0,
        "precedence_violations": 0,
        "is_valid_schedule": True,
    }


class JobShopScheduler(DomainApplication):
    """Discrete-time Job-Shop Scheduling QUBO verifying zero machine overlaps & precedence constraints."""

    app_name: str = "opt_job_shop_scheduler"
    domain: str = "combinatorial_optimization"
    description: str = (
        "Discrete-time Job-Shop Scheduling QUBO (one-start, intra-job precedence, machine "
        "non-overlap, and makespan objective) benchmarked against classical list scheduling."
    )

    def __init__(
        self,
        *,
        makespan_weight: float = 0.25,
        solver: str = "auto",
        backend: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 60,
        seed: int = 2026,
    ) -> None:
        self.makespan_weight: float = float(makespan_weight)
        self.solver: str = str(solver).strip().lower()
        self.backend: Any | None = backend
        self.shots: int = max(10, int(shots))
        self.annealing_steps: int = max(1, int(annealing_steps))
        self.seed: int = int(seed)
        self._last_n_vars: int = 12
        self._last_billed_shots: int = 0

    def build_qubo(
        self,
        jobs: Sequence[Sequence[tuple[int, int]]],
        horizon: int | None = None,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Construct the exact discrete-time Job-Shop QUBO matrix, offset, and variable index map."""
        if not jobs:
            raise ValueError("jobs must be non-empty")
        cl = _list_schedule_classical(jobs)
        t_horizon = (int(cl["makespan"]) + 1) if horizon is None else int(horizon)
        if t_horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {t_horizon}")

        ops: list[dict[str, Any]] = []
        var_starts: list[tuple[int, int]] = []  # (op_global_idx, start_time)
        op_vars: list[list[tuple[int, int]]] = []  # per op: [(vid, start_time), ...]

        for j_idx, job in enumerate(jobs):
            for o_idx, (m_id, dur) in enumerate(job):
                d = int(dur)
                if d < 1 or d > t_horizon:
                    raise ValueError(f"Operation duration {d} invalid for horizon {t_horizon}")
                g_idx = len(ops)
                ops.append({"job": j_idx, "op": o_idx, "machine": int(m_id), "duration": d})
                vlist: list[tuple[int, int]] = []
                for t in range(t_horizon - d + 1):
                    vid = len(var_starts)
                    var_starts.append((g_idx, t))
                    vlist.append((vid, t))
                op_vars.append(vlist)

        n_vars = len(var_starts)
        Q = np.zeros((n_vars, n_vars), dtype=np.float64)
        offset = 0.0

        # Penalty strictly exceeds total possible makespan objective so feasibility is strictly enforced
        max_obj = self.makespan_weight * float(len(ops) * t_horizon)
        pen = max(6.0, max_obj + 4.0)

        def _add_quad(u: int, v: int, w: float) -> None:
            if u == v:
                Q[u, u] += w
            else:
                Q[u, v] += 0.5 * w
                Q[v, u] += 0.5 * w

        # 1. Single start time per operation: pen * (sum_t x_{op,t} - 1)^2
        for g_idx, vlist in enumerate(op_vars):
            offset += pen
            d = ops[g_idx]["duration"]
            for idx_a, (u, t_u) in enumerate(vlist):
                # Linear completion-time objective w_m * (t_u + d) + one-hot linear -pen
                Q[u, u] += -pen + self.makespan_weight * float(t_u + d)
                for v, _t_v in vlist[idx_a + 1 :]:
                    _add_quad(u, v, 2.0 * pen)

        # 2. Intra-job precedence: op_a precedes op_b => penalize t_a + d_a > t_b
        for a in range(len(ops)):
            for b in range(len(ops)):
                if ops[a]["job"] == ops[b]["job"] and ops[b]["op"] == ops[a]["op"] + 1:
                    da = ops[a]["duration"]
                    for u, ta in op_vars[a]:
                        for v, tb in op_vars[b]:
                            if ta + da > tb:
                                _add_quad(u, v, pen)

        # 3. Machine non-overlap: distinct ops on same machine cannot have overlapping intervals
        for a in range(len(ops)):
            for b in range(a + 1, len(ops)):
                if ops[a]["machine"] == ops[b]["machine"]:
                    da = ops[a]["duration"]
                    db = ops[b]["duration"]
                    for u, ta in op_vars[a]:
                        for v, tb in op_vars[b]:
                            if ta < tb + db and tb < ta + da:
                                _add_quad(u, v, pen)

        meta = {
            "ops": ops,
            "op_vars": op_vars,
            "horizon": t_horizon,
        }
        return 0.5 * (Q + Q.T), float(offset), meta

    @staticmethod
    def decode_and_verify(x_bin: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
        ops = meta["ops"]
        op_vars = meta["op_vars"]
        valid_onehot = True
        schedule: list[dict[str, int]] = []
        starts: list[int] = []

        for g_idx, vlist in enumerate(op_vars):
            chosen = [t for vid, t in vlist if x_bin[vid] > 0.5]
            if len(chosen) != 1:
                valid_onehot = False
                st = chosen[0] if chosen else vlist[0][1]
            else:
                st = chosen[0]
            starts.append(st)
            dur = int(ops[g_idx]["duration"])
            schedule.append(
                {
                    "job": int(ops[g_idx]["job"]),
                    "op": int(ops[g_idx]["op"]),
                    "machine": int(ops[g_idx]["machine"]),
                    "start": int(st),
                    "end": int(st + dur),
                }
            )

        overlaps = 0
        for a in range(len(ops)):
            for b in range(a + 1, len(ops)):
                if ops[a]["machine"] == ops[b]["machine"]:
                    if starts[a] < starts[b] + ops[b]["duration"] and starts[b] < starts[a] + ops[a]["duration"]:
                        overlaps += 1

        prec_viol = 0
        for a in range(len(ops)):
            for b in range(len(ops)):
                if ops[a]["job"] == ops[b]["job"] and ops[b]["op"] == ops[a]["op"] + 1:
                    if starts[a] + ops[a]["duration"] > starts[b]:
                        prec_viol += 1

        makespan = max((item["end"] for item in schedule), default=0)
        return {
            "schedule": schedule,
            "makespan": int(makespan),
            "valid_onehot": valid_onehot,
            "num_overlaps": int(overlaps),
            "precedence_violations": int(prec_viol),
            "is_valid_schedule": bool(valid_onehot and overlaps == 0 and prec_viol == 0),
        }

    def run(
        self,
        jobs: Sequence[Sequence[tuple[int, int]]] | None = None,
        horizon: int | None = None,
        *,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Solve the Job-Shop Scheduling QUBO and verify zero machine overlaps & valid precedence."""
        job_spec = _default_job_shop() if jobs is None else jobs
        q_mat, offset, meta = self.build_qubo(job_spec, horizon=horizon)
        n_vars = q_mat.shape[0]
        self._last_n_vars = n_vars

        x_best, q_energy, solver_mode, job_id, billed = _solve_qubo_backend_or_sa(
            q_mat,
            offset=offset,
            solver=self.solver,
            backend=self.backend if backend is None else backend,
            shots=self.shots,
            annealing_steps=self.annealing_steps,
            seed=self.seed,
            name=f"opt_jobshop_{n_vars}v",
        )
        # One-hot block-coordinate polish strictly minimizing QUBO energy
        op_vars = meta["op_vars"]
        for _ in range(4):
            improved = False
            for vlist in op_vars:
                best_t_vid = None
                best_e = q_energy
                base = x_best.copy()
                for vid, _t in vlist:
                    base[vid] = 0.0
                for vid, _t in vlist:
                    cand = base.copy()
                    cand[vid] = 1.0
                    ce = float(cand @ q_mat @ cand) + offset
                    if ce < best_e - 1e-11:
                        best_e = ce
                        best_t_vid = vid
                if best_t_vid is not None:
                    x_best = base.copy()
                    x_best[best_t_vid] = 1.0
                    q_energy = best_e
                    improved = True
            if not improved:
                break

        self._last_billed_shots = billed
        decoded = self.decode_and_verify(x_best, meta)
        return {
            "n_qubo_vars": int(n_vars),
            "horizon": int(meta["horizon"]),
            "qubo_energy": float(q_energy),
            "solver_mode": solver_mode,
            "job_id": job_id,
            "billed_shots": int(billed),
            **decoded,
        }

    def benchmark_vs_classical(
        self,
        jobs: Sequence[Sequence[tuple[int, int]]] | None = None,
        horizon: int | None = None,
    ) -> dict[str, Any]:
        """Compare QUBO job-shop schedule against classical earliest-available list scheduling."""
        job_spec = _default_job_shop() if jobs is None else jobs
        q_out = self.run(job_spec, horizon=horizon)
        cl = _list_schedule_classical(job_spec)
        return {
            "qubo_schedule": q_out,
            "classical_list_schedule": cl,
            "matches_or_beats_list_makespan": bool(
                q_out["is_valid_schedule"] and q_out["makespan"] <= cl["makespan"]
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
register_app(MaxCutSolver.app_name, MaxCutSolver)
register_app(TSPSolver.app_name, TSPSolver)
register_app(GraphColoringSolver.app_name, GraphColoringSolver)
register_app(JobShopScheduler.app_name, JobShopScheduler)


__all__ = [
    "GraphColoringSolver",
    "JobShopScheduler",
    "MaxCutSolver",
    "TSPSolver",
]
