"""QMemNet v3.0 Quantitative Finance, Portfolio QUBO, IQAE Option Pricing & Risk (VaR/CVaR) Vertical."""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm

from ..algorithms.factorization_and_decoding import _qubo_to_ising_matrices
from ..algorithms.spectral_and_search import IterativeQAE
from ..core.resources import ResourceLedger
from ..hub.registry import DomainApplication, register_app
from ..native.generative import QuantumBornMachine
from ..native.trainer import NativeQuantumTrainer
from ..solvers.optical_solvers import OpticalIsingSolver, OpticalQUBOSelector


# ---------------------------------------------------------------------------
# 1. PortfolioQUBOSolver (Markowitz Mean-Variance + Exact Cardinality QUBO/Ising)
# ---------------------------------------------------------------------------


def _default_portfolio_problem(n_assets: int = 8, seed: int = 2026) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate a realistic positive-definite factor-model return & covariance portfolio instance."""
    rng = np.random.default_rng(int(seed))
    mu = rng.uniform(0.04, 0.18, size=n_assets).astype(np.float64)
    # 2-factor + idiosyncratic covariance guarantees strict positive definiteness
    factors = rng.normal(0.0, 0.12, size=(n_assets, 2))
    idio = np.diag(rng.uniform(0.015, 0.055, size=n_assets))
    sigma = factors @ factors.T + idio
    sigma = 0.5 * (sigma + sigma.T)
    budget = max(2, n_assets // 2)
    return mu, sigma, budget


class PortfolioQUBOSolver(DomainApplication):
    """Markowitz mean-variance portfolio optimizer with exact cardinality constraint on QUBO/Ising.

    Minimizes ``q * x^T Sigma x - mu^T x + lambda * (sum_i x_i - B)^2`` directly via Planck 2
    ``/v1/solve/qubo`` or ``/v1/solve/ising`` (``OpticalIsingSolver``), or classical fallback,
    benchmarked against exact subset enumeration (``N <= 18``) and greedy-swap heuristics.
    """

    app_name: str = "finance_portfolio_qubo"
    domain: str = "quantitative_finance"
    description: str = (
        "Markowitz mean-variance portfolio selection with exact cardinality constraint "
        "on Planck 2 /v1/solve/qubo & /v1/solve/ising, benchmarked vs exact enumeration."
    )

    def __init__(
        self,
        *,
        risk_aversion: float = 0.5,
        penalty_cardinality: float | None = None,
        risk_free_rate: float = 0.02,
        solver: str = "qubo",
        backend: Any | None = None,
        shots: int = 20,
        annealing_steps: int = 40,
        seed: int = 2026,
    ) -> None:
        s = str(solver).strip().lower()
        if s not in ("qubo", "ising", "auto"):
            raise ValueError(f"solver must be 'qubo', 'ising', or 'auto', got {solver!r}")
        self.risk_aversion: float = float(risk_aversion)
        self.penalty_cardinality: float | None = (
            None if penalty_cardinality is None else float(penalty_cardinality)
        )
        self.risk_free_rate: float = float(risk_free_rate)
        self.solver: str = s
        self.backend: Any | None = backend
        self.shots: int = max(10, int(shots))
        self.annealing_steps: int = max(1, int(annealing_steps))
        self.seed: int = int(seed)
        self._last_n_vars: int = 8
        self._last_billed_shots: int = 0

    def build_qubo(
        self,
        expected_returns: np.ndarray | Sequence[float],
        covariance: np.ndarray | Sequence[Sequence[float]],
        budget: int,
    ) -> tuple[np.ndarray, float, float]:
        """Construct symmetric Markowitz cardinality-constrained QUBO ``(Q, offset, lambda)``."""
        mu = np.asarray(expected_returns, dtype=np.float64).reshape(-1)
        sig = np.asarray(covariance, dtype=np.float64)
        n = int(mu.size)
        if sig.shape != (n, n) or n < 2:
            raise ValueError(f"Expected covariance shape {(n, n)} with n >= 2, got {sig.shape}")
        b = int(budget)
        if not (1 <= b <= n):
            raise ValueError(f"budget must lie in [1, {n}], got {budget}")

        sig_sym = 0.5 * (sig + sig.T)
        lam = (
            max(2.0, 2.0 * (abs(self.risk_aversion) * float(np.sum(np.abs(sig_sym))) + float(np.sum(np.abs(mu)))) + 1.0)
            if self.penalty_cardinality is None
            else self.penalty_cardinality
        )
        q_mat = self.risk_aversion * sig_sym + lam * np.ones((n, n), dtype=np.float64)
        diag = np.diag(q_mat) - mu - 2.0 * lam * float(b)
        np.fill_diagonal(q_mat, diag)
        q_sym = 0.5 * (q_mat + q_mat.T)
        offset = lam * float(b * b)
        return q_sym, float(offset), float(lam)

    def _portfolio_metrics(
        self,
        x_bin: np.ndarray,
        mu: np.ndarray,
        sig: np.ndarray,
    ) -> dict[str, Any]:
        x = (np.asarray(x_bin, dtype=np.float64) > 0.5).astype(np.float64)
        sel = [int(i) for i in np.flatnonzero(x > 0.5)]
        k = len(sel)
        w = x / float(k) if k > 0 else np.zeros_like(x)
        exp_ret = float(np.dot(mu, w))
        vol = math.sqrt(max(0.0, float(w @ sig @ w)))
        sharpe = float((exp_ret - self.risk_free_rate) / max(vol, 1e-12))
        markowitz_obj = float(self.risk_aversion * (x @ sig @ x) - np.dot(mu, x))
        return {
            "selected_assets": sel,
            "num_selected": k,
            "expected_return": exp_ret,
            "volatility": vol,
            "sharpe_ratio": sharpe,
            "markowitz_objective": markowitz_obj,
        }

    @staticmethod
    def _cardinality_swap_polish(x_init: np.ndarray, q_mat: np.ndarray, budget: int) -> np.ndarray:
        x = OpticalQUBOSelector._enforce_exact_cardinality(x_init, q_mat, budget)
        improved = True
        while improved:
            improved = False
            ones = np.flatnonzero(x > 0.5)
            zeros = np.flatnonzero(x < 0.5)
            cur_e = float(x @ q_mat @ x)
            best_swap: tuple[int, int] | None = None
            best_e = cur_e
            for i_on in ones:
                for j_off in zeros:
                    cand = x.copy()
                    cand[i_on] = 0.0
                    cand[j_off] = 1.0
                    ce = float(cand @ q_mat @ cand)
                    if ce < best_e - 1e-12:
                        best_e = ce
                        best_swap = (int(i_on), int(j_off))
            if best_swap is not None:
                x[best_swap[0]] = 0.0
                x[best_swap[1]] = 1.0
                improved = True
        return x

    def run(
        self,
        expected_returns: np.ndarray | Sequence[float] | None = None,
        covariance: np.ndarray | Sequence[Sequence[float]] | None = None,
        budget: int | None = None,
        *,
        backend: Any | None = None,
    ) -> dict[str, Any]:
        """Solve the Markowitz cardinality-constrained portfolio QUBO/Ising problem."""
        if expected_returns is None or covariance is None or budget is None:
            expected_returns, covariance, budget = _default_portfolio_problem(8, self.seed)

        mu = np.asarray(expected_returns, dtype=np.float64).reshape(-1)
        sig = 0.5 * (np.asarray(covariance, dtype=np.float64) + np.asarray(covariance, dtype=np.float64).T)
        b = int(budget)
        n = mu.size
        self._last_n_vars = n

        q_mat, offset, lam = self.build_qubo(mu, sig, b)
        eff_backend = self.backend if backend is None else backend
        job_id = ""
        billed = 0

        if eff_backend is not None and n <= 512:
            if self.solver == "ising" and hasattr(eff_backend, "solve_ising"):
                j_mat, h_vec, _ = _qubo_to_ising_matrices(q_mat, offset)
                iso = OpticalIsingSolver(
                    shots=self.shots,
                    annealing_steps=self.annealing_steps,
                    seed=self.seed,
                ).solve(j_mat, h_vec, backend=eff_backend, name=f"fin_port_ising_{n}v")
                x_raw = (iso.spins > 0).astype(np.float64)
                job_id = str(iso.job_id)
                billed = int(iso.billed_shots)
                solver_mode = "OJANVU_OPTICAL_ISING"
            elif hasattr(eff_backend, "solve_qubo"):
                sol = eff_backend.solve_qubo(
                    q_mat,
                    shots=self.shots,
                    annealing_steps=self.annealing_steps,
                    name=f"fin_port_qubo_{n}v",
                )
                x_raw = np.asarray(sol.solution, dtype=np.float64)
                job_id = str(sol.job_id)
                billed = int(sol.billed_shots)
                solver_mode = "OJANVU_OPTICAL_QUBO"
            else:
                x_raw = np.zeros(n, dtype=np.float64)
                solver_mode = "CLASSICAL_QUBO_SWAP_TABU"
            x_best = self._cardinality_swap_polish(x_raw, q_mat, b)
        elif self.solver == "ising":
            j_mat, h_vec, _ = _qubo_to_ising_matrices(q_mat, offset)
            iso = OpticalIsingSolver(
                shots=self.shots,
                annealing_steps=self.annealing_steps,
                seed=self.seed,
            ).solve(j_mat, h_vec, backend=None, name=f"fin_port_ising_{n}v")
            x_best = self._cardinality_swap_polish((iso.spins > 0).astype(np.float64), q_mat, b)
            solver_mode = iso.solver_mode
        else:
            rng = np.random.default_rng(self.seed)
            best_x = self._cardinality_swap_polish(np.zeros(n, dtype=np.float64), q_mat, b)
            best_e = float(best_x @ q_mat @ best_x)
            for _ in range(12):
                init = np.zeros(n, dtype=np.float64)
                init[rng.choice(n, size=b, replace=False)] = 1.0
                cand = self._cardinality_swap_polish(init, q_mat, b)
                ce = float(cand @ q_mat @ cand)
                if ce < best_e - 1e-12:
                    best_e = ce
                    best_x = cand
            x_best = best_x
            solver_mode = "CLASSICAL_QUBO_SWAP_TABU"

        self._last_billed_shots = billed
        metrics = self._portfolio_metrics(x_best, mu, sig)
        qubo_energy = float(x_best @ q_mat @ x_best) + offset

        return {
            "n_assets": n,
            "budget": b,
            "cardinality_satisfied": bool(metrics["num_selected"] == b),
            "penalty_lambda": float(lam),
            "qubo_energy": float(qubo_energy),
            "solver_mode": solver_mode,
            "job_id": job_id,
            "billed_shots": int(billed),
            **metrics,
        }

    def benchmark_vs_classical(
        self,
        expected_returns: np.ndarray | Sequence[float] | None = None,
        covariance: np.ndarray | Sequence[Sequence[float]] | None = None,
        budget: int | None = None,
    ) -> dict[str, Any]:
        """Compare Markowitz QUBO portfolio against exact enumeration (N<=18) and greedy heuristic."""
        if expected_returns is None or covariance is None or budget is None:
            expected_returns, covariance, budget = _default_portfolio_problem(8, self.seed)

        mu = np.asarray(expected_returns, dtype=np.float64).reshape(-1)
        sig = 0.5 * (np.asarray(covariance, dtype=np.float64) + np.asarray(covariance, dtype=np.float64).T)
        b = int(budget)
        n = mu.size

        q_out = self.run(mu, sig, b)

        # Classical 1: Greedy marginal Markowitz selection
        chosen: list[int] = []
        rem = list(range(n))
        for _ in range(b):
            best_a = rem[0]
            best_obj = float("inf")
            for a in rem:
                cand_x = np.zeros(n, dtype=np.float64)
                cand_x[chosen + [a]] = 1.0
                obj = float(self.risk_aversion * (cand_x @ sig @ cand_x) - np.dot(mu, cand_x))
                if obj < best_obj:
                    best_obj = obj
                    best_a = a
            chosen.append(best_a)
            rem.remove(best_a)
        greedy_x = np.zeros(n, dtype=np.float64)
        greedy_x[chosen] = 1.0
        greedy_metrics = self._portfolio_metrics(greedy_x, mu, sig)

        # Classical 2: Exact exhaustive enumeration when N <= 18 and C(N, B) <= 50,000
        exact_metrics: dict[str, Any] | None = None
        if n <= 18 and math.comb(n, b) <= 50_000:
            best_obj = float("inf")
            best_vec = np.zeros(n, dtype=np.float64)
            for combo in itertools.combinations(range(n), b):
                xv = np.zeros(n, dtype=np.float64)
                xv[list(combo)] = 1.0
                obj = float(self.risk_aversion * (xv @ sig @ xv) - np.dot(mu, xv))
                if obj < best_obj:
                    best_obj = obj
                    best_vec = xv
            exact_metrics = self._portfolio_metrics(best_vec, mu, sig)

        return {
            "quantum_qubo_portfolio": q_out,
            "classical_greedy_portfolio": greedy_metrics,
            "exact_enumeration_portfolio": exact_metrics,
            "objective_gap_vs_exact": (
                float(q_out["markowitz_objective"] - exact_metrics["markowitz_objective"])
                if exact_metrics is not None
                else None
            ),
            "matches_exact_optimum": (
                bool(abs(q_out["markowitz_objective"] - exact_metrics["markowitz_objective"]) < 1e-9)
                if exact_metrics is not None
                else None
            ),
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="OPTICAL_QUBO_SOLVER",
            input_qubits=1,
            memory_qubits=0,
            copies_per_prediction=1,
            execution_mode="OJANVU_OPTICAL_QUBO" if self.backend is not None else "CLASSICAL_QUBO_SWAP_TABU",
            billed_shots=int(self._last_billed_shots),
            optical_qubo_variables=int(self._last_n_vars),
        )


# ---------------------------------------------------------------------------
# 2. QuantumOptionPricer (European Call/Put via IterativeQAE vs Black-Scholes & MC)
# ---------------------------------------------------------------------------


def black_scholes_price(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    maturity: float,
    option_type: str = "call",
) -> float:
    """Exact closed-form Black-Scholes-Merton European option price."""
    s0 = float(spot)
    k = float(strike)
    r = float(rate)
    sig = float(volatility)
    t = float(maturity)
    ot = str(option_type).strip().lower()
    if ot not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if s0 <= 0.0 or k <= 0.0 or sig <= 0.0 or t <= 0.0:
        raise ValueError("spot, strike, volatility, and maturity must all be strictly positive")

    sqrt_t = math.sqrt(t)
    d1 = (math.log(s0 / k) + (r + 0.5 * sig * sig) * t) / (sig * sqrt_t)
    d2 = d1 - sig * sqrt_t
    disc = math.exp(-r * t)
    if ot == "call":
        return float(s0 * norm.cdf(d1) - k * disc * norm.cdf(d2))
    return float(k * disc * norm.cdf(-d2) - s0 * norm.cdf(-d1))


class QuantumOptionPricer(DomainApplication):
    """European Call/Put option pricer using ``IterativeQAE`` over discretized log-normal prices.

    Constructs the exact ``(n_price_qubits + 1)``-qubit amplitude-encoded statevector loading
    discretized terminal prices ``S_T`` and normalized option payoff ``g(S_T) in [0, 1]`` into
    an ancilla qubit, runs ``IterativeQAE`` (Grinko et al. *npj QI* 2021), and benchmarks
    directly against exact analytical Black-Scholes and matched-precision classical Monte Carlo.
    """

    app_name: str = "finance_quantum_option_pricer"
    domain: str = "quantitative_finance"
    description: str = (
        "European Call/Put option pricing via IterativeQAE over discretized log-normal terminal "
        "asset prices, benchmarked against analytical Black-Scholes and classical Monte Carlo."
    )

    def __init__(
        self,
        *,
        spot: float = 100.0,
        strike: float = 100.0,
        rate: float = 0.05,
        volatility: float = 0.2,
        maturity: float = 1.0,
        option_type: str = "call",
        n_price_qubits: int = 5,
        z_truncation: float = 4.0,
        epsilon: float = 0.015,
        alpha: float = 0.05,
        shots_per_round: int = 128,
        seed: int = 2026,
    ) -> None:
        ot = str(option_type).strip().lower()
        if ot not in ("call", "put"):
            raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
        nq = int(n_price_qubits)
        if not (2 <= nq <= 8):
            raise ValueError(f"n_price_qubits must lie in [2, 8], got {n_price_qubits}")
        self.spot: float = float(spot)
        self.strike: float = float(strike)
        self.rate: float = float(rate)
        self.volatility: float = float(volatility)
        self.maturity: float = float(maturity)
        self.option_type: str = ot
        self.n_price_qubits: int = nq
        self.z_truncation: float = float(z_truncation)
        self.epsilon: float = float(epsilon)
        self.alpha: float = float(alpha)
        self.shots_per_round: int = max(20, int(shots_per_round))
        self.seed: int = int(seed)
        self._last_oracle_queries: int = 0

    def _build_discretized_state(
        self,
        spot: float,
        strike: float,
        rate: float,
        volatility: float,
        maturity: float,
        option_type: str,
    ) -> tuple[np.ndarray, list[int], float, float, np.ndarray, np.ndarray]:
        """Build exact ``(n_price_qubits + 1)``-qubit payoff-loading statevector and metadata."""
        m = 1 << self.n_price_qubits
        edges = np.linspace(-self.z_truncation, self.z_truncation, m + 1, dtype=np.float64)
        cdf_vals = norm.cdf(edges)
        probs = np.diff(cdf_vals)
        probs = np.clip(probs, 1e-15, None)
        probs = probs / float(np.sum(probs))

        # Exact conditional log-normal mean E[S_T | Z in [a_i, b_i]] per bin minimizes discretization bias!
        sig_rt = volatility * math.sqrt(maturity)
        shifted_cdf = norm.cdf(edges - sig_rt)
        cond_factor = np.clip(np.diff(shifted_cdf), 0.0, None) / np.maximum(np.diff(cdf_vals), 1e-15)
        prices = spot * math.exp(rate * maturity) * cond_factor

        if option_type == "call":
            payoffs = np.maximum(prices - strike, 0.0)
        else:
            payoffs = np.maximum(strike - prices, 0.0)

        f_max = max(float(np.max(payoffs)), 1e-12)
        g_norm = np.clip(payoffs / f_max, 0.0, 1.0)
        disc_exact_price = math.exp(-rate * maturity) * float(np.dot(probs, payoffs))

        # Amplitude statevector over 2^(n + 1) basis states: LSB (index 2*i + 1) is payoff ancilla |1>
        psi = np.zeros(2 * m, dtype=np.complex128)
        for i in range(m):
            sp = math.sqrt(float(probs[i]))
            psi[2 * i] = sp * math.sqrt(max(0.0, 1.0 - float(g_norm[i])))
            psi[2 * i + 1] = sp * math.sqrt(float(g_norm[i]))
        psi /= float(np.linalg.norm(psi))
        marked = [2 * i + 1 for i in range(m)]
        return psi, marked, f_max, disc_exact_price, prices, probs

    def run(
        self,
        *,
        spot: float | None = None,
        strike: float | None = None,
        rate: float | None = None,
        volatility: float | None = None,
        maturity: float | None = None,
        option_type: str | None = None,
    ) -> dict[str, Any]:
        """Price the European option via ``IterativeQAE`` and compare to exact Black-Scholes."""
        s0 = self.spot if spot is None else float(spot)
        k = self.strike if strike is None else float(strike)
        r = self.rate if rate is None else float(rate)
        sig = self.volatility if volatility is None else float(volatility)
        t = self.maturity if maturity is None else float(maturity)
        ot = self.option_type if option_type is None else str(option_type).strip().lower()

        psi, marked, f_max, disc_price, _prices, _probs = self._build_discretized_state(
            s0, k, r, sig, t, ot
        )
        iqae = IterativeQAE(
            psi,
            marked_states=marked,
            epsilon=self.epsilon,
            alpha=self.alpha,
            confint_method="beta",
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.run()
        self._last_oracle_queries = int(res.num_oracle_queries)

        disc = math.exp(-r * t)
        scale = disc * f_max
        iqae_price = float(scale * res.estimate)
        ci_low = float(scale * res.confidence_interval[0])
        ci_high = float(scale * res.confidence_interval[1])
        bs_price = black_scholes_price(s0, k, r, sig, t, option_type=ot)

        return {
            "option_type": ot,
            "spot": s0,
            "strike": k,
            "rate": r,
            "volatility": sig,
            "maturity": t,
            "n_total_qubits": int(self.n_price_qubits + 1),
            "iqae_price": iqae_price,
            "confidence_interval_price": [ci_low, ci_high],
            "discretized_exact_price": float(disc_price),
            "black_scholes_exact_price": float(bs_price),
            "abs_error_vs_black_scholes": float(abs(iqae_price - bs_price)),
            "abs_error_vs_discretized": float(abs(iqae_price - disc_price)),
            "discretization_bias": float(abs(disc_price - bs_price)),
            "in_confidence_interval_discretized": bool(res.in_confidence_interval),
            "iqae_oracle_queries": int(res.num_oracle_queries),
            "classical_mc_hoeffding_equivalent": int(res.classical_mc_queries_equivalent),
        }

    def benchmark_vs_classical(self, **kwargs: Any) -> dict[str, Any]:
        """Compare IQAE option pricing against closed-form Black-Scholes and classical Monte Carlo."""
        q_out = self.run(**kwargs)
        s0 = float(q_out["spot"])
        k = float(q_out["strike"])
        r = float(q_out["rate"])
        sig = float(q_out["volatility"])
        t = float(q_out["maturity"])
        ot = str(q_out["option_type"])
        bs_price = float(q_out["black_scholes_exact_price"])

        # Classical Monte Carlo at matched theoretical Chernoff/Hoeffding precision budget
        n_mc = min(50_000, max(500, int(q_out["classical_mc_hoeffding_equivalent"])))
        rng = np.random.default_rng(self.seed + 505)
        z = rng.standard_normal(size=n_mc)
        st = s0 * np.exp((r - 0.5 * sig * sig) * t + sig * math.sqrt(t) * z)
        payoffs = np.maximum(st - k, 0.0) if ot == "call" else np.maximum(k - st, 0.0)
        disc_pay = math.exp(-r * t) * payoffs
        mc_price = float(np.mean(disc_pay))
        mc_se = float(np.std(disc_pay, ddof=1) / math.sqrt(float(n_mc)))

        return {
            "iqae_result": q_out,
            "black_scholes_exact": bs_price,
            "classical_monte_carlo": {
                "price": mc_price,
                "std_error": mc_se,
                "n_samples": int(n_mc),
                "abs_error_vs_black_scholes": float(abs(mc_price - bs_price)),
            },
            "query_ratio_mc_over_iqae": float(n_mc / max(1, int(q_out["iqae_oracle_queries"]))),
            "honest_caveat": (
                "IQAE achieves O(1/epsilon) oracle query scaling vs O(1/epsilon^2) classical MC, "
                "subject to the state-preparation circuit cost of loading the log-normal distribution."
            ),
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="ITERATIVE_QAE_AMPLITUDE_ESTIMATION",
            input_qubits=self.n_price_qubits + 1,
            memory_qubits=0,
            copies_per_prediction=1,
            shots_per_prediction=self.shots_per_round,
            execution_mode="EXACT_GROVER_IQAE_SIMULATOR",
            billed_shots=0,
        )


# ---------------------------------------------------------------------------
# 3. QuantumVaREstimator (VaR_alpha & CVaR_alpha via Bisection over IterativeQAE)
# ---------------------------------------------------------------------------


def _default_loss_distribution(n_qubits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Construct a realistic skewed heavy-tailed portfolio loss distribution over ``2^n`` bins."""
    m = 1 << n_qubits
    # Skewed mixture: 85% normal daily P&L fluctuations + 15% stressed right-tail loss regime
    edges = np.linspace(-3.0, 6.0, m + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cdf = 0.85 * norm.cdf(edges, loc=0.0, scale=1.0) + 0.15 * norm.cdf(edges, loc=2.2, scale=1.35)
    probs = np.clip(np.diff(cdf), 1e-12, None)
    probs = probs / float(np.sum(probs))
    return centers, probs


class QuantumVaREstimator(DomainApplication):
    """Portfolio Value-at-Risk (``VaR_alpha``) & Conditional VaR (``CVaR_alpha``) via ``IterativeQAE``.

    Performs ``O(log M)`` binary search over ``IterativeQAE`` tail-probability queries to locate
    ``VaR_alpha`` and evaluates exact Rockafellar-Uryasev excess tail loss via ``IterativeQAE``
    so ``CVaR_alpha >= VaR_alpha`` holds rigorously. Optionally learns the discrete loss
    distribution with a pure-quantum ``QuantumBornMachine``.
    """

    app_name: str = "finance_quantum_var_estimator"
    domain: str = "quantitative_finance"
    description: str = (
        "Quantum portfolio tail-risk estimator computing VaR_alpha and CVaR_alpha via "
        "bisection over IterativeQAE (with optional QuantumBornMachine distribution model)."
    )

    def __init__(
        self,
        *,
        confidence_level: float = 0.95,
        n_qubits: int = 5,
        epsilon: float = 0.015,
        alpha: float = 0.05,
        use_born_machine: bool = False,
        shots_per_round: int = 128,
        seed: int = 2026,
    ) -> None:
        cl = float(confidence_level)
        if not (0.5 <= cl < 0.999):
            raise ValueError(f"confidence_level must lie in [0.5, 0.999), got {confidence_level}")
        nq = int(n_qubits)
        if not (2 <= nq <= 8):
            raise ValueError(f"n_qubits must lie in [2, 8], got {n_qubits}")
        self.confidence_level: float = cl
        self.n_qubits: int = nq
        self.epsilon: float = float(epsilon)
        self.alpha: float = float(alpha)
        self.use_born_machine: bool = bool(use_born_machine)
        self.shots_per_round: int = max(20, int(shots_per_round))
        self.seed: int = int(seed)
        self._last_oracle_queries: int = 0

    @staticmethod
    def _exact_discrete_var_cvar(
        loss_grid: np.ndarray,
        probs: np.ndarray,
        confidence_level: float,
    ) -> tuple[float, float, int]:
        """Exact discrete CDF VaR and Rockafellar-Uryasev CVaR."""
        cdf = np.cumsum(probs)
        idx = int(np.searchsorted(cdf, confidence_level, side="left"))
        idx = min(max(idx, 0), loss_grid.size - 1)
        var_val = float(loss_grid[idx])
        tail_excess = float(np.dot(probs, np.maximum(loss_grid - var_val, 0.0)))
        cvar_val = var_val + tail_excess / max(1.0 - confidence_level, 1e-12)
        return var_val, float(cvar_val), idx

    def _prepare_distribution(
        self,
        loss_grid: np.ndarray | Sequence[float] | None,
        probs: np.ndarray | Sequence[float] | None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
        if loss_grid is None or probs is None:
            l_grid, p_vec = _default_loss_distribution(self.n_qubits)
        else:
            l_grid = np.asarray(loss_grid, dtype=np.float64).reshape(-1)
            p_vec = np.asarray(probs, dtype=np.float64).reshape(-1)
            if l_grid.size != p_vec.size or l_grid.size < 4:
                raise ValueError("loss_grid and probs must have equal length >= 4")
            order = np.argsort(l_grid)
            l_grid = l_grid[order]
            p_vec = np.clip(p_vec[order], 0.0, None)
            p_vec = p_vec / float(np.sum(p_vec))

            # Pad or re-bin to power of 2 if needed
            m = l_grid.size
            if (m & (m - 1)) != 0:
                target_m = 1 << self.n_qubits
                new_edges = np.linspace(float(l_grid[0]), float(l_grid[-1]), target_m + 1)
                new_p = np.zeros(target_m, dtype=np.float64)
                for lv, pv in zip(l_grid, p_vec):
                    b_idx = min(target_m - 1, max(0, int(np.searchsorted(new_edges, lv, side="right") - 1)))
                    new_p[b_idx] += pv
                l_grid = 0.5 * (new_edges[:-1] + new_edges[1:])
                p_vec = new_p / max(float(np.sum(new_p)), 1e-15)

        born_info: dict[str, Any] | None = None
        if self.use_born_machine:
            n_q = int(round(math.log2(p_vec.size)))
            qcbm = QuantumBornMachine(n_qubits=n_q, n_layers=2, ansatz="zz_brickwork")
            trainer = NativeQuantumTrainer(qcbm, optimizer="adam_quantum", lr=0.08, seed=self.seed)
            hist = trainer.fit(p_vec, steps=40)
            p_born = qcbm.probabilities(hist["params"])
            tvd = 0.5 * float(np.sum(np.abs(p_born - p_vec)))
            born_info = {
                "born_tvd": tvd,
                "born_mmd_loss": float(hist["best_loss"]),
                "born_quantum_params": int(qcbm.num_params),
            }
            p_vec = p_born

        return l_grid, p_vec, born_info

    def run(
        self,
        loss_grid: np.ndarray | Sequence[float] | None = None,
        probs: np.ndarray | Sequence[float] | None = None,
        *,
        confidence_level: float | None = None,
    ) -> dict[str, Any]:
        """Estimate ``VaR_alpha`` via bisection over ``IterativeQAE`` and ``CVaR_alpha`` via tail-excess IQAE."""
        cl = self.confidence_level if confidence_level is None else float(confidence_level)
        l_grid, p_vec, born_info = self._prepare_distribution(loss_grid, probs)
        m = p_vec.size
        n_q = int(round(math.log2(m)))

        psi_loss = np.sqrt(np.clip(p_vec, 0.0, None)).astype(np.complex128)
        psi_loss /= float(np.linalg.norm(psi_loss))

        # Binary search over threshold index mid in [0, m - 1] using IQAE for CDF F(L_mid) = P(L <= L_mid)
        lo, hi = 0, m - 1
        total_queries = 0
        bisection_steps = 0
        while lo < hi:
            mid = (lo + hi) // 2
            bisection_steps += 1
            iqae_cdf = IterativeQAE(
                psi_loss,
                marked_states=list(range(0, mid + 1)),
                epsilon=self.epsilon,
                alpha=self.alpha,
                confint_method="beta",
                shots_per_round=self.shots_per_round,
                seed=self.seed + bisection_steps,
            ).run()
            total_queries += int(iqae_cdf.num_oracle_queries)
            if iqae_cdf.estimate >= cl:
                hi = mid
            else:
                lo = mid + 1

        var_idx = lo
        var_est = float(l_grid[var_idx])

        # Exact Rockafellar-Uryasev excess tail expectation E[(L - VaR)_+] via 1-ancilla IterativeQAE
        excess = np.maximum(l_grid - var_est, 0.0)
        ex_max = float(np.max(excess))
        if ex_max > 1e-12:
            g_ex = np.clip(excess / ex_max, 0.0, 1.0)
            psi_cvar = np.zeros(2 * m, dtype=np.complex128)
            for i in range(m):
                sp = math.sqrt(float(p_vec[i]))
                psi_cvar[2 * i] = sp * math.sqrt(max(0.0, 1.0 - float(g_ex[i])))
                psi_cvar[2 * i + 1] = sp * math.sqrt(float(g_ex[i]))
            psi_cvar /= float(np.linalg.norm(psi_cvar))
            iqae_ex = IterativeQAE(
                psi_cvar,
                marked_states=[2 * i + 1 for i in range(m)],
                epsilon=self.epsilon,
                alpha=self.alpha,
                confint_method="beta",
                shots_per_round=self.shots_per_round,
                seed=self.seed + 99,
            ).run()
            total_queries += int(iqae_ex.num_oracle_queries)
            tail_excess_est = ex_max * float(iqae_ex.estimate)
        else:
            tail_excess_est = 0.0

        cvar_est = float(var_est + tail_excess_est / max(1.0 - cl, 1e-12))
        self._last_oracle_queries = total_queries

        exact_var, exact_cvar, exact_idx = self._exact_discrete_var_cvar(l_grid, p_vec, cl)

        return {
            "confidence_level": float(cl),
            "n_qubits": int(n_q),
            "quantum_var": float(var_est),
            "quantum_cvar": float(cvar_est),
            "cvar_ge_var": bool(cvar_est >= var_est - 1e-12),
            "exact_discrete_var": float(exact_var),
            "exact_discrete_cvar": float(exact_cvar),
            "var_abs_error": float(abs(var_est - exact_var)),
            "cvar_abs_error": float(abs(cvar_est - exact_cvar)),
            "var_bin_index": int(var_idx),
            "exact_bin_index": int(exact_idx),
            "bisection_steps": int(bisection_steps),
            "total_iqae_oracle_queries": int(total_queries),
            "born_machine_summary": born_info,
        }

    def benchmark_vs_classical(
        self,
        loss_grid: np.ndarray | Sequence[float] | None = None,
        probs: np.ndarray | Sequence[float] | None = None,
        *,
        confidence_level: float | None = None,
    ) -> dict[str, Any]:
        """Compare Quantum VaR/CVaR against exact discrete CDF and classical Monte Carlo."""
        cl = self.confidence_level if confidence_level is None else float(confidence_level)
        q_out = self.run(loss_grid, probs, confidence_level=cl)
        l_grid, p_vec, _ = self._prepare_distribution(loss_grid, probs)

        n_mc = 10_000
        rng = np.random.default_rng(self.seed + 707)
        draws = rng.choice(l_grid, size=n_mc, p=p_vec)
        mc_var = float(np.quantile(draws, cl))
        mc_tail_ex = float(np.mean(np.maximum(draws - mc_var, 0.0)))
        mc_cvar = float(mc_var + mc_tail_ex / max(1.0 - cl, 1e-12))

        return {
            "quantum_iqae_risk": q_out,
            "classical_monte_carlo_risk": {
                "n_samples": int(n_mc),
                "var": mc_var,
                "cvar": mc_cvar,
                "var_abs_error_vs_exact": float(abs(mc_var - q_out["exact_discrete_var"])),
                "cvar_abs_error_vs_exact": float(abs(mc_cvar - q_out["exact_discrete_cvar"])),
            },
            "exact_discrete_risk": {
                "var": q_out["exact_discrete_var"],
                "cvar": q_out["exact_discrete_cvar"],
            },
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="ITERATIVE_QAE_TAIL_RISK",
            input_qubits=self.n_qubits + 1,
            memory_qubits=0,
            copies_per_prediction=1,
            shots_per_prediction=self.shots_per_round,
            execution_mode="EXACT_GROVER_IQAE_SIMULATOR",
            billed_shots=0,
        )


# Auto-register domain applications in qmemnet.hub
register_app(PortfolioQUBOSolver.app_name, PortfolioQUBOSolver)
register_app(QuantumOptionPricer.app_name, QuantumOptionPricer)
register_app(QuantumVaREstimator.app_name, QuantumVaREstimator)


__all__ = [
    "PortfolioQUBOSolver",
    "QuantumOptionPricer",
    "QuantumVaREstimator",
    "black_scholes_price",
]
