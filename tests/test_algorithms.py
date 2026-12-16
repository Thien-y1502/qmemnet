"""Comprehensive numerical verification suite for qmemnet.algorithms (v3.0)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qmemnet.algorithms import (
    ExcitedStateVQD,
    GroverSearch,
    IQAE,
    IterativeQAE,
    QAOA,
    QITE,
    QPE,
    QSP,
    QSVT,
    QUBOFactorizer,
    QuantumAmplitudeEstimation,
    QuantumLatticeSVPSolver,
    QuantumOrderFinder,
    QuantumPhaseEstimation,
    QuantumSignalProcessing,
    QuantumSyndromeDecoder,
    QuantumWalk,
    RQAOA,
    RecursiveQAOA,
    VQE,
    VQLS,
    VQSVD,
    VariationalQuantumSVD,
    lll_reduce,
    maxcut_hamiltonian,
    maxcut_qubo,
    qubo_to_hamiltonian,
)
from qmemnet.measurements import Hamiltonian
from qmemnet.ojanvu.backend import RecordedReplayBackend


# ---------------------------------------------------------------------------
# Benchmark Molecular & Code Fixtures
# ---------------------------------------------------------------------------


def _h2_2q_hamiltonian() -> Hamiltonian:
    """Standard 2-qubit parity-tapered H2 Hamiltonian at R = 0.735 A (O'Malley et al. PRX 2016)."""
    return Hamiltonian.from_pauli_dict(
        {
            "II": -1.052373245772859,
            "IZ": 0.39793742484318045,
            "ZI": -0.39793742484318045,
            "ZZ": -0.01128010425623538,
            "XX": 0.18093119978423156,
            "YY": 0.18093119978423156,
        }
    )


def _h2_4q_hamiltonian() -> Hamiltonian:
    """Standard 4-qubit Jordan-Wigner H2 Hamiltonian in STO-3G at R = 0.735 A (15 Pauli terms)."""
    return Hamiltonian.from_pauli_dict(
        {
            "IIII": -0.0988639693354571,
            "ZIII": 0.17119774903432944,
            "IZII": 0.17119774903432944,
            "IIZI": -0.22278593040418496,
            "IIIZ": -0.22278593040418496,
            "ZZII": 0.16862219158920938,
            "ZIZI": 0.120544822053018,
            "ZIIZ": 0.165867024105892,
            "IZZI": 0.165867024105892,
            "IZIZ": 0.120544822053018,
            "IIZZ": 0.17434844185575687,
            "XXYY": -0.045322202052874,
            "YYXX": -0.045322202052874,
            "XYYX": 0.045322202052874,
            "YXXY": 0.045322202052874,
        }
    )


def _hamming74_parity_check() -> np.ndarray:
    """Standard Hamming(7, 4) parity-check matrix H (3 x 7); columns are binary 1..7."""
    return np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.int64,
    )


# ---------------------------------------------------------------------------
# 1. Variational Algorithms Tests (VQE, VQD, QAOA, RQAOA, QITE, VQLS)
# ---------------------------------------------------------------------------


def test_vqe_h2_2q_zz_brickwork_and_bell_frame_3x() -> None:
    h2 = _h2_2q_hamiltonian()
    res = VQE(
        h2,
        n_qubits=2,
        ansatz="zz_brickwork",
        n_layers=2,
        optimizer="cobyla",
        use_bell_frame=True,
        max_iter=400,
    ).run()

    assert res.exact_ground_energy is not None
    assert res.energy_error is not None
    assert res.energy_error < 1e-3, f"2Q H2 VQE error too large: {res.energy_error}"
    assert res.energy >= res.exact_ground_energy - 1e-9  # Variational principle
    assert res.billed_shots == 0

    # Pure {XX, YY, ZZ} Bell-frame collapse is an exact 3x circuit reduction
    heis = Hamiltonian.from_pauli_dict({"XX": 0.5, "YY": 0.5, "ZZ": 0.5})
    vqe_heis = VQE(heis, n_qubits=2, use_bell_frame=True)
    res_heis = vqe_heis.run()
    assert res_heis.num_qwc_groups == 3
    assert len(res_heis.bell_frame_groups) == 1
    assert math.isclose(res_heis.circuit_reduction_ratio, 3.0, rel_tol=1e-9)
    assert res_heis.energy_error is not None and res_heis.energy_error < 1e-3


def test_vqe_h2_4q_jordan_wigner_and_bell_frame_reduction() -> None:
    h2_4q = _h2_4q_hamiltonian()
    vqe = VQE(
        h2_4q,
        n_qubits=4,
        ansatz="zz_brickwork",
        n_layers=2,
        optimizer="qng",
        use_bell_frame=True,
        max_iter=160,
        lr=0.15,
        seed=7,
    )
    res = vqe.run()
    assert res.exact_ground_energy is not None
    assert res.energy_error is not None
    assert res.energy_error < 1e-3, f"4Q H2 VQE error too large: {res.energy_error}"
    # Bell-frame strictly reduces circuit count on 4Q H2 (5 QWC -> 4 Bell+QWC)
    assert len(res.bell_frame_groups) < res.num_qwc_groups

    # On 2-pair 4Q spin-coupled Hamiltonian (QWC = 3 -> Bell-frame = 2 -> exact 1.5x reduction!)
    h4_paired = Hamiltonian.from_pauli_dict(
        {
            "XXII": 0.4,
            "YYII": 0.4,
            "ZZII": 0.4,
            "IIXX": 0.4,
            "IIYY": 0.4,
            "IIZZ": 0.4,
            "ZIII": -0.2,
            "IIZI": 0.2,
        }
    )
    res4_bf = VQE(h4_paired, n_qubits=4, ansatz="zz_brickwork", n_layers=2, optimizer="qng", max_iter=100, lr=0.15).run()
    assert res4_bf.num_qwc_groups == 3
    assert len(res4_bf.bell_frame_groups) == 2
    assert math.isclose(res4_bf.circuit_reduction_ratio, 1.5, rel_tol=1e-9)
    assert res4_bf.energy_error is not None and res4_bf.energy_error < 1e-3


def test_vqe_ansatzes_optimizers_and_replay_backend() -> None:
    h2 = _h2_2q_hamiltonian()

    res_uccsd = VQE(h2, 2, ansatz="uccsd_2q", n_layers=1, optimizer="adam", max_iter=200, lr=0.12).run()
    assert res_uccsd.energy_error is not None and res_uccsd.energy_error < 1e-3

    res_qng = VQE(h2, 2, ansatz="hardware_efficient", n_layers=2, optimizer="qng", max_iter=120, lr=0.12).run()
    assert res_qng.energy_error is not None and res_qng.energy_error < 1e-3

    res_spsa = VQE(h2, 2, ansatz="zz_brickwork", n_layers=1, optimizer="spsa", max_iter=180, lr=0.25).run()
    assert res_spsa.energy_error is not None and res_spsa.energy_error < 5e-2

    # Replay backend smoke check (zero live cloud calls, real BellFrameEstimatorV2 shot accounting)
    replay = RecordedReplayBackend(seed=2026)
    res_rep = VQE(
        h2,
        2,
        ansatz="zz_brickwork",
        n_layers=1,
        optimizer="cobyla",
        device=replay,
        use_bell_frame=True,
        max_iter=12,
    ).run()
    assert res_rep.billed_shots > 0
    assert math.isfinite(res_rep.energy)


def test_excited_state_vqd_ground_and_excited_states() -> None:
    h2 = _h2_2q_hamiltonian()
    res = ExcitedStateVQD(h2, n_qubits=2, n_states=2, beta=5.0, n_layers=2).run()

    assert res.exact_energies is not None and res.energy_errors is not None
    assert len(res.energies) == 2
    assert res.energy_errors[0] < 1e-3, f"VQD E0 error: {res.energy_errors[0]}"
    assert res.energy_errors[1] < 2e-2, f"VQD E1 error: {res.energy_errors[1]}"
    assert res.energies[0] < res.energies[1]
    # Verify orthogonality |<psi_0 | psi_1>|^2 ~ 0
    assert res.overlaps[0, 1] < 1e-3
    assert res.overlaps[1, 0] < 1e-3


def test_excited_state_vqd_destructive_bell_overlap() -> None:
    ham = Hamiltonian.from_pauli_dict({"ZI": 0.7, "IZ": -0.4, "XX": 0.5, "ZZ": 0.3})
    res = ExcitedStateVQD(
        ham,
        n_qubits=2,
        n_states=2,
        beta=5.0,
        n_layers=2,
        overlap_method="destructive_bell",
        max_iter=250,
        n_restarts=2,
    ).run()
    assert res.exact_energies is not None and res.energy_errors is not None
    assert res.energy_errors[0] < 2e-2
    assert res.energy_errors[1] < 2e-2
    assert res.overlaps[0, 1] < 2e-2


def test_qaoa_maxcut_4node_and_6node() -> None:
    # 4-node cycle C4: max cut = 4
    adj4 = np.array(
        [
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=np.float64,
    )
    q4 = maxcut_qubo(adj4)
    res4 = QAOA(q4, p_layers=2, max_iter=160, n_restarts=3, seed=7).run()
    assert res4.exact_min_cost is not None
    assert math.isclose(res4.best_cost, -4.0, abs_tol=1e-9)
    assert math.isclose(res4.exact_min_cost, -4.0, abs_tol=1e-9)
    assert res4.approximation_ratio is not None and res4.approximation_ratio >= 0.999

    # 6-node cycle C6 with cross chord: bipartite 3-regular K_{3,3} minus 0 edges -> K_{3,3} has max cut = 9
    adj6 = np.zeros((6, 6), dtype=np.float64)
    for i in (0, 2, 4):
        for j in (1, 3, 5):
            adj6[i, j] = adj6[j, i] = 1.0
    h6 = maxcut_hamiltonian(adj6)
    res6 = QAOA(h6, p_layers=2, max_iter=160, n_restarts=3, seed=11).run()
    assert res6.exact_min_cost is not None
    assert math.isclose(res6.exact_min_cost, -9.0, abs_tol=1e-9)
    assert math.isclose(res6.best_cost, -9.0, abs_tol=1e-9)


def test_rqaoa_maxcut_6node_recursive_elimination() -> None:
    # 6-node prism graph (two triangles connected by 3 rungs -> max cut = 7)
    adj6 = np.array(
        [
            [0, 1, 1, 1, 0, 0],
            [1, 0, 1, 0, 1, 0],
            [1, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 1],
            [0, 0, 1, 1, 1, 0],
        ],
        dtype=np.float64,
    )
    res = RQAOA(adj6, p_layers=1, n_cutoff=4, seed=2026).run()
    assert isinstance(RQAOA(adj6), RecursiveQAOA)
    assert len(res.eliminations) == 2
    assert res.exact_min_cost is not None
    assert math.isclose(res.exact_min_cost, -7.0, abs_tol=1e-9)
    assert math.isclose(res.cost, -7.0, abs_tol=1e-9)
    assert res.cut_value is not None and math.isclose(res.cut_value, 7.0, abs_tol=1e-9)


def test_qite_exact_normalized_and_variational_mclachlan() -> None:
    # 2Q transverse-field Ising Hamiltonian with healthy spectral gap
    tfim = Hamiltonian.from_pauli_dict({"ZZ": -1.0, "XI": -0.7, "IX": -0.7, "ZI": -0.2})

    res_exact = QITE(tfim, n_qubits=2, beta_total=2.0, n_steps=15, step_method="exact_normalized").run()
    assert res_exact.monotonic is True
    assert res_exact.energy_error is not None and res_exact.energy_error < 1e-2

    res_var = QITE(
        tfim,
        n_qubits=2,
        beta_total=2.0,
        n_steps=18,
        step_method="variational_mclachlan",
        ansatz="zz_brickwork",
        n_layers=2,
        seed=2026,
    ).run()
    assert res_var.monotonic is True
    assert res_var.optimal_params is not None
    assert res_var.energy_error is not None and res_var.energy_error < 1e-2


def test_vqls_4x4_and_3x3_high_fidelity() -> None:
    # 4 x 4 non-diagonal SPD system
    A = np.array(
        [
            [2.0, 0.3, -0.2, 0.1],
            [0.3, 1.8, 0.25, -0.15],
            [-0.2, 0.25, 2.2, 0.3],
            [0.1, -0.15, 0.3, 1.7],
        ],
        dtype=np.float64,
    )
    b = np.array([1.0, -0.5, 0.75, 0.25], dtype=np.float64)

    res = VQLS(A, b, n_layers=2, seed=2026).run()
    assert res.fidelity > 0.99, f"VQLS fidelity too low: {res.fidelity}"
    assert res.cost < 1e-3
    assert res.relative_residual < 1e-2

    # Verify exact Pauli LCU decomposition sum_l c_l P_l == A
    from qmemnet.core.observables import pauli_string

    recon_a = sum(c * pauli_string(lbl) for lbl, c in res.lcu_terms.items())
    assert np.allclose(recon_a, A, atol=1e-12)

    # Also verify non-power-of-2 padding (3 x 3 system)
    res3 = VQLS(A[:3, :3], b[:3], n_layers=2, seed=7).run()
    assert res3.fidelity > 0.99
    assert res3.relative_residual < 1e-2


# ---------------------------------------------------------------------------
# 2. Spectral, Signal-Processing, Phase/Amplitude Estimation & Search Tests
# ---------------------------------------------------------------------------


def test_vqsvd_top2_singular_values_4x4() -> None:
    rng = np.random.default_rng(123)
    M = rng.normal(size=(4, 4)) + 0.5j * rng.normal(size=(4, 4))
    res = VariationalQuantumSVD(M, rank=2, n_layers=3, seed=2026).run()
    assert isinstance(VQSVD(M, rank=2), VariationalQuantumSVD)

    assert res.singular_value_error < 2e-2, f"VQSVD singular value error: {res.singular_value_error}"
    assert abs(res.reconstruction_error - res.exact_reconstruction_error) < 2e-2
    # Orthonormality of learned left/right singular vectors
    assert np.allclose(res.left_vectors.conj().T @ res.left_vectors, np.eye(2), atol=1e-10)
    assert np.allclose(res.right_vectors.conj().T @ res.right_vectors, np.eye(2), atol=1e-10)


def test_qsp_unitarity_and_even_odd_polynomial_fitting() -> None:
    qsp = QuantumSignalProcessing()
    assert isinstance(QSP(), QuantumSignalProcessing)

    # Exact unitarity check of U_Phi(x)
    test_phases = np.array([0.3, -0.7, 1.1, -0.4, 0.2])
    for x_val in (-0.9, -0.25, 0.0, 0.6, 1.0):
        u = qsp.unitary(x_val, test_phases)
        assert np.allclose(u.conj().T @ u, np.eye(2), atol=1e-12)

    # Even polynomial fit: f(x) = x^2 (degree 2)
    even_res = qsp.fit_polynomial(lambda x: x * x, degree=2, parity="even")
    assert even_res.max_error < 1e-4, f"QSP even fit error: {even_res.max_error}"

    # Odd polynomial fit: f(x) = 0.8 * sin(1.5 * x) (degree 5)
    odd_res = qsp.fit_polynomial(lambda x: 0.8 * np.sin(1.5 * x), degree=5, parity="odd")
    assert odd_res.max_error < 5e-2, f"QSP odd fit error: {odd_res.max_error}"


def test_qsvt_block_encoding_and_singular_value_transformation() -> None:
    qsvt = QSVT()
    rng = np.random.default_rng(77)
    u_r, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    v_r, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    sigmas = np.array([0.9, 0.7, 0.5, 0.35], dtype=np.float64)
    A = (u_r * sigmas[None, :]) @ v_r.T

    # Verify exact block-encoding unitarity and top-left block
    u_a, alpha = qsvt.block_encode(A)
    assert math.isclose(alpha, 1.0, abs_tol=1e-12)
    assert np.allclose(u_a.conj().T @ u_a, np.eye(8), atol=1e-12)
    assert np.allclose(u_a[:4, :4], A, atol=1e-12)

    # Even transformation: P(sigma) = 0.9 * sigma^2
    res_even = qsvt.transform(A, lambda x: 0.9 * x * x, degree=2, parity="even")
    assert res_even.matrix_error < 1e-4, f"QSVT even matrix error: {res_even.matrix_error}"

    # Odd matrix inversion transformation: P(sigma) = 0.25 / sigma on [0.3, 1.0]
    res_inv = qsvt.transform(
        A,
        lambda x: 0.25 / x,
        degree=9,
        parity="odd",
        domain=(0.3, 1.0),
    )
    assert res_inv.matrix_error < 5e-2, f"QSVT inversion matrix error: {res_inv.matrix_error}"


def test_qpe_exact_and_non_dyadic_eigenphases() -> None:
    # Exact dyadic phase phi = 5/16 on 1-qubit diagonal unitary
    phi_exact = 5.0 / 16.0
    u1 = np.diag([1.0, np.exp(2.0j * math.pi * phi_exact)])
    res1 = QuantumPhaseEstimation(u1, eigenstate="1", n_ancillas=5).run()
    assert isinstance(QPE(u1, "1", 5), QuantumPhaseEstimation)
    assert res1.phase_error is not None and res1.phase_error < 1e-12
    assert res1.peak_probability > 0.999999

    # Non-dyadic phase phi = 1/3 on 2-qubit unitary with Bell eigenstate
    phi_nd = 1.0 / 3.0
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    proj = np.outer(bell, bell.conj())
    u2 = np.eye(4, dtype=np.complex128) + (np.exp(2.0j * math.pi * phi_nd) - 1.0) * proj
    res2 = QPE(u2, eigenstate=bell, n_ancillas=5).run()
    assert res2.true_phase is not None and abs(res2.true_phase - phi_nd) < 1e-12
    assert res2.phase_error is not None and res2.phase_error < 1.0 / (2**4)


def test_iterative_qae_confidence_interval_and_quadratic_scaling() -> None:
    # Scalar amplitude estimation a = 0.30
    res1 = IterativeQAE(0.30, epsilon=0.01, alpha=0.05, confint_method="chernoff", shots_per_round=80, seed=2026).run()
    assert isinstance(IQAE(0.30), QuantumAmplitudeEstimation)
    assert res1.in_confidence_interval is True
    assert res1.epsilon_achieved <= 0.01 + 1e-12
    assert abs(res1.estimate - 0.30) <= 0.01 + 1e-12
    assert res1.num_oracle_queries < res1.classical_mc_queries_equivalent

    # Multi-qubit uniform superposition: 2 marked states out of 8 -> a = 0.25
    res2 = IterativeQAE(
        n_qubits=3,
        marked_states=[2, 6],
        epsilon=0.015,
        alpha=0.05,
        confint_method="beta",
        shots_per_round=60,
        seed=42,
    ).run()
    assert math.isclose(res2.true_amplitude, 0.25, abs_tol=1e-12)
    assert res2.in_confidence_interval is True
    assert abs(res2.estimate - 0.25) <= 0.015 + 1e-12


def test_grover_search_3q_and_4q() -> None:
    res3 = GroverSearch(n_qubits=3, marked_states=["101"], seed=2026).run()
    assert res3.iterations == 2
    assert res3.success_probability > 0.90
    assert res3.most_frequent_bitstring == "101"
    assert res3.most_frequent_state == 5

    res4 = GroverSearch(n_qubits=4, marked_states=[3, 11], seed=2026).run()
    assert res4.iterations == 2
    assert res4.success_probability > 0.90
    assert res4.most_frequent_state in (3, 11)


def test_quantum_walk_continuous_and_discrete_unitarity() -> None:
    # 6-node cycle graph (regular)
    n = 6
    adj_c6 = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        adj_c6[i, (i + 1) % n] = 1.0
        adj_c6[(i + 1) % n, i] = 1.0

    ctqw = QuantumWalk(adj_c6, mode="continuous", time=1.7, gamma=1.0, initial_node=0).run()
    assert abs(ctqw.total_probability - 1.0) < 1e-12
    assert ctqw.evolution_unitary is not None
    assert np.allclose(ctqw.evolution_unitary.conj().T @ ctqw.evolution_unitary, np.eye(n), atol=1e-12)
    assert ctqw.shannon_entropy > 0.5

    # Irregular 5-node graph (star + tail) for discrete coined walk
    adj_irreg = np.array(
        [
            [0, 1, 1, 1, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0],
        ],
        dtype=np.float64,
    )
    dtqw_grover = QuantumWalk(adj_irreg, mode="discrete", time=5, coin="grover", initial_node=0).run()
    assert abs(dtqw_grover.total_probability - 1.0) < 1e-12
    assert dtqw_grover.evolution_unitary is not None
    m_arcs = dtqw_grover.evolution_unitary.shape[0]
    assert np.allclose(
        dtqw_grover.evolution_unitary.conj().T @ dtqw_grover.evolution_unitary,
        np.eye(m_arcs),
        atol=1e-12,
    )

    dtqw_had = QuantumWalk(adj_irreg, mode="discrete", time=4, coin="hadamard", initial_node=3).run()
    assert abs(dtqw_had.total_probability - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 3. Factorization, Shor Order-Finding, Syndrome Decoding & Lattice SVP Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("N", "expected_factors"),
    [
        (15, (3, 5)),
        (21, (3, 7)),
        (35, (5, 7)),
        (77, (7, 11)),
        (143, (11, 13)),
        (221, (13, 17)),
    ],
)
def test_qubo_factorizer_semiprimes_classical(N: int, expected_factors: tuple[int, int]) -> None:
    fac = QUBOFactorizer(seed=2026)
    res = fac.factor(N)
    assert res.verified is True
    assert res.p * res.q == N
    assert res.factors == expected_factors
    assert abs(res.residual_energy) < 1e-9
    assert res.n_qubo_vars <= 512
    assert "exponential" in res.scaling_disclaimer.lower()


def test_qubo_factorizer_recorded_replay_backend_qubo_and_ising() -> None:
    replay = RecordedReplayBackend(seed=2026)
    fac = QUBOFactorizer(seed=2026)

    for N, exp in ((15, (3, 5)), (35, (5, 7)), (143, (11, 13))):
        res_q = fac.factor(N, backend=replay, endpoint="qubo", shots=20, annealing_steps=30)
        assert res_q.verified is True
        assert res_q.factors == exp
        assert res_q.billed_shots > 0
        assert res_q.job_id.startswith("oj_")

    res_i = fac.factor(77, backend=replay, endpoint="ising", shots=20, annealing_steps=30)
    assert res_i.verified is True
    assert res_i.factors == (7, 11)
    assert res_i.billed_shots > 0
    assert res_i.job_id.startswith("oj_")


def test_quantum_order_finder_shor_n15_and_n21() -> None:
    res15 = QuantumOrderFinder(15, a=7).run()
    assert res15.period == 4
    assert res15.factors == (3, 5)
    assert res15.verified_order is True
    assert res15.verified_factors is True

    res21 = QuantumOrderFinder(21, a=2).run()
    assert res21.period == 6
    assert res21.factors == (3, 7)
    assert res21.verified_order is True
    assert res21.verified_factors is True


def test_quantum_syndrome_decoder_hamming74_all_7_syndromes_qubo_and_ising() -> None:
    H = _hamming74_parity_check()
    decoder = QuantumSyndromeDecoder(H, seed=2026)
    replay = RecordedReplayBackend(seed=2026)

    # Test all 7 single-bit errors via QUBO (with replay backend) and Ising
    for bit_pos in range(7):
        true_e = np.zeros(7, dtype=np.int64)
        true_e[bit_pos] = 1
        syndrome = (H @ true_e) % 2

        res_qubo = decoder.decode(syndrome, method="qubo", backend=replay)
        assert res_qubo.syndrome_verified is True
        assert np.array_equal((H @ res_qubo.error_vector) % 2, syndrome)
        assert np.array_equal(res_qubo.error_vector, true_e)
        assert res_qubo.hamming_weight == 1
        assert res_qubo.matches_ml_weight is True
        assert res_qubo.billed_shots > 0

        res_ising = decoder.decode(syndrome, method="ising", backend=replay)
        assert res_ising.syndrome_verified is True
        assert np.array_equal(res_ising.error_vector, true_e)
        assert res_ising.matches_ml_weight is True


def test_quantum_syndrome_decoder_hamming74_all_7_syndromes_qaoa() -> None:
    H = _hamming74_parity_check()
    decoder = QuantumSyndromeDecoder(H, seed=2026)

    for bit_pos in range(7):
        true_e = np.zeros(7, dtype=np.int64)
        true_e[bit_pos] = 1
        syndrome = (H @ true_e) % 2

        res_qaoa = decoder.decode(syndrome, method="qaoa", p_layers=2)
        assert res_qaoa.syndrome_verified is True
        assert np.array_equal((H @ res_qaoa.error_vector) % 2, syndrome)
        assert np.array_equal(res_qaoa.error_vector, true_e)
        assert res_qaoa.hamming_weight == 1
        assert res_qaoa.matches_ml_weight is True


def test_quantum_lattice_svp_and_lll_2d_and_3d_skewed_bases() -> None:
    replay = RecordedReplayBackend(seed=2026)

    # 2D skewed basis: b0 = (10, 1), b1 = (31, 3) -> 3*b0 - b1 = (-1, 0), norm = 1.0!
    B2 = np.array([[10.0, 31.0], [1.0, 3.0]], dtype=np.float64)
    B2_lll, U2 = lll_reduce(B2, delta=0.75, return_transform=True)
    assert math.isclose(abs(np.linalg.det(U2)), 1.0, abs_tol=1e-9)
    assert np.allclose(B2 @ U2, B2_lll, atol=1e-12)

    res2 = QuantumLatticeSVPSolver(B2, bound_bits=2, seed=2026).solve(method="qubo", backend=replay)
    assert not np.all(res2.coefficients == 0)
    assert res2.norm <= res2.lll_norm + 1e-9
    assert math.isclose(res2.norm, 1.0, abs_tol=1e-9)
    assert res2.beats_or_matches_lll is True
    assert res2.billed_shots > 0

    # 3D skewed unimodular-mixed lattice whose true shortest vector has norm sqrt(2)
    B3_short = np.array(
        [
            [1.0, 0.0, 1.0],
            [1.0, 2.0, 0.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    U_mix = np.array(
        [
            [1, 2, 1],
            [0, 1, 2],
            [0, 0, 1],
        ],
        dtype=np.int64,
    )
    B3 = B3_short @ U_mix.astype(np.float64)
    B3_lll, U3 = lll_reduce(B3, delta=0.75, return_transform=True)
    assert math.isclose(abs(np.linalg.det(U3)), 1.0, abs_tol=1e-9)
    assert np.allclose(B3 @ U3, B3_lll, atol=1e-12)

    res3 = QuantumLatticeSVPSolver(B3, bound_bits=2, seed=2026).solve(method="ising", backend=replay)
    assert not np.all(res3.coefficients == 0)
    assert res3.norm <= res3.lll_norm + 1e-9
    assert math.isclose(res3.norm, math.sqrt(2.0), abs_tol=1e-9)
    assert res3.beats_or_matches_lll is True
    assert res3.billed_shots > 0


def test_qubo_to_hamiltonian_exact_diagonal_equivalence() -> None:
    rng = np.random.default_rng(99)
    raw = rng.normal(size=(4, 4))
    Q = 0.5 * (raw + raw.T)
    ham, _ = qubo_to_hamiltonian(Q)
    diag_h = np.real(np.diag(ham.matrix(range(4))))
    for mask in range(16):
        x = np.array([(mask >> (3 - i)) & 1 for i in range(4)], dtype=np.float64)
        exact_q = float(x @ Q @ x)
        assert math.isclose(diag_h[mask], exact_q, abs_tol=1e-12)


def test_qpe_from_hamiltonian_trotterized_evolution() -> None:
    # 2Q Hamiltonian with exact ground eigenstate -> QPE(exp(-i H t)) via Suzuki-Trotter
    ham = Hamiltonian.from_pauli_dict({"ZZ": 0.5, "XX": 0.25, "ZI": 0.3})
    evals, evecs = np.linalg.eigh(ham.matrix(range(2)))
    e0 = float(evals[0])
    psi0 = evecs[:, 0]
    t = 1.0
    expected_phase = (-e0 * t / (2.0 * math.pi)) % 1.0

    qpe_ham = QuantumPhaseEstimation.from_hamiltonian(
        ham,
        psi0,
        time=t,
        n_ancillas=5,
        n_trotter_steps=6,
        order=2,
        n_qubits=2,
    )
    res = qpe_ham.run()
    diff = abs(res.estimated_phase - expected_phase)
    circ_err = min(diff, 1.0 - diff)
    assert circ_err < 1.0 / (2**4)


def test_vqe_shot_budget_guard_enforcement() -> None:
    from qmemnet.backends import StatevectorDevice
    from qmemnet.core.resources import ShotBudgetExceededError, ShotBudgetGuard

    h2 = _h2_2q_hamiltonian()
    guard = ShotBudgetGuard(max_shots=600)
    dev_sh = StatevectorDevice(wires=2, shots=256, seed=2026)
    vqe = VQE(
        h2,
        2,
        ansatz="zz_brickwork",
        n_layers=1,
        optimizer="cobyla",
        device=dev_sh,
        use_bell_frame=True,
        max_iter=20,
        budget_guard=guard,
    )
    with pytest.raises(ShotBudgetExceededError):
        vqe.run()

