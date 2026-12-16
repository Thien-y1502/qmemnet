"""Comprehensive verification suite for QMemNet v3.0 6 Cross-Domain Quantum Application Verticals."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

import qmemnet.apps as apps
from qmemnet.backends.ojanvu_device import OjanvuReplayDevice
from qmemnet.core.resources import ResourceLedger
from qmemnet.hub import BenchmarkHarness, DomainApplication, get_app, list_apps
from qmemnet.ojanvu.backend import RecordedReplayBackend


# ---------------------------------------------------------------------------
# 1. Universal Hub Registration, Preflight Audit & SHA-256 BenchmarkHarness
# ---------------------------------------------------------------------------


EXPECTED_APPS = {
    "cyber_zero_day_detector",
    "cyber_graph_motif_selector",
    "cyber_crypto_benchmark",
    "chemistry_molecular_vqe",
    "chemistry_lattice_protein_folder",
    "physics_quantum_phase_recognizer",
    "physics_quantum_pde_solver",
    "physics_quantum_metrology_probe",
    "opt_maxcut_solver",
    "opt_tsp_solver",
    "opt_graph_coloring_solver",
    "opt_job_shop_scheduler",
    "finance_portfolio_qubo",
    "finance_quantum_option_pricer",
    "finance_quantum_var_estimator",
    "bio_medical_image_qcnn",
    "bio_molecular_graph_classifier",
    "nlp_quantum_lora_finetuner",
}


def test_all_18_domain_apps_auto_registered_in_hub() -> None:
    registered = set(list_apps())
    assert EXPECTED_APPS.issubset(registered)
    for name in sorted(EXPECTED_APPS):
        cls = get_app(name)
        assert issubclass(cls, DomainApplication)
        inst = cls()
        ledger = inst.resources()
        assert isinstance(ledger, ResourceLedger)
        assert ledger.input_qubits >= 1


def test_benchmark_harness_sha256_integrity_across_domains() -> None:
    harness = BenchmarkHarness(seed=2026)
    domain_apps = [
        apps.QuantumGraphMotifSelector(random_state=7),
        apps.LatticeProteinFolderQUBO("HPPH", seed=7),
        apps.QuantumMetrologyProbe(n_qubits=4),
        apps.MaxCutSolver(seed=7),
        apps.PortfolioQUBOSolver(seed=7),
        apps.QuantumLoRAFineTuner(epochs=40, random_state=7),
    ]
    for app in domain_apps:
        report = harness.run(app)
        assert report["schema_version"] == "qmemnet.benchmark.v3.0"
        assert BenchmarkHarness.verify_report_integrity(report) is True
        assert len(report["integrity"]["report_sha256"]) == 64
        assert len(report["integrity"]["output_sha256"]) == 64

        # Verify strict JSON roundtrip (no NaN/Inf)
        raw_json = BenchmarkHarness.to_json(report)
        parsed = json.loads(raw_json)
        assert parsed["application"]["app_name"] == app.app_name

        # Tampering with any metric must fail SHA-256 verification
        tampered = dict(report)
        tampered["seed"] = 99999
        assert BenchmarkHarness.verify_report_integrity(tampered) is False


def test_preflight_audit_zero_shot_spend() -> None:
    circuit_apps = [
        apps.QuantumZeroDayDetector(n_qubits=3, latent_qubits=1, n_layers=1, encoder_mode="angle_phase"),
        apps.MolecularVQESolver("H2", bond_length=0.735),
        apps.QuantumPhaseRecognizer(model="cluster_ising", n_qubits=4),
        apps.MedicalImageQCNN(mode="native_qcnn"),
    ]
    for app in circuit_apps:
        audit = app.preflight_audit()
        assert "verdict" in audit
        assert "num_wires" in audit and audit["num_wires"] >= 3
        assert "effective_cuts" in audit and audit["effective_cuts"] >= 0
        assert "estimated_shots_per_run" in audit and audit["estimated_shots_per_run"] > 0
        assert "predicted_planck2_mode" in audit


# ---------------------------------------------------------------------------
# 2. Cybersecurity Vertical (qmemnet.apps.cyber)
# ---------------------------------------------------------------------------


def test_cyber_entropy_spectral_encoder_modes() -> None:
    rng = np.random.default_rng(11)
    benign_win = np.exp(-np.linspace(-2.0, 2.0, 16) ** 2)
    anom_win = rng.uniform(0.2, 1.5, size=16)

    for mode in ("qft_spectral", "angle_phase"):
        enc = apps.QuantumEntropySpectralEncoder(n_qubits=4, mode=mode)
        st_b = enc.encode_sample(benign_win)
        st_a = enc.encode_sample(anom_win)
        assert math.isclose(float(np.linalg.norm(st_b.statevector())), 1.0, abs_tol=1e-12)
        assert math.isclose(st_b.purity(), 1.0, abs_tol=1e-12)
        assert st_b.fidelity(st_a) < 0.99

        # Raw bytes support & StatePrepSpec export
        spec = enc.encode_sample(b"GET /index.html HTTP/1.1\r\n", return_prep_spec=True)
        assert spec.num_qubits == 4
        assert len(spec.gates) > 0


def test_cyber_zero_day_detector_benign_only_and_classical_comparison() -> None:
    det = apps.QuantumZeroDayDetector(
        n_qubits=4,
        latent_qubits=2,
        n_layers=2,
        encoder_mode="qft_spectral",
        train_steps=45,
        random_state=0,
    )
    run_out = det.run()
    assert run_out["classical_linear_params"] == 0
    assert run_out["malware_labels_used_in_training"] == 0
    assert run_out["roc_auc"] >= 0.85
    assert run_out["pr_auc"] >= 0.85
    assert run_out["mean_anomaly_score"] > run_out["mean_benign_anomaly_score"]

    cmp = det.benchmark_vs_classical()
    assert cmp["quantum_zero_day"]["roc_auc"] >= 0.85
    assert "roc_auc" in cmp["isolation_forest"] and "pr_auc" in cmp["isolation_forest"]
    assert "roc_auc" in cmp["one_class_svm"] and "pr_auc" in cmp["one_class_svm"]
    assert cmp["dequantized_classical_surrogate"]["max_abs_score_diff"] < 1e-10
    assert cmp["dequantized_classical_surrogate"]["verdict"] == "MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE"


def test_cyber_zero_day_detector_ojanvu_replay_trash_probs() -> None:
    # 3Q, 1 latent, 1 layer, angle_phase -> 3 ZZ cuts <= Planck 2 k<=5 ceiling!
    replay_dev = OjanvuReplayDevice(wires=3, shots=128, seed=2026)
    det = apps.QuantumZeroDayDetector(
        n_qubits=3,
        latent_qubits=1,
        n_layers=1,
        encoder_mode="angle_phase",
        train_steps=30,
        random_state=3,
    )
    rng = np.random.default_rng(3)
    x_benign = 0.2 + 0.03 * rng.normal(size=(12, 8))
    x_test = np.vstack([0.2 + 0.03 * rng.normal(size=(3, 8)), rng.uniform(0.6, 1.8, size=(3, 8))])
    det.fit(x_benign)
    scores_replay = det.score_samples(x_test, device=replay_dev)
    assert scores_replay.shape == (6,)
    assert np.all((scores_replay >= 0.0) & (scores_replay <= 1.0))
    assert len(replay_dev.receipts) == 6
    assert all(r["non_clifford_cuts"] <= 5 for r in replay_dev.receipts)


def test_cyber_graph_motif_selector_implanted_cluster_and_replay() -> None:
    # Build 10-node graph with clear implanted dense malicious clique {5, 6, 7}
    rng = np.random.default_rng(21)
    n = 10
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.2:
                adj[i, j] = adj[j, i] = 0.1
    risks = np.full(n, 0.1, dtype=np.float64)
    implanted = [5, 6, 7]
    for u in implanted:
        risks[u] = 0.95
        for v in implanted:
            if u != v:
                adj[u, v] = 1.0

    sel = apps.QuantumGraphMotifSelector(backend=RecordedReplayBackend(seed=21), random_state=21)
    cmp = sel.benchmark_vs_classical(adj, risks, k_select=3)
    assert cmp["qubo_selector"]["selected_nodes"] == implanted
    assert cmp["qubo_selector"]["solver_mode"] == "OJANVU_OPTICAL_QUBO"
    assert cmp["qubo_selector"]["objective_score"] > cmp["classical_random_mean"]["objective_score"]
    assert cmp["matches_or_beats_greedy"] is True


def test_cyber_crypto_benchmark_factor_syndrome_svp() -> None:
    bench = apps.CyberCryptoBenchmark(factor_target=35, random_state=2026)
    cmp = bench.benchmark_vs_classical()
    q = cmp["quantum_results"]
    assert q["factorization"]["verified"] is True
    assert sorted(q["factorization"]["factors"]) == [5, 7]
    assert q["syndrome_decoding"]["syndrome_verified"] is True
    assert q["syndrome_decoding"]["matches_ml_weight"] is True
    assert q["lattice_svp"]["beats_or_matches_lll"] is True
    assert "Honest" in cmp["scaling_disclosure"]


# ---------------------------------------------------------------------------
# 3. Quantum Chemistry Vertical (qmemnet.apps.chemistry)
# ---------------------------------------------------------------------------


def test_chemistry_jw_and_bk_mappers_match_fock_eigenvalues() -> None:
    rng = np.random.default_rng(77)
    m = 4
    # Random Hermitian 1-body and 2-body fermionic integrals
    a1 = rng.normal(size=(m, m))
    h1 = 0.5 * (a1 + a1.T)
    h2 = np.zeros((m, m, m, m), dtype=np.float64)
    # Build symmetric real physicist-style 2-body tensor h2[p,q,r,s] == h2[s,r,q,p]
    for p in range(m):
        for q in range(m):
            for r in range(m):
                for s in range(m):
                    if p != q and r != s:
                        val = rng.normal() * 0.2
                        h2[p, q, r, s] += val
                        h2[s, r, q, p] += val

    fock_mat = apps.fock_space_hamiltonian_matrix(h1, h2, constant=0.35, two_body_factor=0.5)
    assert np.allclose(fock_mat, fock_mat.conj().T, atol=1e-12)
    e_fock = np.linalg.eigvalsh(fock_mat)

    jw_ham = apps.JordanWignerMapper().map(h1, h2, constant=0.35, two_body_factor=0.5)
    bk_ham = apps.BravyiKitaevMapper().map(h1, h2, constant=0.35, two_body_factor=0.5)
    m_jw = jw_ham.matrix(range(m))
    m_bk = bk_ham.matrix(range(m))
    assert np.allclose(m_jw, m_jw.conj().T, atol=1e-12)
    assert np.allclose(m_bk, m_bk.conj().T, atol=1e-12)
    assert np.max(np.abs(np.linalg.eigvalsh(m_jw) - e_fock)) < 1e-12
    assert np.max(np.abs(np.linalg.eigvalsh(m_bk) - e_fock)) < 1e-12


def test_chemistry_molecular_hamiltonian_catalog() -> None:
    for mol in ("H2", "LiH", "BeH2", "H2O"):
        jw = apps.molecular_hamiltonian(mol, mapping="jordan_wigner")
        bk = apps.molecular_hamiltonian(mol, mapping="bravyi_kitaev")
        for key in ("hamiltonian", "n_qubits", "nuclear_repulsion", "fci_energy", "hf_energy", "bond_length", "molecule"):
            assert key in jw
        assert jw["n_qubits"] == 4
        assert jw["fci_energy"] < jw["hf_energy"]
        assert abs(jw["fci_energy"] - bk["fci_energy"]) < 1e-12
        e_jw = np.linalg.eigvalsh(jw["hamiltonian"].matrix(range(4)))
        e_bk = np.linalg.eigvalsh(bk["hamiltonian"].matrix(range(4)))
        assert np.max(np.abs(e_jw - e_bk)) < 1e-12

    h2_eq = apps.molecular_hamiltonian("H2", bond_length=0.735)
    assert math.isclose(h2_eq["fci_energy"], -1.1373, abs_tol=2e-3)


def test_chemistry_molecular_vqe_chemical_accuracy_and_dissociation_curve() -> None:
    solver = apps.MolecularVQESolver("H2", bond_length=0.735, use_bell_frame=True)
    cmp = solver.benchmark_vs_classical()
    assert cmp["within_chemical_accuracy"] is True
    assert cmp["abs_error_vs_fci_ha"] < 1.6e-3
    assert cmp["beats_hartree_fock"] is True
    assert cmp["num_bell_frame_groups"] <= cmp["num_qwc_groups"]

    curve = solver.dissociation_curve([0.5, 0.735, 1.2, 2.0])
    assert curve["all_within_chemical_accuracy"] is True
    assert math.isclose(curve["equilibrium_bond_length"], 0.735, abs_tol=1e-9)
    assert curve["equilibrium_vqe_energy"] < curve["vqe_energies"][0]
    assert curve["equilibrium_vqe_energy"] < curve["vqe_energies"][-1]


def test_chemistry_molecular_vqe_excited_state_vqd() -> None:
    solver = apps.MolecularVQESolver(
        "H2",
        bond_length=0.735,
        compute_excited_states=True,
        n_excited_states=2,
        max_iter=150,
    )
    out = solver.run()
    assert out["within_chemical_accuracy"] is True
    assert out["excited_states"] is not None
    es = out["excited_states"]["energies"]
    assert len(es) == 2
    assert es[1] > es[0] + 0.1
    assert out["excited_states"]["vertical_excitation_gap"] > 0.1


def test_chemistry_lattice_protein_folder_qubo_exact_and_replay() -> None:
    # 4-residue "HPPH" has optimal U-turn contact (0, 3) -> E = -1
    f4 = apps.LatticeProteinFolderQUBO("HPPH", backend=RecordedReplayBackend(seed=5), seed=5)
    c4 = f4.benchmark_vs_classical()
    assert c4["qubo_result"]["is_valid_fold"] is True
    assert c4["qubo_result"]["self_avoiding"] is True
    assert c4["qubo_result"]["hp_energy"] == -1
    assert c4["matches_exact_optimum"] is True

    # 6-residue "HPHPPH" has optimal 2 H-H contacts -> E = -2
    f6 = apps.LatticeProteinFolderQUBO("HPHPPH", seed=7)
    c6 = f6.benchmark_vs_classical()
    assert c6["qubo_result"]["is_valid_fold"] is True
    assert c6["qubo_result"]["hp_energy"] == c6["exact_enumeration"]["optimal_hp_energy"] == -2
    assert c6["matches_exact_optimum"] is True


# ---------------------------------------------------------------------------
# 4. Condensed-Matter Physics, PDEs & Metrology Vertical (qmemnet.apps.physics)
# ---------------------------------------------------------------------------


def test_physics_spin_chain_hamiltonians_and_ground_states() -> None:
    for model in ("tfim", "xxz", "cluster_ising"):
        ham = apps.spin_chain_hamiltonian(model, n_qubits=4, h_field=0.5)
        e0, psi0 = ham.exact_ground_state()
        h_mat = ham.matrix(range(4))
        assert np.allclose(h_mat, h_mat.conj().T, atol=1e-12)
        assert math.isclose(float(np.linalg.norm(psi0)), 1.0, abs_tol=1e-12)
        resid = float(np.linalg.norm(h_mat @ psi0 - e0 * psi0))
        assert resid < 1e-12

    # Exact Cluster-Ising stabilizer ground energy at h = 0 is -N
    h_spt = apps.spin_chain_hamiltonian("cluster_ising", n_qubits=4, h_field=0.0)
    e0_spt, _ = h_spt.exact_ground_state()
    assert math.isclose(e0_spt, -4.0, abs_tol=1e-12)


def test_physics_quantum_phase_recognizer_beats_ablation() -> None:
    qpr = apps.QuantumPhaseRecognizer(
        model="cluster_ising",
        n_qubits=4,
        train_steps=80,
        seed=2026,
    )
    cmp = qpr.benchmark_vs_classical()
    assert cmp["classical_linear_params"] == 0
    assert cmp["native_qcnn_accuracy"] >= 0.90
    assert cmp["beats_measure_and_reencode"] is True
    assert cmp["coherence_advantage_over_ablation"] > 0.0
    assert "classical_local_z_magnetization_accuracy" in cmp
    assert "dequantized_surrogate_accuracy" in cmp


def test_physics_quantum_pde_solver_helmholtz_1d() -> None:
    solver = apps.QuantumPDESolver(pde="helmholtz_1d", n_qubits=4, n_layers=2, epochs=120, seed=2026)
    cmp = solver.benchmark_vs_classical()
    assert cmp["quantum_bilinear_pinn"]["relative_l2_error"] < 0.05
    assert cmp["classical_finite_difference"]["relative_l2_error"] < 0.05
    assert cmp["classical_mlp_pinn"]["relative_l2_error"] < 0.10


def test_physics_quantum_pde_solver_heat_and_burgers() -> None:
    for pde_name in ("heat_1d", "burgers_1d"):
        solver = apps.QuantumPDESolver(pde=pde_name, n_qubits=4, n_layers=1, n_colloc=25, epochs=80, seed=2026)
        out = solver.run()
        assert math.isfinite(out["relative_l2_error"])
        assert out["relative_l2_error"] < 0.15


def test_physics_quantum_metrology_probe_heisenberg_sql_and_noise() -> None:
    for n in (3, 4, 5):
        probe = apps.QuantumMetrologyProbe(n_qubits=n, noise_levels=(0.0, 0.1, 0.3, 0.6))
        out = probe.run()
        # Exact Heisenberg F_Q(GHZ) = N^2 vs SQL F_Q(prod) = N at p = 0
        assert math.isclose(out["noiseless_qfi_ghz"], float(n * n), abs_tol=1e-11)
        assert math.isclose(out["noiseless_qfi_sql"], float(n), abs_tol=1e-11)
        assert math.isclose(out["qcrb_ghz"][0], 1.0 / float(n), abs_tol=1e-11)
        assert math.isclose(out["qcrb_product_sql"][0], 1.0 / math.sqrt(float(n)), abs_tol=1e-11)
        # Strict noisy degradation
        assert out["qfi_ghz"][1] < out["qfi_ghz"][0]
        assert out["qfi_ghz"][2] < out["qfi_ghz"][1]
        # Exact crossover p* where Heisenberg advantage vanishes
        p_star = out["heisenberg_crossover_noise_p"]
        assert 0.0 < p_star < 1.0
        fg_lo, fp_lo = probe.noisy_probe_qfi(p_star * 0.5)
        fg_hi, fp_hi = probe.noisy_probe_qfi(min(0.95, p_star + 0.15))
        assert fg_lo > fp_lo
        assert fg_hi < fp_hi


# ---------------------------------------------------------------------------
# 5. Combinatorial Optimization Vertical (qmemnet.apps.optimization)
# ---------------------------------------------------------------------------


def test_opt_maxcut_6node_qaoa_rqaoa_and_20node_qubo() -> None:
    # 6-node graph across QUBO, QAOA, and RQAOA
    rng = np.random.default_rng(101)
    adj6 = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        adj6[i, (i + 1) % 6] = adj6[(i + 1) % 6, i] = 1.0
    adj6[0, 3] = adj6[3, 0] = 1.5
    adj6[1, 4] = adj6[4, 1] = 1.2

    cmp_qubo = apps.MaxCutSolver(solver="qubo", seed=101).benchmark_vs_classical(adj6)
    assert cmp_qubo["approximation_ratio_vs_exact"] >= 0.999

    cmp_qaoa = apps.MaxCutSolver(solver="qaoa", p_layers=2, seed=101).benchmark_vs_classical(adj6)
    assert cmp_qaoa["solver_mode"] == "QAOA"
    assert cmp_qaoa["approximation_ratio_vs_exact"] >= 0.85

    cmp_rqaoa = apps.MaxCutSolver(solver="rqaoa", n_cutoff=4, seed=101).benchmark_vs_classical(adj6)
    assert cmp_rqaoa["solver_mode"] == "RQAOA"
    assert cmp_rqaoa["approximation_ratio_vs_exact"] >= 0.85

    # 20-node weighted graph via RecordedReplayBackend /v1/solve/qubo
    adj20 = np.zeros((20, 20), dtype=np.float64)
    for i in range(20):
        for j in range(i + 1, 20):
            if rng.random() < 0.35:
                w = round(float(rng.uniform(0.5, 2.0)), 2)
                adj20[i, j] = adj20[j, i] = w
    mc20 = apps.MaxCutSolver(backend=RecordedReplayBackend(seed=101), seed=101).benchmark_vs_classical(adj20)
    assert mc20["n_nodes"] == 20
    assert mc20["solver_mode"] == "OJANVU_OPTICAL_QUBO"
    assert mc20["ratio_vs_best_heuristic"] >= 0.95


def test_opt_tsp_4city_exact_optimal_tour() -> None:
    dist = np.array(
        [
            [0.0, 1.0, 2.2, 1.3],
            [1.0, 0.0, 1.1, 2.4],
            [2.2, 1.1, 0.0, 1.0],
            [1.3, 2.4, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    tsp = apps.TSPSolver(seed=2026)
    q_mat, _ = tsp.build_qubo(dist)
    assert q_mat.shape == (16, 16)
    cmp = tsp.benchmark_vs_classical(dist)
    assert cmp["qubo_tsp"]["tour_valid"] is True
    assert cmp["matches_exact_optimum"] is True
    assert math.isclose(cmp["qubo_tsp"]["tour_length"], cmp["exact_held_karp"]["tour_length"], abs_tol=1e-9)


def test_opt_graph_coloring_4node_3coloring_zero_conflicts() -> None:
    adj = np.array(
        [
            [0, 1, 1, 1],
            [1, 0, 1, 0],
            [1, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=np.float64,
    )
    gc = apps.GraphColoringSolver(seed=2026)
    cmp = gc.benchmark_vs_classical(adj, num_colors=3)
    assert cmp["qubo_coloring"]["n_qubo_vars"] == 12
    assert cmp["qubo_coloring"]["valid_onehot"] is True
    assert cmp["qubo_coloring"]["num_conflicts"] == 0
    assert cmp["qubo_coloring"]["is_valid_coloring"] is True
    assert cmp["matches_or_beats_welsh_powell"] is True


def test_opt_job_shop_scheduler_zero_overlaps_and_precedence() -> None:
    jobs = [
        [(0, 2), (1, 1)],
        [(1, 2), (0, 1)],
    ]
    js = apps.JobShopScheduler(seed=2026)
    cmp = js.benchmark_vs_classical(jobs)
    q_sched = cmp["qubo_schedule"]
    assert q_sched["is_valid_schedule"] is True
    assert q_sched["num_overlaps"] == 0
    assert q_sched["precedence_violations"] == 0
    assert cmp["matches_or_beats_list_makespan"] is True


def test_opt_solvers_with_replay_ising_and_qubo() -> None:
    replay = RecordedReplayBackend(seed=19)
    tsp_out = apps.TSPSolver(solver="ising", backend=replay, seed=19).run()
    assert tsp_out["tour_valid"] is True
    assert tsp_out["solver_mode"] == "OJANVU_OPTICAL_ISING"

    gc_out = apps.GraphColoringSolver(solver="qubo", backend=replay, seed=19).run()
    assert gc_out["is_valid_coloring"] is True
    assert gc_out["solver_mode"] == "OJANVU_OPTICAL_QUBO"

    js_out = apps.JobShopScheduler(solver="qubo", backend=replay, seed=19).run()
    assert js_out["is_valid_schedule"] is True
    assert js_out["solver_mode"] == "OJANVU_OPTICAL_QUBO"


# ---------------------------------------------------------------------------
# 6. Quantitative Finance & Risk Vertical (qmemnet.apps.finance)
# ---------------------------------------------------------------------------


def test_finance_portfolio_qubo_cardinality_and_replay() -> None:
    replay = RecordedReplayBackend(seed=2026)
    for mode in ("qubo", "ising"):
        pf = apps.PortfolioQUBOSolver(solver=mode, backend=replay, seed=2026)
        cmp = pf.benchmark_vs_classical()
        q_res = cmp["quantum_qubo_portfolio"]
        assert q_res["cardinality_satisfied"] is True
        assert q_res["num_selected"] == q_res["budget"]
        assert cmp["matches_exact_optimum"] is True
        assert math.isclose(
            q_res["sharpe_ratio"],
            cmp["exact_enumeration_portfolio"]["sharpe_ratio"],
            abs_tol=1e-6,
        )


def test_finance_quantum_option_pricer_call_and_put_vs_black_scholes() -> None:
    pricer_call = apps.QuantumOptionPricer(
        spot=100.0,
        strike=100.0,
        rate=0.05,
        volatility=0.20,
        maturity=1.0,
        option_type="call",
        n_price_qubits=5,
        epsilon=0.015,
        seed=2026,
    )
    cmp_c = pricer_call.benchmark_vs_classical()
    assert cmp_c["iqae_result"]["abs_error_vs_black_scholes"] < 0.75
    assert cmp_c["iqae_result"]["in_confidence_interval_discretized"] is True
    assert cmp_c["iqae_result"]["iqae_oracle_queries"] > 0
    assert cmp_c["classical_monte_carlo"]["n_samples"] > 0

    pricer_put = apps.QuantumOptionPricer(
        spot=100.0,
        strike=100.0,
        rate=0.05,
        volatility=0.20,
        maturity=1.0,
        option_type="put",
        n_price_qubits=5,
        epsilon=0.015,
        seed=2026,
    )
    out_p = pricer_put.run()
    assert out_p["abs_error_vs_black_scholes"] < 0.75
    # Verify exact Black-Scholes put-call parity: C - P == S - K * exp(-rT)
    bs_diff = cmp_c["black_scholes_exact"] - out_p["black_scholes_exact_price"]
    parity_rhs = 100.0 - 100.0 * math.exp(-0.05)
    assert math.isclose(bs_diff, parity_rhs, abs_tol=1e-10)


def test_finance_quantum_var_and_cvar_95() -> None:
    est = apps.QuantumVaREstimator(confidence_level=0.95, n_qubits=5, epsilon=0.012, seed=2026)
    cmp = est.benchmark_vs_classical()
    q = cmp["quantum_iqae_risk"]
    assert q["cvar_ge_var"] is True
    assert q["quantum_cvar"] >= q["quantum_var"]
    assert q["var_abs_error"] < 0.5
    assert q["cvar_abs_error"] < 0.6
    assert abs(q["var_bin_index"] - q["exact_bin_index"]) <= 1


def test_finance_quantum_var_with_born_machine() -> None:
    est = apps.QuantumVaREstimator(
        confidence_level=0.90,
        n_qubits=3,
        epsilon=0.02,
        use_born_machine=True,
        seed=2026,
    )
    out = est.run()
    assert out["born_machine_summary"] is not None
    assert out["born_machine_summary"]["born_quantum_params"] > 0
    assert out["cvar_ge_var"] is True
    assert out["quantum_cvar"] >= out["quantum_var"]


# ---------------------------------------------------------------------------
# 7. Medical Vision, Molecular Graphs & Foundation-Model Q-LoRA (bio_vision_nlp)
# ---------------------------------------------------------------------------


def test_bio_medical_image_qcnn_native_and_8x8_patch() -> None:
    # 4x4 pure NativeQCNN (0 nn.Linear)
    app4 = apps.MedicalImageQCNN(mode="native_qcnn", patch_size=4, train_steps=45, random_state=2026)
    cmp4 = app4.benchmark_vs_classical()
    assert cmp4["classical_linear_params"] == 0
    assert cmp4["quantum_qcnn_accuracy"] >= 0.85
    assert "classical_logistic_regression_accuracy" in cmp4
    assert "classical_mlp_accuracy" in cmp4
    assert "dequantized_surrogate_accuracy" in cmp4

    # 8x8 patch downsampled into 4-qubit NativeQCNN
    app8 = apps.MedicalImageQCNN(mode="native_qcnn", patch_size=8, train_steps=40, random_state=2026)
    out8 = app8.run()
    assert out8["patch_size"] == 8
    assert out8["test_accuracy"] >= 0.85


def test_bio_medical_image_qcnn_hybrid_conv2d_optical() -> None:
    replay = RecordedReplayBackend(seed=2026)
    app_hyb = apps.MedicalImageQCNN(
        mode="hybrid_conv2d",
        patch_size=4,
        out_channels=4,
        optical_backend=replay,
        epochs=18,
        random_state=2026,
    )
    out = app_hyb.run()
    assert out["mode"] == "hybrid_conv2d"
    assert out["test_accuracy"] >= 0.80
    assert out["billed_shots"] > 0


def test_bio_molecular_graph_classifier_qwalk_qgnn() -> None:
    clf = apps.MolecularGraphClassifier(epochs=35, random_state=2026)
    cmp = clf.benchmark_vs_classical()
    assert cmp["quantum_walk_qgnn_accuracy"] >= 0.80
    assert cmp["classical_spectral_rf_accuracy"] >= 0.80


def test_nlp_quantum_lora_finetuner_frozen_base_and_classical_lora() -> None:
    torch.manual_seed(2026)
    base = nn.Linear(64, 64)
    ft = apps.QuantumLoRAFineTuner(
        base_linear=base,
        rank_qubits=2,
        alpha=2.0,
        n_layers=1,
        epochs=110,
        lr=0.015,
        random_state=2026,
    )
    cmp = ft.benchmark_vs_classical()
    q_info = cmp["quantum_lora"]
    c_info = cmp["classical_lora"]

    assert q_info["base_weights_frozen"] is True
    assert q_info["trainable_param_ratio"] < 0.10
    assert cmp["qlora_improves_over_base"] is True
    assert q_info["test_mse"] < cmp["frozen_base_test_mse"]
    assert c_info["rank"] == 2
    assert c_info["trainable_params"] == 64 * 2 + 2 * 64
