"""Comprehensive numerical & scientific test suite for QMemNet v2.0 kernels, qinfo, viz, AI models & controls."""

from __future__ import annotations

import math
from pathlib import Path

import pymupdf  # PyMuPDF for pure-vector PDF verification (imgs == 0)
import matplotlib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qmemnet.ai import (
    QBoostClassifier,
    QuantumClassifier,
    QuantumKernelSVM,
    QuantumRegressor,
    QuantumSequenceModel,
)
from qmemnet.ai.qboost import _qubo_to_ising
from qmemnet.backends import device
from qmemnet.controls import (
    ClassicalRecordProductControl,
    ClassicalShadowControl,
    CubicDegreeAuditResult,
    CubicDegreeNegativeControl,
    DequantizedClassicalSurrogate,
    EntanglementBreakingControl,
)
from qmemnet.core.resources import ResourceLedger
from qmemnet.core.state import bloch_qubit, maximally_mixed, partial_trace
from qmemnet.kernels import (
    FidelityKernel,
    ProjectedQuantumKernel,
    StabilizerKernel,
    kernel_target_alignment,
    project_psd_gram,
)
from qmemnet.measurements import expval
from qmemnet.ojanvu.backend import RecordedReplayBackend
from qmemnet.ops import CNOT, Hadamard, IsingZZ, PauliZ, RY, RZ
from qmemnet.qinfo import (
    barren_plateau_variance,
    expressibility_kl,
    meyer_wallach_entanglement,
    purity,
    state_fidelity,
    trace_distance,
    von_neumann_entropy,
)
from qmemnet.qnode import CircuitTape, qnode
from qmemnet.viz import draw, draw_mpl, specs


# ---------------------------------------------------------------------------
# 1. Quantum Kernels Tests
# ---------------------------------------------------------------------------


def test_project_psd_gram_enforces_psd_and_symmetry() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(8, 4))
    K_true = base @ base.T
    # Corrupt with non-symmetric finite-shot noise inducing negative eigenvalues
    K_noisy = K_true + rng.normal(0.0, 0.4, size=(8, 8))
    K_noisy = 0.5 * (K_noisy + K_noisy.T) - 0.5 * np.eye(8)
    assert float(np.linalg.eigvalsh(K_noisy).min()) < 0.0

    K_psd = project_psd_gram(K_noisy, eps=1e-9)
    assert np.allclose(K_psd, K_psd.T, atol=1e-14)
    min_eig = float(np.linalg.eigvalsh(K_psd).min())
    assert min_eig >= 1e-9 - 1e-12

    # Idempotence on already-PSD matrix
    K_idemp = project_psd_gram(K_psd, eps=1e-9)
    assert np.allclose(K_idemp, K_psd, atol=1e-12)


def test_fidelity_kernel_exact_and_bell_overlap_replay() -> None:
    rng = np.random.default_rng(11)
    X = rng.uniform(-1.0, 1.0, size=(5, 2))

    fk_exact = FidelityKernel(n_qubits=2, shots=None, use_bell_overlap=True)
    K_exact = fk_exact(X)
    assert K_exact.shape == (5, 5)
    assert np.allclose(K_exact, K_exact.T, atol=1e-12)
    assert np.allclose(np.diag(K_exact), 1.0, atol=1e-12)
    assert float(np.linalg.eigvalsh(K_exact).min()) >= -1e-12

    # Verify exact match with compute-uncompute analytic evaluation on same feature map
    def simple_map(x: np.ndarray, wires: tuple[int, ...]) -> None:
        RY(float(x[0]), wires[0])
        RY(float(x[1]), wires[1])
        IsingZZ(float(x[0] * x[1]), [wires[0], wires[1]])

    fk_sv = FidelityKernel(feature_map=simple_map, n_qubits=2, shots=None)
    K_sv = fk_sv(X[:3])

    # Manual statevector overlap check (< 1e-12)
    sv_dev = device("default.statevector", wires=2)
    states = []
    for row in X[:3]:
        t = CircuitTape(num_wires=2)
        with t:
            simple_map(row, (0, 1))
        sv, _ = sv_dev.statevector_and_tape(t)
        states.append(sv)
    for i in range(3):
        for j in range(3):
            expected = float(abs(np.vdot(states[i], states[j])) ** 2)
            assert abs(K_sv[i, j] - expected) < 1e-12

    # Offline Planck 2 replay via 1-cut-per-pair Destructive-Bell overlap (4 wires, 4 cuts <= 5!)
    replay_dev = device("ojanvu.replay", wires=4, shots=1024, seed=42)
    fk_hw = FidelityKernel(
        feature_map=simple_map,
        n_qubits=2,
        device=replay_dev,
        shots=1024,
        use_bell_overlap=True,
    )
    K_hw = fk_hw(X[:3])
    assert K_hw.shape == (3, 3)
    assert fk_hw.last_execution_mode != "NATIVE_BLOCH_FALLBACK"
    assert np.allclose(K_hw, K_sv, atol=0.12)


def test_projected_quantum_kernel_matches_exact_rdm_formula() -> None:
    rng = np.random.default_rng(13)
    X = rng.uniform(-1.0, 1.0, size=(6, 4))
    pqk = ProjectedQuantumKernel(n_qubits=4, gamma=0.8, n_layers=1, seed=3)
    K = pqk(X)
    assert K.shape == (6, 6)
    assert np.allclose(K, K.T, atol=1e-12)
    assert np.allclose(np.diag(K), 1.0, atol=1e-12)
    assert float(np.linalg.eigvalsh(K).min()) >= -1e-12

    # Verify exact Huang et al. (2021) formula K(x, x') = exp(-gamma * sum_k ||rho_k(x) - rho_k(x')||_F^2)
    rdms_0 = pqk.reduced_density_matrices(X[0])
    rdms_1 = pqk.reduced_density_matrices(X[1])
    assert len(rdms_0) == 4
    frob_sum = sum(float(np.sum(np.abs(r0 - r1) ** 2)) for r0, r1 in zip(rdms_0, rdms_1))
    expected_k01 = math.exp(-0.8 * frob_sum)
    assert abs(K[0, 1] - expected_k01) < 1e-12

    # Verify replay hardware execution path
    replay_dev = device("ojanvu.replay", wires=4, shots=512, seed=19)
    pqk_hw = ProjectedQuantumKernel(n_qubits=4, gamma=0.8, n_layers=1, device=replay_dev, seed=3)
    K_hw = pqk_hw(X[:3])
    assert K_hw.shape == (3, 3)
    assert np.allclose(K_hw, K[:3, :3], atol=0.20)


def test_stabilizer_kernel_32q_clifford_and_zero_cuts() -> None:
    rng = np.random.default_rng(29)
    X = rng.normal(size=(8, 10))
    cliff_dev = device("default.clifford", wires=32)
    sk = StabilizerKernel(n_qubits=32, depth=2, gamma=0.5, seed=0, device=cliff_dev)
    sk.fit(X)
    K = sk(X)

    assert K.shape == (8, 8)
    assert np.allclose(K, K.T, atol=1e-12)
    assert np.allclose(np.diag(K), 1.0, atol=1e-12)
    assert float(np.linalg.eigvalsh(K).min()) >= -1e-12
    assert sk.last_cut_analysis is not None
    assert sk.last_cut_analysis.is_pure_clifford is True
    assert sk.last_cut_analysis.effective_cuts == 0
    assert sk.last_cut_analysis.predicted_execution_mode == "NATIVE_CLIFFORD_MBQC"
    # Non-degenerate off-diagonal entries
    off_diag = K[~np.eye(8, dtype=bool)]
    assert float(np.std(off_diag)) > 1e-3

    # Verify offline Planck 2 replay on 16Q pure Clifford (k_eff == 0)
    replay_16 = device("ojanvu.replay", wires=16, shots=128, seed=7)
    sk_hw = StabilizerKernel(n_qubits=16, depth=2, gamma=0.5, seed=0, device=replay_16)
    K_hw = sk_hw(X[:3])
    assert K_hw.shape == (3, 3)
    assert sk_hw.last_execution_mode == "NATIVE_CLIFFORD_MBQC"


def test_kernel_target_alignment_bounds_and_exactness() -> None:
    y_bin = np.array([0, 0, 0, 1, 1, 1])
    y_pm = np.where(y_bin == 1, 1.0, -1.0)
    Y_ideal = np.outer(y_pm, y_pm)
    assert abs(kernel_target_alignment(Y_ideal, y_bin, centered=True) - 1.0) < 1e-12
    assert abs(kernel_target_alignment(Y_ideal, y_bin, centered=False) - 1.0) < 1e-12
    assert abs(kernel_target_alignment(-Y_ideal, y_bin, centered=True) - (-1.0)) < 1e-12

    rng = np.random.default_rng(5)
    M = rng.normal(size=(6, 6))
    K_rand = M @ M.T
    kta_c = kernel_target_alignment(K_rand, y_bin, centered=True)
    kta_u = kernel_target_alignment(K_rand, y_bin, centered=False)
    assert -1.0 <= kta_c <= 1.0
    assert -1.0 <= kta_u <= 1.0

    # Multi-class (3 classes) KTA
    y_multi = np.array([0, 0, 1, 1, 2, 2])
    same = (y_multi[:, None] == y_multi[None, :]).astype(np.float64)
    K_ideal_3 = np.where(same > 0.5, 1.0, -0.5)
    assert abs(kernel_target_alignment(K_ideal_3, y_multi, centered=True) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 2. Quantum Information & Trainability Diagnostics Tests
# ---------------------------------------------------------------------------


def test_qinfo_exact_state_metrics() -> None:
    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)
    ket_plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)

    # Pure-pure fidelity & trace distance
    assert abs(state_fidelity(ket0, ket0) - 1.0) < 1e-12
    assert abs(state_fidelity(ket0, ket1) - 0.0) < 1e-12
    assert abs(state_fidelity(ket0, ket_plus) - 0.5) < 1e-12
    assert abs(trace_distance(ket0, ket_plus) - math.sqrt(0.5)) < 1e-12
    assert abs(trace_distance(ket0, ket1) - 1.0) < 1e-12

    # Mixed-mixed Uhlmann fidelity & symmetry across sv/dm combinations
    rho_a = bloch_qubit(0.7, 0.4, purity=0.78)
    rho_b = bloch_qubit(1.9, -0.8, purity=0.65)
    f_ab = state_fidelity(rho_a, rho_b)
    f_ba = state_fidelity(rho_b, rho_a)
    assert abs(f_ab - f_ba) < 1e-12
    assert abs(state_fidelity(rho_a, rho_a) - 1.0) < 1e-12
    assert abs(state_fidelity(ket_plus, rho_a) - state_fidelity(np.outer(ket_plus, ket_plus.conj()), rho_a)) < 1e-12

    # Analytical Uhlmann fidelity for commuting diagonal states: (sqrt(p1 q1) + sqrt(p2 q2))^2
    d1 = np.diag([0.8, 0.2]).astype(np.complex128)
    d2 = np.diag([0.3, 0.7]).astype(np.complex128)
    expected_uhlmann = (math.sqrt(0.8 * 0.3) + math.sqrt(0.2 * 0.7)) ** 2
    assert abs(state_fidelity(d1, d2) - expected_uhlmann) < 1e-12
    assert abs(trace_distance(d1, d2) - 0.5) < 1e-12

    # Entropy & purity
    mm3 = maximally_mixed(3)
    assert abs(von_neumann_entropy(mm3, base=2.0) - 3.0) < 1e-12
    assert abs(von_neumann_entropy(maximally_mixed(1), base=math.e) - math.log(2.0)) < 1e-12
    assert abs(von_neumann_entropy(ket0) - 0.0) < 1e-12
    assert abs(purity(ket_plus) - 1.0) < 1e-12
    assert abs(purity(mm3) - 0.125) < 1e-12
    assert abs(purity(rho_a) - 0.78) < 1e-12


def test_meyer_wallach_entanglement_exact() -> None:
    # 3Q product state |000> -> Q = 0.0
    ket000 = np.zeros(8, dtype=np.complex128)
    ket000[0] = 1.0
    assert abs(meyer_wallach_entanglement(ket000) - 0.0) < 1e-12
    assert abs(meyer_wallach_entanglement(np.outer(ket000, ket000.conj())) - 0.0) < 1e-12

    # 3Q GHZ state (|000> + |111>)/sqrt(2) -> Q = 1.0
    ghz3 = np.zeros(8, dtype=np.complex128)
    ghz3[0] = 1.0 / math.sqrt(2.0)
    ghz3[7] = 1.0 / math.sqrt(2.0)
    assert abs(meyer_wallach_entanglement(ghz3) - 1.0) < 1e-12
    assert abs(meyer_wallach_entanglement(np.outer(ghz3, ghz3.conj())) - 1.0) < 1e-12

    # 3Q W state (|001> + |010> + |100>)/sqrt(3) -> Q = 8/9
    w3 = np.zeros(8, dtype=np.complex128)
    w3[1] = w3[2] = w3[4] = 1.0 / math.sqrt(3.0)
    assert abs(meyer_wallach_entanglement(w3) - (8.0 / 9.0)) < 1e-12


def test_expressibility_kl_and_barren_plateau_variance() -> None:
    # Shallow 1-layer product circuit vs expressive entangling circuit
    def shallow_product(params: np.ndarray) -> None:
        RY(float(params[0]), 0)
        RY(float(params[1]), 1)

    def expressive_entangling(params: np.ndarray) -> None:
        for l in range(2):
            for q in range(2):
                RY(float(params[l * 4 + 2 * q]), q)
                RZ(float(params[l * 4 + 2 * q + 1]), q)
            CNOT([0, 1])

    res_shallow = expressibility_kl(shallow_product, n_qubits=2, n_params=2, n_samples=150, n_bins=25, seed=1)
    res_expr = expressibility_kl(expressive_entangling, n_qubits=2, n_params=8, n_samples=150, n_bins=25, seed=1)
    assert res_shallow["kl_divergence"] > 0.0
    assert res_expr["kl_divergence"] > 0.0
    # Entangling 2-layer ansatz must be strictly closer to Haar than product RY circuit
    assert res_expr["kl_divergence"] < res_shallow["kl_divergence"]

    # Barren plateau scaling: deep global entangling ansatz with global Z^{x n} observable
    def deep_global_circuit(params: np.ndarray, n: int) -> object:
        # params shape: (2*n, n, 2)
        for l in range(params.shape[0]):
            for q in range(n):
                RY(float(params[l, q, 0]), q)
                RZ(float(params[l, q, 1]), q)
            for q in range(n - 1):
                CNOT([q, q + 1])
        obs = PauliZ(0)
        for q in range(1, n):
            obs = obs @ PauliZ(q)
        return expval(obs)

    bp = barren_plateau_variance(
        deep_global_circuit,
        n_qubits_list=[2, 3, 4, 5],
        param_shape_fn=lambda n: (n + 1, n, 2),
        n_samples=20,
        seed=4,
    )
    assert len(bp["variances"]) == 4
    assert all(v >= 0.0 for v in bp["variances"])
    assert bp["decay_slope_alpha"] > 0.2
    assert bp["variances"][-1] < bp["variances"][0]


# ---------------------------------------------------------------------------
# 3. Circuit Visualization & Resource Profiler Tests
# ---------------------------------------------------------------------------


def test_viz_draw_draw_mpl_pure_vector_pdf_and_specs(tmp_path: Path) -> None:
    dev = device("default.statevector", wires=3, shots=128)

    @qnode(dev)
    def sample_circuit(x: np.ndarray) -> object:
        Hadamard(0)
        RY(float(x[0]), 0)
        RY(float(x[1]), 1)
        IsingZZ(float(x[2]), [0, 1])
        CNOT([1, 2])
        RZ(float(x[3]), 2)
        return expval(PauliZ(0)), expval(PauliZ(2))

    params = np.array([0.42, -0.75, 0.33, 1.12])

    # 1. Text draw (both QNode and direct Tape)
    text_qnode = draw(sample_circuit)(params)
    assert isinstance(text_qnode, str)
    assert "q0:" in text_qnode and "q1:" in text_qnode and "q2:" in text_qnode
    assert "RY(0.42)" in text_qnode
    assert "⊕" in text_qnode

    tape = sample_circuit.construct_tape(params)
    text_tape = draw(tape, show_params=False)
    assert "[RY]" in text_tape

    # 2. Pure-vector Matplotlib PDF check via PyMuPDF (imgs == 0!)
    pdf_path = tmp_path / "circuit_vector.pdf"
    fig, ax = draw_mpl(sample_circuit, style="nature", save_path=pdf_path)(params)
    assert fig is not None and ax is not None
    plt.close(fig)
    assert pdf_path.is_file() and pdf_path.stat().st_size > 1000

    doc = pymupdf.open(str(pdf_path))
    try:
        assert len(doc) == 1
        page = doc[0]
        assert len(page.get_images()) == 0  # Guaranteed 100% pure vector (zero raster images!)
        assert len(page.get_drawings()) > 5
    finally:
        doc.close()

    # 3. Specs resource profiler (exact cut count, execution mode, packing factor)
    sp = specs(sample_circuit)(params)
    assert sp["num_wires"] == 3
    assert sp["total_gates"] >= 6
    assert sp["trainable_params"] == 4
    assert sp["effective_cuts"] == 2  # 1 fused IsingZZ + 1 CNOT = 2 cuts <= 5
    assert sp["predicted_execution_mode"] == "HYBRID_CIRCUIT_CUTTING"
    assert sp["estimated_shots_per_eval"] > 0
    assert sp["recommended_packing_factor"] == min(336 // 3, 5 // 2)  # 2

    # Pure Clifford tape -> 0 cuts, NATIVE_CLIFFORD_MBQC, packing factor = 336 // 4 = 84
    cliff_tape = CircuitTape(num_wires=4, name="pure_cliff")
    with cliff_tape:
        Hadamard(0)
        CNOT([0, 1])
        CNOT([1, 2])
        CNOT([2, 3])
    sp_cliff = specs(cliff_tape)
    assert sp_cliff["effective_cuts"] == 0
    assert sp_cliff["predicted_execution_mode"] == "NATIVE_CLIFFORD_MBQC"
    assert sp_cliff["recommended_packing_factor"] == 84


# ---------------------------------------------------------------------------
# 4. High-Level Scikit-Learn Quantum AI Models Tests
# ---------------------------------------------------------------------------


def test_quantum_classifier_binary_multiclass_and_replay() -> None:
    # A. Binary classification on real load_breast_cancer (zero leakage stratified split)
    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X_bc, y_bc, test_size=0.25, stratify=y_bc, random_state=42)

    clf = QuantumClassifier(
        n_qubits=4,
        memory_qubits=1,
        n_features=12,
        ridge_alpha=1e-2,
        use_stabilizer_cortex=True,
        use_qubo_selection=True,
        use_optical_linear=True,
        backend=None,
        random_state=0,
    )
    # Verify sklearn clone / get_params / set_params compatibility
    cloned = clone(clf)
    assert cloned.get_params()["n_qubits"] == 4

    clf.fit(X_tr, y_tr)
    acc = clf.score(X_te, y_te)
    assert acc > 0.88, f"Expected > 0.88 accuracy on breast_cancer, got {acc:.4f}"

    proba = clf.predict_proba(X_te)
    assert proba.shape == (X_te.shape[0], 2)
    assert np.allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    ledger = clf.resources()
    assert isinstance(ledger, ResourceLedger)
    assert ledger.non_clifford_cuts <= 5
    cb = clf.cost_breakdown()
    for key in ("C_encode", "C_quantum", "C_qubo", "C_linear", "C_classical", "C_IO"):
        assert key in cb

    # B. 3-class classification on real load_digits subset {0, 1, 2}
    X_dig, y_dig = load_digits(return_X_y=True)
    mask = y_dig < 3
    X_d3, y_d3 = X_dig[mask][:180], y_dig[mask][:180]
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_d3, y_d3, test_size=0.3, stratify=y_d3, random_state=7)

    clf3 = QuantumClassifier(
        n_qubits=4,
        memory_qubits=1,
        n_features=14,
        ridge_alpha=1e-2,
        use_stabilizer_cortex=True,
        use_qubo_selection=True,
        use_optical_linear=True,
        random_state=1,
    )
    clf3.fit(Xd_tr, yd_tr)
    acc3 = clf3.score(Xd_te, yd_te)
    assert acc3 > 0.88, f"Expected > 0.88 accuracy on 3-class digits, got {acc3:.4f}"
    proba3 = clf3.predict_proba(Xd_te)
    assert proba3.shape == (Xd_te.shape[0], 3)
    assert np.allclose(np.sum(proba3, axis=1), 1.0, atol=1e-10)

    # C. Offline RecordedReplayBackend end-to-end Tri-Modal execution (zero live network calls!)
    replay_backend = RecordedReplayBackend(seed=101)
    clf_hw = QuantumClassifier(
        n_qubits=4,
        memory_qubits=1,
        n_features=8,
        ridge_alpha=1e-2,
        use_stabilizer_cortex=False,
        use_qubo_selection=True,
        use_optical_linear=True,
        backend=replay_backend,
        shots=128,
        random_state=0,
    )
    clf_hw.fit(X_tr[:60], y_tr[:60])
    acc_hw = clf_hw.score(X_te[:30], y_te[:30])
    assert acc_hw > 0.85, f"Expected > 0.85 replay accuracy, got {acc_hw:.4f}"
    cb_hw = clf_hw.cost_breakdown()
    assert cb_hw["C_qubo"]["solver_mode"] == "OJANVU_OPTICAL_QUBO"
    assert cb_hw["C_linear"]["solver_mode"] == "OJANVU_OPTICAL_ITERATIVE_REFINEMENT"
    assert cb_hw["total_billed_shots"] > 0


def test_quantum_regressor_high_r2_and_resources() -> None:
    rng = np.random.default_rng(19)
    X = rng.uniform(-1.5, 1.5, size=(140, 4))
    y = 1.4 * np.sin(X[:, 0]) + 0.9 * np.cos(X[:, 1]) - 0.7 * X[:, 2] + 0.5 * X[:, 0] * X[:, 1]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=19)

    reg = QuantumRegressor(
        n_qubits=4,
        memory_qubits=1,
        n_features=12,
        ridge_alpha=1e-3,
        use_stabilizer_cortex=True,
        use_qubo_selection=True,
        use_optical_linear=True,
        random_state=0,
    )
    reg.fit(X_tr, y_tr)
    r2 = reg.score(X_te, y_te)
    assert r2 > 0.88, f"Expected R^2 > 0.88, got {r2:.4f}"
    preds = reg.predict(X_te)
    assert preds.shape == y_te.shape
    assert isinstance(reg.resources(), ResourceLedger)
    assert "C_linear" in reg.cost_breakdown()


def test_qboost_classifier_qubo_and_ising_modes() -> None:
    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X_bc, y_bc, test_size=0.25, stratify=y_bc, random_state=42)

    # Verify exact algebraic QUBO <-> Ising bijection (< 1e-12)
    rng = np.random.default_rng(3)
    A = rng.normal(size=(6, 6))
    Q_test = 0.5 * (A + A.T)
    J_test, h_test, c_test = _qubo_to_ising(Q_test)
    for bits in range(1 << 6):
        w = np.array([(bits >> i) & 1 for i in range(6)], dtype=np.float64)
        s = 2.0 * w - 1.0
        e_qubo = float(w @ Q_test @ w)
        e_ising = float(s @ J_test @ s + np.dot(h_test, s) + c_test)
        assert abs(e_qubo - e_ising) < 1e-12

    # QUBO mode on RecordedReplayBackend
    replay_q = RecordedReplayBackend(seed=55)
    qb_qubo = QBoostClassifier(
        n_weak_learners=32,
        lam_reg=0.05,
        solver="qubo",
        backend=replay_q,
        shots=20,
        max_depth=2,
        random_state=0,
    )
    qb_qubo.fit(X_tr, y_tr)
    acc_qubo = qb_qubo.score(X_te, y_te)
    assert acc_qubo > 0.90, f"Expected QBoost QUBO accuracy > 0.90, got {acc_qubo:.4f}"
    assert 1 <= qb_qubo.n_active_learners_ <= 32
    assert qb_qubo.cost_breakdown()["C_qubo"]["solver_mode"] == "OJANVU_OPTICAL_QUBO"

    # Ising mode on RecordedReplayBackend (OpticalIsingSolver)
    replay_i = RecordedReplayBackend(seed=56)
    qb_ising = QBoostClassifier(
        n_weak_learners=32,
        lam_reg=0.05,
        solver="ising",
        backend=replay_i,
        shots=20,
        max_depth=2,
        random_state=0,
    )
    qb_ising.fit(X_tr, y_tr)
    acc_ising = qb_ising.score(X_te, y_te)
    assert acc_ising > 0.90, f"Expected QBoost Ising accuracy > 0.90, got {acc_ising:.4f}"
    proba_i = qb_ising.predict_proba(X_te)
    assert proba_i.shape == (X_te.shape[0], 2)
    assert np.allclose(np.sum(proba_i, axis=1), 1.0, atol=1e-10)
    assert qb_ising.cost_breakdown()["C_qubo"]["solver_mode"] == "OJANVU_OPTICAL_ISING"
    assert isinstance(qb_ising.resources(), ResourceLedger)


def test_quantum_kernel_svm_all_three_kernels() -> None:
    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_sub, y_sub = X_bc[:140], y_bc[:140]
    X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=0.3, stratify=y_sub, random_state=12)

    for kernel_name, nq in [("fidelity", 4), ("projected", 4), ("stabilizer", 16)]:
        svm = QuantumKernelSVM(kernel=kernel_name, n_qubits=nq, C=2.0, gamma=0.8, random_state=0)
        svm.fit(X_tr, y_tr)
        acc = svm.score(X_te, y_te)
        assert acc > 0.85, f"QuantumKernelSVM({kernel_name}) accuracy {acc:.4f} <= 0.85"
        assert float(np.linalg.eigvalsh(svm.train_gram_).min()) >= 0.0
        assert svm.train_kta_ > 0.0
        proba = svm.predict_proba(X_te)
        assert proba.shape == (X_te.shape[0], 2)
        assert np.allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)
        assert isinstance(svm.resources(), ResourceLedger)
        cb = svm.cost_breakdown()
        for key in ("C_encode", "C_quantum", "C_qubo", "C_linear", "C_classical", "C_IO"):
            assert key in cb


def test_quantum_sequence_model_coherent_vs_eb_and_noise() -> None:
    """Phase-memory sequence benchmark: coherent memory preserves X/Y phase across distractors,
    while Z-axis entanglement-breaking control wipes out phase coherence!
    """
    rng = np.random.default_rng(77)
    n_seq = 120
    seq_len = 4
    X_seq = np.zeros((n_seq, seq_len, 2), dtype=np.float64)
    y_seq = np.zeros(n_seq, dtype=np.int64)

    for i in range(n_seq):
        # Randomly choose X-axis (dim 0) or Y-axis (dim 1) phase encoding at t = 0
        axis = int(rng.integers(0, 2))
        sign0 = 1.0 if rng.random() < 0.5 else -1.0
        same_phase = int(rng.integers(0, 2))
        sign_last = sign0 if same_phase == 1 else -sign0

        # Step 0: encode phase along X or Y; middle steps: near-zero distractors; final step: phase probe
        X_seq[i, 0, axis] = 1.6 * sign0
        X_seq[i, 1, :] = rng.normal(0.0, 0.03, size=2)
        X_seq[i, 2, :] = rng.normal(0.0, 0.03, size=2)
        X_seq[i, 3, axis] = 1.6 * sign_last
        y_seq[i] = same_phase

    X_tr, X_te, y_tr, y_te = train_test_split(X_seq, y_seq, test_size=0.3, stratify=y_seq, random_state=77)

    # 1. Coherent quantum memory (noise_p = 0, use_entanglement_breaking = False)
    coh_seq = QuantumSequenceModel(
        memory_qubits=1,
        input_qubits=1,
        hidden_features=8,
        ridge_alpha=1e-3,
        use_entanglement_breaking=False,
        noise_p=0.0,
        random_state=0,
    )
    coh_seq.fit(X_tr, y_tr)
    acc_coh = coh_seq.score(X_te, y_te)
    assert acc_coh > 0.90, f"Expected coherent QuantumSequenceModel accuracy > 0.90, got {acc_coh:.4f}"
    proba = coh_seq.predict_proba(X_te)
    assert proba.shape == (X_te.shape[0], 2)
    assert np.allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)
    assert isinstance(coh_seq.resources(), ResourceLedger)
    assert coh_seq.resources().memory_qubits == 1

    # 2. Entanglement-breaking Z-basis control destroys X/Y phase memory!
    eb_seq = QuantumSequenceModel(
        memory_qubits=1,
        input_qubits=1,
        hidden_features=8,
        ridge_alpha=1e-3,
        use_entanglement_breaking=True,
        eb_axis="Z",
        noise_p=0.0,
        random_state=0,
    )
    eb_seq.fit(X_tr, y_tr)
    acc_eb = eb_seq.score(X_te, y_te)
    assert eb_seq.resources().memory_qubits == 0
    assert acc_coh - acc_eb > 0.25, f"Coherent memory ({acc_coh:.3f}) should clearly beat Z-EB control ({acc_eb:.3f})"

    # 3. Strong memory depolarizing noise degrades coherent fidelity
    noisy_seq = QuantumSequenceModel(
        memory_qubits=1,
        input_qubits=1,
        hidden_features=8,
        ridge_alpha=1e-3,
        use_entanglement_breaking=False,
        noise_p=0.75,
        random_state=0,
    )
    noisy_seq.fit(X_tr, y_tr)
    acc_noisy = noisy_seq.score(X_te, y_te)
    assert acc_noisy < acc_coh

    # 4. Continuous sequence forecasting (regression mode)
    y_reg = np.array([float(np.dot(X_seq[i, 0], X_seq[i, 3])) for i in range(n_seq)], dtype=np.float64)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_seq, y_reg, test_size=0.25, random_state=5)
    seq_reg = QuantumSequenceModel(memory_qubits=1, input_qubits=1, hidden_features=8, ridge_alpha=1e-4)
    seq_reg.fit(Xr_tr, yr_tr)
    r2_seq = seq_reg.score(Xr_te, yr_te)
    assert r2_seq > 0.85, f"Expected sequence regression R^2 > 0.85, got {r2_seq:.4f}"


# ---------------------------------------------------------------------------
# 5. DequantizedClassicalSurrogate Scientific Falsification Control Tests
# ---------------------------------------------------------------------------


def test_dequantized_classical_surrogate_matches_simulator_and_detects_noise() -> None:
    # Verify all v1.0 control exports remain untouched
    assert ClassicalRecordProductControl is not None
    assert ClassicalShadowControl is not None
    assert CubicDegreeAuditResult is not None
    assert CubicDegreeNegativeControl is not None
    assert EntanglementBreakingControl is not None

    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X_bc, y_bc, test_size=0.25, stratify=y_bc, random_state=42)

    q_clf = QuantumClassifier(
        n_qubits=4,
        memory_qubits=1,
        n_features=12,
        ridge_alpha=1e-2,
        use_stabilizer_cortex=True,
        use_qubo_selection=True,
        use_optical_linear=True,
        backend=None,
        random_state=0,
    )
    q_clf.fit(X_tr, y_tr)

    surr = DequantizedClassicalSurrogate(q_clf, random_state=0)
    surr.fit(X_tr, y_tr)
    report = surr.compare_against(q_clf, X_te, y_te, n_bootstrap=300)

    assert report["metric"] == "accuracy"
    assert report["verdict"] == "MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE"
    assert abs(report["delta"]) < 1e-12
    assert report["prediction_agreement"] == 1.0
    assert report["mean_abs_proba_diff"] is not None and report["mean_abs_proba_diff"] < 1e-6
    assert report["surrogate_billed_shots"] == 0
    assert report["ci_95"][0] <= 0.0 <= report["ci_95"][1]
    assert surr.resources().billed_shots == 0

    # Regression exactness check
    rng = np.random.default_rng(23)
    Xr = rng.uniform(-1.0, 1.0, size=(80, 4))
    yr = np.sin(Xr[:, 0]) + 0.5 * Xr[:, 1] * Xr[:, 2]
    q_reg = QuantumRegressor(n_qubits=4, memory_qubits=1, n_features=10, use_stabilizer_cortex=False, random_state=0)
    q_reg.fit(Xr[:60], yr[:60])
    surr_reg = DequantizedClassicalSurrogate(q_reg, random_state=0).fit(Xr[:60], yr[:60])
    rep_reg = surr_reg.compare_against(q_reg, Xr[60:], yr[60:], n_bootstrap=200)
    assert rep_reg["metric"] == "mse"
    assert rep_reg["max_abs_pred_diff"] < 1e-6
    assert rep_reg["verdict"] == "MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE"

    # Hardware-noise gap detection: completely depolarized memory (p = 0.75 -> Bloch factor 1 - 4p/3 = 0)
    # vs its own exact noiseless surrogate
    X_seq = np.zeros((100, 4, 2), dtype=np.float64)
    y_seq = np.zeros(100, dtype=np.int64)
    for i in range(100):
        ax = i % 2
        s0 = 1.0 if (i // 2) % 2 == 0 else -1.0
        same = 1 if i % 4 < 2 else 0
        X_seq[i, 0, ax] = 1.6 * s0
        X_seq[i, 3, ax] = 1.6 * (s0 if same else -s0)
        y_seq[i] = same
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X_seq, y_seq, test_size=0.4, stratify=y_seq, random_state=1)

    noisy_model = QuantumSequenceModel(memory_qubits=1, input_qubits=1, hidden_features=8, noise_p=0.75, random_state=0)
    noisy_model.fit(Xs_tr, ys_tr)
    surr_seq = DequantizedClassicalSurrogate(noisy_model, random_state=0).fit(Xs_tr, ys_tr)
    rep_noise = surr_seq.compare_against(noisy_model, Xs_te, ys_te, n_bootstrap=300)
    assert rep_noise["verdict"] == "HARDWARE_NOISE_GAP"
    assert rep_noise["delta"] < -0.15

    # Confounder alert sanity check: dummy oracle model exceeding noisy/weak callable feature map surrogate
    surr_weak = DequantizedClassicalSurrogate(lambda X: X[:, :1] * 0.0, random_state=0).fit(X_tr, y_tr)

    class _OracleDummy:
        def predict(self, X: np.ndarray) -> np.ndarray:
            _ = X
            return y_te.copy()

    rep_conf = surr_weak.compare_against(_OracleDummy(), X_te, y_te, n_bootstrap=300)
    assert rep_conf["verdict"] == "EXCEEDS_SURROGATE_CHECK_CONFOUNDER"
