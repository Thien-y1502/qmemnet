"""Unit tests for QuantumCircuitIR, Planck2CutCompiler, OpticalQUBOSelector, and OpticalIterativeRefinementSolver."""

from __future__ import annotations

import numpy as np
import pytest

from qmemnet import (
    CutBudgetExceededError,
    IdentityEncoder,
    OpticalIterativeRefinementSolver,
    OpticalQUBOSelector,
    Planck2CutCompiler,
    QuantumCircuitIR,
    QuantumMemoryNeuron,
    RecordedReplayBackend,
    SharedQuantumMemoryNetwork,
    StatePrepSpec,
    ZZFusedBrickworkEncoder,
    bell_swap_observable,
    count_effective_zz_cuts,
    pauli_sum,
    purified_bloch_state_spec,
)


def test_ccx_and_cswap_decompositions_are_exact_to_machine_precision() -> None:
    # Ideal 3-qubit CCX(0, 1, 2) flips |110> <-> |111>
    ideal_ccx = np.eye(8, dtype=np.complex128)
    ideal_ccx[6, 6] = 0.0
    ideal_ccx[7, 7] = 0.0
    ideal_ccx[6, 7] = 1.0
    ideal_ccx[7, 6] = 1.0
    ccx_ir = QuantumCircuitIR(3, [("ccx", 0, 1, 2)])
    np.testing.assert_allclose(ccx_ir.unitary_matrix(), ideal_ccx, atol=1e-13)

    # Ideal 3-qubit CSWAP(0, 1, 2) swaps |101> (idx 5) <-> |110> (idx 6)
    ideal_cswap = np.eye(8, dtype=np.complex128)
    ideal_cswap[5, 5] = 0.0
    ideal_cswap[6, 6] = 0.0
    ideal_cswap[5, 6] = 1.0
    ideal_cswap[6, 5] = 1.0
    cswap_ir = QuantumCircuitIR(3, [("cswap", 0, 1, 2)])
    np.testing.assert_allclose(cswap_ir.unitary_matrix(), ideal_cswap, atol=1e-13)


def test_openqasm2_and_openqasm3_roundtrip() -> None:
    ir = QuantumCircuitIR(
        2,
        [("ry", 0, 0.75), ("cx", 0, 1), ("rz", 1, -0.42), ("cx", 0, 1), ("h", 0)],
        name="zz_test",
    )
    qasm2 = ir.to_openqasm2(include_measurements=True)
    parsed2 = QuantumCircuitIR.from_openqasm(qasm2)
    np.testing.assert_allclose(ir.unitary_matrix(), parsed2.unitary_matrix(), atol=1e-11)

    qasm3 = """
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    bit[2] c;
    ry(pi/3) q[0];
    cx q[0], q[1];
    rz(-pi/5) q[1];
    cx q[0], q[1];
    c = measure q;
    """
    parsed3 = QuantumCircuitIR.from_openqasm(qasm3)
    cuts = count_effective_zz_cuts(parsed3)
    assert cuts.fused_zz_blocks == 1
    assert cuts.effective_cuts == 1
    assert cuts.predicted_execution_mode == "HYBRID_CIRCUIT_CUTTING"


def test_cut_counter_distinguishes_clifford_zz_fused_and_cswap_overflow() -> None:
    bell_ir = QuantumCircuitIR(2, [("h", 0), ("cx", 0, 1)])
    c_bell = count_effective_zz_cuts(bell_ir)
    assert c_bell.is_pure_clifford
    assert c_bell.effective_cuts == 0
    assert c_bell.predicted_execution_mode == "NATIVE_CLIFFORD_MBQC"

    prep_a = purified_bloch_state_spec(0.7, 0.4, purity=1.0)
    prep_b = purified_bloch_state_spec(1.2, -0.3, purity=1.0)
    compiler = Planck2CutCompiler(max_cuts=5, allow_bloch_fallback=False)

    bell_ov_ir, _ = compiler.compile_destructive_bell_overlap(prep_a, prep_b)
    c_dest = count_effective_zz_cuts(bell_ov_ir)
    assert c_dest.effective_cuts == 1
    assert c_dest.predicted_execution_mode == "HYBRID_CIRCUIT_CUTTING"

    with pytest.raises(CutBudgetExceededError):
        compiler.compile_naive_cswap_overlap(prep_a, prep_b)

    permissive = Planck2CutCompiler(max_cuts=5, allow_bloch_fallback=True)
    cswap_ir = permissive.compile_naive_cswap_overlap(prep_a, prep_b)
    assert count_effective_zz_cuts(cswap_ir).effective_cuts >= 8


def test_destructive_bell_and_qwc_pooling_match_exact_two_copy_expectations() -> None:
    replay = RecordedReplayBackend(seed=99)
    spec = StatePrepSpec(
        num_qubits=2,
        gates=(("ry", 0, 0.85), ("ry", 1, -0.55), ("cx", 0, 1), ("rz", 1, 0.4), ("cx", 0, 1)),
    )
    enc = ZZFusedBrickworkEncoder(input_qubits=2, keep=(0,), n_layers=1, seed=5)
    n1 = QuantumMemoryNeuron(enc, pauli_sum({"XZX": 0.7, "ZZI": -0.3}), bias=0.15, name="h1")
    n2 = QuantumMemoryNeuron(enc, pauli_sum({"XZI": -0.5, "YIY": 0.4}), bias=-0.1, name="h2")
    net = SharedQuantumMemoryNetwork({"h1": n1, "h2": n2})

    exact = net.predict_exact(spec)
    hw_ests = net.predict_backend(spec, replay, shots=4096)
    for key in ("h1", "h2"):
        assert abs(hw_ests[key].value - exact[key]) < 0.06
        assert hw_ests[key].non_clifford_cuts <= 5

    # Also verify purified mixed-state Destructive-Bell purity on Replay
    mixed_spec = purified_bloch_state_spec(1.1, 0.5, purity=0.74)
    p_neuron = QuantumMemoryNeuron(IdentityEncoder(1), bell_swap_observable(1))
    est_p = p_neuron.predict_backend(mixed_spec, replay, shots=4096)
    assert abs(est_p.value - 0.74) < 0.04
    assert est_p.non_clifford_cuts == 3


def test_optical_iterative_refinement_breaks_4decimal_quantization_floor() -> None:
    replay = RecordedReplayBackend(seed=2026)
    rng = np.random.default_rng(77)
    n = 12
    q_orth, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = np.geomspace(1.0, 320.0, num=n)
    a_mat = q_orth @ np.diag(eigs) @ q_orth.T
    x_true = rng.normal(size=n)
    b_vec = a_mat @ x_true

    solver = OpticalIterativeRefinementSolver(max_rounds=4, tol=1e-10, iters_per_round=15)
    res = solver.solve(replay, a_mat, b_vec)

    # Single-round %.4f quantized solve stops around ~1e-3..1e-2, while 4 rounds reach < 1e-8!
    assert res.raw_first_round_relative_residual > 1e-4
    assert res.final_relative_residual < 1e-8
    assert res.final_relative_residual < res.raw_first_round_relative_residual * 1e-4


def test_optical_qubo_selector_exact_cardinality() -> None:
    replay = RecordedReplayBackend(seed=17)
    rng = np.random.default_rng(17)
    z_cand = rng.uniform(-1.0, 1.0, size=(30, 24))
    y_true = 0.8 * z_cand[:, 3] - 0.7 * z_cand[:, 11] + 0.5 * z_cand[:, 19]
    selector = OpticalQUBOSelector(n_select=4, qubo_shots=20)
    sel = selector.select(z_cand, y_true, backend=replay)
    assert len(sel.selected_indices) == 4
    assert len(set(sel.selected_indices)) == 4
    assert 3 in sel.selected_indices and 11 in sel.selected_indices
