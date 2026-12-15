"""Comprehensive unit tests for QMemNet v2.0 transforms, mitigation, Ojanvu Runtime, and optical solvers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qmemnet.backends import CliffordTableau, device
from qmemnet.circuits.compiler import CutBudgetExceededError, QuantumCircuitIR, count_effective_zz_cuts
from qmemnet.measurements import Hamiltonian, expval, probs
from qmemnet.ojanvu import (
    Batch,
    BellFrameEstimatorV2,
    OjanvuEstimatorV2,
    OjanvuRuntimeService,
    RecordedReplayBackend,
    RuntimeSamplerV2,
    Session,
    generate_planck2_pass_manager,
)
from qmemnet.ops import CNOT, Hadamard, IsingZZ, PauliX, PauliY, PauliZ, RX, RY, RZ, S, Sdg
from qmemnet.qnode import CircuitTape, qnode
from qmemnet.solvers import BlockOpticalLinearSolver, OpticalIsingSolver
from qmemnet.transforms import (
    Planck2ExecutionPlanner,
    bell_frame_diagonalize,
    cancel_inverses,
    commuting_pauli_group,
    count_bell_frame_groups,
    cut_circuit_decompose,
    dag_zz_fuse,
    fold_global,
    merge_rotations,
    readout_mitigation,
    spatial_multiplex,
    unpack_multiplexed_counts,
    zero_noise_extrapolation,
    zne,
)


def test_simplify_cancel_inverses_merge_rotations_and_pauli_grouping() -> None:
    with CircuitTape(num_wires=2) as tape:
        Hadamard(0)
        RX(0.3, 0)
        RX(0.5, 0)
        S(1)
        Sdg(1)
        CNOT([0, 1])
        CNOT([0, 1])
        RZ(0.4, 1)
        RZ(-0.4, 1)
        Hadamard(0)

    u_orig = tape.to_circuit_ir().unitary_matrix()
    t1 = cancel_inverses(tape)
    t2 = merge_rotations(t1)
    u_opt = t2.to_circuit_ir().unitary_matrix()
    assert np.linalg.norm(u_orig - u_opt) < 1e-12
    # Only H(0), RX(0.8, 0), H(0) should remain (3 gates instead of 10!)
    assert len(t2.operations) == 3

    # Commuting Pauli grouping: QWC vs General Commuting (GC)
    h = 0.7 * (PauliX(0) @ PauliX(1)) - 0.4 * (PauliY(0) @ PauliY(1)) + 0.9 * (PauliZ(0) @ PauliZ(1))
    qwc_g = commuting_pauli_group(h, general=False)
    gc_g = commuting_pauli_group(h, general=True)
    assert len(qwc_g) == 3
    assert len(gc_g) == 1  # XX, YY, ZZ all mutually commute!


def test_dag_zz_fuse_cuts_above_8_down_to_le_5_preserving_exact_unitary() -> None:
    # Build an interleaved circuit whose naive sequential scan has k_eff = 10 (>= 8, BLOCH_FALLBACK!)
    # because commuting RZ gates sit inside CX-RZ-CX sandwiches and duplicate ZZ rotations exist on same pairs
    gates = [
        ("ry", 0, 0.41),
        ("ry", 1, -0.27),
        ("ry", 2, 0.35),
        # Sandwich 1 on (0, 1) interrupted by commuting RZ on control 0 -> naive = 2 unfused CX cuts
        ("cx", 0, 1),
        ("rz", 0, 0.31),
        ("rz", 1, 0.42),
        ("cx", 0, 1),
        # Sandwich 2 on (1, 0) (reversed orientation!) -> naive = 2 unfused CX cuts
        ("cx", 1, 0),
        ("rz", 1, 0.19),
        ("rz", 0, 0.58),
        ("cx", 1, 0),
        # Sandwich 3 on (1, 2) interrupted by commuting RZ on control 1 -> naive = 2 unfused CX cuts
        ("cx", 1, 2),
        ("rz", 1, -0.22),
        ("rz", 2, 0.67),
        ("cx", 1, 2),
        # Sandwich 4 on (1, 2) duplicate pair -> naive = 2 unfused CX cuts
        ("cx", 1, 2),
        ("rz", 1, 0.15),
        ("rz", 2, -0.33),
        ("cx", 1, 2),
        # Sandwich 5 on (0, 2) -> naive = 2 unfused CX cuts
        ("cx", 0, 2),
        ("rz", 0, 0.25),
        ("rz", 2, 0.49),
        ("cx", 0, 2),
    ]
    ir_before = QuantumCircuitIR(3, gates, name="interleaved_qaoa")
    ana_before = count_effective_zz_cuts(ir_before)
    assert ana_before.effective_cuts >= 8
    assert ana_before.predicted_execution_mode == "NATIVE_BLOCH_FALLBACK"

    ir_after = dag_zz_fuse(ir_before)
    ana_after = count_effective_zz_cuts(ir_after)
    assert ana_after.effective_cuts <= 3
    assert ana_after.predicted_execution_mode == "HYBRID_CIRCUIT_CUTTING"

    # Exact Frobenius unitary equivalence < 1e-12 (including global phase!)
    u_before = ir_before.unitary_matrix()
    u_after = ir_after.unitary_matrix()
    frob_err = float(np.linalg.norm(u_before - u_after))
    assert frob_err < 1e-12, f"dag_zz_fuse altered unitary by {frob_err}"

    # Verify @dag_zz_fuse works cleanly as a QNode decorator
    dev = device("default.statevector", wires=3)

    @qnode(dev)
    def base_q():
        RY(0.41, 0)
        CNOT([0, 1])
        RZ(0.31, 0)
        RZ(0.42, 1)
        CNOT([0, 1])
        CNOT([1, 0])
        RZ(0.58, 0)
        CNOT([1, 0])
        return expval(PauliZ(0) @ PauliZ(1))

    fused_q = dag_zz_fuse(base_q)
    assert abs(base_q() - fused_q()) < 1e-12


def test_bell_frame_diagonalize_exact_value_and_3x_circuit_reduction() -> None:
    heisenberg = (
        0.7 * (PauliX(0) @ PauliX(1))
        - 0.4 * (PauliY(0) @ PauliY(1))
        + 0.9 * (PauliZ(0) @ PauliZ(1))
    )
    stats = count_bell_frame_groups(heisenberg, num_qubits=2)
    assert stats["qwc_groups"] == 3
    assert stats["bell_frame_groups"] == 1
    assert stats["bell_circuits"] == 1

    dev = device("default.statevector", wires=2)

    @qnode(dev)
    def raw_heis(theta: float, phi: float):
        RY(theta, 0)
        RX(phi, 1)
        CNOT([0, 1])
        IsingZZ(0.45, [0, 1])
        return expval(heisenberg)

    @bell_frame_diagonalize
    @qnode(dev)
    def bell_heis(theta: float, phi: float):
        RY(theta, 0)
        RX(phi, 1)
        CNOT([0, 1])
        IsingZZ(0.45, [0, 1])
        return expval(heisenberg)

    for th, ph in [(0.0, 0.0), (0.7, -0.4), (math.pi / 2, 1.1)]:
        assert abs(raw_heis(th, ph) - bell_heis(th, ph)) < 1e-12

    # Check direct tape API produces exactly 1 Bell tape with Delta k_cut == 0
    tape = raw_heis.construct_tape(0.7, -0.4)
    k_before = tape.cut_analysis().effective_cuts
    sub_tapes, _ = bell_frame_diagonalize(tape)
    assert len(sub_tapes) == 1
    # Appending DestructiveBellMap adds 1 CX + 1 H on a non-Clifford circuit (0 non-Clifford rotations added!)
    assert sub_tapes[0].cut_analysis().non_clifford_rotations == tape.cut_analysis().non_clifford_rotations


def test_spatial_multiplex_336q_clifford_and_non_clifford_cut_bin_packing() -> None:
    # 1. Pack 84 disjoint 4-qubit Clifford circuits (= 336 wires!) into 1 single job
    cliff_irs: list[QuantumCircuitIR] = []
    expected_patterns: list[set[str]] = []
    for idx in range(84):
        if idx % 2 == 0:
            # Deterministic |1010> (wire 0=1, wire 1=0, wire 2=1, wire 3=0) -> little-endian "0101"
            ir = QuantumCircuitIR(4, [("x", 0), ("x", 2)], name=f"cliff_det_{idx}")
            expected_patterns.append({"0101"})
        else:
            # 2 Bell pairs on (0,1) and (2,3): little-endian valid outcomes {"0000", "0011", "1100", "1111"}
            ir = QuantumCircuitIR(4, [("h", 0), ("cx", 0, 1), ("h", 2), ("cx", 2, 3)], name=f"cliff_bell_{idx}")
            expected_patterns.append({"0000", "0011", "1100", "1111"})
        cliff_irs.append(ir)

    batches = spatial_multiplex(cliff_irs, max_wires=336, max_cuts=5)
    assert len(batches) == 1
    b0 = batches[0]
    assert b0.total_wires == 336
    assert b0.total_effective_cuts == 0
    assert b0.execution_mode == "NATIVE_CLIFFORD_MBQC"
    assert len(b0.slices) == 84

    # Simulate the full 336Q multiplexed batch on CliffordTableau and verify exact unpacked marginals!
    tab = CliffordTableau(336)
    for g in b0.combined_ir.gates:
        tab.apply_ir_gate(g)
    rng = np.random.default_rng(99)
    bits = tab.sample_bitstrings(range(336), shots=32, rng=rng)
    combined_counts_little: dict[str, int] = {}
    for row in bits:
        key = "".join("1" if bit else "0" for bit in row[::-1])
        combined_counts_little[key] = combined_counts_little.get(key, 0) + 1

    unpacked = unpack_multiplexed_counts(combined_counts_little, b0.slices, 336, bit_order="little")
    for sl, sub_c in zip(b0.slices, unpacked):
        assert sum(sub_c.values()) == 32
        assert set(sub_c.keys()).issubset(expected_patterns[sl.tape_index])

    # 2. Non-Clifford batch: 6 circuits with k_eff in [3, 2, 2, 1, 1, 1] -> total cuts = 10 -> packs into 2 bins (5 + 5)!
    nc_irs = [
        # k_eff = 3 (3 fused ZZ)
        QuantumCircuitIR(4, [("ry", 0, 0.3), ("cx", 0, 1), ("rz", 1, 0.4), ("cx", 0, 1), ("cx", 1, 2), ("rz", 2, 0.5), ("cx", 1, 2), ("cx", 2, 3), ("rz", 3, 0.6), ("cx", 2, 3)], name="k3"),
        # k_eff = 2
        QuantumCircuitIR(3, [("ry", 0, 0.2), ("cx", 0, 1), ("rz", 1, 0.3), ("cx", 0, 1), ("cx", 1, 2), ("rz", 2, 0.4), ("cx", 1, 2)], name="k2a"),
        QuantumCircuitIR(3, [("ry", 0, 0.5), ("cx", 0, 1), ("rz", 1, 0.6), ("cx", 0, 1), ("cx", 1, 2), ("rz", 2, 0.7), ("cx", 1, 2)], name="k2b"),
        # k_eff = 1 x 3
        QuantumCircuitIR(2, [("ry", 0, 0.4), ("cx", 0, 1), ("rz", 1, 0.5), ("cx", 0, 1)], name="k1a"),
        QuantumCircuitIR(2, [("ry", 0, 0.6), ("cx", 0, 1), ("rz", 1, 0.2), ("cx", 0, 1)], name="k1b"),
        QuantumCircuitIR(2, [("x", 0), ("ry", 1, 0.0001), ("cx", 0, 1), ("rz", 1, 0.3), ("cx", 0, 1)], name="k1c"),
    ]
    planner = Planck2ExecutionPlanner(max_wires=336, max_cuts=5, fuse_zz=True, allow_bloch_fallback=False)
    nc_batches = planner.plan(nc_irs)
    assert len(nc_batches) == 2
    assert all(b.total_effective_cuts <= 5 for b in nc_batches)
    assert all(b.execution_mode == "HYBRID_CIRCUIT_CUTTING" for b in nc_batches)
    assert planner.last_plan_summary["fallback_jobs"] == 0
    assert planner.last_plan_summary["compression_ratio"] == pytest.approx(3.0)

    # Execute non-Clifford multiplexed plan on RecordedReplayBackend and verify unpacked counts!
    replay = RecordedReplayBackend(seed=1234)
    unpacked_list = planner.execute(nc_irs, replay, shots=128)
    assert len(unpacked_list) == len(nc_irs)
    for ir, c_dict in zip(nc_irs, unpacked_list):
        assert sum(c_dict.values()) == 128
        assert all(len(k) == ir.num_qubits for k in c_dict)


def test_zne_readout_mitigation_and_cut_circuit_decompose() -> None:
    # 1. Verify noiseless folding preserves exact unitary < 1e-12
    with CircuitTape(num_wires=2) as base_t:
        RY(0.6, 0)
        CNOT([0, 1])
        RZ(0.4, 1)
    u_base = base_t.to_circuit_ir().unitary_matrix()
    for sf in (1.0, 2.0, 3.0, 5.0):
        u_fold = fold_global(base_t, sf).to_circuit_ir().unitary_matrix()
        assert np.linalg.norm(u_base - u_fold) < 1e-12

    # 2. Verify ZNE strictly reduces depolarizing noise bias on default.mixed
    dev_ideal = device("default.statevector", wires=2)
    dev_noisy = device("default.mixed", wires=2, noise_p=0.04)

    def _body():
        RY(0.4, 0)
        CNOT([0, 1])
        RY(0.3, 1)
        CNOT([0, 1])
        return expval(PauliZ(0) @ PauliZ(1))

    ideal_val = qnode(dev_ideal)(_body)()
    noisy_val = qnode(dev_noisy)(_body)()
    zne_rich = zne(scale_factors=(1.0, 3.0, 5.0), extrapolator="richardson")(qnode(dev_noisy)(_body))()
    zne_lin = zero_noise_extrapolation(scale_factors=(1.0, 3.0), extrapolator="linear")(qnode(dev_noisy)(_body))()

    err_noisy = abs(noisy_val - ideal_val)
    err_rich = abs(zne_rich - ideal_val)
    err_lin = abs(zne_lin - ideal_val)
    assert err_noisy > 0.05
    assert err_rich < err_noisy * 0.25
    assert err_lin < err_noisy

    # 3. Verify readout_mitigation recovers exact probabilities under asymmetric SPAM matrix
    m0 = np.array([[0.96, 0.09], [0.04, 0.91]], dtype=np.float64)
    m1 = np.array([[0.95, 0.07], [0.05, 0.93]], dtype=np.float64)
    m_full = np.kron(m0, m1)
    p_true = np.array([0.45, 0.15, 0.05, 0.35], dtype=np.float64)
    p_noisy = m_full @ p_true

    p_rec = readout_mitigation([m0, m1], p_noisy)
    assert np.linalg.norm(p_rec - p_true) < 1e-12

    # Simplex projection under over-inverted finite-shot noise
    p_pert = m_full @ np.array([1.0, 0.0, 0.0, 0.0]) + np.array([-0.03, 0.01, 0.01, 0.01])
    p_proj = readout_mitigation(m_full, p_pert, project_simplex=True)
    assert np.all(p_proj >= -1e-15)
    assert abs(float(np.sum(p_proj)) - 1.0) < 1e-12

    # Decorator mode on QNode
    @readout_mitigation(m_full)
    @qnode(dev_ideal)
    def probs_circ():
        Hadamard(0)
        CNOT([0, 1])
        return probs([0, 1])

    p_dec = probs_circ()
    assert p_dec.shape == (4,)
    assert np.all(p_dec >= 0.0) and abs(float(np.sum(p_dec)) - 1.0) < 1e-12

    # 4. Analytical cut_circuit_decompose overhead report (9^{k_wire})
    report = cut_circuit_decompose(base_t, cut_wires=[0, 1])
    assert report.wire_cuts == 2
    assert report.wire_cut_sampling_overhead == pytest.approx(81.0)
    assert report.wire_cut_locc_overhead == pytest.approx(16.0)
    assert report.planck2_feasible is True


def test_ojanvu_runtime_service_session_batch_pass_manager_and_bell_estimator() -> None:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp

    service = OjanvuRuntimeService(max_session_shots=9500)
    replay_b = service.backend("planck2_replay")
    assert replay_b.name == "ojanvu_planck2_replay"
    assert len(service.backends(simulator=True)) == 1

    # 1. generate_planck2_pass_manager: Qiskit transpilation + dag_zz_fuse + cut guard
    qc_interleaved = QuantumCircuit(2)
    qc_interleaved.ry(0.5, 0)
    qc_interleaved.cx(0, 1)
    qc_interleaved.rz(0.3, 0)
    qc_interleaved.rz(0.4, 1)
    qc_interleaved.cx(0, 1)
    qc_interleaved.cx(1, 0)
    qc_interleaved.rz(0.6, 0)
    qc_interleaved.cx(1, 0)

    pm = generate_planck2_pass_manager(optimization_level=3, backend=replay_b)
    opt_qc = pm.run(qc_interleaved)
    assert pm.last_cut_analysis is not None
    assert pm.last_cut_analysis.effective_cuts == 1
    assert pm.last_cut_analysis.predicted_execution_mode == "HYBRID_CIRCUIT_CUTTING"
    u_orig = QuantumCircuitIR.from_qiskit(qc_interleaved).unitary_matrix()
    u_opt = QuantumCircuitIR.from_qiskit(opt_qc).unitary_matrix()
    # Global phase invariant check after Qiskit transpile
    overlap = np.vdot(u_orig, u_opt)
    assert np.linalg.norm(u_orig * (overlap / abs(overlap)) - u_opt) < 1e-11

    # 2. Session + BellFrameEstimatorV2 (3x fewer measurement circuits on Heisenberg / H2!)
    bell_qc = QuantumCircuit(2)
    bell_qc.h(0)
    bell_qc.cx(0, 1)
    heis_op = SparsePauliOp.from_list([("XX", 0.7), ("YY", -0.4), ("ZZ", 0.9), ("II", 0.2)])
    # Exact value on |Phi+>: 0.7*(+1) - 0.4*(-1) + 0.9*(+1) + 0.2 = 2.2

    with Session(backend=replay_b, service=service) as session:
        assert session.status() == "Open"
        bf_est = BellFrameEstimatorV2(mode=session, default_shots=512, bell_frame_grouping=True)
        qwc_est = OjanvuEstimatorV2(replay_b, default_shots=512)

        bf_res = bf_est.run([(bell_qc, heis_op)]).result()[0]
        qwc_res = qwc_est.run([(bell_qc, heis_op)]).result()[0]

        assert bf_res.metadata["num_bell_groups"] == 1
        assert bf_res.metadata["total_measurement_circuits"] == 1
        assert qwc_res.metadata["num_qwc_groups"] == 3
        assert abs(float(bf_res.data.evs) - 2.2) < 1e-9
        assert abs(float(qwc_res.data.evs) - 2.2) < 1e-9

        sampler = RuntimeSamplerV2(mode=session, default_shots=128)
        s_res = sampler.run([bell_qc]).result()[0]
        assert sum(s_res.get_counts().values()) == 128
    assert session.status() == "Closed"

    # 3. Batch with spatial multiplexing compresses 4 circuits into 1 multiplexed job
    c_list = [bell_qc.copy() for _ in range(4)]
    with Batch(backend=replay_b, service=service, spatial_multiplex=True) as batch:
        job = batch.run(c_list, shots=128)
        res = job.result()
        assert batch.last_plan_summary["multiplexed_jobs"] == 1
        assert batch.last_plan_summary["compression_ratio"] == pytest.approx(4.0)
        for i in range(4):
            cts = res.get_counts(i)
            assert isinstance(cts, dict)
            assert sum(cts.values()) == 128
            assert set(cts.keys()).issubset({"00", "11"})


def test_optical_ising_solver_and_block_optical_linear_solver_d52_and_d104() -> None:
    replay = RecordedReplayBackend(seed=2026)

    # 1. OpticalIsingSolver upper-triangle normalization & exact ground state
    # 6-spin antiferromagnetic ring: symmetric J with J[i, (i+1)%6] = +0.5 -> s^T J s = sum_{edges} s_i s_j
    n_spins = 6
    j_sym = np.zeros((n_spins, n_spins), dtype=np.float64)
    for i in range(n_spins):
        j = (i + 1) % n_spins
        j_sym[i, j] += 0.5
        j_sym[j, i] += 0.5
    h_vec = np.array([-0.2, 0.2, -0.2, 0.2, -0.2, 0.2], dtype=np.float64)

    j_ut, offset = OpticalIsingSolver.normalize_upper_triangle(j_sym)
    assert np.allclose(np.tril(j_ut), 0.0)
    assert offset == 0.0
    # Verify exact energy equivalence s^T J_ut s == s^T J_sym s across random spin configs
    rng = np.random.default_rng(5)
    for _ in range(10):
        s = rng.choice([-1.0, 1.0], size=n_spins)
        assert abs(float(s @ j_ut @ s) - float(s @ j_sym @ s)) < 1e-12

    ising_solver = OpticalIsingSolver(shots=20, annealing_steps=30, seed=7)
    res_replay = ising_solver.solve(j_sym, h_vec, backend=replay)
    res_sa = ising_solver.solve(j_sym, h_vec, backend=None)
    # Exact ground state is alternating [+1, -1, +1, -1, +1, -1] with energy = -6 - 1.2 = -7.2
    assert res_replay.energy == pytest.approx(-7.2, abs=1e-9)
    assert res_sa.energy == pytest.approx(-7.2, abs=1e-9)
    assert res_replay.solver_mode == "OJANVU_OPTICAL_ISING"
    assert res_sa.solver_mode == "CLASSICAL_SA_FALLBACK"

    # 2. BlockOpticalLinearSolver at D = 52 and D = 104 (> 26 hardware ceiling!) on RecordedReplayBackend
    for dim in (52, 104):
        rng_lin = np.random.default_rng(1000 + dim)
        # Construct well-conditioned dense diagonally-dominant SPD system A = M^T M / dim + 4 I
        m_mat = rng_lin.normal(size=(dim, dim))
        a_mat = (m_mat.T @ m_mat) / float(dim) + 4.0 * np.eye(dim)
        x_true = rng_lin.normal(size=dim)
        b_vec = a_mat @ x_true

        solver = BlockOpticalLinearSolver(
            block_size=26,
            max_sweeps=8,
            max_inner_rounds=2,
            iters_per_round=5,
            tol=1e-6,
        )
        res = solver.solve(a_mat, b_vec, backend=replay, name=f"block_test_d{dim}")
        assert res.dimension == dim
        assert res.num_blocks == dim // 26
        assert res.final_relative_residual < 1e-5, (
            f"D={dim} residual {res.final_relative_residual:.3e} >= 1e-5; history={res.residual_history}"
        )
        assert np.linalg.norm(res.x - x_true) / np.linalg.norm(x_true) < 1e-4
        assert res.solver_mode == "OJANVU_BLOCK_OPTICAL_FGMRES"
        # Verify monotonic non-increasing residual trajectory
        for r_prev, r_next in zip(res.residual_history, res.residual_history[1:]):
            assert r_next <= r_prev + 1e-12
