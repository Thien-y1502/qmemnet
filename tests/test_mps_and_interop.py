"""Comprehensive numerical & integration tests for 64Q MPS, OpenQASM 3.0, Multi-Vendor Interop, and Plugin Hub."""

from __future__ import annotations

import builtins
import copy
import json
import math
import time
from typing import Any

import numpy as np
import pytest

import qmemnet as qm
from qmemnet.backends import (
    AzureQuantumDeviceAdapter,
    BraketDeviceAdapter,
    MPSDevice,
    MPSState,
    PennyLaneDeviceAdapter,
    TranslatedPennyLaneCircuit,
    device,
    list_devices,
    openqasm3_to_tape,
    safe_eval_qasm3_angle,
    tape_to_openqasm3,
)
from qmemnet.core.resources import ResourceLedger, ShotBudgetExceededError, ShotBudgetGuard
from qmemnet.hub import (
    BenchmarkHarness,
    DomainApplication,
    LowShotWorkflowAudit,
    _ALGORITHM_REGISTRY,
    _APP_REGISTRY,
    _NATIVE_LAYER_REGISTRY,
    get_algorithm,
    get_app,
    get_native_layer,
    list_algorithms,
    list_apps,
    list_native_layers,
    register_algorithm,
    register_app,
    register_native_layer,
)
from qmemnet.qnode import CircuitTape


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _exact_schmidt_entropy_bits(sv: np.ndarray, cut_wire: int, n_wires: int) -> float:
    """Exact bipartite von Neumann entropy (base 2) across ``(cut_wire, cut_wire + 1)``."""
    left_dim = 1 << (cut_wire + 1)
    right_dim = 1 << (n_wires - cut_wire - 1)
    svals = np.linalg.svd(sv.reshape(left_dim, right_dim), compute_uv=False)
    probs = np.clip(svals * svals, 0.0, None)
    probs /= float(probs.sum())
    pos = probs[probs > 1e-15]
    return float(-np.sum(pos * np.log2(pos))) if pos.size else 0.0


def _tape_dense_unitary(tape: CircuitTape) -> np.ndarray:
    """Compute exact 2^n x 2^n unitary matrix of a small tape via StatevectorDevice."""
    from qmemnet.backends.statevector import apply_op_to_state

    n = tape.num_wires
    dim = 1 << n
    u = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        st = np.zeros(dim, dtype=np.complex128)
        st[col] = 1.0 + 0.0j
        for op in tape.operations:
            st = apply_op_to_state(st, op, n)
        u[:, col] = st
    return u


def _build_random_non_clifford_ops(n: int, rng: np.random.Generator) -> list[qm.Operation]:
    """Construct a rich non-Clifford circuit with non-adjacent 2Q & 3Q gates (unrecorded)."""
    ops: list[qm.Operation] = []
    with qm.ops.pause_recording():
        for q in range(n):
            ops.append(
                qm.Rot(
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                    q,
                    record=False,
                )
            )
        # Adjacent + non-adjacent (both u < v and u > v) entangling gates
        pairs = [
            (0, 1),
            (n - 1, 1),  # reversed non-adjacent
            (2, n - 2),  # forward non-adjacent
            (3, 0),      # reversed non-adjacent
            (1, 4),
            (n - 2, 2),
        ]
        for idx, (u, v) in enumerate(pairs):
            if u == v or u >= n or v >= n:
                continue
            if idx % 3 == 0:
                ops.append(qm.CNOT([u, v], record=False))
            elif idx % 3 == 1:
                ops.append(qm.IsingZZ(float(rng.uniform(-2.0, 2.0)), [u, v], record=False))
            else:
                ops.append(qm.CRX(float(rng.uniform(-2.0, 2.0)), [u, v], record=False))

        # Mix in 3-qubit gates + non-Clifford rotations
        if n >= 6:
            ops.append(qm.Toffoli([0, 3, 5], record=False))
            ops.append(qm.CSWAP([n - 1, 1, 4], record=False))
        for q in range(n):
            ops.append(qm.RY(float(rng.uniform(-math.pi, math.pi)), q, record=False))
            ops.append(qm.T(q, record=False))
            ops.append(qm.RZ(float(rng.uniform(-math.pi, math.pi)), q, record=False))
        for q in range(0, n - 1, 2):
            ops.append(qm.CRY(float(rng.uniform(-1.5, 1.5)), [q, q + 1], record=False))
        for q in range(1, n - 1, 2):
            ops.append(qm.IsingXX(float(rng.uniform(-1.5, 1.5)), [q + 1, q], record=False))
    return ops


# ---------------------------------------------------------------------------
# 1-7. MPS Simulator Tests (8Q/10Q Exact < 1e-12, 32Q & 64Q Fast, Sampling, Autograd)
# ---------------------------------------------------------------------------

def test_mps_exact_equivalence_8q_random_non_clifford() -> None:
    """8Q random non-Clifford circuit (non-adjacent CX/IsingZZ/Rot/CRX/Toffoli/CSWAP): MPS == SV < 1e-12."""
    n = 8
    rng = np.random.default_rng(202601)
    ops = _build_random_non_clifford_ops(n, rng)
    ham = (
        0.75 * (qm.X(0) @ qm.Z(3) @ qm.Y(7))
        - 0.42 * (qm.Y(1) @ qm.Y(5))
        + 0.31 * (qm.Z(2) @ qm.X(6))
        + 0.19 * qm.Z(4)
        - 0.25 * qm.I(0)
    )

    dev_sv = device("default.statevector", wires=n)
    dev_mps = device("default.mps", wires=n, chi_max=64, cutoff=1e-15)

    assert "default.mps" in list_devices()

    tape_state = CircuitTape(ops=ops, measurements=[qm.state()], num_wires=n)
    sv_exact = dev_sv.execute(tape_state)
    sv_mps = dev_mps.execute(tape_state)
    assert np.linalg.norm(sv_exact - sv_mps) < 1e-12

    tape_obs = CircuitTape(
        ops=ops,
        measurements=[
            qm.expval(ham),
            qm.var(ham),
            qm.probs(wires=[0, 3, 7]),
            qm.bell_overlap([0, 1], [4, 5]),
        ],
        num_wires=n,
    )
    ev_sv, var_sv, p_sv, ov_sv = dev_sv.execute(tape_obs)
    ev_mps, var_mps, p_mps, ov_mps = dev_mps.execute(tape_obs)

    assert abs(ev_sv - ev_mps) < 1e-12
    assert abs(var_sv - var_mps) < 1e-12
    assert np.max(np.abs(p_sv - p_mps)) < 1e-12
    assert abs(ov_sv - ov_mps) < 1e-12

    mps_state = dev_mps.mps_for_tape(tape_state)
    assert mps_state.total_truncation_error < 1e-12
    for cut in range(n - 1):
        s_exact = _exact_schmidt_entropy_bits(sv_exact, cut, n)
        s_mps = mps_state.entanglement_entropy(cut)
        assert abs(s_exact - s_mps) < 1e-12


def test_mps_exact_equivalence_10q_random_non_clifford() -> None:
    """10Q random non-Clifford circuit: MPS (chi_max=64) matches Statevector to < 1e-12 on all metrics."""
    n = 10
    rng = np.random.default_rng(202602)
    ops = _build_random_non_clifford_ops(n, rng)
    ham = (
        0.6 * (qm.Z(0) @ qm.X(4) @ qm.Z(9))
        + 0.35 * (qm.X(1) @ qm.Y(2) @ qm.Y(8))
        - 0.5 * (qm.Z(3) @ qm.Z(6))
        + 0.22 * qm.X(5)
    )

    dev_sv = device("default.statevector", wires=n)
    dev_mps = device("default.mps", wires=n, chi_max=64, cutoff=1e-15)

    tape_sv = CircuitTape(ops=ops, measurements=[qm.state()], num_wires=n)
    sv_exact = dev_sv.execute(tape_sv)
    sv_mps = dev_mps.execute(tape_sv)
    assert np.linalg.norm(sv_exact - sv_mps) < 1e-12

    tape_eval = CircuitTape(
        ops=ops,
        measurements=[qm.expval(ham), qm.var(ham), qm.purity(wires=[0, 1, 2, 3])],
        num_wires=n,
    )
    ev_sv, var_sv, pur_sv = dev_sv.execute(tape_eval)
    ev_mps, var_mps, pur_mps = dev_mps.execute(tape_eval)

    assert abs(ev_sv - ev_mps) < 1e-12
    assert abs(var_sv - var_mps) < 1e-12
    assert abs(pur_sv - pur_mps) < 1e-12

    mps_state = dev_mps.mps_for_tape(tape_sv)
    assert mps_state.total_truncation_error < 1e-12
    for cut in range(n - 1):
        s_exact = _exact_schmidt_entropy_bits(sv_exact, cut, n)
        s_mps = mps_state.entanglement_entropy(cut)
        assert abs(s_exact - s_mps) < 1e-12


def test_mps_ferris_vidal_sampling_statistical_exactness() -> None:
    """Ferris-Vidal conditional sampling matches exact statevector distribution within tight statistical TVD."""
    n = 6
    rng = np.random.default_rng(77)
    ops = _build_random_non_clifford_ops(n, rng)
    shots = 16384

    dev_sv = device("default.statevector", wires=n)
    dev_mps = device("default.mps", wires=n, chi_max=32, shots=shots, seed=12345)

    exact_probs = dev_sv.execute(CircuitTape(ops=ops, measurements=[qm.probs()], num_wires=n))
    sampled_counts = dev_mps.execute(CircuitTape(ops=ops, measurements=[qm.counts()], num_wires=n))
    assert sum(sampled_counts.values()) == shots

    emp_probs = np.zeros(1 << n, dtype=np.float64)
    for bstr, cnt in sampled_counts.items():
        assert len(bstr) == n
        emp_probs[int(bstr, 2)] = cnt / float(shots)

    tvd = 0.5 * float(np.sum(np.abs(exact_probs - emp_probs)))
    assert tvd < 0.025


def _build_brickwork_qcnn_tape(n: int, seed: int) -> tuple[CircuitTape, qm.Hamiltonian]:
    """Build a multi-scale non-Clifford brickwork + QCNN-style pooling tape on ``n`` qubits."""
    rng = np.random.default_rng(seed)
    ops: list[qm.Operation] = []
    with qm.ops.pause_recording():
        # Encoding layer
        for q in range(n):
            ops.append(qm.RY(float(rng.uniform(-1.0, 1.0)), q, record=False))
            ops.append(qm.RZ(float(rng.uniform(-1.0, 1.0)), q, record=False))
        # Brickwork convolution layer 1 (even then odd bonds)
        for q in range(0, n - 1, 2):
            ops.append(qm.IsingZZ(float(rng.uniform(-0.8, 0.8)), [q, q + 1], record=False))
            ops.append(qm.RY(float(rng.uniform(-0.6, 0.6)), q, record=False))
            ops.append(qm.RX(float(rng.uniform(-0.6, 0.6)), q + 1, record=False))
        for q in range(1, n - 1, 2):
            ops.append(qm.CNOT([q, q + 1], record=False))
            ops.append(qm.RZ(float(rng.uniform(-0.7, 0.7)), q + 1, record=False))
            ops.append(qm.RY(float(rng.uniform(-0.5, 0.5)), q, record=False))
        # QCNN pooling layer 1 (stride-2 controlled rotations)
        for q in range(0, n - 1, 2):
            ops.append(qm.CRX(float(rng.uniform(-0.6, 0.6)), [q, q + 1], record=False))
        # QCNN coarse convolution layer 2 (stride-2 on surviving wires 1, 3, 5, ...)
        for q in range(1, n - 2, 4):
            ops.append(qm.IsingZZ(float(rng.uniform(-0.5, 0.5)), [q, q + 2], record=False))
            ops.append(qm.RY(float(rng.uniform(-0.4, 0.4)), q + 2, record=False))
        # QCNN pooling layer 2 (stride-4)
        for q in range(3, n - 4, 8):
            ops.append(qm.CRZ(float(rng.uniform(-0.5, 0.5)), [q, q + 4], record=False))

    ham = (
        0.5 * (qm.Z(0) @ qm.Z(1))
        + 0.35 * (qm.X(n // 2 - 1) @ qm.X(n // 2))
        - 0.4 * (qm.Z(0) @ qm.Z(n - 1))
        + 0.25 * qm.Y(n - 1)
    )
    tape = CircuitTape(ops=ops, measurements=[qm.expval(ham)], num_wires=n, name=f"qcnn_{n}q")
    return tape, ham


def test_mps_32q_non_clifford_brickwork_and_qcnn_sampling() -> None:
    """32Q non-Clifford brickwork + QCNN executes exact expval + Ferris-Vidal sampling cleanly in < 5s."""
    n = 32
    chi_max = 32
    tape, ham = _build_brickwork_qcnn_tape(n, seed=3200)
    dev = device("default.mps", wires=n, chi_max=chi_max, cutoff=1e-10, seed=3201)

    t0 = time.perf_counter()
    ev = dev.execute(tape)
    mps = dev.last_state
    assert mps is not None
    ent_mid = mps.entanglement_entropy(n // 2 - 1)
    counts = mps.sample_bitstrings(shots=512, rng=np.random.default_rng(3202))
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0
    assert math.isfinite(ev)
    assert abs(ev) <= sum(abs(c) for c in ham.coeffs) + 1e-9
    assert mps.max_bond_dim <= chi_max
    assert ent_mid >= 0.0
    assert sum(counts.values()) == 512
    assert all(len(b) == n for b in counts)


def test_mps_64q_non_clifford_brickwork_and_qcnn_sampling() -> None:
    """64Q non-Clifford brickwork + QCNN executes exact expval + Ferris-Vidal sampling cleanly in < 5s."""
    n = 64
    chi_max = 32
    tape, ham = _build_brickwork_qcnn_tape(n, seed=6400)
    dev = device("default.mps", wires=n, chi_max=chi_max, cutoff=1e-10, seed=6401)

    t0 = time.perf_counter()
    ev = dev.execute(tape)
    mps = dev.last_state
    assert mps is not None
    ent_mid = mps.entanglement_entropy(31)
    counts = mps.sample_bitstrings(shots=512, rng=np.random.default_rng(6402))
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"64Q MPS execution + sampling took {elapsed:.2f}s (> 5s)"
    assert math.isfinite(ev)
    assert abs(ev) <= sum(abs(c) for c in ham.coeffs) + 1e-9
    assert mps.max_bond_dim <= chi_max
    assert ent_mid > 0.0
    assert sum(counts.values()) == 512
    assert all(len(b) == 64 for b in counts)

    # Confirm dense 2^64 statevector is strictly refused (never materializes 2^n!)
    with pytest.raises(ValueError, match="cap is 14 qubits"):
        mps.to_statevector()


def test_mps_64q_ghz_exact_and_truncation_tracking() -> None:
    """64Q GHZ has exact bond dim 2, entropy 1.0 bit, <X^64>=1.0; small chi_max tracks truncation error."""
    n = 64
    mps = MPSState(n, chi_max=16)
    with qm.ops.pause_recording():
        mps.apply_op(qm.H(0, record=False))
        for q in range(n - 1):
            mps.apply_op(qm.CNOT([q, q + 1], record=False))

    assert mps.max_bond_dim == 2
    assert mps.total_truncation_error == 0.0
    assert abs(mps.expval_pauli_word({0: "Z", 63: "Z"}) - 1.0) < 1e-12
    assert abs(mps.expval_pauli_word({q: "X" for q in range(n)}) - 1.0) < 1e-12
    assert abs(mps.expval_pauli_word({31: "Z"})) < 1e-12
    assert abs(mps.entanglement_entropy(31) - 1.0) < 1e-12

    samples = mps.sample_bitstrings(256, rng=np.random.default_rng(99))
    assert set(samples.keys()).issubset({"0" * n, "1" * n})
    assert sum(samples.values()) == 256

    # Verify bounded chi_max truncation error tracking & preserved unit normalization
    rng = np.random.default_rng(55)
    ops_10 = _build_random_non_clifford_ops(10, rng)
    mps_trunc = MPSState(10, chi_max=4, cutoff=1e-12)
    for op in ops_10:
        mps_trunc.apply_op(op)
    assert mps_trunc.max_bond_dim <= 4
    assert mps_trunc.total_truncation_error > 0.0
    assert abs(mps_trunc.expval_pauli_word({}) - 1.0) < 1e-12


def test_mps_qnode_parameter_shift_and_midcircuit_reset() -> None:
    """@qnode on default.mps computes exact parameter-shift gradients matching statevector adjoint."""
    dev_sv = device("default.statevector", wires=4)
    dev_mps = device("default.mps", wires=4, chi_max=16)

    def ansatz(theta0: float, theta1: float, theta2: float) -> Any:
        qm.RY(theta0, 0)
        qm.RX(theta1, 1)
        qm.IsingZZ(theta2, [0, 3])
        qm.CNOT([1, 2])
        qm.CNOT([2, 3])
        return qm.expval(0.7 * (qm.Z(0) @ qm.Z(3)) + 0.3 * qm.X(2))

    q_sv = qm.qnode(dev_sv, diff_method="adjoint")(ansatz)
    q_mps = qm.qnode(dev_mps, diff_method="parameter-shift")(ansatz)

    params = (0.43, -0.87, 1.15)
    assert abs(q_sv(*params) - q_mps(*params)) < 1e-12

    jac_sv = q_sv._jacobian_tape(q_sv.construct_tape(*params))
    jac_mps = q_mps._jacobian_tape(q_mps.construct_tape(*params))
    assert np.max(np.abs(jac_sv - jac_mps)) < 1e-10

    # Mid-circuit reset collapses |+> back to |0> cleanly
    @qm.qnode(device("default.mps", wires=2, seed=42))
    def reset_circuit() -> Any:
        qm.H(0)
        qm.CNOT([0, 1])
        qm.MemoryReset(0)
        return qm.expval(qm.Z(0))

    assert abs(reset_circuit() - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 8-9. OpenQASM 3.0 Round-Trip Unitary Equivalence (< 1e-12) & AST Parser
# ---------------------------------------------------------------------------

def test_openqasm3_roundtrip_unitary_equivalence_1e12() -> None:
    """tape_to_openqasm3 -> openqasm3_to_tape preserves exact 2^n x 2^n unitary to < 1e-12."""
    n = 4
    with qm.ops.pause_recording():
        ops = [
            qm.H(0, record=False),
            qm.X(1, record=False),
            qm.Y(2, record=False),
            qm.Z(3, record=False),
            qm.S(0, record=False),
            qm.Sdg(1, record=False),
            qm.T(2, record=False),
            qm.Tdg(3, record=False),
            qm.SX(0, record=False),
            qm.RX(0.3141592653589793, 0, record=False),
            qm.RY(-1.2345678901234567, 1, record=False),
            qm.RZ(math.pi / 7.0, 2, record=False),
            qm.PhaseShift(0.7777777777777777, 3, record=False),
            qm.Rot(0.21, -0.53, 1.07, 1, record=False),
            qm.U3(0.62, -0.41, 0.93, 2, record=False),
            qm.CNOT([0, 1], record=False),
            qm.CY([1, 2], record=False),
            qm.CZ([2, 3], record=False),
            qm.SWAP([0, 3], record=False),
            qm.IsingZZ(0.9876543210987654, [0, 2], record=False),
            qm.IsingXX(-0.456789123456789, [1, 3], record=False),
            qm.IsingYY(0.321654987321654, [0, 1], record=False),
            qm.CRX(0.55, [0, 3], record=False),
            qm.CRY(-0.66, [2, 1], record=False),
            qm.CRZ(0.77, [3, 0], record=False),
            qm.CPhase(0.88, [1, 2], record=False),
            qm.Toffoli([0, 1, 3], record=False),
            qm.CSWAP([3, 0, 2], record=False),
        ]
    orig_tape = CircuitTape(ops=ops, measurements=[qm.counts()], num_wires=n, name="rt_4q")

    qasm3 = tape_to_openqasm3(orig_tape, include_measurements=True)
    assert qasm3.startswith("OPENQASM 3.0;\n")
    assert 'include "stdgates.inc";' in qasm3
    assert "qubit[4] q;" in qasm3
    assert "bit[4] c;" in qasm3
    assert "rzz(" in qasm3
    assert "c = measure q;" in qasm3

    rt_tape = openqasm3_to_tape(qasm3, name="parsed_4q")
    assert rt_tape.num_wires == n
    assert len(rt_tape.measurements) == 1
    assert rt_tape.measurements[0].return_type == "counts"

    u_orig = _tape_dense_unitary(orig_tape)
    u_rt = _tape_dense_unitary(rt_tape)
    err = float(np.linalg.norm(u_orig - u_rt))
    assert err < 1e-12, f"OpenQASM 3.0 round-trip unitary error {err:.3e} >= 1e-12"


def test_openqasm3_parser_ast_angles_comments_and_safety() -> None:
    """openqasm3_to_tape parses AST angle expressions, comments, broadcasts, per-wire measures, and rejects unsafe code."""
    qasm3_src = """
    // Test OpenQASM 3.0 script with block comments & arithmetic angles
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[3] q;
    bit[3] c;
    /* Broadcast Hadamard across q */
    h q;
    rx(pi / 4 + 0.5 * (pi / 2)) q[0];
    rzz(-tau / 8) q[0], q[2];
    cx q[1], q[2];
    c[0] = measure q[0];
    c[1] = measure q[1];
    c[2] = measure q[2];
    """
    tape = openqasm3_to_tape(qasm3_src)
    assert tape.num_wires == 3
    # 3 broadcast H + rx + rzz + cx = 6 ops
    assert len(tape.operations) == 6
    assert abs(float(tape.operations[3].params[0]) - (0.5 * math.pi)) < 1e-14
    assert abs(float(tape.operations[4].params[0]) - (-0.25 * math.pi)) < 1e-14
    assert tape.measurements[0].wires == (0, 1, 2)

    # Confirm AST angle evaluator rejects arbitrary code execution safely
    with pytest.raises(ValueError):
        safe_eval_qasm3_angle("__import__('os').system('echo pwn')")
    with pytest.raises(ValueError):
        safe_eval_qasm3_angle("1 / 0")


# ---------------------------------------------------------------------------
# 10-12. Multi-Vendor QPU Adapter Tests (PennyLane, Braket, Azure — 0 ext deps!)
# ---------------------------------------------------------------------------

def _simulate_qasm3_counts(
    qasm3: str,
    shots: int,
    *,
    bit_order: str,
    seed: int = 2026,
) -> dict[str, int]:
    """Exact offline QPU emulator executing an OpenQASM 3.0 string via MPSState."""
    tape = openqasm3_to_tape(qasm3)
    mps = MPSState(tape.num_wires, chi_max=32)
    for op in tape.operations:
        mps.apply_op(op)
    big_counts = mps.sample_bitstrings(shots, rng=np.random.default_rng(seed))
    if bit_order == "little":
        return {b[::-1]: c for b, c in big_counts.items()}
    return big_counts


def test_pennylane_device_adapter_mock_and_import_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """PennyLaneDeviceAdapter registers, translates & executes via mock device, and emits install hint if absent."""
    assert "pennylane.device" in list_devices()

    seen_scripts: list[TranslatedPennyLaneCircuit] = []

    class _MockPLDevice:
        name = "mock.pennylane.qubit"

        def execute(self, script: TranslatedPennyLaneCircuit) -> Any:
            seen_scripts.append(script)
            # Execute the translated OpenQASM 3.0 on QMemNet's exact statevector to return exact measurement
            tape = openqasm3_to_tape(script.openqasm3)
            tape.measurements = list(script.measurements)
            sv_dev = device("default.statevector", wires=script.num_wires)
            return sv_dev.execute(tape)

    guard = ShotBudgetGuard(max_shots=1000)
    pl_dev = device("pennylane.device", wires=2, shots=200, pl_device=_MockPLDevice(), budget_guard=guard)
    assert isinstance(pl_dev, PennyLaneDeviceAdapter)

    @qm.qnode(pl_dev)
    def bell_circ(theta: float) -> Any:
        qm.H(0)
        qm.CNOT([0, 1])
        qm.RZ(theta, 1)
        return qm.expval(qm.Z(0) @ qm.Z(1))

    val = bell_circ(0.42)
    assert abs(val - 1.0) < 1e-12
    assert len(seen_scripts) == 1
    assert seen_scripts[0].operations[0][0] == "Hadamard"
    assert guard.consumed_shots == 200
    assert pl_dev.last_receipt is not None and pl_dev.last_receipt["provider"] == "pennylane"

    # Simulate missing pennylane package -> must raise ImportError with clear install hint
    real_import = builtins.__import__

    def _block_pl(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pennylane" or name.startswith("pennylane."):
            raise ImportError("Simulated missing pennylane")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pl)
    with pytest.raises(ImportError, match="pip install pennylane"):
        PennyLaneDeviceAdapter(wires=2)


def test_braket_device_adapter_mock_budget_and_import_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """BraketDeviceAdapter executes OpenQASM 3.0 via mock device, enforces ShotBudgetGuard, and emits install hint."""
    assert "braket.device" in list_devices()

    submitted_qasm3: list[str] = []

    class _MockBraketResult:
        def __init__(self, counts: dict[str, int]) -> None:
            self.measurement_counts = counts

    class _MockBraketTask:
        def __init__(self, tid: str, counts: dict[str, int]) -> None:
            self.id = tid
            self._counts = counts

        def result(self) -> _MockBraketResult:
            return _MockBraketResult(self._counts)

    class _MockBraketDevice:
        name = "mock_braket_sv"

        def run(self, qasm3: str, shots: int = 1024) -> _MockBraketTask:
            submitted_qasm3.append(qasm3)
            counts = _simulate_qasm3_counts(qasm3, shots, bit_order="big", seed=100 + len(submitted_qasm3))
            return _MockBraketTask(f"arn:braket:mock:{len(submitted_qasm3)}", counts)

    guard = ShotBudgetGuard(max_shots=600)
    bk_dev = device(
        "braket.device",
        wires=2,
        shots=256,
        braket_device=_MockBraketDevice(),
        budget_guard=guard,
    )
    assert isinstance(bk_dev, BraketDeviceAdapter)

    # Bell state |Phi+>: <XX + ZZ - YY> == 3.0 collapsed into 1 single Bell-frame circuit!
    ham = (qm.X(0) @ qm.X(1)) + (qm.Z(0) @ qm.Z(1)) - (qm.Y(0) @ qm.Y(1))

    @qm.qnode(bk_dev)
    def bell_energy() -> Any:
        qm.H(0)
        qm.CNOT([0, 1])
        return qm.expval(ham)

    ev = bell_energy()
    assert abs(ev - 3.0) < 1e-12  # Bell-frame eigenstate |Phi+> has zero shot variance!
    assert len(submitted_qasm3) == 1
    assert "OPENQASM 3.0;" in submitted_qasm3[0]
    assert guard.consumed_shots == 256
    assert bk_dev.last_receipt is not None and bk_dev.last_receipt["provider"] == "amazon_braket"

    # Second call uses 512/600; third call must be blocked fail-closed by ShotBudgetGuard!
    bell_energy()
    assert guard.consumed_shots == 512
    with pytest.raises(ShotBudgetExceededError):
        bell_energy()

    # Simulate missing amazon-braket-sdk -> ImportError with install hint
    real_import = builtins.__import__

    def _block_braket(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "braket" or name.startswith("braket."):
            raise ImportError("Simulated missing braket")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_braket)
    with pytest.raises(ImportError, match="pip install amazon-braket-sdk"):
        BraketDeviceAdapter(wires=2)


def test_azure_device_adapter_mock_budget_and_import_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """AzureQuantumDeviceAdapter executes via mock target (counts & prob histogram), enforces budget & install hint."""
    assert "azure.device" in list_devices()

    class _MockAzureJob:
        def __init__(self, jid: str, payload: dict[str, Any]) -> None:
            self.id = jid
            self._payload = payload

        def get_results(self) -> dict[str, Any]:
            return self._payload

    class _MockAzureTarget:
        name = "ionq.simulator.mock"

        def __init__(self, *, as_prob_histogram: bool = False) -> None:
            self.as_prob_histogram = as_prob_histogram
            self.submissions: list[str] = []

        def submit(self, qasm3: str, shots: int = 1024) -> _MockAzureJob:
            self.submissions.append(qasm3)
            counts = _simulate_qasm3_counts(qasm3, shots, bit_order="little", seed=200 + len(self.submissions))
            if self.as_prob_histogram:
                # Azure QIR style "[b0, b1]" probability histogram
                tot = float(sum(counts.values()))
                hist = {str([int(ch) for ch in b]): c / tot for b, c in counts.items()}
                return _MockAzureJob(f"az-job-{len(self.submissions)}", {"histogram": hist})
            return _MockAzureJob(f"az-job-{len(self.submissions)}", counts)

    guard = ShotBudgetGuard(max_shots=500)
    target_prob = _MockAzureTarget(as_prob_histogram=True)
    az_dev = device(
        "azure.device",
        wires=2,
        shots=256,
        target=target_prob,
        budget_guard=guard,
    )
    assert isinstance(az_dev, AzureQuantumDeviceAdapter)

    @qm.qnode(az_dev)
    def ghz2_qnode() -> Any:
        qm.H(0)
        qm.CNOT([0, 1])
        return qm.expval(qm.Z(0) @ qm.Z(1)), qm.probs(wires=[0, 1])

    ev_zz, probs_vec = ghz2_qnode()
    assert abs(ev_zz - 1.0) < 1e-12
    assert abs(probs_vec[0] + probs_vec[3] - 1.0) < 1e-9
    assert probs_vec[1] < 1e-9 and probs_vec[2] < 1e-9
    assert len(target_prob.submissions) == 1  # shared Z-basis circuit reused for both expval(ZZ) and probs!
    assert guard.consumed_shots == 256
    assert az_dev.last_receipt is not None and az_dev.last_receipt["provider"] == "azure_quantum"

    # Second call (256 + 256 = 512 > 500) must be blocked by ShotBudgetGuard
    with pytest.raises(ShotBudgetExceededError):
        ghz2_qnode()

    # Simulate missing azure-quantum -> ImportError with install hint
    real_import = builtins.__import__

    def _block_azure(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "azure" or name.startswith("azure."):
            raise ImportError("Simulated missing azure-quantum")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_azure)
    with pytest.raises(ImportError, match="pip install azure-quantum"):
        AzureQuantumDeviceAdapter(wires=2)


# ---------------------------------------------------------------------------
# 13-16. Plugin Hub, LowShotWorkflowAudit & BenchmarkHarness SHA-256 Tests
# ---------------------------------------------------------------------------

class _DemoSpinChainApp(DomainApplication):
    """Concrete DomainApplication exercising MPS simulation & classical exact baseline."""

    app_name = "demo_ising_spin_chain"
    domain = "condensed_matter"
    description = "4-qubit transverse-field Ising variational energy estimator"
    supported_backends = ("default.statevector", "default.mps", "ojanvu.replay")

    def __init__(self, theta: float = 0.45, *, high_cuts: bool = False) -> None:
        self.theta = float(theta)
        self.high_cuts = bool(high_cuts)
        self._dev = device("default.mps", wires=4, chi_max=16)

    def build_tape(self, **kwargs: Any) -> CircuitTape:
        th = float(kwargs.get("theta", self.theta))
        with qm.ops.pause_recording():
            ops: list[qm.Operation] = [
                qm.RY(th, 0, record=False),
                qm.RY(th, 1, record=False),
                qm.RY(th, 2, record=False),
                qm.RY(th, 3, record=False),
                qm.IsingZZ(0.35, [0, 1], record=False),
                qm.IsingZZ(0.35, [2, 3], record=False),
            ]
            if self.high_cuts:
                for _ in range(4):
                    ops.append(qm.IsingZZ(0.21, [0, 1], record=False))
                    ops.append(qm.RY(0.33, 1, record=False))
                    ops.append(qm.IsingZZ(0.27, [1, 2], record=False))
                    ops.append(qm.RY(0.29, 2, record=False))
        ham = -(qm.Z(0) @ qm.Z(1)) - (qm.Z(2) @ qm.Z(3)) - 0.5 * (qm.X(0) + qm.X(1) + qm.X(2) + qm.X(3))
        return CircuitTape(ops=ops, measurements=[qm.expval(ham)], num_wires=4, name=self.app_name)

    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        tape = self.build_tape(**kwargs)
        energy = float(self._dev.execute(tape))
        return {
            "variational_energy": energy,
            "max_bond_dim": int(self._dev.last_max_bond_dim),
            "truncation_error": float(self._dev.last_truncation_error),
        }

    def benchmark_vs_classical(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # Exact ground-state energy of 4Q TFIM H = -Z0Z1 - Z2Z3 - 0.5*(X0+X1+X2+X3)
        ham = -(qm.Z(0) @ qm.Z(1)) - (qm.Z(2) @ qm.Z(3)) - 0.5 * (qm.X(0) + qm.X(1) + qm.X(2) + qm.X(3))
        eigs = np.linalg.eigvalsh(ham.matrix(wires=[0, 1, 2, 3]))
        exact_gs = float(eigs[0])
        q_energy = self.run(**kwargs)["variational_energy"]
        return {
            "classical_exact_ground_energy": exact_gs,
            "quantum_variational_energy": q_energy,
            "energy_gap": float(q_energy - exact_gs),
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="STATE_SINGLE_COPY",
            input_qubits=4,
            memory_qubits=0,
            copies_per_prediction=1,
            shots_per_prediction=256,
            two_qubit_gates=16 if self.high_cuts else 4,
            non_clifford_cuts=8 if self.high_cuts else 2,
            circuit_depth=12 if self.high_cuts else 4,
            execution_mode="MPS_TENSOR_NETWORK",
        )


def test_hub_universal_registries() -> None:
    """Universal registries for apps, algorithms, and native layers register, retrieve, list, and validate cleanly."""
    app_key = "_test_demo_spin_chain"
    alg_key = "_test_vqe_alg"
    layer_key = "_test_mps_layer"

    class _DummyAlg:
        pass

    class _DummyLayer:
        pass

    try:
        register_app(app_key, _DemoSpinChainApp)
        register_algorithm(alg_key, _DummyAlg)
        register_native_layer(layer_key, _DummyLayer)

        assert get_app(app_key) is _DemoSpinChainApp
        assert app_key in list_apps()
        assert get_algorithm(alg_key) is _DummyAlg
        assert alg_key in list_algorithms()
        assert get_native_layer(layer_key) is _DummyLayer
        assert layer_key in list_native_layers()

        # Type & lookup validation
        with pytest.raises(TypeError):
            register_app("bad_app", _DummyAlg)  # type: ignore[arg-type]
        with pytest.raises(KeyError):
            get_app("nonexistent_app_xyz")
        with pytest.raises(KeyError):
            get_algorithm("nonexistent_alg_xyz")
        with pytest.raises(KeyError):
            get_native_layer("nonexistent_layer_xyz")
    finally:
        _APP_REGISTRY.pop(app_key, None)
        _ALGORITHM_REGISTRY.pop(alg_key, None)
        _NATIVE_LAYER_REGISTRY.pop(layer_key, None)


def test_low_shot_workflow_audit_all_regimes() -> None:
    """LowShotWorkflowAudit classifies Clifford 336Q, Hybrid k<=5, Fallback k>5, and budget overruns accurately."""
    # 1. Pure Clifford 12Q QNode -> NATIVE_CLIFFORD_MBQC, 336 // 12 == 28 packed circuits/job
    dev12 = device("default.clifford", wires=12, shots=128)

    @qm.qnode(dev12)
    def clifford_12q() -> Any:
        qm.H(0)
        for i in range(11):
            qm.CNOT([i, i + 1])
        return qm.expval(qm.Z(0) @ qm.Z(11))

    rep_cliff = LowShotWorkflowAudit.inspect(clifford_12q)
    assert rep_cliff["num_wires"] == 12
    assert rep_cliff["effective_cuts"] == 0
    assert rep_cliff["predicted_planck2_mode"] == "NATIVE_CLIFFORD_MBQC"
    assert rep_cliff["fallback_risk"] == "NONE"
    assert rep_cliff["estimated_shots_per_run"] == 128
    assert rep_cliff["recommended_spatial_packing"]["circuits_per_job"] == 28
    assert rep_cliff["mps_local_feasible"] is True
    assert rep_cliff["verdict"] == "PASS_CLIFFORD_336Q"

    # 2. Hybrid 2-cut DomainApplication -> HYBRID_CIRCUIT_CUTTING, packing == 2 (floor(5/2))
    app_ok = _DemoSpinChainApp(high_cuts=False)
    rep_hyb = LowShotWorkflowAudit.inspect(app_ok, shots=256)
    assert rep_hyb["num_wires"] == 4
    assert rep_hyb["effective_cuts"] == 2
    assert rep_hyb["predicted_planck2_mode"] == "HYBRID_CIRCUIT_CUTTING"
    assert rep_hyb["fallback_risk"] == "LOW"
    assert rep_hyb["recommended_spatial_packing"]["circuits_per_job"] == 2
    assert rep_hyb["mps_local_feasible"] is True
    assert rep_hyb["verdict"] == "PASS_HYBRID_EXACT"

    # 3. High-cut fallback app -> NATIVE_BLOCH_FALLBACK, FAIL_BLOCK_FALLBACK
    app_bad = _DemoSpinChainApp(high_cuts=True)
    rep_bad = LowShotWorkflowAudit.inspect(app_bad, shots=256)
    assert rep_bad["effective_cuts"] > 5
    assert rep_bad["predicted_planck2_mode"] == "NATIVE_BLOCH_FALLBACK"
    assert rep_bad["fallback_risk"] == "CRITICAL"
    assert rep_bad["recommended_spatial_packing"]["circuits_per_job"] == 0
    assert rep_bad["verdict"] == "FAIL_BLOCK_FALLBACK"

    # 4. Budget exceeded guard
    rep_over = LowShotWorkflowAudit.inspect(app_ok, shots=256, num_evals=10, max_budget_shots=1000)
    assert rep_over["estimated_shots_per_run"] > 1000
    assert rep_over["verdict"] == "FAIL_BUDGET_EXCEEDED"


def test_benchmark_harness_domain_app_and_sha256_integrity() -> None:
    """BenchmarkHarness runs DomainApplication end-to-end and enforces tamper-evident SHA-256 integrity."""
    app = _DemoSpinChainApp(theta=0.65, high_cuts=False)
    harness = BenchmarkHarness(seed=2026, strict_preflight=True)

    rep1 = harness.run(app, dataset_meta={"benchmark": "4q_tfim_unit"})
    rep2 = harness.run(app, dataset_meta={"benchmark": "4q_tfim_unit"})

    # Validate schema & JSON serializability
    json_str = BenchmarkHarness.to_json(rep1)
    parsed = json.loads(json_str)
    assert parsed["schema_version"] == "qmemnet.benchmark.v3.0"
    assert parsed["application"]["app_name"] == "demo_ising_spin_chain"
    assert parsed["preflight_audit"]["verdict"] == "PASS_HYBRID_EXACT"
    assert parsed["resource_ledger"]["input_qubits"] == 4
    assert parsed["classical_comparison"]["energy_gap"] >= -1e-12

    # Deterministic input & output SHA-256 digests
    assert len(rep1["integrity"]["input_sha256"]) == 64
    assert len(rep1["integrity"]["output_sha256"]) == 64
    assert len(rep1["integrity"]["report_sha256"]) == 64
    assert rep1["integrity"]["input_sha256"] == rep2["integrity"]["input_sha256"]
    assert rep1["integrity"]["output_sha256"] == rep2["integrity"]["output_sha256"]
    assert BenchmarkHarness.verify_report_integrity(rep1) is True

    # Tampering any single metric breaks SHA-256 integrity check immediately
    tampered = copy.deepcopy(rep1)
    tampered["run_result"]["variational_energy"] += 1e-5
    assert BenchmarkHarness.verify_report_integrity(tampered) is False


def test_benchmark_harness_model_dataset_and_strict_preflight_block() -> None:
    """BenchmarkHarness supports (model, dataset) pairs and strict_preflight blocks fallback apps fail-closed."""
    # Strict preflight blocks high-cut app before spending any shots
    bad_app = _DemoSpinChainApp(high_cuts=True)
    strict_harness = BenchmarkHarness(seed=2026, strict_preflight=True)
    with pytest.raises(RuntimeError, match="FAIL_BLOCK_FALLBACK"):
        strict_harness.run(bad_app)

    # Model + dataset mode
    class _LinearSignModel:
        n_qubits = 2

        def __init__(self) -> None:
            self.w = np.zeros(2, dtype=np.float64)

        def fit(self, x: np.ndarray, y: np.ndarray) -> None:
            pos = x[y == 1].mean(axis=0)
            neg = x[y == 0].mean(axis=0)
            self.w = pos - neg

        def predict(self, x: np.ndarray) -> np.ndarray:
            return (x @ self.w >= 0.0).astype(np.int64)

    rng = np.random.default_rng(7)
    x_pos = rng.normal(loc=1.5, scale=0.3, size=(20, 2))
    x_neg = rng.normal(loc=-1.5, scale=0.3, size=(20, 2))
    dataset = {
        "X_train": np.vstack([x_pos[:15], x_neg[:15]]),
        "y_train": np.array([1] * 15 + [0] * 15),
        "X_test": np.vstack([x_pos[15:], x_neg[15:]]),
        "y_test": np.array([1] * 5 + [0] * 5),
    }

    report = BenchmarkHarness(seed=2026).run(_LinearSignModel(), dataset)
    assert report["run_result"]["metric_score"] == 1.0
    assert report["classical_comparison"]["classical_metric_score"] <= 0.6
    assert BenchmarkHarness.verify_report_integrity(report) is True


def test_mps_16q_two_copy_bell_overlap_and_32q_marginal_probs() -> None:
    """16Q interleaved two-copy bell_overlap via DestructiveBellMap+Ferris-Vidal is exact 1.0; 32Q marginal probs."""
    # Interleaved two identical copies of an 8Q entangled non-Clifford state:
    # Copy A on even wires [0, 2, ..., 14], Copy B on odd wires [1, 3, ..., 15] -> local Bell pairs, chi <= 8!
    dev16 = device("default.mps", wires=16, chi_max=16, shots=256, seed=1616)
    wires_a = list(range(0, 16, 2))
    wires_b = list(range(1, 16, 2))

    @qm.qnode(dev16)
    def two_copy_overlap() -> Any:
        for reg in (wires_a, wires_b):
            for j in range(8):
                qm.RY(0.31 * (j + 1), reg[j])
            for j in range(7):
                qm.CNOT([reg[j], reg[j + 1]])
                qm.RZ(0.19 * (j + 1), reg[j + 1])
        return qm.bell_overlap(wires_a, wires_b)

    ov = two_copy_overlap()
    # Identical pure copies have deterministic SWAP eigenvalue +1 on every single shot!
    assert abs(ov - 1.0) < 1e-12
    assert dev16.last_truncation_error < 1e-12

    # 32Q exact analytic marginal probabilities on a 3-wire subset (without ever building 2^32 vector!)
    dev32 = device("default.mps", wires=32, chi_max=16)

    @qm.qnode(dev32)
    def ghz32_marginal() -> Any:
        qm.H(0)
        for q in range(31):
            qm.CNOT([q, q + 1])
        return qm.probs(wires=[0, 15, 31])

    p3 = ghz32_marginal()
    assert p3.shape == (8,)
    assert abs(p3[0] - 0.5) < 1e-12
    assert abs(p3[7] - 0.5) < 1e-12
    assert float(np.sum(p3[1:7])) < 1e-12

    # Verify right_environments() yields identity on right-canonical suffix & unit norm at site 0
    mps = dev32.last_state
    assert mps is not None
    mps.move_center(10)
    renvs = mps.right_environments()
    assert len(renvs) == 32
    for k in range(10, 32):
        r_k = renvs[k]
        assert np.allclose(r_k, np.eye(r_k.shape[0], dtype=np.complex128), atol=1e-12)


def test_openqasm3_include_measurements_false_and_modifiers() -> None:
    """tape_to_openqasm3(include_measurements=False) with adjoint/ctrl modifiers round-trips < 1e-12."""
    with CircuitTape(num_wires=3, name="mod_3q") as tape:
        qm.H(0)
        qm.RX(0.73, 1)
        qm.adjoint(qm.T(0))
        qm.ctrl(qm.RY(0.91, 2), 0)
        qm.ctrl(qm.PauliZ(2), 1)
        qm.IsingZZ(-0.64, [1, 2])
    qasm3 = tape_to_openqasm3(tape, include_measurements=False)
    assert "\nbit[" not in qasm3
    assert "measure" not in qasm3

    rt = openqasm3_to_tape(qasm3)
    assert rt.measurements == []
    assert rt.num_wires == 3
    err = float(np.linalg.norm(_tape_dense_unitary(tape) - _tape_dense_unitary(rt)))
    assert err < 1e-12

