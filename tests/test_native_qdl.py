"""Comprehensive mathematical & functional test suite for QMemNet v3.0 Native Quantum-to-Quantum Deep Learning."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from qmemnet.backends import device, list_devices
from qmemnet.backends.statevector import StatevectorDevice
from qmemnet.core.state import StatePrepSpec, purified_bloch_state_spec
from qmemnet.measurements import expval
from qmemnet.native import (
    BuresDistanceLoss,
    DissipativeQNN,
    DissipativeQNNLayer,
    LowShotPreflightReport,
    MMDLoss,
    NativeQCNN,
    NativeQuantumTrainer,
    PureQuantumMemoryStack,
    PureQuantumStateAutoencoder,
    PureQuantumSwapAttention,
    PureStateFidelityLoss,
    QuantumBoltzmannMachine,
    QuantumBornMachine,
    QuantumChannelSequential,
    QuantumCircuitSequential,
    QuantumConvLayer,
    QuantumDiffusionModel,
    QuantumEquivariantLayer,
    QuantumPoolLayer,
    QuantumRelativeEntropyLoss,
    QuantumReservoirComputer,
    QuantumStateTensor,
    TensorNetworkNativeLayer,
    TraceDistanceLoss,
    preflight_low_shot_audit,
)
from qmemnet.ops import PauliZ, pause_recording


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _central_fd(fn, theta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    g = np.zeros_like(theta, dtype=np.float64)
    for k in range(theta.size):
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += eps
        tm[k] -= eps
        g[k] = (float(fn(tp)) - float(fn(tm))) / (2.0 * eps)
    return g


def _assert_valid_cptp_state(st: QuantumStateTensor, *, tol: float = 1e-11) -> None:
    rho = st.density_matrix()
    assert np.all(np.isfinite(rho))
    assert abs(complex(np.trace(rho)) - 1.0) <= tol
    assert float(np.max(np.abs(rho - rho.conj().T))) <= tol
    min_eig = float(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))[0])
    assert min_eig >= -tol, f"Non-PSD eigenvalue {min_eig}"


def _pauli_kron(n: int, paulis: dict[int, str]) -> np.ndarray:
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }
    acc = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for q in range(n):
        acc = np.kron(acc, mats[paulis.get(q, "I")])
    return acc


def _cluster_ising_ground_state(lam: float, h_z: float = 0.0) -> QuantumStateTensor:
    """Exact 4-qubit periodic Cluster-Ising SPT Hamiltonian ground state."""
    n = 4
    h_mat = np.zeros((16, 16), dtype=np.complex128)
    for i in range(n):
        h_mat -= (1.0 - lam) * _pauli_kron(n, {(i - 1) % n: "Z", i: "X", (i + 1) % n: "Z"})
        h_mat -= lam * _pauli_kron(n, {i: "X"})
        if abs(h_z) > 0.0:
            h_mat -= h_z * _pauli_kron(n, {i: "Z"})
    _, evecs = np.linalg.eigh(0.5 * (h_mat + h_mat.conj().T))
    return QuantumStateTensor.from_statevector(evecs[:, 0], normalize=True)


# ---------------------------------------------------------------------------
# 1. Zero Classical Linear Params & Pure-NumPy AST Architectural Invariant
# ---------------------------------------------------------------------------


def test_zero_classical_linear_params_across_all_native_models_and_ast() -> None:
    models = [
        QuantumConvLayer(4, ansatz="zz_brickwork"),
        QuantumConvLayer(4, ansatz="su4"),
        QuantumPoolLayer(4, mode="coherent_controlled"),
        QuantumPoolLayer(4, mode="zz_pool"),
        NativeQCNN(4),
        QuantumCircuitSequential([QuantumConvLayer(4), QuantumPoolLayer(4)]),
        DissipativeQNNLayer(2, 1),
        QuantumChannelSequential([DissipativeQNNLayer(2, 2), DissipativeQNNLayer(2, 1)]),
        DissipativeQNN([2, 2, 1]),
        PureQuantumMemoryStack(1, 1, n_layers=2),
        PureQuantumSwapAttention(n_qubits_per_token=1, n_tokens=3),
        QuantumBornMachine(4, n_layers=2),
        PureQuantumStateAutoencoder(3, 1, n_layers=2),
        QuantumBoltzmannMachine(3),
        QuantumDiffusionModel(2, n_steps=3),
        QuantumEquivariantLayer(4, symmetry="SU2"),
        QuantumReservoirComputer(3),
        TensorNetworkNativeLayer(4, architecture="mera"),
    ]
    for obj in models:
        assert obj.classical_linear_params == 0, f"{type(obj).__name__} violated 0 classical_linear_params"

    # AST static audit: ZERO nn.Linear references and ZERO top-level torch imports in src/qmemnet/native/
    native_dir = Path(__file__).resolve().parents[1] / "src" / "qmemnet" / "native"
    py_files = sorted(native_dir.glob("*.py"))
    assert len(py_files) == 10
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id != "Linear", f"Unexpected Linear reference in {path.name}"
            if isinstance(node, ast.Attribute):
                assert node.attr != "Linear", f"Unexpected .Linear attribute in {path.name}"
        for top in tree.body:
            if isinstance(top, ast.Import):
                assert all(not a.name.startswith("torch") for a in top.names), f"Top-level torch import in {path.name}"
            elif isinstance(top, ast.ImportFrom):
                assert not (top.module or "").startswith("torch"), f"Top-level torch import in {path.name}"


# ---------------------------------------------------------------------------
# 2. QuantumStateTensor Invariants, Partial Trace, Tensor, Unitary & Validation
# ---------------------------------------------------------------------------


def test_quantum_state_tensor_invariants_and_operations() -> None:
    # Pure Bell state (|00> + |11>)/sqrt(2)
    bell = QuantumStateTensor.from_statevector([1.0, 0.0, 0.0, 1.0], normalize=True)
    assert bell.num_qubits == 2
    assert bell.is_pure
    assert math.isclose(bell.purity(), 1.0, abs_tol=1e-12)
    assert math.isclose(bell.von_neumann_entropy(), 0.0, abs_tol=1e-12)
    _assert_valid_cptp_state(bell)

    # Partial trace of Bell state -> maximally mixed I/2 with entropy 1 bit & purity 0.5
    red0 = bell.partial_trace([0])
    assert red0.num_qubits == 1
    assert not red0.is_pure
    assert math.isclose(red0.purity(), 0.5, abs_tol=1e-12)
    assert math.isclose(red0.von_neumann_entropy(base=2.0), 1.0, abs_tol=1e-12)
    with pytest.raises(ValueError):
        red0.statevector()

    # Tensor product and non-sorted partial trace wire ordering
    q0 = QuantumStateTensor.from_basis("0")
    q1 = QuantumStateTensor.from_basis("1")
    prod = q0.tensor(q1)
    assert math.isclose(prod.fidelity(QuantumStateTensor.from_basis("01")), 1.0, abs_tol=1e-12)
    swapped = prod.partial_trace([1, 0])
    assert math.isclose(swapped.fidelity(QuantumStateTensor.from_basis("10")), 1.0, abs_tol=1e-12)

    # Local unitary evolution H on wire 0 -> |+1>
    h_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    evolved = prod.evolve_unitary(h_mat, wires=[0])
    expected_sv = np.kron([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], [0.0, 1.0])
    assert math.isclose(evolved.fidelity(QuantumStateTensor.from_statevector(expected_sv)), 1.0, abs_tol=1e-12)

    # StatePrepSpec constructor (both pure and purified mixed Bloch state)
    pure_spec = purified_bloch_state_spec(0.7, 0.4, purity=1.0)
    st_pure_spec = QuantumStateTensor.from_prep_spec(pure_spec)
    assert st_pure_spec.is_pure
    mixed_spec = purified_bloch_state_spec(0.7, 0.4, purity=0.72)
    st_mixed_spec = QuantumStateTensor.from_prep_spec(mixed_spec)
    assert not st_mixed_spec.is_pure
    assert math.isclose(st_mixed_spec.purity(), 0.72, abs_tol=1e-8)

    # Strict validation catches non-Hermitian, wrong-trace, and negative-eigenvalue matrices
    with pytest.raises(ValueError):
        QuantumStateTensor.from_density(np.array([[0.5, 0.2], [0.0, 0.5]], dtype=np.complex128))
    with pytest.raises(ValueError):
        QuantumStateTensor.from_density(np.array([[0.7, 0.0], [0.0, 0.5]], dtype=np.complex128))
    with pytest.raises(ValueError):
        QuantumStateTensor.from_density(np.array([[1.1, 0.0], [0.0, -0.1]], dtype=np.complex128))


# ---------------------------------------------------------------------------
# 3. QuantumCircuitSequential — Single Coherent Tape Across Multi-Backend Targets
# ---------------------------------------------------------------------------


def test_quantum_circuit_sequential_single_tape_and_backends() -> None:
    seq = QuantumCircuitSequential(
        [
            QuantumConvLayer(2, ansatz="zz_brickwork"),
            QuantumPoolLayer(2, mode="zz_pool"),
        ],
        device="default.statevector",
        apply_dag_fuse=True,
    )
    params = seq.init_params(seed=11)
    assert seq.classical_linear_params == 0
    assert seq.in_qubits == 2 and seq.out_qubits == 1

    specs = seq.specs(np.array([0.3, -0.4]), params)
    assert specs["inter_layer_collapses"] == 0
    assert specs["classical_linear_params"] == 0
    assert specs["effective_cuts"] == 2
    assert specs["predicted_execution_mode"] == "HYBRID_CIRCUIT_CUTTING"

    diagram = seq.draw(np.array([0.3, -0.4]), params)
    assert "q0:" in diagram and "q1:" in diagram

    # Exact parity between default.statevector, default.mixed, and default.mps (when registered)
    x_feat = np.array([0.3, -0.4])
    val_sv = float(seq.forward(x_feat, params, device="default.statevector"))
    val_mix = float(seq.forward(x_feat, params, device="default.mixed"))
    assert abs(val_sv - val_mix) < 1e-12
    if "default.mps" in list_devices():
        val_mps = float(seq.forward(x_feat, params, device="default.mps"))
        assert abs(val_sv - val_mps) < 1e-12

    # Compatible with ojanvu.replay (HYBRID_CIRCUIT_CUTTING, 0 Bloch fallback) and qiskit.backend
    val_oj = float(seq.forward(x_feat, params, device=device("ojanvu.replay", wires=2, shots=1024, seed=42)))
    val_qk = float(seq.forward(x_feat, params, device=device("qiskit.backend", wires=2, shots=1024)))
    assert abs(val_sv - val_oj) < 0.12
    assert abs(val_sv - val_qk) < 0.12


# ---------------------------------------------------------------------------
# 4. QuantumChannelSequential & DissipativeQNNLayer CPTP + Stinespring Exactness
# ---------------------------------------------------------------------------


def test_quantum_channel_sequential_cptp_and_stinespring_exactness() -> None:
    l1 = DissipativeQNNLayer(2, 2, ansatz="zz_brickwork")
    l2 = DissipativeQNNLayer(2, 1, ansatz="zz_brickwork")
    chan = QuantumChannelSequential([l1, l2])
    params = chan.init_params(seed=17)

    rho_in = QuantumStateTensor.from_statevector([0.4, -0.5j, 0.6, 0.3 + 0.2j], normalize=True)
    traj = chan.forward_trajectory(rho_in, params)
    assert len(traj) == 3
    assert [s.num_qubits for s in traj] == [2, 2, 1]
    for st in traj:
        _assert_valid_cptp_state(st)

    # Exact Stinespring dilation on 2 + 2 + 1 = 5 qubits matches density-channel forward to < 1e-12
    stine_tape = chan.to_stinespring_tape(params, input_prep=rho_in)
    assert stine_tape.num_wires == 5
    dm_stine = StatevectorDevice(wires=5, shots=None).execute(stine_tape)
    dm_chan = traj[-1].density_matrix()
    assert float(np.max(np.abs(dm_stine - dm_chan))) < 1e-12


# ---------------------------------------------------------------------------
# 5. DissipativeQNNLayer CPTP + Hilbert-Schmidt Adjoint Duality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ansatz", ["zz_brickwork", "hardware_efficient"])
def test_dqnn_layer_cptp_and_adjoint_duality(ansatz: str) -> None:
    layer = DissipativeQNNLayer(2, 1, ansatz=ansatz)
    params = layer.init_params(seed=21)
    rng = np.random.default_rng(5)

    # Random mixed input density matrix
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho_in = QuantumStateTensor.from_density((a @ a.conj().T) / np.trace(a @ a.conj().T))
    rho_out = layer.apply_to_state(rho_in, params)
    _assert_valid_cptp_state(rho_out)

    # Random Hermitian operator on output space
    b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    sigma = 0.5 * (b + b.conj().T)
    adj_sigma = layer.adjoint_channel(sigma, params)

    lhs = complex(np.trace(sigma @ rho_out.density_matrix()))
    rhs = complex(np.trace(adj_sigma @ rho_in.density_matrix()))
    assert abs(lhs - rhs) < 1e-12

    # Unitality of adjoint channel: E^dag(I_out) = I_in
    adj_eye = layer.adjoint_channel(np.eye(2, dtype=np.complex128), params)
    assert float(np.max(np.abs(adj_eye - np.eye(4, dtype=np.complex128)))) < 1e-12


# ---------------------------------------------------------------------------
# 6. DissipativeQNN Gradient Parity (Adjoint vs Finite-Diff vs Optional PyTorch)
# ---------------------------------------------------------------------------


def test_dqnn_gradient_parity_adjoint_fd_and_torch() -> None:
    dqnn = DissipativeQNN([2, 2, 1], ansatz="zz_brickwork")
    params = dqnn.init_params(seed=29)
    pairs = [
        (QuantumStateTensor.from_statevector([1, 0, 1j, 0], normalize=True), QuantumStateTensor.from_basis("0")),
        (QuantumStateTensor.from_statevector([0, 1, 0, -1], normalize=True), QuantumStateTensor.from_basis("1")),
    ]
    g_adj = dqnn.fidelity_gradient(pairs, params, method="adjoint")
    g_fd = dqnn.fidelity_gradient(pairs, params, method="finite_diff")
    assert float(np.max(np.abs(g_adj - g_fd))) < 1e-7

    torch = pytest.importorskip("torch")
    _ = torch
    g_torch = dqnn.fidelity_gradient(pairs, params, method="torch")
    assert float(np.max(np.abs(g_adj - g_torch))) < 1e-12


# ---------------------------------------------------------------------------
# 7. DissipativeQNN Learns Target Unitary to Fidelity > 0.92
# ---------------------------------------------------------------------------


def test_dqnn_learns_target_unitary_high_fidelity() -> None:
    dqnn = DissipativeQNN([1, 2, 1], ansatz="zz_brickwork")
    th, ph = 1.15, 0.65
    u_tgt = np.array(
        [
            [math.cos(0.5 * th), -np.exp(-1.0j * ph) * math.sin(0.5 * th)],
            [np.exp(1.0j * ph) * math.sin(0.5 * th), math.cos(0.5 * th)],
        ],
        dtype=np.complex128,
    )
    probes = [
        QuantumStateTensor.from_basis("0"),
        QuantumStateTensor.from_basis("1"),
        QuantumStateTensor.from_statevector([1.0, 1.0], normalize=True),
        QuantumStateTensor.from_statevector([1.0, 1.0j], normalize=True),
    ]
    pairs = [(s, s.evolve_unitary(u_tgt)) for s in probes]
    res = dqnn.train_unitary_learning(pairs, steps=65, lr=0.12, seed=2)
    assert res["final_fidelity"] > 0.95

    # Generalization check on unseen Bloch state
    unseen = QuantumStateTensor.from_statevector([math.cos(0.4), np.exp(0.9j) * math.sin(0.4)], normalize=True)
    out_fid = dqnn.forward_state(unseen, res["params"]).fidelity(unseen.evolve_unitary(u_tgt))
    assert out_fid > 0.92


# ---------------------------------------------------------------------------
# 8. NativeQCNN Exact Gradients (Adjoint, Parameter-Shift, Cut-Packed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "conv_ansatz,pool_mode,share_weights",
    [
        ("zz_brickwork", "coherent_controlled", True),
        ("su4", "zz_pool", False),
    ],
)
def test_native_qcnn_gradients_exactness(conv_ansatz: str, pool_mode: str, share_weights: bool) -> None:
    qcnn = NativeQCNN(4, conv_ansatz=conv_ansatz, pool_mode=pool_mode, share_weights=share_weights)
    params = qcnn.init_params(seed=13)
    rng = np.random.default_rng(7)
    sv = rng.normal(size=16) + 1.0j * rng.normal(size=16)
    st = QuantumStateTensor.from_statevector(sv, normalize=True)

    g_adj = qcnn.gradient(st, params, method="adjoint")
    g_ps = qcnn.gradient(st, params, method="parameter-shift")
    g_fd = _central_fd(lambda p: qcnn.forward(st, p), params)
    assert float(np.max(np.abs(g_adj - g_fd))) < 1e-7
    assert float(np.max(np.abs(g_ps - g_fd))) < 1e-7

    # Also verify cut-packed-parameter-shift on 2Q QCNN obeying Planck 2 k <= 5 ceiling
    qcnn2 = NativeQCNN(2, conv_ansatz="zz_brickwork", pool_mode="zz_pool", share_weights=True)
    p2 = qcnn2.init_params(seed=5)
    x2 = np.array([0.4, -0.7])
    g_cp = qcnn2.gradient(x2, p2, method="cut-packed-parameter-shift")
    g_adj2 = qcnn2.gradient(x2, p2, method="adjoint")
    assert float(np.max(np.abs(g_cp - g_adj2))) < 1e-7


# ---------------------------------------------------------------------------
# 9. NativeQCNN >= 90% Quantum Phase Classification + Beats Theorem-4 Ablation
# ---------------------------------------------------------------------------


def test_native_qcnn_cluster_ising_classification_and_beats_ablation() -> None:
    rng = np.random.default_rng(123)
    states: list[QuantumStateTensor] = []
    labels: list[int] = []
    # Class 1: Entangled Cluster-Ising SPT phase; Class 0: Product Paramagnetic phase
    for lam in np.linspace(0.0, 0.30, 10):
        states.append(_cluster_ising_ground_state(float(lam), h_z=float(rng.uniform(-0.04, 0.04))))
        labels.append(1)
    for lam in np.linspace(0.70, 1.0, 10):
        states.append(_cluster_ising_ground_state(float(lam), h_z=float(rng.uniform(-0.04, 0.04))))
        labels.append(0)
    y_arr = np.asarray(labels, dtype=np.int64)

    qcnn = NativeQCNN(4, conv_ansatz="zz_brickwork", pool_mode="coherent_controlled", share_weights=True)
    trainer = NativeQuantumTrainer(qcnn, optimizer="adam_quantum", lr=0.12, seed=7)
    res = trainer.fit((states, y_arr), steps=45)
    best_p = res["params"]

    coherent_acc = float(np.mean([qcnn.predict(s, best_p) == y for s, y in zip(states, y_arr)]))
    ablation_preds = [
        1 if (0.5 * (1.0 - qcnn.measure_and_reencode_ablation(s, best_p)) >= 0.5) else 0
        for s in states
    ]
    ablation_acc = float(np.mean([p == y for p, y in zip(ablation_preds, y_arr)]))

    assert coherent_acc >= 0.90, f"Expected >= 90% accuracy, got {coherent_acc:.3f}"
    assert coherent_acc > ablation_acc + 0.20, (
        f"Coherent QCNN ({coherent_acc:.3f}) must strictly beat measure-and-reencode ablation ({ablation_acc:.3f})"
    )


# ---------------------------------------------------------------------------
# 10. NativeQCNN Hardware Compilation to ojanvu.replay & qiskit.backend
# ---------------------------------------------------------------------------


def test_native_qcnn_compiles_to_ojanvu_replay_and_qiskit_backend() -> None:
    # 2Q zz_brickwork + zz_pool compiles to exactly 2 cuts (HYBRID_CIRCUIT_CUTTING, 0 Bloch fallback!)
    dev_oj = device("ojanvu.replay", wires=2, shots=1024, seed=2026)
    qcnn_oj = NativeQCNN(2, conv_ansatz="zz_brickwork", pool_mode="zz_pool", device=dev_oj)
    p2 = qcnn_oj.init_params(seed=3)
    report = preflight_low_shot_audit(qcnn_oj)
    assert report.effective_cuts <= 5
    assert report.predicted_planck2_mode == "HYBRID_CIRCUIT_CUTTING"
    assert report.fallback_risk == "LOW"

    spec = StatePrepSpec(num_qubits=2, gates=(("ry", 0, 0.7), ("ry", 1, -0.5)))
    val_oj = qcnn_oj.forward(spec, p2)
    val_exact = qcnn_oj.forward(spec, p2, device="default.statevector")
    assert abs(val_oj - val_exact) < 0.12
    assert dev_oj.last_receipt is not None
    assert dev_oj.last_receipt["execution_mode"] == "HYBRID_CIRCUIT_CUTTING"

    # 4Q QCNN on Qiskit BackendV2
    dev_qk = device("qiskit.backend", wires=4, shots=1024)
    qcnn_qk = NativeQCNN(4, conv_ansatz="zz_brickwork", pool_mode="zz_pool", device=dev_qk)
    p4 = qcnn_qk.init_params(seed=4)
    feats = np.array([0.2, -0.5, 0.8, -0.3])
    val_qk = qcnn_qk.forward(feats, p4)
    val_sv4 = qcnn_qk.forward(feats, p4, device="default.statevector")
    assert abs(val_qk - val_sv4) < 0.12


# ---------------------------------------------------------------------------
# 11. PureQuantumMemoryStack CPTP Invariants & Multi-Layer Q-BPTT Gradient
# ---------------------------------------------------------------------------


def test_pure_quantum_memory_stack_cptp_and_bptt_gradient() -> None:
    mem = PureQuantumMemoryStack(1, 1, n_layers=2, encoder="zz_brickwork")
    params = mem.init_params(seed=14)
    seq = [
        QuantumStateTensor.from_statevector([1.0, 1.0], normalize=True),
        QuantumStateTensor.from_statevector([1.0, 1.0j], normalize=True),
        QuantumStateTensor.from_statevector([1.0, -1.0], normalize=True),
    ]
    probe = QuantumStateTensor.from_statevector([1.0, 1.0], normalize=True)

    traj = mem.forward_trajectory(seq, params)
    assert len(traj) == len(seq) + 1
    for st in traj:
        _assert_valid_cptp_state(st)

    ov, grad_bptt = mem.bell_overlap_and_gradient(seq, probe, params)
    assert 0.0 <= ov <= 1.0
    grad_fd = _central_fd(lambda p: mem.bell_overlap_readout(seq, probe, p), params)
    assert float(np.max(np.abs(grad_bptt - grad_fd))) < 1e-7


# ---------------------------------------------------------------------------
# 12. PureQuantumMemoryStack Coherent Beats Entanglement-Breaking Control
# ---------------------------------------------------------------------------


def test_pure_quantum_memory_stack_coherent_beats_eb_control() -> None:
    # |+> and |-> share identical Z-basis diagonal (0.5, 0.5): EB along Z erases all phase memory!
    s_plus = QuantumStateTensor.from_statevector([1.0, 1.0], normalize=True)
    s_minus = QuantumStateTensor.from_statevector([1.0, -1.0], normalize=True)
    s_zero = QuantumStateTensor.from_basis("0")
    dataset = [
        ([s_plus, s_zero], s_plus, 1.0),
        ([s_minus, s_zero], s_plus, 0.0),
        ([s_plus, s_zero], s_minus, 0.0),
        ([s_minus, s_zero], s_minus, 1.0),
    ]

    mem_coh = PureQuantumMemoryStack(1, 1, n_layers=1, encoder="zz_brickwork", entanglement_breaking_axis=None)
    mem_eb = PureQuantumMemoryStack(1, 1, n_layers=1, encoder="zz_brickwork", entanglement_breaking_axis="Z")

    res_coh = NativeQuantumTrainer(mem_coh, optimizer="adam_quantum", lr=0.15, seed=1).fit(dataset, steps=55)
    res_eb = NativeQuantumTrainer(mem_eb, optimizer="adam_quantum", lr=0.15, seed=1).fit(dataset, steps=55)

    assert res_coh["best_metric"] >= 0.99
    assert res_coh["best_loss"] < 0.05
    assert res_coh["best_loss"] < res_eb["best_loss"] - 0.15
    assert res_coh["best_metric"] > res_eb["best_metric"]


# ---------------------------------------------------------------------------
# 13. PureQuantumSwapAttention CPTP & 2-Copy Bell Interference Exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_qubits", [1, 2])
def test_pure_quantum_swap_attention_cptp_and_bell_overlaps(k_qubits: int) -> None:
    attn = PureQuantumSwapAttention(n_qubits_per_token=k_qubits, n_tokens=3, temperature=0.4)
    params = attn.init_params(seed=19)
    rng = np.random.default_rng(19 + k_qubits)
    dim = 1 << k_qubits
    tokens = [
        QuantumStateTensor.from_statevector(rng.normal(size=dim) + 1.0j * rng.normal(size=dim), normalize=True)
        for _ in range(3)
    ]

    outputs, overlaps, weights = attn.forward_with_weights(tokens, params)
    assert len(outputs) == 3
    assert overlaps.shape == (3, 3)
    assert weights.shape == (3, 3)
    assert np.allclose(np.sum(weights, axis=1), 1.0, atol=1e-12)
    assert np.all(weights >= 0.0)

    for i in range(3):
        _assert_valid_cptp_state(outputs[i])
        for j in range(3):
            bell_ov = attn.two_copy_bell_overlap(tokens[i], tokens[j])
            assert abs(overlaps[i, j] - bell_ov) < 1e-12


# ---------------------------------------------------------------------------
# 14. QuantumBornMachine Exact MMD Gradient (<1e-6) & >5x Drop on 4Q BAS
# ---------------------------------------------------------------------------


def test_qcbm_mmd_gradient_and_bars_and_stripes_training() -> None:
    qcbm = QuantumBornMachine(4, n_layers=2, ansatz="zz_brickwork")
    bas_probs = np.zeros(16, dtype=np.float64)
    bas_probs[[0, 15, 3, 12, 5, 10]] = 1.0 / 6.0
    mmd = MMDLoss()

    # Exact Liu-Wang analytic parameter-shift gradient matches central finite diff < 1e-6
    p0 = qcbm.init_params(seed=0)
    g_ana = qcbm.mmd_gradient(p0, bas_probs, mmd)
    g_fd = _central_fd(lambda t: mmd(qcbm.probabilities(t), bas_probs), p0)
    assert float(np.max(np.abs(g_ana - g_fd))) < 1e-6

    # Training reduces MMDLoss by > 5x on 4Q Bars-and-Stripes
    trainer = NativeQuantumTrainer(qcbm, optimizer="adam_quantum", lr=0.12, loss_fn=mmd, seed=0)
    res = trainer.fit(bas_probs, steps=55)
    init_mmd = res["loss_history"][0]
    best_mmd = res["best_loss"]
    assert init_mmd / max(best_mmd, 1e-12) > 5.0

    # Sampling works directly on ojanvu.replay (1-layer 4Q = 3 cuts <= 5!) and qiskit.backend
    qcbm_hw = QuantumBornMachine(4, n_layers=1, ansatz="zz_brickwork", device=device("ojanvu.replay", wires=4, shots=256))
    samples_oj = qcbm_hw.sample(qcbm_hw.init_params(seed=1), n_samples=32, seed=0)
    assert samples_oj.shape == (32, 4) and set(np.unique(samples_oj)).issubset({0, 1})
    samples_qk = qcbm_hw.sample(
        qcbm_hw.init_params(seed=1),
        n_samples=16,
        seed=0,
        device=device("qiskit.backend", wires=4, shots=256),
    )
    assert samples_qk.shape == (16, 4)


# ---------------------------------------------------------------------------
# 15. PureQuantumStateAutoencoder Compression (>0.92 Fidelity) & Anomaly Score
# ---------------------------------------------------------------------------


def test_pure_quantum_state_autoencoder_compression_and_anomaly_detection() -> None:
    qae = PureQuantumStateAutoencoder(3, 1, n_layers=2, ansatz="zz_brickwork")
    secret_u = qae.encoder_unitary(qae.init_params(seed=99)).conj().T

    latent_basis = [
        QuantumStateTensor.from_basis("0"),
        QuantumStateTensor.from_basis("1"),
        QuantumStateTensor.from_statevector([1.0, 1.0], normalize=True),
        QuantumStateTensor.from_statevector([1.0, 1.0j], normalize=True),
    ]
    benign_states = [
        QuantumStateTensor.from_statevector(secret_u @ np.kron(s.statevector(), [1, 0, 0, 0]), normalize=True)
        for s in latent_basis
    ]
    anomalous_states = [
        QuantumStateTensor.from_statevector(secret_u @ np.kron(s.statevector(), [0, 0, 0, 1]), normalize=True)
        for s in latent_basis
    ]

    # Exact adjoint gradient check
    p0 = qae.init_params(seed=5)
    _, g_adj = qae.loss_and_gradient(benign_states, p0)
    g_fd = _central_fd(lambda t: 1.0 - float(np.mean([qae.trash_fidelity(s, t) for s in benign_states])), p0)
    assert float(np.max(np.abs(g_adj - g_fd))) < 1e-7

    # Train purely in NumPy/SciPy
    res = NativeQuantumTrainer(qae, optimizer="adam_quantum", lr=0.12, seed=5).fit(benign_states, steps=55)
    best_p = res["params"]

    rec_fids = [s.fidelity(qae.reconstruct(s, best_p)) for s in benign_states]
    benign_scores = [qae.anomaly_score(s, best_p) for s in benign_states]
    anom_scores = [qae.anomaly_score(s, best_p) for s in anomalous_states]

    assert float(np.mean(rec_fids)) > 0.92
    assert float(np.mean(benign_scores)) < 0.08
    assert float(np.mean(anom_scores)) > 0.85

    # Hardware execution of trash_fidelity on ojanvu.replay (1-layer 3Q -> 3 cuts <= 5!) & qiskit.backend
    qae_1l = PureQuantumStateAutoencoder(3, 1, n_layers=1, ansatz="zz_brickwork")
    p1l = qae_1l.init_params(seed=2)
    tf_sv = qae_1l.trash_fidelity(QuantumStateTensor.from_basis("000"), p1l)
    tf_oj = qae_1l.trash_fidelity(
        QuantumStateTensor.from_basis("000"),
        p1l,
        device=device("ojanvu.replay", wires=3, shots=1024, seed=7),
    )
    tf_qk = qae_1l.trash_fidelity(
        QuantumStateTensor.from_basis("000"),
        p1l,
        device=device("qiskit.backend", wires=3, shots=1024),
    )
    assert abs(tf_oj - tf_sv) < 0.10
    assert abs(tf_qk - tf_sv) < 0.10


# ---------------------------------------------------------------------------
# 16. QuantumBoltzmannMachine Exact Duhamel Gradients & KL/Relative-Entropy Fit
# ---------------------------------------------------------------------------


def test_quantum_boltzmann_machine_gradients_and_training() -> None:
    qbm = QuantumBoltzmannMachine(3, transverse_field=True)
    p0 = qbm.init_params(seed=6)
    _assert_valid_cptp_state(qbm.gibbs_state(p0))

    target_probs = np.array([0.35, 0.05, 0.05, 0.25, 0.05, 0.05, 0.05, 0.15], dtype=np.float64)
    g_kl = qbm.kl_gradient(target_probs, p0)
    g_kl_fd = _central_fd(lambda t: qbm.kl_loss(target_probs, t), p0)
    assert float(np.max(np.abs(g_kl - g_kl_fd))) < 1e-7

    # Train diagonal distribution matching
    res = NativeQuantumTrainer(qbm, optimizer="adam_quantum", lr=0.15, seed=0).fit(target_probs, steps=55)
    assert res["best_loss"] < res["loss_history"][0] * 0.2
    assert res["best_metric"] > 0.85

    # Also test quantum relative entropy matching against a genuine non-diagonal Gibbs target
    true_p = np.array([0.4, -0.3, 0.2, 0.5, -0.4, 0.2, 0.3, -0.25, 0.35], dtype=np.float64)
    target_rho = qbm.gibbs_state(true_p)
    g_re = qbm.relative_entropy_gradient(target_rho, p0)
    g_re_fd = _central_fd(lambda t: qbm.relative_entropy_loss(target_rho, t), p0)
    assert float(np.max(np.abs(g_re - g_re_fd))) < 1e-7
    res_re = NativeQuantumTrainer(qbm, optimizer="adam_quantum", lr=0.2, seed=2).fit(target_rho, steps=45)
    assert res_re["best_loss"] < res_re["loss_history"][0] * 0.15
    assert res_re["best_metric"] > 0.97


# ---------------------------------------------------------------------------
# 17. QuantumDiffusionModel Forward Depolarization, CPTP Denoising & Training
# ---------------------------------------------------------------------------


def test_quantum_diffusion_model_denoising_fidelity_and_bures_gradients() -> None:
    bell = QuantumStateTensor.from_statevector([1.0, 0.0, 0.0, 1.0], normalize=True)
    qdm = QuantumDiffusionModel(2, n_steps=3, n_layers=1)

    # Forward diffusion strictly reduces purity toward maximally mixed 1/4 while staying CPTP
    fwd = qdm.forward_diffuse(bell)
    assert len(fwd) == 4
    for st in fwd:
        _assert_valid_cptp_state(st)
    purities = [s.purity() for s in fwd]
    assert purities[0] > purities[1] > purities[2] > purities[3]
    assert purities[-1] < 0.35

    # Reverse denoising preserves strict CPTP & exact gradients for both PureStateFidelityLoss and BuresDistanceLoss
    p0 = qdm.init_params(seed=1)
    rev = qdm.reverse_denoise(fwd[-1], p0)
    assert len(rev) == 4
    for st in rev:
        _assert_valid_cptp_state(st)

    for lf in (PureStateFidelityLoss(), BuresDistanceLoss()):
        _, g_ana = qdm.loss_and_gradient(bell, p0, loss_fn=lf)
        g_fd = _central_fd(lambda t: qdm.loss_and_gradient(bell, t, loss_fn=lf)[0], p0)
        assert float(np.max(np.abs(g_ana - g_fd))) < 1e-6

    # Training denoises maximally mixed I/4 -> entangled 2Q Bell state at > 0.95 fidelity!
    res = NativeQuantumTrainer(qdm, optimizer="adam_quantum", lr=0.15, seed=1).fit(bell, steps=55)
    assert res["best_loss"] < res["loss_history"][0] * 0.05
    gen_state = qdm.generate(res["params"])
    _assert_valid_cptp_state(gen_state)
    assert gen_state.fidelity(bell) > 0.95
    assert gen_state.purity() > 0.92


# ---------------------------------------------------------------------------
# 18. QuantumEquivariantLayer Exact Commutator Norm < 1e-12 (Z2, SU2, S_n)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits", [3, 4])
@pytest.mark.parametrize("symmetry", ["Z2", "SU2", "permutation"])
def test_quantum_equivariant_layer_exact_symmetry_commutator(n_qubits: int, symmetry: str) -> None:
    layer = QuantumEquivariantLayer(n_qubits, symmetry=symmetry, n_layers=2)
    params = layer.init_params(seed=100 + n_qubits)
    comm_norm = layer.verify_equivariance(params, n_samples=10, seed=42)
    assert comm_norm < 1e-12, f"Symmetry {symmetry} ({n_qubits}Q) commutator norm {comm_norm:.3e} >= 1e-12"


# ---------------------------------------------------------------------------
# 19. QuantumReservoirComputer Zero-Backprop Temporal Regression
# ---------------------------------------------------------------------------


def test_quantum_reservoir_computer_temporal_regression_zero_backprop() -> None:
    qrc = QuantumReservoirComputer(3, evolution_time=1.2, n_steps=3, seed=42)
    assert qrc.num_params == 0
    assert qrc.classical_linear_params == 0

    phases = np.linspace(0.0, 3.0, 24)
    seqs = [np.sin(np.linspace(0.0, 2.0, 5) + ph) for ph in phases]
    targets = np.array([float(s[-1] * s[-2] + 0.5 * s[-3]) for s in seqs], dtype=np.float64)

    fit_info = qrc.fit_readout(seqs[:18], targets[:18], ridge_alpha=1e-4)
    assert fit_info["gradient_shots"] == 0
    assert fit_info["train_mse"] < 1e-3
    test_preds = qrc.predict(seqs[18:])
    test_mse = float(np.mean((test_preds - targets[18:]) ** 2))
    assert test_mse < 0.05

    # Also verify QuantumStateTensor sequence injection works cleanly
    q_seq = [
        QuantumStateTensor.from_basis("0"),
        QuantumStateTensor.from_statevector([1.0, 1.0], normalize=True),
    ]
    feats = qrc.extract_features(q_seq, return_trajectory=True)
    assert feats.shape == (2, qrc.num_features)
    assert np.all(np.isfinite(feats))


# ---------------------------------------------------------------------------
# 20. TensorNetworkNativeLayer (MPS, TTN, MERA) Topologies & Monotonic Training
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["mps", "ttn", "mera"])
def test_tensor_network_native_layer_topologies_and_training(arch: str) -> None:
    tn = TensorNetworkNativeLayer(4, architecture=arch, n_layers=1)
    summary = tn.topology_summary()
    assert summary["architecture"] == arch
    assert summary["classical_linear_params"] == 0
    if arch == "mps":
        assert summary["bond_pairs"] == ((0, 1), (1, 2), (2, 3))
    elif arch == "ttn":
        assert summary["bond_pairs"] == ((0, 1), (2, 3), (1, 3))
    else:
        assert summary["disentanglers_per_layer"] >= 1
        assert summary["isometries_per_layer"] == 3

    with pause_recording():
        meas = expval(PauliZ(3, record=False))
    model = QuantumCircuitSequential([tn], measurement=meas, device="default.statevector")
    xs = [np.array([0.1, 0.2, 0.3, 0.4]), np.array([2.2, 2.1, 1.9, 2.3])]
    ys = np.array([1.0, -1.0])
    res = NativeQuantumTrainer(model, optimizer="adam_quantum", lr=0.15, seed=3).fit((xs, ys), steps=25)
    assert res["best_loss"] < res["loss_history"][0] * 0.25


# ---------------------------------------------------------------------------
# 21. All 5 Native Losses: Mathematical Identities + Optional PyTorch Parity
# ---------------------------------------------------------------------------


def test_native_losses_identities_and_optional_torch_parity() -> None:
    st_a = QuantumStateTensor.from_statevector([math.cos(0.4), np.exp(0.7j) * math.sin(0.4)], normalize=True)
    st_b = QuantumStateTensor.from_statevector([math.cos(1.1), np.exp(-0.3j) * math.sin(1.1)], normalize=True)
    st_mix = QuantumStateTensor.from_density(0.7 * st_a.density_matrix() + 0.3 * st_b.density_matrix())

    fid_loss = PureStateFidelityLoss()
    bures_loss = BuresDistanceLoss()
    tr_loss = TraceDistanceLoss()
    rel_loss = QuantumRelativeEntropyLoss()
    mmd_loss = MMDLoss()

    # Exact zero on identical inputs
    assert fid_loss(st_a, st_a) < 1e-12
    assert bures_loss(st_a, st_a) < 1e-12
    assert tr_loss(st_a, st_a) < 1e-12
    assert rel_loss(st_mix, st_mix) < 1e-12
    p = np.array([0.4, 0.1, 0.2, 0.3])
    q = np.array([0.1, 0.5, 0.2, 0.2])
    assert mmd_loss(p, p) < 1e-12
    assert mmd_loss(p, q) > 0.0

    # Exact pure-state relation: D_tr(|a>, |b>) = sqrt(1 - F)
    assert abs(tr_loss(st_a, st_b) - math.sqrt(fid_loss(st_a, st_b))) < 1e-12

    # Optional PyTorch complex128 parity & autograd flow
    torch = pytest.importorskip("torch")
    ta = torch.tensor(st_a.density_matrix(), dtype=torch.complex128, requires_grad=True)
    tb = torch.tensor(st_b.density_matrix(), dtype=torch.complex128)
    tmix = torch.tensor(st_mix.density_matrix(), dtype=torch.complex128, requires_grad=True)

    assert abs(float(fid_loss(ta, tb).item()) - fid_loss(st_a, st_b)) < 1e-10
    assert abs(float(bures_loss(ta, tb).item()) - bures_loss(st_a, st_b)) < 1e-5
    assert abs(float(tr_loss(ta, tb).item()) - tr_loss(st_a, st_b)) < 1e-10
    assert abs(float(rel_loss(tmix, ta).item()) - rel_loss(st_mix, st_a)) < 1e-9

    pt = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    qt = torch.tensor(q, dtype=torch.float64)
    l_mmd_t = mmd_loss(pt, qt)
    assert abs(float(l_mmd_t.item()) - mmd_loss(p, q)) < 1e-12
    l_mmd_t.backward()
    assert pt.grad is not None and float(torch.linalg.vector_norm(pt.grad).item()) > 0.0


# ---------------------------------------------------------------------------
# 22. NativeQuantumTrainer All 4 Optimizers & Preflight Auditor Telemetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["adam_quantum", "qng", "rotosolve", "spsa"])
def test_native_trainer_all_four_optimizers(opt_name: str) -> None:
    qcbm = QuantumBornMachine(2, n_layers=1, ansatz="zz_brickwork")
    target = np.array([0.5, 0.0, 0.0, 0.5], dtype=np.float64)
    trainer = NativeQuantumTrainer(qcbm, optimizer=opt_name, lr=0.15, seed=3)
    res = trainer.fit(target, steps=16)

    assert len(res["loss_history"]) == 16
    assert len(res["metric_history"]) == 16
    assert len(res["grad_norm_history"]) == 16
    assert res["total_qpu_shots"] == 0  # analytic statevector uses 0 QPU shots
    assert res["best_loss"] < res["loss_history"][0]


def test_preflight_low_shot_audit_and_replay_shot_counting() -> None:
    qcnn = NativeQCNN(2, conv_ansatz="zz_brickwork", pool_mode="zz_pool", device=device("ojanvu.replay", wires=2, shots=64))
    rep_qcnn = preflight_low_shot_audit(qcnn)
    assert isinstance(rep_qcnn, LowShotPreflightReport)
    assert rep_qcnn.classical_linear_params == 0
    assert rep_qcnn.effective_cuts == 2
    assert rep_qcnn.predicted_planck2_mode == "HYBRID_CIRCUIT_CUTTING"
    assert rep_qcnn.fallback_risk == "LOW"
    assert rep_qcnn.estimated_shots_per_step > 0

    # Verify NativeQuantumTrainer logs cumulative shots on shot-based replay device
    xs = [np.array([0.2, 0.4]), np.array([2.4, 2.1])]
    ys = np.array([0, 1])
    tr = NativeQuantumTrainer(qcnn, optimizer="spsa", lr=0.1, seed=0)
    res = tr.fit((xs, ys), steps=3)
    assert res["total_qpu_shots"] > 0

    # Audit every major native model family cleanly
    for mdl in (
        DissipativeQNN([2, 1]),
        QuantumBornMachine(4, n_layers=1),
        PureQuantumStateAutoencoder(3, 1, n_layers=1),
        PureQuantumMemoryStack(1, 1),
        QuantumBoltzmannMachine(3),
        QuantumDiffusionModel(2, n_steps=2),
        QuantumReservoirComputer(3),
    ):
        rep = preflight_low_shot_audit(mdl)
        assert rep.classical_linear_params == 0
        assert rep.num_qubits >= 1
        assert rep.estimated_shots_per_step >= 1
