"""Comprehensive unit tests for QMemNet v2.0 ops, measurements, qnode, templates, and backends."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.linalg import expm

from qmemnet.backends import (
    CliffordTableau,
    CliffordTableauDevice,
    MixedStateDevice,
    OjanvuReplayDevice,
    QiskitBackendDevice,
    StatevectorDevice,
    device,
    list_devices,
)
from qmemnet.circuits.compiler import CutBudgetExceededError, QuantumCircuitIR, count_effective_zz_cuts
from qmemnet.measurements import (
    Hamiltonian,
    PauliWord,
    bell_overlap,
    counts,
    density_matrix,
    expval,
    mutual_info,
    probs,
    purity,
    sample,
    state,
    var,
)
from qmemnet.ojanvu import OjanvuProvider
from qmemnet.ops import (
    AdjointOperation,
    AmplitudeDamping,
    BitFlip,
    CCX,
    CNOT,
    CPhase,
    CRX,
    CRY,
    CRZ,
    CSWAP,
    CX,
    CY,
    CZ,
    DepolarizingChannel,
    DestructiveBellMap,
    ECR,
    GlobalPhase,
    H,
    Hadamard,
    I,
    ISWAP,
    Identity,
    IsingXX,
    IsingYY,
    IsingZZ,
    MemoryReset,
    MidCircuitMeasure,
    MultiControlledX,
    PauliX,
    PauliY,
    PauliZ,
    PhaseDamping,
    PhaseFlip,
    PhaseShift,
    QubitUnitary,
    RX,
    RY,
    RZ,
    Rot,
    S,
    SWAP,
    SX,
    SXdg,
    Sdg,
    T,
    Tdg,
    ThermalRelaxation,
    Toffoli,
    TwoCopyPrepare,
    U3,
    X,
    Y,
    Z,
    adjoint,
    ctrl,
)
from qmemnet.qnode import CircuitTape, QNode, qnode
from qmemnet.templates import (
    AmplitudeEmbedding,
    AngleEmbedding,
    BasicEntanglerLayers,
    BasisEmbedding,
    DataReuploadingEmbedding,
    DisplacementPhaseEmbedding,
    HardwareEfficientAnsatz,
    IQPEmbedding,
    InverseQFT,
    MPSLayer,
    QAOALayer,
    QFT,
    QuantumAutoencoderBlock,
    SimplifiedTwoDesign,
    StabilizerCortexLayer,
    StronglyEntanglingLayers,
    TreeTensorLayer,
    TrotterizedEvolution,
    ZZBrickworkLayer,
)


def _unitary_equiv_up_to_global_phase(u1: np.ndarray, u2: np.ndarray) -> float:
    """Return Frobenius distance after aligning optimal global phase."""
    overlap = np.vdot(u1, u2)
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(u1 - u2))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(u1 * phase - u2))


def test_all_18_1q_and_17_multiq_gates_unitary_adjoint_and_ir_lowering() -> None:
    rng = np.random.default_rng(42)
    q_rand, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))

    gates_1q = [
        Identity(0),
        PauliX(0),
        PauliY(0),
        PauliZ(0),
        Hadamard(0),
        S(0),
        Sdg(0),
        T(0),
        Tdg(0),
        SX(0),
        SXdg(0),
        RX(0.73, 0),
        RY(-1.14, 0),
        RZ(0.41, 0),
        PhaseShift(0.92, 0),
        Rot(0.3, 0.7, -0.5, 0),
        U3(0.6, 0.4, -0.8, 0),
        GlobalPhase(0.55, 0),
    ]
    assert len(gates_1q) == 18

    gates_multi = [
        CNOT([0, 1]),
        CY([0, 1]),
        CZ([0, 1]),
        SWAP([0, 1]),
        ISWAP([0, 1]),
        ECR([0, 1]),
        CRX(0.65, [0, 1]),
        CRY(-0.42, [0, 1]),
        CRZ(1.13, [0, 1]),
        CPhase(0.87, [0, 1]),
        IsingXX(0.51, [0, 1]),
        IsingYY(-0.63, [0, 1]),
        IsingZZ(0.95, [0, 1]),
        CSWAP([0, 1, 2]),
        Toffoli([0, 1, 2]),
        MultiControlledX([0, 1, 2], 3),
        QubitUnitary(q_rand, 0),
    ]
    assert len(gates_multi) == 17

    for op in gates_1q + gates_multi:
        u = op.matrix()
        dim = 1 << op.num_wires
        assert u.shape == (dim, dim)
        # Exact unitarity < 1e-12
        assert np.linalg.norm(u.conj().T @ u - np.eye(dim)) < 1e-12, f"Unitarity failed for {op}"
        # Exact adjoint < 1e-12
        u_adj = op.adjoint().matrix()
        assert np.linalg.norm(u @ u_adj - np.eye(dim)) < 1e-12, f"Adjoint failed for {op}"
        # Exact IR lowering equivalence (up to global phase)
        ir = QuantumCircuitIR(op.num_wires, op.to_ir_gates())
        u_ir = ir.unitary_matrix()
        assert _unitary_equiv_up_to_global_phase(u, u_ir) < 1e-12, f"IR lowering mismatch for {op}"

    # Verify aliases
    assert np.allclose(I(0).matrix(), Identity(0).matrix())
    assert np.allclose(X(0).matrix(), PauliX(0).matrix())
    assert np.allclose(Y(0).matrix(), PauliY(0).matrix())
    assert np.allclose(Z(0).matrix(), PauliZ(0).matrix())
    assert np.allclose(H(0).matrix(), Hadamard(0).matrix())
    assert np.allclose(CX([0, 1]).matrix(), CNOT([0, 1]).matrix())
    assert np.allclose(CCX([0, 1, 2]).matrix(), Toffoli([0, 1, 2]).matrix())

    # Verify modifiers adjoint() and ctrl()
    c_ry = ctrl(RY(0.77, 1), control_wire=0)
    assert np.linalg.norm(c_ry.matrix() - CRY(0.77, [0, 1]).matrix()) < 1e-12
    adj_iswap = adjoint(ISWAP([0, 1]))
    assert np.linalg.norm(adj_iswap.matrix() @ ISWAP([0, 1]).matrix() - np.eye(4)) < 1e-12
    # Verify ctrl(1Q) IR lowering matches exact unitary up to global phase
    c_u3 = ctrl(U3(0.4, 0.7, -0.3, 1), control_wire=0)
    u_cu3_ir = QuantumCircuitIR(2, c_u3.to_ir_gates()).unitary_matrix()
    assert _unitary_equiv_up_to_global_phase(c_u3.matrix(), u_cu3_ir) < 1e-11


def test_exact_generators_match_finite_difference_derivative() -> None:
    theta = 0.6123
    eps = 1e-7
    param_factories = [
        lambda t: RX(t, 0),
        lambda t: RY(t, 0),
        lambda t: RZ(t, 0),
        lambda t: PhaseShift(t, 0),
        lambda t: GlobalPhase(t, 0),
        lambda t: CRX(t, [0, 1]),
        lambda t: CRY(t, [0, 1]),
        lambda t: CRZ(t, [0, 1]),
        lambda t: CPhase(t, [0, 1]),
        lambda t: IsingXX(t, [0, 1]),
        lambda t: IsingYY(t, [0, 1]),
        lambda t: IsingZZ(t, [0, 1]),
        lambda t: AdjointOperation(RX(t, 0)),
        lambda t: ctrl(RX(t, 1), 0),
    ]
    for factory in param_factories:
        op = factory(theta)
        gen = op.generator()
        assert gen is not None
        g_mat, s = gen
        # Generator must be Hermitian
        assert np.linalg.norm(g_mat - g_mat.conj().T) < 1e-12
        # Analytic derivative dU/dtheta = -i * s * G @ U
        du_analytic = (-1.0j * s) * (g_mat @ op.matrix())
        du_fd = (factory(theta + eps).matrix() - factory(theta - eps).matrix()) / (2.0 * eps)
        err = float(np.linalg.norm(du_analytic - du_fd))
        assert err < 1e-9, f"Generator derivative error {err} for {op}"


def test_all_6_kraus_channels_and_memory_channels_cptp_completeness() -> None:
    channels = [
        DepolarizingChannel(0.18, 0),
        AmplitudeDamping(0.25, 0),
        PhaseDamping(0.31, 0),
        BitFlip(0.12, 0),
        PhaseFlip(0.22, 0),
        ThermalRelaxation(t1=50.0, t2=35.0, time=10.0, wires=0, excited_state_population=0.05),
        ThermalRelaxation(t1=40.0, t2=70.0, time=12.0, wires=0, excited_state_population=0.08),
        MemoryReset(0),
        MemoryReset([0, 1]),
        MidCircuitMeasure(0, reset=False),
        MidCircuitMeasure(0, reset=True),
    ]
    for ch in channels:
        assert ch.is_channel is True
        k_ops = ch.kraus_ops()
        dim = 1 << ch.num_wires
        completeness = sum(k.conj().T @ k for k in k_ops)
        err = float(np.linalg.norm(completeness - np.eye(dim)))
        assert err < 1e-12, f"CPTP completeness failed for {ch}: err={err}"

    # Verify physical T1/T2 decay on default.mixed matches analytic formula
    dev_m = device("default.mixed", wires=1)

    @qnode(dev_m)
    def thermal_probe(t1: float, t2: float, t: float):
        Hadamard(0)
        ThermalRelaxation(t1, t2, t, wires=0, excited_state_population=0.0)
        return density_matrix(wires=[0])

    # Test both T2 <= T1 and T1 < T2 <= 2*T1 regimes
    for t1, t2, t in [(50.0, 30.0, 15.0), (40.0, 75.0, 15.0)]:
        rho = thermal_probe(t1, t2, t)
        expected_p1 = 0.5 * math.exp(-t / t1)
        expected_off = 0.5 * math.exp(-t / t2)
        assert abs(rho[1, 1].real - expected_p1) < 1e-12
        assert abs(rho[0, 1].real - expected_off) < 1e-12


def test_operator_algebra_and_active_tape_hygiene() -> None:
    dev = device("default.statevector", wires=2)

    @qnode(dev)
    def circuit(theta: float):
        RY(theta, 0)
        CNOT([0, 1])
        H = 0.5 * (PauliZ(0) @ PauliZ(1)) - 0.3 * PauliX(0) + 0.2 * PauliY(1)
        return expval(H)

    val = circuit(0.7)
    assert circuit.last_tape is not None
    # Only RY and CNOT should remain on the tape; PauliZ/X/Y inside H must NOT leak as gates!
    assert [op.name for op in circuit.last_tape.operations] == ["RY", "CNOT"]

    # Check exact value against dense matrix
    h_obs = 0.5 * (PauliZ(0) @ PauliZ(1)) - 0.3 * PauliX(0) + 0.2 * PauliY(1)
    assert isinstance(h_obs, Hamiltonian)
    psi = np.array([math.cos(0.35), 0.0, 0.0, math.sin(0.35)], dtype=np.complex128)
    expected = float(np.real(np.vdot(psi, h_obs.matrix([0, 1]) @ psi)))
    assert abs(val - expected) < 1e-12


def test_all_18_templates_on_statevector_and_mixed_plus_math_exactness() -> None:
    dev_sv = device("default.statevector", wires=4)
    dev_mx = device("default.mixed", wires=4)

    # 1. Exact complex AmplitudeEmbedding verification (3 qubits)
    rng = np.random.default_rng(123)
    target_sv = rng.normal(size=8) + 1j * rng.normal(size=8)
    target_sv /= np.linalg.norm(target_sv)

    @qnode(device("default.statevector", wires=3))
    def amp_circ():
        AmplitudeEmbedding(target_sv, wires=[0, 1, 2])
        return state()

    prepared = amp_circ()
    assert np.linalg.norm(prepared - target_sv) < 1e-12

    # 2. Exact QFT & InverseQFT verification against DFT matrix
    n_qft = 3
    dim = 1 << n_qft
    idx = np.arange(dim)
    dft_exact = np.exp(2.0j * math.pi * np.outer(idx, idx) / dim) / math.sqrt(dim)

    # Exact zero-global-phase check via StatevectorDevice over all 2^n computational basis inputs
    dev_qft = device("default.statevector", wires=n_qft)
    u_qft_sv = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        @qnode(dev_qft)
        def _qft_basis():
            BasisEmbedding(col, range(n_qft))
            QFT(range(n_qft))
            return state()

        u_qft_sv[:, col] = _qft_basis()
    assert np.linalg.norm(u_qft_sv - dft_exact) < 1e-12

    # IR lowering matches DFT up to global phase (CPhase -> rz + IsingZZ)
    with CircuitTape(num_wires=n_qft) as qft_tape:
        QFT(range(n_qft))
    qft_ir = qft_tape.to_circuit_ir()
    assert _unitary_equiv_up_to_global_phase(qft_ir.unitary_matrix(), dft_exact) < 1e-12

    with CircuitTape(num_wires=n_qft) as rt_tape:
        QFT(range(n_qft))
        InverseQFT(range(n_qft))
    assert np.linalg.norm(rt_tape.to_circuit_ir().unitary_matrix() - np.eye(dim)) < 1e-12

    # 3. TrotterizedEvolution 2nd-order Suzuki-Trotter vs scipy.linalg.expm (exact O(1/N^2) scaling!)
    ham_trot = 0.6 * (PauliZ(0) @ PauliZ(1)) + 0.4 * PauliX(0) + 0.3 * PauliX(1)
    t_evol = 0.5
    u_exact = expm(-1.0j * t_evol * ham_trot.matrix([0, 1]))
    with CircuitTape(num_wires=2) as trot_12:
        TrotterizedEvolution(ham_trot, t_evol, n_steps=12, order=2, wires=[0, 1])
    with CircuitTape(num_wires=2) as trot_24:
        TrotterizedEvolution(ham_trot, t_evol, n_steps=24, order=2, wires=[0, 1])
    err_12 = float(np.linalg.norm(trot_12.to_circuit_ir().unitary_matrix() - u_exact))
    err_24 = float(np.linalg.norm(trot_24.to_circuit_ir().unitary_matrix() - u_exact))
    assert err_24 < 5e-5
    assert 3.8 < (err_12 / err_24) < 4.2  # Exact O(dt^2) 2nd-order Suzuki-Trotter convergence!

    # 4. Run ALL 18 templates on both default.statevector and default.mixed and verify exact agreement
    x4 = np.array([0.2, 0.5, -0.3, 0.8])
    h_qaoa = 0.5 * (PauliZ(0) @ PauliZ(1)) + 0.5 * (PauliZ(2) @ PauliZ(3))

    template_builders = [
        lambda: AngleEmbedding(x4, wires=[0, 1, 2, 3], rotation="Y"),
        lambda: AmplitudeEmbedding(np.arange(1, 17, dtype=float), wires=[0, 1, 2, 3], normalize=True),
        lambda: IQPEmbedding(x4, wires=[0, 1, 2, 3], n_repeats=1),
        lambda: DataReuploadingEmbedding(x4, np.full((2, 4, 3), 0.3), wires=[0, 1, 2, 3]),
        lambda: DisplacementPhaseEmbedding(x4, wires=[0, 1, 2, 3], gain=0.9),
        lambda: BasisEmbedding("1010", wires=[0, 1, 2, 3]),
        lambda: BasicEntanglerLayers(np.full((2, 4), 0.4), wires=[0, 1, 2, 3]),
        lambda: StronglyEntanglingLayers(np.full((2, 4, 3), 0.25), wires=[0, 1, 2, 3]),
        lambda: HardwareEfficientAnsatz(np.full((2, 4, 2), 0.35), wires=[0, 1, 2, 3], entangler="cz", topology="2d_grid"),
        lambda: ZZBrickworkLayer(np.full((1, 7), 0.3), wires=[0, 1, 2, 3]),
        lambda: StabilizerCortexLayer(wires=[0, 1, 2, 3], depth=2, topology="2d_cluster"),
        lambda: SimplifiedTwoDesign(np.full(4, 0.2), np.full((2, 3, 2), 0.3), wires=[0, 1, 2, 3]),
        lambda: TreeTensorLayer(np.full(7, 0.4), wires=[0, 1, 2, 3]),
        lambda: MPSLayer(np.full(12, 0.3), wires=[0, 1, 2, 3], bond_layers=1),
        lambda: QFT([0, 1, 2, 3]),
        lambda: InverseQFT([0, 1, 2, 3]),
        lambda: QAOALayer(0.4, 0.25, h_qaoa, wires=[0, 1, 2, 3]),
        lambda: TrotterizedEvolution(h_qaoa, 0.3, n_steps=2, order=2, wires=[0, 1, 2, 3]),
        lambda: QuantumAutoencoderBlock(np.full((1, 4, 2), 0.3), wires=[0, 1, 2, 3], latent_wires=[0, 1]),
    ]
    assert len(template_builders) == 19

    for builder in template_builders:
        @qnode(dev_sv)
        def c_sv():
            builder()
            return expval(PauliZ(0))

        @qnode(dev_mx)
        def c_mx():
            builder()
            return expval(PauliZ(0))

        v_sv = c_sv()
        v_mx = c_mx()
        assert abs(v_sv - v_mx) < 1e-12


def test_all_10_measurements_and_two_copy_bell_overlap() -> None:
    dev_sv = device("default.statevector", wires=4, seed=7)
    dev_mx = device("default.mixed", wires=4, seed=7)

    # Bell state on (0, 1) and product state on (2, 3)
    @qnode(dev_sv)
    def multi_meas():
        Hadamard(0)
        CNOT([0, 1])
        RY(0.6, 2)
        return (
            expval(PauliZ(0) @ PauliZ(1)),
            var(PauliZ(0)),
            probs(wires=[0, 1]),
            density_matrix(wires=[0]),
            purity(wires=[0]),
            purity(wires=[0, 1]),
            mutual_info([0], [1]),
            mutual_info([0], [1], log_base=2),
            mutual_info([0], [2]),
        )

    res_sv = multi_meas()
    assert abs(res_sv[0] - 1.0) < 1e-12
    assert abs(res_sv[1] - 1.0) < 1e-12
    assert np.allclose(res_sv[2], [0.5, 0.0, 0.0, 0.5], atol=1e-12)
    assert np.allclose(res_sv[3], 0.5 * np.eye(2), atol=1e-12)
    assert abs(res_sv[4] - 0.5) < 1e-12
    assert abs(res_sv[5] - 1.0) < 1e-12
    assert abs(res_sv[6] - 2.0 * math.log(2.0)) < 1e-12
    assert abs(res_sv[7] - 2.0) < 1e-12
    assert abs(res_sv[8] - 0.0) < 1e-12

    # TwoCopyPrepare + bell_overlap equals Tr(rho^2) = 1 for pure states and < 1 for noisy states
    @qnode(dev_mx)
    def noisy_two_copy_purity(p: float):
        TwoCopyPrepare([RY(0.7, 0), RZ(0.4, 0)], wires_a=[0], wires_b=[1])
        DepolarizingChannel(p, 0)
        DepolarizingChannel(p, 1)
        return bell_overlap([0], [1]), purity(wires=[0])

    ov, pur = noisy_two_copy_purity(0.25)
    assert abs(ov - pur) < 1e-12
    assert ov < 0.8

    # Finite-shot counts and sample
    dev_shots = device("default.statevector", wires=2, shots=512, seed=11)

    @qnode(dev_shots)
    def shot_circ():
        Hadamard(0)
        CNOT([0, 1])
        return counts([0, 1]), sample(PauliZ(0) @ PauliZ(1))

    c_dict, s_arr = shot_circ()
    assert sum(c_dict.values()) == 512
    assert set(c_dict.keys()).issubset({"00", "11"})
    assert s_arr.shape == (512,)
    assert np.all(s_arr == 1.0)


def test_qnode_batch_broadcasting_caching_specs_and_torch_gradients() -> None:
    import torch

    dev = device("default.statevector", wires=3)

    # 1. Batch broadcasting + specs + caching
    @qnode(dev, cache=True)
    def batch_circ(x):
        AngleEmbedding(x, wires=[0, 1, 2], rotation="Y")
        CNOT([0, 1])
        return expval(PauliZ(0))

    x_batch = np.array([[0.0, 0.1, 0.2], [math.pi / 2, 0.3, 0.4], [math.pi, 0.5, 0.6]])
    out = batch_circ(x_batch)
    assert out.shape == (3,)
    assert np.allclose(out, [1.0, 0.0, -1.0], atol=1e-12)

    # Second identical call hits deterministic cache
    prev_hits = batch_circ.cache_hits
    _ = batch_circ(x_batch)
    assert batch_circ.cache_hits >= prev_hits + 3

    sp = batch_circ.specs(np.array([0.2, 0.3, 0.4]))
    assert sp["wires"] == 3
    assert sp["two_qubit_gates"] == 1
    assert sp["effective_cuts"] == 1
    assert sp["predicted_execution_mode"] == "HYBRID_CIRCUIT_CUTTING"

    # 2. Exact PyTorch autograd across adjoint, parameter-shift (incl. 4-pt CRX!), and hybrid nn.Linear
    for dm in ("adjoint", "parameter-shift", "finite-diff"):
        @qnode(dev, interface="torch", diff_method=dm, cache=False)
        def diff_circ(w):
            RY(w[0], 0)
            RX(w[1], 1)
            IsingZZ(w[2], [0, 1])
            CRX(w[3], [1, 2])
            return expval(0.7 * (PauliZ(0) @ PauliZ(2)) - 0.4 * PauliX(1))

        w_np = np.array([0.55, -0.32, 0.78, 0.41], dtype=np.float64)
        w_t = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
        y = diff_circ(w_t)
        y.backward()
        assert w_t.grad is not None
        grad_got = w_t.grad.detach().numpy()

        # Central finite-diff reference
        eps = 1e-6
        grad_ref = np.zeros(4, dtype=np.float64)
        for k in range(4):
            wp = w_np.copy()
            wp[k] += eps
            wm = w_np.copy()
            wm[k] -= eps
            grad_ref[k] = (
                float(diff_circ(torch.tensor(wp)).item()) - float(diff_circ(torch.tensor(wm)).item())
            ) / (2.0 * eps)

        assert np.max(np.abs(grad_got - grad_ref)) < 1e-6, f"{dm} gradient mismatch: {grad_got} vs {grad_ref}"

    # Hybrid PyTorch classical nn.Linear -> QNode chain rule
    linear = torch.nn.Linear(2, 2, dtype=torch.float64)

    @qnode(device("default.statevector", wires=2), interface="torch", diff_method="adjoint", cache=False)
    def hybrid_qnode(angles):
        RY(angles[0], 0)
        RY(angles[1], 1)
        CNOT([0, 1])
        return expval(PauliZ(0) @ PauliZ(1))

    inp = torch.tensor([0.4, -0.7], dtype=torch.float64)
    loss = (hybrid_qnode(linear(inp)) - 0.5) ** 2
    loss.backward()
    assert linear.weight.grad is not None
    assert float(torch.linalg.norm(linear.weight.grad).item()) > 0.0


def test_clifford_tableau_exact_match_6q_and_336q_bell_and_cluster_fast() -> None:
    # 1. Random 6Q Clifford circuit exact match against default.statevector (< 1e-12)
    rng = np.random.default_rng(2026)
    n = 6
    dev_sv = device("default.statevector", wires=n)
    dev_cl = device("default.clifford", wires=n)

    gate_seq = []
    for _ in range(40):
        choice = int(rng.integers(0, 12))
        q0 = int(rng.integers(0, n))
        q1 = int((q0 + 1 + rng.integers(0, n - 1)) % n)
        gate_seq.append((choice, q0, q1))

    def _apply_seq():
        for choice, q0, q1 in gate_seq:
            if choice == 0:
                Hadamard(q0)
            elif choice == 1:
                S(q0)
            elif choice == 2:
                Sdg(q0)
            elif choice == 3:
                PauliX(q0)
            elif choice == 4:
                PauliY(q0)
            elif choice == 5:
                PauliZ(q0)
            elif choice == 6:
                SX(q0)
            elif choice == 7:
                SXdg(q0)
            elif choice == 8:
                CNOT([q0, q1])
            elif choice == 9:
                CZ([q0, q1])
            elif choice == 10:
                ISWAP([q0, q1])
            else:
                ECR([q0, q1])

    obs_list = [
        PauliZ(0) @ PauliX(2) @ PauliY(5),
        PauliX(1) @ PauliZ(3),
        0.5 * (PauliZ(0) @ PauliZ(1)) - 0.3 * (PauliX(2) @ PauliY(4)),
    ]

    @qnode(dev_sv)
    def c6_sv():
        _apply_seq()
        return [expval(o) for o in obs_list] + [var(obs_list[0]), probs([0, 1, 2]), bell_overlap([0, 1], [2, 3])]

    @qnode(dev_cl)
    def c6_cl():
        _apply_seq()
        return [expval(o) for o in obs_list] + [var(obs_list[0]), probs([0, 1, 2]), bell_overlap([0, 1], [2, 3])]

    r_sv = c6_sv()
    r_cl = c6_cl()
    for i in range(4):
        assert abs(r_sv[i] - r_cl[i]) < 1e-12
    assert np.allclose(r_sv[4], r_cl[4], atol=1e-12)
    assert abs(r_sv[5] - r_cl[5]) < 1e-12

    # 2. 336-qubit parallel Bell pairs (168 pairs) in < 2s (typically < 100 ms!)
    t0 = time.perf_counter()
    dev_336 = device("default.clifford", wires=336)

    @qnode(dev_336)
    def bell_336():
        for pair in range(168):
            Hadamard(2 * pair)
            CNOT([2 * pair, 2 * pair + 1])
        return [
            expval(PauliZ(0) @ PauliZ(1)),
            expval(PauliX(0) @ PauliX(1)),
            expval(PauliY(0) @ PauliY(1)),
            expval(PauliZ(334) @ PauliZ(335)),
            expval(PauliX(334) @ PauliX(335)),
            expval(PauliY(334) @ PauliY(335)),
            expval(PauliX(0) @ PauliZ(1)),
        ]

    b_vals = bell_336()
    dt_bell = time.perf_counter() - t0
    assert b_vals == [1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 0.0]
    assert dt_bell < 2.0, f"336Q Bell took too long: {dt_bell:.3f}s"

    # 3. 336-qubit 2D Cluster State stabilizer verification in < 2s
    t1 = time.perf_counter()
    cols = int(math.ceil(math.sqrt(336)))  # 19

    def _cluster_stabilizer(site: int) -> PauliWord:
        r, c = divmod(site, cols)
        pmap = {site: "X"}
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr and 0 <= nc < cols:
                nb = nr * cols + nc
                if 0 <= nb < 336:
                    pmap[nb] = "Z"
        return PauliWord(pmap, 1.0)

    @qnode(dev_336)
    def cluster_336():
        StabilizerCortexLayer(range(336), depth=1, topology="2d_cluster")
        return [
            expval(_cluster_stabilizer(0)),    # corner
            expval(_cluster_stabilizer(10)),   # top edge
            expval(_cluster_stabilizer(100)),  # bulk 4-neighbor
            expval(_cluster_stabilizer(335)),  # bottom-right corner
            expval(PauliZ(100)),               # single-site Z must be 0
        ]

    cl_vals = cluster_336()
    dt_cluster = time.perf_counter() - t1
    assert cl_vals == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert dt_cluster < 2.0, f"336Q 2D Cluster took too long: {dt_cluster:.3f}s"


def test_ojanvu_replay_and_qiskit_backend_devices() -> None:
    assert "default.statevector" in list_devices()
    assert "default.mixed" in list_devices()
    assert "default.clifford" in list_devices()
    assert "ojanvu.planck2" in list_devices()
    assert "ojanvu.replay" in list_devices()
    assert "qiskit.backend" in list_devices()

    # 1. ojanvu.replay device (zero live network calls!)
    dev_oj = device("ojanvu.replay", wires=2, shots=512, seed=2026)

    @qnode(dev_oj)
    def bell_oj():
        Hadamard(0)
        CNOT([0, 1])
        return expval(PauliZ(0) @ PauliZ(1)), counts([0, 1])

    zz_val, c_dict = bell_oj()
    assert abs(zz_val - 1.0) < 1e-9
    assert set(c_dict.keys()).issubset({"00", "11"})
    assert dev_oj.last_receipt is not None
    assert dev_oj.last_receipt["execution_mode"] == "NATIVE_CLIFFORD_MBQC"

    # Fail-closed check: >5 non-Clifford cuts must raise CutBudgetExceededError
    @qnode(device("ojanvu.replay", wires=4, shots=64, allow_bloch_fallback=False, optimize_cuts=False))
    def overflow_oj():
        for i in range(6):
            RY(0.31, i % 4)
            CNOT([i % 4, (i + 1) % 4])
        return expval(PauliZ(0))

    with pytest.raises(CutBudgetExceededError):
        overflow_oj()

    # 2. qiskit.backend device with default BasicSimulator AND OjanvuQiskitBackendV2
    dev_qk = device("qiskit.backend", wires=2, shots=1024)

    @qnode(dev_qk)
    def bell_qk():
        Hadamard(0)
        CNOT([0, 1])
        return expval(PauliX(0) @ PauliX(1)), probs([0, 1])

    xx_qk, p_qk = bell_qk()
    assert abs(xx_qk - 1.0) < 0.05
    assert p_qk[0] + p_qk[3] > 0.99

    replay_qiskit_backend = OjanvuProvider().get_qiskit_backend("planck2_replay")
    dev_qk_oj = device("qiskit.backend", wires=2, shots=512, backend=replay_qiskit_backend)

    @qnode(dev_qk_oj)
    def bell_qk_oj():
        Hadamard(0)
        CNOT([0, 1])
        return expval(PauliZ(0) @ PauliZ(1))

    assert abs(bell_qk_oj() - 1.0) < 1e-9
