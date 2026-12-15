"""Comprehensive verification of QMemNet v2.0 differentiation engines, QNG metric tensor, optimizers, and Sim-to-QPU trainer."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from qmemnet.backends import device
from qmemnet.gradients import (
    adjoint_diff,
    backprop_diff,
    cut_packed_parameter_shift,
    parameter_shift_diff,
    qng_metric_tensor,
    spsa_diff,
    torch_statevector_execute,
)
from qmemnet.measurements import Hamiltonian, bell_overlap, expval, var
from qmemnet.ojanvu import RecordedReplayBackend
from qmemnet.ops import CNOT, CRX, CRY, CRZ, CPhase, Hadamard, IsingXX, IsingYY, IsingZZ, PhaseShift, RX, RY, RZ, Rot, U3, X, Y, Z
from qmemnet.optim import (
    BatchedSPSAOptimizer,
    PyTorchOptimizerBridge,
    QNGOptimizer,
    RotosolveOptimizer,
    ShotAdaptiveAdam,
    SimToQPUTrainer,
)
from qmemnet.qnode import CircuitTape, qnode
from qmemnet.torch import OpticalLinearReadout, QuantumLinear


def _central_fd_tape(tape: CircuitTape, dev, eps: float = 1e-6) -> np.ndarray:
    base = tape.get_parameters(as_float=True)
    n_p = len(base)
    out0 = np.asarray(dev.execute(tape), dtype=np.float64).reshape(-1)
    jac = np.zeros((out0.size, n_p), dtype=np.float64)
    for k in range(n_p):
        p_plus = list(base)
        p_minus = list(base)
        p_plus[k] += eps
        p_minus[k] -= eps
        y_p = np.asarray(dev.execute(tape.copy_with_params(p_plus)), dtype=np.float64).reshape(-1)
        y_m = np.asarray(dev.execute(tape.copy_with_params(p_minus)), dtype=np.float64).reshape(-1)
        jac[:, k] = (y_p - y_m) / (2.0 * eps)
    return jac


# ---------------------------------------------------------------------------
# 1. Gradient Engine Exactness Tests (< 1e-7 analytic, < 1e-6 vs FD)
# ---------------------------------------------------------------------------


def test_all_exact_differentiators_match_finite_diff_multi_expval() -> None:
    dev = device("default.statevector", wires=4)
    ham = Hamiltonian([0.6, -0.4, 0.3], [Z(0) @ Z(1), X(1) @ X(2), Y(2) @ Y(3)])

    @qnode(dev)
    def circuit(p):
        RY(p[0], 0)
        RX(p[1], 1)
        RZ(p[2], 2)
        PhaseShift(p[3], 3)
        IsingZZ(p[4], [0, 1])
        CRX(p[5], [1, 2])
        CRY(p[6], [2, 3])
        Rot(p[7], p[8], p[9], 0)
        U3(p[10], p[11], p[12], 3)
        return expval(Z(0)), expval(ham), expval(X(1) @ Z(3))

    params = np.array([0.41, -0.73, 0.25, 0.91, -0.35, 0.62, -0.48, 0.19, 0.84, -0.52, 0.33, -0.27, 0.66])
    tape = circuit.construct_tape(params)

    j_fd = _central_fd_tape(tape, dev, eps=1e-6)
    j_adj = adjoint_diff(tape, dev)
    j_bp = backprop_diff(tape, dev)
    j_ps1 = parameter_shift_diff(tape, dev, order=1)
    j_ps2 = parameter_shift_diff(tape, dev, order=2)

    assert j_adj.shape == (3, len(params))
    assert np.max(np.abs(j_adj - j_bp)) < 1e-13
    assert np.max(np.abs(j_ps1 - j_bp)) < 1e-13
    assert np.max(np.abs(j_ps2 - j_bp)) < 1e-13
    assert np.max(np.abs(j_adj - j_fd)) < 1e-7
    assert np.max(np.abs(j_bp - j_fd)) < 1e-7
    assert np.max(np.abs(j_ps1 - j_fd)) < 1e-7
    assert np.max(np.abs(j_ps2 - j_fd)) < 1e-7


def test_adjoint_backprop_and_order2_parameter_shift_on_bell_overlap_and_var() -> None:
    dev = device("default.statevector", wires=4)

    # Multi-measurement: expval + bell_overlap
    @qnode(dev)
    def bell_circ(p):
        RY(p[0], 0)
        RZ(p[1], 1)
        IsingZZ(p[2], [0, 1])
        RY(p[3], 2)
        RX(p[4], 3)
        IsingXX(p[5], [2, 3])
        return bell_overlap([0, 1], [2, 3]), expval(Z(0) @ Z(2))

    p = np.array([0.55, -0.42, 0.71, -0.29, 0.63, 0.38])
    tape = bell_circ.construct_tape(p)
    j_fd = _central_fd_tape(tape, dev)
    j_adj = adjoint_diff(tape, dev)
    j_bp = backprop_diff(tape, dev)
    j_ps = parameter_shift_diff(tape, dev, order=1)

    assert np.max(np.abs(j_adj - j_bp)) < 1e-13
    assert np.max(np.abs(j_adj - j_fd)) < 1e-7
    assert np.max(np.abs(j_ps - j_fd)) < 1e-7

    # Genuine 2-frequency objective: shared parameter across 2 copies in bell_overlap!
    @qnode(dev)
    def two_copy_shared(theta, phi):
        RY(theta, 0)
        RZ(phi, 0)
        RY(theta, 1)
        RZ(0.3, 1)
        return bell_overlap([0], [1])

    tape_2c = two_copy_shared.construct_tape(0.65, -0.4)
    # Group indices (0, 2) correspond to shared parameter `theta` on wire 0 and wire 1
    j_ps_order2 = parameter_shift_diff(tape_2c, dev, order=2, param_groups=[[0, 2], [1]])
    eps = 1e-6
    fd_theta = (two_copy_shared(0.65 + eps, -0.4) - two_copy_shared(0.65 - eps, -0.4)) / (2.0 * eps)
    fd_phi = (two_copy_shared(0.65, -0.4 + eps) - two_copy_shared(0.65, -0.4 - eps)) / (2.0 * eps)
    assert abs(j_ps_order2[0, 0] - fd_theta) < 1e-8
    assert abs(j_ps_order2[0, 1] - fd_phi) < 1e-8

    # Genuine 2-frequency variance measurement var(Z(0)) = 1 - <Z(0)>^2
    @qnode(dev)
    def var_circ(th):
        RY(th[0], 0)
        RX(th[1], 0)
        return var(Z(0))

    tape_var = var_circ.construct_tape(np.array([0.72, -0.51]))
    j_var_fd = _central_fd_tape(tape_var, dev)
    j_var_ps2 = parameter_shift_diff(tape_var, dev, order=2)
    j_var_bp = backprop_diff(tape_var, dev)
    assert np.max(np.abs(j_var_ps2 - j_var_bp)) < 1e-13
    assert np.max(np.abs(j_var_ps2 - j_var_fd)) < 1e-7


def test_cut_packed_parameter_shift_packs_jobs_obeys_k_le_5_and_matches_exact() -> None:
    dev_sv = device("default.statevector", wires=3)

    # 1. QWC-collapsible Hamiltonian: Z(0)@Z(1) and X(2) commute qubit-wise -> 1 circuit per shifted tape!
    @qnode(dev_sv)
    def cut_safe_qwc_circ(p):
        RY(p[0], 0)
        RY(p[1], 1)
        RY(p[2], 2)
        IsingZZ(p[3], [0, 1])  # 1 cut!
        RZ(p[4], 2)
        return expval(Z(0) @ Z(1) + 0.5 * X(2))

    p = np.array([0.4, -0.6, 0.8, 0.55, -0.3])
    tape_qwc = cut_safe_qwc_circ.construct_tape(p)
    j_fd_qwc = _central_fd_tape(tape_qwc, dev_sv)
    j_cp_qwc, stats_qwc = cut_packed_parameter_shift(tape_qwc, dev_sv, max_wires=336, max_cuts=5, return_stats=True)

    assert np.max(np.abs(j_cp_qwc - j_fd_qwc)) < 1e-7
    assert stats_qwc["measurement_circuits"] == 10  # QWC collapses ZZI + IIX into 1 circuit per shifted tape
    assert stats_qwc["multiplexed_jobs"] == 2       # 10 circuits of 1 cut packed at max_cuts=5 -> 2 jobs (5x!)
    assert stats_qwc["compression_ratio"] == 5.0
    assert stats_qwc["max_batch_cuts"] <= 5
    assert stats_qwc["fallback_jobs"] == 0

    # 2. Non-QWC Hamiltonian: Z(0)@Z(1) + 0.5*X(0) requires 2 measurement bases per shifted tape -> 20 circuits -> 4 jobs
    @qnode(dev_sv)
    def cut_safe_non_qwc_circ(p):
        RY(p[0], 0)
        RY(p[1], 1)
        RY(p[2], 2)
        IsingZZ(p[3], [0, 1])  # 1 cut!
        RZ(p[4], 2)
        return expval(Z(0) @ Z(1) + 0.5 * X(0))

    tape = cut_safe_non_qwc_circ.construct_tape(p)
    j_fd = _central_fd_tape(tape, dev_sv)
    j_cp, stats = cut_packed_parameter_shift(tape, dev_sv, max_wires=336, max_cuts=5, return_stats=True)

    assert np.max(np.abs(j_cp - j_fd)) < 1e-7
    assert stats["measurement_circuits"] == 20
    assert stats["multiplexed_jobs"] == 4
    assert stats["compression_ratio"] == 5.0
    assert stats["max_batch_cuts"] <= 5
    assert stats["fallback_jobs"] == 0

    # 3. Bell-frame collapsed Hamiltonian (XX + YY + ZZ collapsed into 1 Bell-frame circuit per shifted tape!)
    @qnode(dev_sv)
    def bell_frame_circ(p):
        RY(p[0], 0)
        RY(p[1], 1)
        IsingZZ(p[2], [0, 1])
        return expval(Z(0) @ Z(1) + 0.4 * (X(0) @ X(1)) - 0.3 * (Y(0) @ Y(1)))

    tape_bf = bell_frame_circ.construct_tape(np.array([0.5, -0.3, 0.7]))
    j_fd_bf = _central_fd_tape(tape_bf, dev_sv)
    j_cp_bf, stats_bf = cut_packed_parameter_shift(tape_bf, dev_sv, max_wires=336, max_cuts=5, return_stats=True)
    assert np.max(np.abs(j_cp_bf - j_fd_bf)) < 1e-7
    assert stats_bf["measurement_circuits"] == 6
    assert stats_bf["multiplexed_jobs"] <= 3
    assert stats_bf["max_batch_cuts"] <= 5
    assert stats_bf["fallback_jobs"] == 0

    # 4. Offline OjanvuReplayDevice execution (ZERO live network calls)
    dev_replay = device("ojanvu.replay", wires=3, shots=512, seed=42)
    j_replay, stats_r = cut_packed_parameter_shift(tape, dev_replay, max_wires=336, max_cuts=5, return_stats=True)
    assert j_replay.shape == j_fd.shape
    assert np.all(np.isfinite(j_replay))
    assert stats_r["max_batch_cuts"] <= 5
    assert stats_r["fallback_jobs"] == 0
    assert stats_r["multiplexed_jobs"] == 4


@pytest.mark.parametrize(
    "diff_method",
    ["adjoint", "backprop", "parameter-shift", "cut-packed-parameter-shift", "spsa"],
)
def test_all_registered_diff_methods_work_through_qnode_torch_backward(diff_method: str) -> None:
    dev = device("default.statevector", wires=2)

    @qnode(dev, interface="torch", diff_method=diff_method)
    def circ(w):
        RY(w[0], 0)
        RY(w[1], 1)
        IsingZZ(w[2], [0, 1])
        return expval(Z(0) @ Z(1))

    w = torch.tensor([0.5, -0.4, 0.6], dtype=torch.float64, requires_grad=True)
    out = circ(w)
    out.backward()
    assert w.grad is not None
    assert torch.all(torch.isfinite(w.grad))
    assert float(torch.linalg.norm(w.grad).item()) > 1e-6


def test_spsa_diff_packs_into_single_job_and_is_unbiased() -> None:
    dev = device("default.statevector", wires=2)

    @qnode(dev)
    def circ(p):
        RY(p[0], 0)
        RY(p[1], 1)
        IsingZZ(p[2], [0, 1])  # k_eff = 1 -> 2 * 1 = 2 <= 5 -> packs into 1 single job!
        return expval(Z(0) @ Z(1))

    p = np.array([0.6, -0.45, 0.35])
    tape = circ.construct_tape(p)
    j_exact = adjoint_diff(tape, dev)

    rng = np.random.default_rng(123)
    j_spsa_1 = spsa_diff(tape, dev, c=0.05, rng=rng, pack_cuts=True)
    assert j_spsa_1.shape == j_exact.shape
    assert spsa_diff.last_stats["packed_into_single_job"] is True
    assert spsa_diff.last_stats["multiplexed_jobs"] == 1
    assert spsa_diff.last_stats["max_batch_cuts"] <= 5

    # Averaged over many Rademacher samples, SPSA converges tightly to exact gradient
    j_spsa_avg = spsa_diff(tape, dev, c=1e-3, rng=np.random.default_rng(7), pack_cuts=True, num_samples=400)
    assert np.max(np.abs(j_spsa_avg - j_exact)) < 0.08


def test_qnode_torch_backprop_exact_higher_order_derivatives() -> None:
    dev = device("default.statevector", wires=2)

    @qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, w):
        RY(x, 0)
        RY(2.0 * x, 1)
        IsingZZ(w[0], [0, 1])
        RX(w[1], 0)
        return expval(Z(0) @ Z(1))

    x = torch.tensor(0.55, dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.4, -0.35], dtype=torch.float64, requires_grad=True)
    u = circuit(x, w)
    du = torch.autograd.grad(u, x, create_graph=True)[0]
    d2u = torch.autograd.grad(du, x, create_graph=True)[0]

    # Verify d^2 u / dx^2 against high-precision central FD
    eps = 1e-4
    f_eval = lambda xv: float(circuit(torch.tensor(xv, dtype=torch.float64), w.detach()).detach().item())
    fd1 = (f_eval(0.55 + eps) - f_eval(0.55 - eps)) / (2.0 * eps)
    fd2 = (f_eval(0.55 + eps) - 2.0 * f_eval(0.55) + f_eval(0.55 - eps)) / (eps**2)

    assert abs(float(du.detach().item()) - fd1) < 1e-7
    assert abs(float(d2u.detach().item()) - fd2) < 1e-6

    # Backpropagate through the 2nd derivative into trainable quantum weights w!
    pde_loss = (d2u + 2.0 * u) ** 2
    pde_loss.backward()
    assert w.grad is not None
    assert torch.all(torch.isfinite(w.grad))
    assert float(torch.linalg.norm(w.grad).item()) > 1e-6


# ---------------------------------------------------------------------------
# 2. Fubini-Study Metric Tensor & Optimizers Tests
# ---------------------------------------------------------------------------


def test_qng_metric_tensor_properties_and_analytic_check() -> None:
    dev = device("default.statevector", wires=3)

    # Analytic check: RY(theta, 0)|0> has exact Fubini-Study metric g_00 = 1/4
    @qnode(dev)
    def single_ry(th):
        RY(th, 0)
        return expval(Z(0))

    g_1 = qng_metric_tensor(single_ry.construct_tape(0.8), dev, approx="full", reg=0.0)
    assert abs(g_1[0, 0] - 0.25) < 1e-12

    # Multi-layer entangled circuit: symmetric PSD across full, block-diag, diag
    @qnode(dev)
    def vqc(p):
        RY(p[0], 0)
        RY(p[1], 1)
        RY(p[2], 2)
        CNOT([0, 1])
        CNOT([1, 2])
        RX(p[3], 0)
        RZ(p[4], 1)
        IsingZZ(p[5], [0, 2])
        return expval(Z(0) @ Z(2))

    tape = vqc.construct_tape(np.array([0.4, 0.7, -0.3, 0.5, -0.6, 0.25]))
    for mode in ("full", "block-diag", "diag"):
        g_raw = qng_metric_tensor(tape, dev, approx=mode, reg=0.0)
        assert g_raw.shape == (6, 6)
        assert np.allclose(g_raw, g_raw.T, atol=1e-12)
        eigs_raw = np.linalg.eigvalsh(g_raw)
        assert np.min(eigs_raw) >= -1e-10

        g_reg = qng_metric_tensor(tape, dev, approx=mode, reg=1e-4)
        assert np.min(np.linalg.eigvalsh(g_reg)) >= 1e-4 - 1e-10


    # Hardware-compatible QNG metric tensor on offline OjanvuReplayDevice (ZERO live network calls)
    dev_rep = device("ojanvu.replay", wires=2, shots=256, seed=17)

    @qnode(dev_rep)
    def small_vqc(p):
        RY(p[0], 0)
        RY(p[1], 1)
        IsingZZ(p[2], [0, 1])
        return expval(Z(0) @ Z(1))

    g_rep = qng_metric_tensor(small_vqc.construct_tape(np.array([0.4, -0.5, 0.3])), dev_rep, approx="block-diag", reg=1e-4)
    assert g_rep.shape == (3, 3)
    assert np.allclose(g_rep, g_rep.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(g_rep)) >= 1e-4 - 1e-10


def test_all_quantum_optimizers_strictly_decrease_variational_objective() -> None:
    dev = device("default.statevector", wires=2)
    ham = Hamiltonian([1.0, 0.6, -0.4], [Z(0), Z(1), X(0) @ X(1)])

    @qnode(dev)
    def vqe(p):
        RY(p[0], 0)
        RY(p[1], 1)
        CNOT([0, 1])
        RY(p[2], 0)
        RY(p[3], 1)
        return expval(ham)

    init_p = np.array([0.3, -0.4, 0.5, -0.2], dtype=np.float64)
    init_cost = float(vqe(init_p))

    # 1. QNGOptimizer
    qng = QNGOptimizer(stepsize=0.2, lam=1e-3, approx="block-diag")
    p_qng = init_p.copy()
    for _ in range(15):
        p_qng, _ = qng.step_and_cost(vqe, p_qng)
    final_qng = float(vqe(p_qng))
    assert final_qng < init_cost - 0.5

    # 2. RotosolveOptimizer (gradient-free analytical!)
    roto = RotosolveOptimizer(max_sweeps=4)
    p_roto, hist_roto = roto.minimize(vqe, init_p.copy())
    final_roto = float(vqe(p_roto))
    assert final_roto < init_cost - 0.5
    assert hist_roto[-1] <= hist_roto[0] + 1e-12

    # 3. BatchedSPSAOptimizer
    spsa = BatchedSPSAOptimizer(lr=0.25, c=0.1, seed=2026)
    p_spsa = init_p.copy()
    batch_calls = 0

    def _batch_eval(pts):
        nonlocal batch_calls
        batch_calls += 1
        return [float(vqe(pt)) for pt in pts]

    for _ in range(40):
        p_spsa = spsa.step(vqe, p_spsa, batch_eval_fn=_batch_eval)
    final_spsa = float(vqe(p_spsa))
    assert batch_calls == 40
    assert final_spsa < init_cost - 0.5

    # 4. ShotAdaptiveAdam (finite-shot QNode)
    dev_shots = device("default.statevector", wires=2, shots=64, seed=99)

    @qnode(dev_shots)
    def vqe_shots(p):
        RY(p[0], 0)
        RY(p[1], 1)
        CNOT([0, 1])
        RY(p[2], 0)
        RY(p[3], 1)
        return expval(ham)

    sa_adam = ShotAdaptiveAdam(lr=0.15, min_shots=32, max_shots=256)
    p_sa = init_p.copy()
    for _ in range(20):
        p_sa, _ = sa_adam.step_and_cost(vqe_shots, p_sa)
    final_sa = float(vqe(p_sa))  # Evaluate exact energy at converged params
    assert final_sa < init_cost - 0.4
    assert sa_adam.total_shots > 0
    assert len(sa_adam.shot_history) == 20
    assert np.all(sa_adam.per_param_shots >= 32) and np.all(sa_adam.per_param_shots <= 256)


def test_pytorch_optimizer_bridge_and_sim_to_qpu_trainer() -> None:
    torch.manual_seed(42)

    class HybridModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qlayer = QuantumLinear(2, 4, n_qubits=2, n_layers=1, ansatz="zz_brickwork")
            self.head = OpticalLinearReadout(4, 1, ridge_alpha=1e-2, max_rounds=2, iters_per_round=5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.qlayer(x))

    # Synthetic smooth regression task
    rng = np.random.default_rng(7)
    X_tr = torch.tensor(rng.uniform(-1.0, 1.0, size=(12, 2)), dtype=torch.float32)
    y_tr = torch.sin(X_tr[:, 0:1]) + 0.5 * torch.cos(X_tr[:, 1:2])
    X_va = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32)
    y_va = torch.sin(X_va[:, 0:1]) + 0.5 * torch.cos(X_va[:, 1:2])

    # PyTorchOptimizerBridge standalone check
    m_bridge = HybridModel()
    bridge = PyTorchOptimizerBridge(m_bridge, lr=0.05, t_max=10, max_grad_norm=1.0)
    lr0 = bridge.current_lr
    loss0 = nn.MSELoss()(m_bridge(X_tr), y_tr)
    info0 = bridge.step(loss0)
    assert info0["loss"] is not None and math.isfinite(info0["grad_norm"])
    for _ in range(5):
        l = nn.MSELoss()(m_bridge(X_tr), y_tr)
        bridge.step(l)
    assert bridge.current_lr < lr0

    # Full 2-Stage Sim-to-QPU Trainer check (default.statevector -> ojanvu.replay + optical refresh!)
    model = HybridModel()
    sim_dev = device("default.statevector", wires=2)
    replay_dev = device("ojanvu.replay", wires=2, shots=64, seed=2026)

    trainer = SimToQPUTrainer(
        model,
        sim_device=sim_dev,
        qpu_device=replay_dev,
        loss_fn=nn.MSELoss(),
        lr=0.05,
        qpu_lr=0.03,
        seed=2026,
    )
    res = trainer.fit(
        X_tr,
        y_tr,
        X_val=X_va,
        y_val=y_va,
        sim_epochs=15,
        qpu_steps=3,
        refresh_optical_readout=True,
    )
    assert len(res.sim_history) == 15
    assert len(res.qpu_history) == 3
    assert res.best_sim_val_loss < res.sim_history[0]["val_loss"]
    assert res.total_qpu_shots > 0
    assert res.optical_refreshed is True
    assert res.optical_fit_info is not None
    assert res.optical_fit_info["solver_used"] == "OpticalIterativeRefinementSolver"
    assert res.qpu_history[-1]["cumulative_shots"] > 0
    assert model.qlayer.qdevice is replay_dev
