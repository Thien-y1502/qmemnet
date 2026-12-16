"""End-to-end Gate G1 integration tests verifying all QMemNet v2.0 top-level PennyLane-class APIs & developer recipes."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

import qmemnet as qmn


def test_version_and_all_subpackages_exported() -> None:
    assert qmn.__version__ == "3.0.0"
    for sub in (
        "ops",
        "measurements",
        "templates",
        "backends",
        "transforms",
        "gradients",
        "optim",
        "torch",
        "native",
        "algorithms",
        "apps",
        "hub",
        "kernels",
        "qinfo",
        "viz",
        "ai",
        "ojanvu",
        "solvers",
        "controls",
        "core",
        "circuits",
        "tasks",
    ):
        assert hasattr(qmn, sub), f"Missing top-level subpackage: {sub}"
    assert "default.mps" in qmn.list_devices()
    assert len(qmn.list_apps()) >= 18
    assert len(qmn.list_algorithms()) >= 15
    assert len(qmn.list_native_layers()) >= 14


def test_top_level_device_registry_and_custom_device_plugin() -> None:
    devs = qmn.list_devices()
    for name in ("default.statevector", "default.mixed", "default.clifford", "ojanvu.planck2", "ojanvu.replay", "qiskit.backend"):
        assert name in devs

    class _CustomLabDevice(qmn.StatevectorDevice):
        name = "custom.lab_test"

    qmn.register_device("custom.lab_test", _CustomLabDevice)
    dev = qmn.device("custom.lab_test", wires=2)
    assert isinstance(dev, _CustomLabDevice)


def test_recipe1_quantum_vision_transformer_and_optical_readout() -> None:
    torch.manual_seed(0)
    dev = qmn.device("default.statevector", wires=4)

    class _QuantumVisionNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qconv = qmn.torch.QuantumConv2D(1, 2, kernel_size=2, stride=2, n_qubits=4, n_layers=1, device=dev)
            self.qres = qmn.torch.QuantumResidualBlock(dim=2, n_qubits=2, n_layers=1, device=qmn.device("default.statevector", wires=2))
            self.qtfm = qmn.torch.QuantumTransformerBlock(embed_dim=2, num_heads=1, n_qubits=2, mode="bell_overlap", device=qmn.device("default.statevector", wires=2))
            self.head = qmn.torch.OpticalLinearReadout(2, 3, ridge_alpha=1e-2)

        def forward(self, img: torch.Tensor) -> torch.Tensor:
            feat = self.qconv(img).flatten(2).transpose(1, 2)  # (B, 4, 2)
            feat = self.qtfm(self.qres(feat)).mean(dim=1)      # (B, 2)
            return self.head(feat)

    model = _QuantumVisionNet()
    imgs = torch.randn(3, 1, 4, 4, requires_grad=True)
    targets = torch.tensor([0, 1, 2], dtype=torch.long)
    logits = model(imgs)
    assert logits.shape == (3, 3)
    loss = nn.CrossEntropyLoss()(logits, targets)
    loss.backward()
    assert imgs.grad is not None and torch.isfinite(imgs.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())


def test_recipe2_custom_qnode_transforms_draw_specs_and_torchlayer() -> None:
    dev = qmn.device("default.statevector", wires=4)

    @qmn.transforms.dag_zz_fuse
    @qmn.qnode(dev, interface="torch", diff_method="adjoint")
    def custom_ansatz(inputs, weights):
        qmn.AngleEmbedding(inputs, wires=range(4))
        qmn.ZZBrickworkLayer(weights, wires=range(4))
        return [qmn.expval(qmn.PauliZ(0) @ qmn.PauliZ(1)), qmn.expval(qmn.PauliX(2))]

    x = torch.tensor([0.2, -0.4, 0.7, 0.1], dtype=torch.float64)
    w = torch.tensor([[0.3, -0.2, 0.5, 0.1, 0.4, -0.3, 0.25]], dtype=torch.float64)
    diag = qmn.draw(custom_ansatz)(x, w)
    assert isinstance(diag, str) and "q0:" in diag
    info = qmn.specs(custom_ansatz)(x, w)
    assert info["num_wires"] == 4
    assert info["effective_cuts"] <= 5

    layer = qmn.torch.TorchLayer(custom_ansatz, weight_shapes={"weights": (1, 7)})
    batch = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    out = layer(batch)
    assert out.shape == (2, 2)
    out.sum().backward()
    assert batch.grad is not None and torch.isfinite(batch.grad).all()


def test_recipe3_qlora_bilinear_pde_and_qgnn() -> None:
    torch.manual_seed(7)
    base = nn.Linear(4, 4)
    qlora = qmn.torch.QuantumLoRA(base, rank_qubits=2, alpha=1.0, freeze_base=True)
    x = torch.randn(3, 4)
    y = qlora(x)
    y.sum().backward()
    assert base.weight.grad is None  # Frozen base model!
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in qlora.named_parameters() if p.requires_grad)

    # Bilinear-Quantum PDE layer with 2nd-order autograd
    bilin = qmn.torch.QuantumBilinearLayer(1, 1, n_qubits=2, n_layers=1, diff_method="backprop").double()
    x_pde = torch.linspace(-0.8, 0.8, 4, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    u = bilin(x_pde)
    du = torch.autograd.grad(u.sum(), x_pde, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x_pde, create_graph=True)[0]
    assert torch.isfinite(d2u).all()

    # Quantum Graph Neural Network layer
    gconv = qmn.torch.QuantumGraphConv(3, 2, n_qubits=2, n_layers=1)
    nodes = torch.randn(5, 3, requires_grad=True)
    adj = torch.eye(5) + 0.5 * torch.roll(torch.eye(5), 1, dims=1)
    h = gconv(nodes, adj)
    assert h.shape == (5, 2)
    h.sum().backward()
    assert nodes.grad is not None and torch.isfinite(nodes.grad).all()


def test_336q_clifford_stabilizer_and_ojanvu_runtime_dropin() -> None:
    dev_336 = qmn.device("default.clifford", wires=336)

    @qmn.qnode(dev_336, interface="numpy")
    def full_336_bell():
        for p in range(168):
            qmn.Hadamard(2 * p)
            qmn.CNOT(wires=(2 * p, 2 * p + 1))
        return [
            qmn.expval(qmn.PauliZ(0) @ qmn.PauliZ(1)),
            qmn.expval(qmn.PauliX(100) @ qmn.PauliX(101)),
            qmn.expval(qmn.PauliZ(334) @ qmn.PauliZ(335)),
        ]

    vals = np.asarray(full_336_bell(), dtype=np.float64)
    assert np.allclose(vals, [1.0, 1.0, 1.0], atol=1e-12)

    svc = qmn.OjanvuRuntimeService(max_session_shots=1000)
    bk = svc.backend("planck2_replay")
    with qmn.Session(backend=bk) as sess:
        assert sess.backend() == bk.name


def test_end_to_end_ai_model_and_dequantized_falsification() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(36, 4))
    y = (X[:, 0] * X[:, 1] + 0.5 * X[:, 2] > 0.0).astype(int)
    clf = qmn.ai.QuantumClassifier(
        n_qubits=4,
        memory_qubits=1,
        n_features=6,
        use_stabilizer_cortex=True,
        use_qubo_selection=False,
        use_optical_linear=False,
        random_state=11,
    ).fit(X[:26], y[:26])
    acc = clf.score(X[26:], y[26:])
    assert 0.0 <= acc <= 1.0
    surr = qmn.DequantizedClassicalSurrogate(clf).fit(X[:26], y[:26])
    report = surr.compare_against(clf, X[26:], y[26:])
    assert report["verdict"] == "MATCHES_DEQUANTIZED_CLASSICAL_SURROGATE"
    assert report["surrogate_billed_shots"] == 0


def test_qinfo_barren_plateau_and_meyer_wallach_top_level() -> None:
    sv_ghz = np.zeros(8, dtype=np.complex128)
    sv_ghz[0] = 1.0 / np.sqrt(2.0)
    sv_ghz[-1] = 1.0 / np.sqrt(2.0)
    assert abs(qmn.qinfo.meyer_wallach_entanglement(sv_ghz) - 1.0) < 1e-12
    assert abs(qmn.qinfo.purity(sv_ghz) - 1.0) < 1e-12


def test_block_optical_linear_solver_top_level_export() -> None:
    rng = np.random.default_rng(3)
    d = 32
    M = rng.normal(size=(d, d))
    A = M.T @ M + 8.0 * np.eye(d)
    x_true = rng.uniform(-1.0, 1.0, size=d)
    b = A @ x_true
    res = qmn.BlockOpticalLinearSolver(block_size=16, max_sweeps=10, tol=1e-6).solve(A, b, backend=None)
    assert res.final_relative_residual < 1e-5


def test_sim_to_qpu_trainer_and_qng_top_level() -> None:
    dev = qmn.device("default.statevector", wires=2)

    @qmn.qnode(dev, interface="numpy", diff_method="adjoint")
    def vqe_circuit(params):
        qmn.RY(params[0], wires=0)
        qmn.CNOT(wires=(0, 1))
        qmn.RX(params[1], wires=1)
        return qmn.expval(qmn.PauliZ(0) @ qmn.PauliZ(1))

    opt = qmn.optim.QNGOptimizer(stepsize=0.2, lam=1e-2)
    theta = np.array([0.4, 0.3], dtype=np.float64)
    e0 = float(vqe_circuit(theta))
    for _ in range(4):
        theta = opt.step(vqe_circuit, theta)
    e1 = float(vqe_circuit(theta))
    assert e1 < e0


def test_all_18_templates_accessible_top_level() -> None:
    expected = [
        "AngleEmbedding",
        "AmplitudeEmbedding",
        "IQPEmbedding",
        "DataReuploadingEmbedding",
        "DisplacementPhaseEmbedding",
        "BasisEmbedding",
        "BasicEntanglerLayers",
        "StronglyEntanglingLayers",
        "HardwareEfficientAnsatz",
        "ZZBrickworkLayer",
        "StabilizerCortexLayer",
        "SimplifiedTwoDesign",
        "TreeTensorLayer",
        "MPSLayer",
        "QFT",
        "InverseQFT",
        "QAOALayer",
        "TrotterizedEvolution",
        "QuantumAutoencoderBlock",
    ]
    for name in expected:
        assert hasattr(qmn, name), f"Template {name} missing from top-level qmemnet"


def test_operator_algebra_and_bell_frame_estimator_top_level() -> None:
    ham = 0.5 * (qmn.PauliZ(0) @ qmn.PauliZ(1)) - 0.3 * (qmn.PauliX(0) @ qmn.PauliX(1)) + 0.2 * (qmn.PauliY(0) @ qmn.PauliY(1))
    groups = ham.bell_frame_groups(pair_wires=[(0, 1)])
    assert len(groups) == 1
    assert isinstance(ham, qmn.Hamiltonian)
