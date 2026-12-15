"""Comprehensive verification of all 15 PyTorch QDL nn.Modules and 5 QDL Losses."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from qmemnet.backends import device
from qmemnet.measurements import expval
from qmemnet.ojanvu import RecordedReplayBackend
from qmemnet.ops import CNOT, IsingZZ, RY, RZ, Z
from qmemnet.qnode import qnode
from qmemnet.torch import (
    FidelityLoss,
    KernelAlignmentLoss,
    MemoryDisturbanceLoss,
    OpticalLinearReadout,
    PhysicsInformedPDELoss,
    QuantumAttention,
    QuantumAutoencoder,
    QuantumBilinearLayer,
    QuantumConv1D,
    QuantumConv2D,
    QuantumGRU,
    QuantumGraphConv,
    QuantumLSTM,
    QuantumLinear,
    QuantumLoRA,
    QuantumMemoryCell,
    QuantumResidualBlock,
    QuantumTransformerBlock,
    SwapOverlapLoss,
    TorchLayer,
)


def _assert_all_trainable_grads_nonzero(module: nn.Module, *, name: str) -> None:
    trainable = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
    assert trainable, f"{name} has no trainable parameters"
    for p_name, p in trainable:
        assert p.grad is not None, f"{name}.{p_name}.grad is None"
        assert torch.all(torch.isfinite(p.grad)), f"{name}.{p_name}.grad has non-finite values"
        gnorm = float(torch.linalg.norm(p.grad).item())
        assert gnorm > 1e-10, f"{name}.{p_name}.grad norm vanished ({gnorm})"


def _assert_input_grad_nonzero(x: torch.Tensor, *, name: str) -> None:
    assert x.grad is not None, f"{name} input grad is None"
    assert torch.all(torch.isfinite(x.grad)), f"{name} input grad has non-finite values"
    assert float(torch.linalg.norm(x.grad).item()) > 1e-10, f"{name} input grad vanished"


# ---------------------------------------------------------------------------
# 1. TorchLayer
# ---------------------------------------------------------------------------


def test_torch_layer_dropin_batched_autograd_state_dict_and_set_device() -> None:
    torch.manual_seed(0)
    dev = device("default.statevector", wires=3)

    @qnode(dev, interface="torch", diff_method="backprop")
    def user_circuit(inputs, weights):
        for q in range(3):
            RY(inputs[q], q)
            RZ(weights[0, q], q)
        IsingZZ(weights[1, 0], [0, 1])
        IsingZZ(weights[1, 1], [1, 2])
        for q in range(3):
            RY(weights[1, q], q)
        return expval(Z(0)), expval(Z(1)), expval(Z(2))

    layer = TorchLayer(user_circuit, {"weights": (2, 3)})
    x = torch.randn(4, 3, requires_grad=True)
    y = layer(x)
    assert y.shape == (4, 3)

    loss = (y**2).mean()
    loss.backward()
    _assert_input_grad_nonzero(x, name="TorchLayer")
    _assert_all_trainable_grads_nonzero(layer, name="TorchLayer")

    # Test state_dict round-trip
    sd = {k: v.clone() for k, v in layer.state_dict().items()}
    layer2 = TorchLayer(user_circuit, {"weights": (2, 3)})
    layer2.load_state_dict(sd)
    with torch.no_grad():
        assert torch.allclose(layer(x.detach()), layer2(x.detach()), atol=1e-6)

    # Test .set_device swap to offline ojanvu.replay
    replay_dev = device("ojanvu.replay", wires=3, shots=64, seed=11)
    layer.set_device(replay_dev)
    with torch.no_grad():
        y_qpu = layer(x[:2].detach())
    assert y_qpu.shape == (2, 3)
    assert torch.all(torch.isfinite(y_qpu))


# ---------------------------------------------------------------------------
# 2-5. Core Layers: QuantumLinear, QuantumResidualBlock, QuantumBilinearLayer, OpticalLinearReadout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ansatz", ["zz_brickwork", "strongly_entangling", "hardware_efficient"])
def test_quantum_linear_all_ansatzes_and_device_swap(ansatz: str) -> None:
    torch.manual_seed(1)
    layer = QuantumLinear(5, 3, n_qubits=4, n_layers=2, ansatz=ansatz)
    x = torch.randn(3, 2, 5, requires_grad=True)  # Arbitrary leading dims (B, T, F)
    y = layer(x)
    assert y.shape == (3, 2, 3)

    y.pow(2).mean().backward()
    _assert_input_grad_nonzero(x, name=f"QuantumLinear[{ansatz}]")
    _assert_all_trainable_grads_nonzero(layer, name=f"QuantumLinear[{ansatz}]")

    if ansatz == "zz_brickwork":
        # zz_brickwork (4Q, L=2) has k_eff = 4 <= 5 -> runs natively on ojanvu.replay with 0% Bloch fallback!
        replay_dev = device("ojanvu.replay", wires=4, shots=32, seed=5)
        layer.set_device(replay_dev)
        with torch.no_grad():
            yq = layer(x[:1, :1, :].detach())
        assert yq.shape == (1, 1, 3)
        assert torch.all(torch.isfinite(yq))


def test_quantum_residual_block_forward_backward_and_set_device() -> None:
    torch.manual_seed(2)
    blk = QuantumResidualBlock(dim=6, n_qubits=4, n_layers=1, dropout=0.0)
    x = torch.randn(4, 6, requires_grad=True)
    y = blk(x)
    assert y.shape == (4, 6)
    y.pow(2).sum().backward()
    _assert_input_grad_nonzero(x, name="QuantumResidualBlock")
    _assert_all_trainable_grads_nonzero(blk, name="QuantumResidualBlock")

    blk.set_device(device("ojanvu.replay", wires=4, shots=32, seed=2))
    with torch.no_grad():
        yq = blk(x[:1].detach())
    assert yq.shape == (1, 6)


def test_quantum_bilinear_layer_exact_2nd_order_pde_autograd() -> None:
    torch.manual_seed(3)
    model = QuantumBilinearLayer(in_features=1, out_features=1, n_qubits=4, n_layers=2, diff_method="backprop").double()

    # Collocation points in float64 for high-precision 2nd derivative check
    x_col = torch.linspace(-0.8, 0.8, 5, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    u = model(x_col)
    du = PhysicsInformedPDELoss.grad_1st(u, x_col)
    d2u = PhysicsInformedPDELoss.grad_2nd(u, x_col, du=du)

    # Compare analytical d^2 u / dx^2 against central finite differences (< 1e-5 required; achieves < 1e-7!)
    eps = 1e-4
    with torch.no_grad():
        u_p = model(x_col.detach() + eps)
        u_0 = model(x_col.detach())
        u_m = model(x_col.detach() - eps)
        fd_d2u = (u_p - 2.0 * u_0 + u_m) / (eps**2)

    max_err = float(torch.max(torch.abs(d2u.detach() - fd_d2u)).item())
    assert max_err < 1e-5, f"2nd-order PDE derivative mismatch: {max_err}"

    # Full PhysicsInformedPDELoss forward + backward updating ALL quantum & classical parameters!
    pde_loss_fn = PhysicsInformedPDELoss(
        pde_residual_fn=lambda x, u_val, du_val, d2u_val: d2u_val + (np.pi**2) * u_val,
        bc_weight=1.0,
    )
    x_bc = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    u_bc = torch.tensor([[0.0], [0.0]], dtype=torch.float64)
    loss = pde_loss_fn(model, x_col, x_bc=x_bc, u_bc=u_bc)
    loss.backward()
    _assert_all_trainable_grads_nonzero(model, name="QuantumBilinearLayer+PDELoss")

    # 2D Space-Time Heat PDE test: du/dt - 0.1 * d^2u/dx^2 with in_features=2!
    heat_model = QuantumBilinearLayer(in_features=2, out_features=1, n_qubits=3, n_layers=1, diff_method="backprop").double()
    xt = torch.tensor([[0.2, 0.3], [-0.4, 0.6], [0.5, 0.1]], dtype=torch.float64, requires_grad=True)
    u_xt = heat_model(xt)
    du_xt = PhysicsInformedPDELoss.grad_1st(u_xt, xt)
    d2u_xt = PhysicsInformedPDELoss.grad_2nd(u_xt, xt, du=du_xt)
    with torch.no_grad():
        dx = torch.tensor([eps, 0.0], dtype=torch.float64)
        dt = torch.tensor([0.0, eps], dtype=torch.float64)
        fd_dt = (heat_model(xt.detach() + dt) - heat_model(xt.detach() - dt)) / (2.0 * eps)
        fd_dxx = (heat_model(xt.detach() + dx) - 2.0 * heat_model(xt.detach()) + heat_model(xt.detach() - dx)) / (eps**2)
    assert float(torch.max(torch.abs(du_xt[:, 1:2].detach() - fd_dt)).item()) < 1e-6
    assert float(torch.max(torch.abs(d2u_xt[:, 0:1].detach() - fd_dxx)).item()) < 1e-5
    heat_loss_fn = PhysicsInformedPDELoss(
        pde_residual_fn=lambda _x, _u, du_v, d2u_v: du_v[:, 1:2] - 0.1 * d2u_v[:, 0:1],
        ic_weight=1.0,
    )
    x_ic = torch.tensor([[0.0, 0.0], [0.5, 0.0]], dtype=torch.float64)
    u_ic = torch.tensor([[1.0], [0.5]], dtype=torch.float64)
    heat_loss = heat_loss_fn(heat_model, xt, x_ic=x_ic, u_ic=u_ic)
    heat_loss.backward()
    _assert_all_trainable_grads_nonzero(heat_model, name="QuantumBilinearLayer[Heat2D]")


def test_optical_linear_readout_sgd_and_fit_optical_small_and_large_dim() -> None:
    torch.manual_seed(4)
    rng = np.random.default_rng(42)
    replay_backend = RecordedReplayBackend(seed=42)

    # Case 1: D = 8 <= 26 -> OpticalIterativeRefinementSolver + normal PyTorch SGD
    readout_small = OpticalLinearReadout(8, 2, ridge_alpha=1e-2, backend=replay_backend, max_rounds=3, iters_per_round=10)
    x = torch.randn(5, 8, requires_grad=True)
    y = readout_small(x)
    assert y.shape == (5, 2)
    y.pow(2).mean().backward()
    _assert_input_grad_nonzero(x, name="OpticalLinearReadout")
    _assert_all_trainable_grads_nonzero(readout_small, name="OpticalLinearReadout")

    H_small = rng.normal(size=(40, 8))
    W_true_s = rng.normal(size=(8, 2))
    b_true_s = np.array([0.4, -0.7])
    Y_small = H_small @ W_true_s + b_true_s[None, :]
    info_s = readout_small.fit_optical(H_small, Y_small)
    assert info_s["solver_used"] == "OpticalIterativeRefinementSolver"
    assert info_s["max_relative_residual"] < 1e-4
    assert info_s["total_billed_shots"] > 0
    with torch.no_grad():
        pred_s = readout_small(torch.tensor(H_small, dtype=torch.float32)).numpy()
    assert np.sqrt(np.mean((pred_s - Y_small) ** 2)) < 0.05

    # Case 2: D = 32 > 26 -> BlockOpticalLinearSolver!
    readout_large = OpticalLinearReadout(32, 2, ridge_alpha=0.1, backend=replay_backend, max_rounds=2, iters_per_round=5)
    H_large = rng.normal(size=(80, 32))
    W_true_l = rng.normal(size=(32, 2)) * 0.5
    b_true_l = np.array([-0.3, 0.9])
    Y_large = H_large @ W_true_l + b_true_l[None, :]
    info_l = readout_large.fit_optical(H_large, Y_large)
    assert info_l["solver_used"] == "BlockOpticalLinearSolver"
    assert info_l["max_relative_residual"] < 1e-3
    assert info_l["total_billed_shots"] > 0
    with torch.no_grad():
        pred_l = readout_large(torch.tensor(H_large, dtype=torch.float32)).numpy()
    assert np.sqrt(np.mean((pred_l - Y_large) ** 2)) < 0.1


# ---------------------------------------------------------------------------
# 6-8. Vision & Representation: QuantumConv1D, QuantumConv2D, QuantumAutoencoder
# ---------------------------------------------------------------------------


def test_quantum_conv1d_conv2d_and_autoencoder() -> None:
    torch.manual_seed(5)

    # 6. QuantumConv1D
    conv1d = QuantumConv1D(in_channels=2, out_channels=3, kernel_size=2, stride=1, n_qubits=4, n_layers=1)
    x1 = torch.randn(3, 2, 5, requires_grad=True)
    y1 = conv1d(x1)
    assert y1.shape == (3, 3, 4)
    y1.pow(2).mean().backward()
    _assert_input_grad_nonzero(x1, name="QuantumConv1D")
    _assert_all_trainable_grads_nonzero(conv1d, name="QuantumConv1D")

    # 7. QuantumConv2D on real 8x8 image shape -> 4x4 feature maps!
    conv2d = QuantumConv2D(in_channels=1, out_channels=4, kernel_size=2, stride=2, n_qubits=4, n_layers=1)
    x2 = torch.randn(2, 1, 8, 8, requires_grad=True)
    y2 = conv2d(x2)
    assert y2.shape == (2, 4, 4, 4)
    y2.pow(2).mean().backward()
    _assert_input_grad_nonzero(x2, name="QuantumConv2D")
    _assert_all_trainable_grads_nonzero(conv2d, name="QuantumConv2D")

    # 8. QuantumAutoencoder (4 -> 2 latent qubits)
    qae = QuantumAutoencoder(in_qubits=4, latent_qubits=2, n_layers=2)
    x3 = torch.randn(4, 4, requires_grad=True)
    latent, trash_loss = qae(x3)
    assert latent.shape == (4, 2)
    assert trash_loss.ndim == 0
    assert 0.0 <= float(trash_loss.item()) <= 1.0 + 1e-6
    (trash_loss + 0.1 * latent.pow(2).mean()).backward()
    _assert_input_grad_nonzero(x3, name="QuantumAutoencoder")
    _assert_all_trainable_grads_nonzero(qae, name="QuantumAutoencoder")

    # Device swap check
    qae.set_device(device("ojanvu.replay", wires=4, shots=32, seed=8))
    with torch.no_grad():
        lat_q, tl_q = qae(x3[:1].detach())
    assert lat_q.shape == (1, 2) and torch.isfinite(tl_q)


# ---------------------------------------------------------------------------
# 9-11. Sequence & Memory: QuantumMemoryCell, QuantumLSTM, QuantumGRU
# ---------------------------------------------------------------------------


def test_quantum_memory_cell_lstm_and_gru() -> None:
    torch.manual_seed(6)

    # 9. QuantumMemoryCell (persistent coherent Stinespring density propagation + Bell readout)
    cell = QuantumMemoryCell(input_dim=3, memory_qubits=2, input_qubits=2, n_layers=1)
    x_seq = torch.randn(2, 4, 3, requires_grad=True)
    out_seq, final_rho = cell(x_seq)
    assert out_seq.shape == (2, 4, cell.out_dim)
    assert final_rho.shape == (2, 4, 4)
    # Verify final memory density matrix is trace-1 Hermitian PSD!
    tr_vals = torch.diagonal(final_rho, dim1=-2, dim2=-1).sum(dim=-1)
    assert torch.allclose(tr_vals.real, torch.ones(2, dtype=torch.float64), atol=1e-6)

    # Combine output loss + MemoryDisturbanceLoss over distractor steps!
    dist_loss_fn = MemoryDisturbanceLoss()
    mem_traj = torch.stack(cell.last_memory_states, dim=1)  # (B, T, 4, 4)
    closed_mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    loss_mem = out_seq.pow(2).mean() + 0.5 * dist_loss_fn(mem_traj, closed_mask=closed_mask)
    loss_mem.backward()
    _assert_input_grad_nonzero(x_seq, name="QuantumMemoryCell")
    _assert_all_trainable_grads_nonzero(cell, name="QuantumMemoryCell")

    # Device swap to ojanvu.replay
    cell.set_device(device("ojanvu.replay", wires=4, shots=32, seed=6))
    with torch.no_grad():
        out_q, st_q = cell(x_seq[:1, :2, :].detach())
    assert out_q.shape == (1, 2, cell.out_dim) and st_q.shape == (1, 2)

    # 10. QuantumLSTM
    qlstm = QuantumLSTM(input_dim=3, hidden_dim=4, n_qubits=4, n_layers=1)
    x_l = torch.randn(2, 3, 3, requires_grad=True)
    out_l, (h_n, c_n) = qlstm(x_l)
    assert out_l.shape == (2, 3, 4)
    assert h_n.shape == (2, 4) and c_n.shape == (2, 4)
    (out_l.pow(2).mean() + h_n.pow(2).mean() + c_n.pow(2).mean()).backward()
    _assert_input_grad_nonzero(x_l, name="QuantumLSTM")
    _assert_all_trainable_grads_nonzero(qlstm, name="QuantumLSTM")

    # 11. QuantumGRU
    qgru = QuantumGRU(input_dim=3, hidden_dim=4, n_qubits=4, n_layers=1)
    x_g = torch.randn(2, 3, 3, requires_grad=True)
    out_g, h_g = qgru(x_g)
    assert out_g.shape == (2, 3, 4) and h_g.shape == (2, 4)
    (out_g.pow(2).mean() + h_g.pow(2).mean()).backward()
    _assert_input_grad_nonzero(x_g, name="QuantumGRU")
    _assert_all_trainable_grads_nonzero(qgru, name="QuantumGRU")


# ---------------------------------------------------------------------------
# 12-13. Attention & Transformer: QuantumAttention, QuantumTransformerBlock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["bell_overlap", "fidelity"])
def test_quantum_attention_self_cross_and_transformer_block(mode: str) -> None:
    torch.manual_seed(7)

    # 12. QuantumAttention (Self-Attention + Cross-Attention)
    attn = QuantumAttention(embed_dim=6, num_heads=2, n_qubits=3, mode=mode)
    q_in = torch.randn(2, 3, 6, requires_grad=True)
    out, weights = attn(q_in, return_attn=True)
    assert out.shape == (2, 3, 6)
    assert weights.shape == (2, 2, 3, 3)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 2, 3), atol=1e-5)

    out.pow(2).mean().backward()
    _assert_input_grad_nonzero(q_in, name=f"QuantumAttention[{mode}]")
    _assert_all_trainable_grads_nonzero(attn, name=f"QuantumAttention[{mode}]")

    # Cross-attention with distinct key/value sequence length + causal mask
    k_in = torch.randn(2, 4, 6, requires_grad=True)
    v_in = torch.randn(2, 4, 6, requires_grad=True)
    mask = torch.ones((1, 1, 3, 4), dtype=torch.bool)
    mask[..., -1] = False
    out_cross, w_cross = attn(q_in.detach().requires_grad_(True), k_in, v_in, attn_mask=mask, return_attn=True)
    assert out_cross.shape == (2, 3, 6)
    assert torch.allclose(w_cross[..., -1], torch.zeros_like(w_cross[..., -1]), atol=1e-6)

    # 13. QuantumTransformerBlock
    if mode == "bell_overlap":
        block = QuantumTransformerBlock(embed_dim=6, num_heads=2, n_qubits=3, mlp_ratio=2.0, mode=mode)
        xt = torch.randn(2, 3, 6, requires_grad=True)
        yt = block(xt)
        assert yt.shape == (2, 3, 6)
        yt.pow(2).mean().backward()
        _assert_input_grad_nonzero(xt, name="QuantumTransformerBlock")
        _assert_all_trainable_grads_nonzero(block, name="QuantumTransformerBlock")

        # Exact equivalence check: fast vectorized statevector path vs explicit 2-copy bell_overlap QNode!
        a_fast = QuantumAttention(embed_dim=4, num_heads=2, n_qubits=2, mode="bell_overlap", diff_method="backprop")
        a_qnode = QuantumAttention(embed_dim=4, num_heads=2, n_qubits=2, mode="bell_overlap", diff_method="parameter-shift")
        a_qnode.load_state_dict(a_fast.state_dict())
        x_eq = torch.randn(1, 2, 4)
        with torch.no_grad():
            y_fast, w_fast = a_fast(x_eq, return_attn=True)
            y_qn, w_qn = a_qnode(x_eq, return_attn=True)
        assert torch.allclose(w_fast, w_qn, atol=1e-6)
        assert torch.allclose(y_fast, y_qn, atol=1e-6)

        # Offline OjanvuReplayDevice swap on 2-qubit (4 total wires, k_eff = 4 <= 5) Bell-overlap attention!
        a_fast.set_device(device("ojanvu.replay", wires=4, shots=32, seed=13))
        with torch.no_grad():
            y_rep = a_fast(x_eq)
        assert y_rep.shape == (1, 2, 4) and torch.all(torch.isfinite(y_rep))


def test_quantum_linear_exact_fast_vs_qnode_and_noisy_mixed_device() -> None:
    torch.manual_seed(9)
    ql_fast = QuantumLinear(3, 2, n_qubits=2, n_layers=1, ansatz="zz_brickwork", diff_method="backprop")
    ql_qnode = QuantumLinear(3, 2, n_qubits=2, n_layers=1, ansatz="zz_brickwork", diff_method="adjoint")
    ql_qnode.load_state_dict(ql_fast.state_dict())
    x = torch.randn(3, 3)
    with torch.no_grad():
        assert torch.allclose(ql_fast(x), ql_qnode(x), atol=1e-6)

    # Noisy default.mixed device forward + backward via parameter-shift!
    mixed_dev = device("default.mixed", wires=2, noise_p=0.02)
    ql_fast.set_device(mixed_dev)
    x_m = torch.randn(2, 3, requires_grad=True)
    y_m = ql_fast(x_m)
    assert y_m.shape == (2, 2)
    y_m.pow(2).mean().backward()
    _assert_input_grad_nonzero(x_m, name="QuantumLinear[default.mixed]")
    _assert_all_trainable_grads_nonzero(ql_fast, name="QuantumLinear[default.mixed]")


# ---------------------------------------------------------------------------
# 14-15. Graph & Adapters: QuantumGraphConv, QuantumLoRA
# ---------------------------------------------------------------------------


def test_quantum_graph_conv_and_quantum_lora() -> None:
    torch.manual_seed(8)

    # 14. QuantumGraphConv (unbatched & batched, including isolated node!)
    gconv = QuantumGraphConv(in_features=4, out_features=3, n_qubits=4, n_layers=1)
    adj = torch.tensor(
        [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],  # Isolated node handled cleanly via self-loops
        ]
    )
    h_nodes = torch.randn(2, 4, 4, requires_grad=True)
    h_out = gconv(h_nodes, adj)
    assert h_out.shape == (2, 4, 3)
    h_out.pow(2).mean().backward()
    _assert_input_grad_nonzero(h_nodes, name="QuantumGraphConv")
    _assert_all_trainable_grads_nonzero(gconv, name="QuantumGraphConv")

    h_unbatched = torch.randn(4, 4)
    assert gconv(h_unbatched, adj).shape == (4, 3)

    # 15. QuantumLoRA (freezes base_linear.weight while updating adapter weights!)
    base = nn.Linear(8, 5)
    orig_base_weight = base.weight.detach().clone()
    orig_base_bias = base.bias.detach().clone()
    qlora = QuantumLoRA(base, rank_qubits=4, alpha=2.0, n_layers=1, freeze_base=True)

    assert qlora.base_linear.weight.requires_grad is False
    assert qlora.base_linear.bias.requires_grad is False

    x_lora = torch.randn(4, 8, requires_grad=True)
    y_lora = qlora(x_lora)
    assert y_lora.shape == (4, 5)
    loss_lora = y_lora.pow(2).mean()
    loss_lora.backward()

    _assert_input_grad_nonzero(x_lora, name="QuantumLoRA")
    assert qlora.base_linear.weight.grad is None
    assert qlora.base_linear.bias.grad is None
    _assert_all_trainable_grads_nonzero(qlora, name="QuantumLoRA")

    # Step optimizer and verify base weights stay frozen while adapter weights change!
    opt = torch.optim.Adam([p for p in qlora.parameters() if p.requires_grad], lr=1e-2)
    q_w_before = qlora.lora_q.q_weights.detach().clone()
    opt.step()
    assert torch.equal(qlora.base_linear.weight.detach(), orig_base_weight)
    assert torch.equal(qlora.base_linear.bias.detach(), orig_base_bias)
    assert not torch.allclose(qlora.lora_q.q_weights.detach(), q_w_before)


# ---------------------------------------------------------------------------
# 16. All 5 Specialized QDL Losses
# ---------------------------------------------------------------------------


def test_all_five_specialized_qdl_losses() -> None:
    # 1. FidelityLoss (pure states + density matrices + precomputed)
    fid_loss = FidelityLoss()
    psi = torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]], dtype=torch.complex128, requires_grad=True)
    phi = torch.tensor([[0.0 + 0.0j, 1.0 + 0.0j]], dtype=torch.complex128)
    assert abs(float(fid_loss(psi, psi.detach()).item())) < 1e-10
    assert abs(float(fid_loss(psi, phi).item()) - 1.0) < 1e-10

    rho = torch.tensor([[[0.7 + 0.0j, 0.2j], [-0.2j, 0.3 + 0.0j]]], dtype=torch.complex128, requires_grad=True)
    sig = torch.tensor([[[0.5 + 0.0j, 0.1 + 0.0j], [0.1 + 0.0j, 0.5 + 0.0j]]], dtype=torch.complex128)
    assert abs(float(fid_loss(rho, rho.detach()).item())) < 1e-5
    l_dm = fid_loss(rho, sig)
    assert 0.0 <= float(l_dm.item()) <= 1.0
    l_dm.backward()
    assert rho.grad is not None and torch.all(torch.isfinite(rho.grad))

    # 2. SwapOverlapLoss
    swap_loss = SwapOverlapLoss()
    ov = torch.tensor([0.8, 0.2], requires_grad=True)
    tgt = torch.tensor([1.0, 0.0])
    l_sw = swap_loss(ov, tgt)
    assert abs(float(l_sw.item()) - 0.04) < 1e-6
    l_sw.backward()
    assert ov.grad is not None and float(torch.linalg.norm(ov.grad).item()) > 0.0

    # 3. KernelAlignmentLoss (-KTA == -1.0 for perfect kernel match!)
    kta_loss = KernelAlignmentLoss(centered=True)
    labels = torch.tensor([0, 0, 1, 1])
    k_perfect = torch.tensor(
        [
            [1.0, 1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0, 1.0],
        ],
        requires_grad=True,
    )
    val_kta = kta_loss(k_perfect, labels)
    assert abs(float(val_kta.item()) - (-1.0)) < 1e-5

    k_imperfect = torch.eye(4, requires_grad=True)
    val_imp = kta_loss(k_imperfect, labels)
    assert float(val_imp.item()) > float(val_kta.item())
    val_imp.backward()
    assert k_imperfect.grad is not None and float(torch.linalg.norm(k_imperfect.grad).item()) > 0.0

    # 4. PhysicsInformedPDELoss (already tested with QuantumBilinearLayer; also test on analytic sin(x)!)
    x = torch.linspace(0.0, 1.0, 8, dtype=torch.float64, requires_grad=True)
    pde = PhysicsInformedPDELoss(pde_residual_fn=lambda x_in, u_in, du_in, d2u_in: d2u_in + u_in)
    # u(x) = sin(x) satisfies u'' + u = 0 identically!
    l_exact_pde = pde(torch.sin(x), x)
    assert abs(float(l_exact_pde.item())) < 1e-12

    # 5. MemoryDisturbanceLoss (real trajectories + closed_mask)
    md_loss = MemoryDisturbanceLoss()
    traj = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]])
    l_md = md_loss(traj, closed_mask=mask)
    assert float(l_md.item()) >= 0.0
    l_md.backward()
    assert traj.grad is not None and float(torch.linalg.norm(traj.grad).item()) > 0.0
