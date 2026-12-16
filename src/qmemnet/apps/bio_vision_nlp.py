"""QMemNet v3.0 Medical Vision QCNN, Molecular Graph QGNN & Foundation-Model Q-LoRA Vertical."""

from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import torch
import torch.nn as nn

from ..algorithms.spectral_and_search import QuantumWalk
from ..controls.dequantized import DequantizedClassicalSurrogate
from ..core.resources import ResourceLedger
from ..hub.registry import DomainApplication, LowShotWorkflowAudit, register_app
from ..native.qcnn import NativeQCNN
from ..native.state_tensor import QuantumStateTensor
from ..native.trainer import NativeQuantumTrainer
from ..qnode import CircuitTape
from ..torch.core_layers import OpticalLinearReadout
from ..torch.graph_and_adapters import QuantumGraphConv, QuantumLoRA
from ..torch.vision import QuantumConv2D


# ---------------------------------------------------------------------------
# 1. MedicalImageQCNN (Pure NativeQCNN or Hybrid QuantumConv2D + OpticalLinearReadout)
# ---------------------------------------------------------------------------


def _synthetic_medical_patches(
    n_train: int = 36,
    n_test: int = 24,
    patch_size: int = 4,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic 2D optical/medical tissue patches (normal striated vs focal lesion)."""
    rng = np.random.default_rng(int(seed))
    s = int(patch_size)
    grid = np.linspace(-1.0, 1.0, s, dtype=np.float64)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)

    def _make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        imgs = np.zeros((n, s, s), dtype=np.float64)
        labels = np.zeros(n, dtype=np.int64)
        for i in range(n):
            lbl = i % 2
            labels[i] = lbl
            if lbl == 0:
                # Normal healthy tissue: smooth laminar horizontal striations
                freq = 1.6 + 0.25 * rng.normal()
                phase = 0.25 * rng.normal()
                base = 0.45 + 0.35 * np.cos(freq * math.pi * yy + phase)
            else:
                # Anomalous focal lesion / hyper-intense core with dark halo
                cx = 0.15 * rng.normal()
                cy = 0.15 * rng.normal()
                r_shift = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                base = 0.15 + 0.85 * np.exp(-3.2 * (r_shift ** 2))
            noisy = np.clip(base + 0.06 * rng.normal(size=(s, s)), 0.01, 1.5)
            imgs[i] = noisy
        return imgs, labels

    x_tr, y_tr = _make_split(n_train)
    x_te, y_te = _make_split(n_test)
    _ = rr
    return x_tr, y_tr, x_te, y_te


def _patch_to_4q_state(patch: np.ndarray) -> QuantumStateTensor:
    """Convert a 2D patch (4x4 or 8x8 -> 4x4 pooled) into a normalized 4-qubit amplitude state."""
    arr = np.asarray(patch, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape == (8, 8):
        arr = arr.reshape(4, 2, 4, 2).mean(axis=(1, 3))
    elif arr.shape != (4, 4):
        # Bilinear-like adaptive pooling to 4x4
        rows = np.array_split(arr, 4, axis=0)
        pooled = np.zeros((4, 4), dtype=np.float64)
        for r_i, r_blk in enumerate(rows):
            cols = np.array_split(r_blk, 4, axis=1)
            for c_i, c_blk in enumerate(cols):
                pooled[r_i, c_i] = float(np.mean(c_blk))
        arr = pooled
    flat = np.maximum(arr.reshape(-1), 1e-6)
    sv = flat.astype(np.complex128)
    sv /= float(np.linalg.norm(sv))
    return QuantumStateTensor.from_statevector(sv, normalize=True, label="med_patch_4q")


class _HybridMedicalConvNet(nn.Module):
    """Hybrid 2D quanvolutional classifier: ``QuantumConv2D -> Flatten -> OpticalLinearReadout``."""

    def __init__(
        self,
        patch_size: int = 4,
        out_channels: int = 4,
        n_qubits: int = 4,
        n_layers: int = 1,
        device: Any = None,
    ) -> None:
        super().__init__()
        self.qconv = QuantumConv2D(
            in_channels=1,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
            n_qubits=n_qubits,
            n_layers=n_layers,
            device=device,
        )
        h_out = patch_size // 2
        self.flat_dim = out_channels * h_out * h_out
        self.readout = OpticalLinearReadout(self.flat_dim, 2, ridge_alpha=1e-2)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        h = self.qconv(x)
        return h.reshape(h.shape[0], -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.readout(feats)


class MedicalImageQCNN(DomainApplication):
    """Medical/optical 2D image patch classifier via pure ``NativeQCNN`` or hybrid ``QuantumConv2D``.

    - ``mode="native_qcnn"``: Pure quantum hierarchical Conv-Pool pyramid (``0`` ``nn.Linear`` weights)
      trained via ``NativeQuantumTrainer`` on amplitude-encoded 2D patches.
    - ``mode="hybrid_conv2d"``: PyTorch ``QuantumConv2D`` + ``OpticalLinearReadout`` (Planck 2
      optical ridge readout compatible!).
    """

    app_name: str = "bio_medical_image_qcnn"
    domain: str = "biomedical_vision"
    description: str = (
        "Medical 2D image patch classifier supporting pure NativeQCNN (0 nn.Linear) and "
        "hybrid QuantumConv2D + OpticalLinearReadout, benchmarked vs classical ML & surrogate."
    )

    def __init__(
        self,
        *,
        mode: str = "native_qcnn",
        patch_size: int = 4,
        n_qubits: int = 4,
        conv_ansatz: str = "zz_brickwork",
        pool_mode: str = "coherent_controlled",
        out_channels: int = 4,
        device: Any = None,
        optical_backend: Any = None,
        train_steps: int = 55,
        epochs: int = 25,
        lr: float = 0.07,
        random_state: int = 2026,
    ) -> None:
        m = str(mode).strip().lower()
        if m not in ("native_qcnn", "hybrid_conv2d"):
            raise ValueError(f"mode must be 'native_qcnn' or 'hybrid_conv2d', got {mode!r}")
        self.mode: str = m
        self.patch_size: int = int(patch_size)
        self.n_qubits: int = int(n_qubits)
        self.conv_ansatz: str = str(conv_ansatz)
        self.pool_mode: str = str(pool_mode)
        self.out_channels: int = int(out_channels)
        self.device: Any = device
        self.optical_backend: Any = optical_backend
        self.train_steps: int = max(10, int(train_steps))
        self.epochs: int = max(5, int(epochs))
        self.lr: float = float(lr)
        self.random_state: int = int(random_state)

        self.qcnn: NativeQCNN | None = None
        self.params_: np.ndarray | None = None
        self.hybrid_net_: _HybridMedicalConvNet | None = None
        self._last_billed_shots: int = 0

        if self.mode == "native_qcnn":
            self.qcnn = NativeQCNN(
                n_qubits=4,
                conv_ansatz=self.conv_ansatz,
                pool_mode=self.pool_mode,
                share_weights=True,
                device=self.device,
            )

    def build_tape(self, **kwargs: Any) -> CircuitTape | None:
        _ = kwargs
        if self.qcnn is not None:
            p = self.params_ if self.params_ is not None else self.qcnn.init_params(seed=self.random_state)
            return self.qcnn.build_tape(None, p, apply_dag_fuse=True)
        return None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> MedicalImageQCNN:
        x_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)

        if self.mode == "native_qcnn":
            assert self.qcnn is not None
            states = [_patch_to_4q_state(x_tr[i]) for i in range(x_tr.shape[0])]
            trainer = NativeQuantumTrainer(
                self.qcnn,
                optimizer="adam_quantum",
                lr=self.lr,
                loss_fn="bce",
                seed=self.random_state,
            )
            hist = trainer.fit((states, y_tr.astype(np.float64)), steps=self.train_steps)
            self.params_ = np.asarray(hist["params"], dtype=np.float64).copy()
            self._last_billed_shots += int(hist.get("total_qpu_shots", 0))
            return self

        # Hybrid QuantumConv2D + OpticalLinearReadout
        torch.manual_seed(self.random_state)
        h_in = x_tr.shape[-1]
        net = _HybridMedicalConvNet(
            patch_size=h_in,
            out_channels=self.out_channels,
            n_qubits=self.n_qubits,
            n_layers=1,
            device=self.device,
        )
        xt = torch.tensor(x_tr, dtype=torch.float32)
        yt = torch.tensor(y_tr, dtype=torch.long)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        ce = nn.CrossEntropyLoss()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = ce(net(xt), yt)
            loss.backward()
            opt.step()

        # Optional closed-form optical ridge refinement on extracted quanvolutional features
        with torch.no_grad():
            h_feats = net.extract_features(xt).detach().cpu().numpy().astype(np.float64)
        y_oh = np.eye(2, dtype=np.float64)[y_tr]
        fit_info = net.readout.fit_optical(h_feats, y_oh, backend=self.optical_backend)
        self._last_billed_shots += int(fit_info.get("total_billed_shots", 0))
        self.hybrid_net_ = net
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(X, dtype=np.float64)
        if self.mode == "native_qcnn":
            if self.qcnn is None or self.params_ is None:
                raise RuntimeError("MedicalImageQCNN must be fitted before predict()")
            return np.array(
                [self.qcnn.predict(_patch_to_4q_state(x_arr[i]), self.params_) for i in range(x_arr.shape[0])],
                dtype=np.int64,
            )
        if self.hybrid_net_ is None:
            raise RuntimeError("MedicalImageQCNN must be fitted before predict()")
        with torch.no_grad():
            logits = self.hybrid_net_(torch.tensor(x_arr, dtype=torch.float32))
            return torch.argmax(logits, dim=-1).detach().cpu().numpy().astype(np.int64)

    def run(
        self,
        X_train: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Train and evaluate the medical image QCNN on 2D tissue patches."""
        if X_train is None or y_train is None or X_test is None or y_test is None:
            X_train, y_train, X_test, y_test = _synthetic_medical_patches(
                patch_size=self.patch_size, seed=self.random_state
            )

        self.fit(X_train, y_train)
        tr_pred = self.predict(X_train)
        te_pred = self.predict(X_test)
        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y_te = np.asarray(y_test, dtype=np.int64).reshape(-1)

        return {
            "mode": self.mode,
            "patch_size": int(np.asarray(X_train).shape[-1]),
            "train_accuracy": float(np.mean(tr_pred == y_tr)),
            "test_accuracy": float(np.mean(te_pred == y_te)),
            "classical_linear_params": (
                0
                if self.mode == "native_qcnn"
                else int(sum(p.numel() for p in self.hybrid_net_.readout.parameters()))  # type: ignore[union-attr]
            ),
            "billed_shots": int(self._last_billed_shots),
        }

    def benchmark_vs_classical(
        self,
        X_train: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
        X_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compare MedicalImageQCNN vs LogisticRegression, MLPClassifier, and DequantizedSurrogate."""
        if X_train is None or y_train is None or X_test is None or y_test is None:
            X_train, y_train, X_test, y_test = _synthetic_medical_patches(
                patch_size=self.patch_size, seed=self.random_state
            )

        x_tr = np.asarray(X_train, dtype=np.float64)
        x_te = np.asarray(X_test, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y_te = np.asarray(y_test, dtype=np.int64).reshape(-1)

        q_out = self.run(x_tr, y_tr, x_te, y_te)
        f_tr = x_tr.reshape(x_tr.shape[0], -1)
        f_te = x_te.reshape(x_te.shape[0], -1)

        lr_clf = LogisticRegression(max_iter=500, random_state=self.random_state).fit(f_tr, y_tr)
        lr_acc = float(lr_clf.score(f_te, y_te))

        mlp_clf = MLPClassifier(
            hidden_layer_sizes=(16,),
            max_iter=1000,
            random_state=self.random_state,
        ).fit(f_tr, y_tr)
        mlp_acc = float(mlp_clf.score(f_te, y_te))

        # Exact DequantizedClassicalSurrogate over the quantum feature map
        if self.mode == "native_qcnn":
            assert self.qcnn is not None and self.params_ is not None
            q_ref = self.qcnn
            p_ref = self.params_.copy()
            side = x_tr.shape[-1]

            def _qcnn_fmap(flat_x: np.ndarray) -> np.ndarray:
                imgs = flat_x.reshape(-1, side, side)
                return np.array(
                    [[q_ref.forward(_patch_to_4q_state(imgs[i]), p_ref, device="default.statevector")] for i in range(imgs.shape[0])],
                    dtype=np.float64,
                )
        else:
            assert self.hybrid_net_ is not None
            net_ref = self.hybrid_net_
            side = x_tr.shape[-1]

            def _qcnn_fmap(flat_x: np.ndarray) -> np.ndarray:
                imgs = torch.tensor(flat_x.reshape(-1, side, side), dtype=torch.float32)
                with torch.no_grad():
                    return net_ref.extract_features(imgs).detach().cpu().numpy().astype(np.float64)

        surr = DequantizedClassicalSurrogate(_qcnn_fmap, ridge_alpha=1e-3, random_state=self.random_state)
        surr.fit(f_tr, y_tr)
        surr_acc = float(surr.score(f_te, y_te))

        return {
            "mode": self.mode,
            "quantum_qcnn_accuracy": q_out["test_accuracy"],
            "classical_logistic_regression_accuracy": lr_acc,
            "classical_mlp_accuracy": mlp_acc,
            "dequantized_surrogate_accuracy": surr_acc,
            "classical_linear_params": q_out["classical_linear_params"],
        }

    def resources(self) -> ResourceLedger:
        if self.mode == "native_qcnn" and self.qcnn is not None:
            tape = self.build_tape()
            assert tape is not None
            audit = LowShotWorkflowAudit.inspect(tape)
            return ResourceLedger(
                access_model="PURE_QUANTUM_QCNN",
                input_qubits=4,
                memory_qubits=0,
                copies_per_prediction=1,
                two_qubit_gates=int(audit["two_qubit_gates"]),
                non_clifford_cuts=int(audit["effective_cuts"]),
                execution_mode=str(audit["predicted_planck2_mode"]),
                billed_shots=int(self._last_billed_shots),
            )
        return ResourceLedger(
            access_model="HYBRID_QUANV2D_OPTICAL",
            input_qubits=self.n_qubits,
            memory_qubits=0,
            copies_per_prediction=1,
            execution_mode="TORCH_BACKPROP_STATEVECTOR",
            billed_shots=int(self._last_billed_shots),
        )


# ---------------------------------------------------------------------------
# 2. MolecularGraphClassifier (QuantumWalk Spectral Embeddings + QuantumGraphConv)
# ---------------------------------------------------------------------------


def _synthetic_molecular_graphs(
    n_train: int = 28,
    n_test: int = 16,
    seed: int = 2026,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Generate molecular graphs distinguishing cyclic/aromatic ring motifs (1) vs acyclic chains (0)."""
    rng = np.random.default_rng(int(seed))

    def _make_graph(is_cyclic: int) -> tuple[np.ndarray, np.ndarray]:
        n = int(rng.integers(6, 9))
        adj = np.zeros((n, n), dtype=np.float64)
        feats = np.zeros((n, 3), dtype=np.float64)
        if is_cyclic == 0:
            # Acyclic branched alkane-like tree
            for i in range(1, n):
                parent = i - 1 if rng.random() < 0.7 else int(rng.integers(0, i))
                adj[parent, i] = 1.0
                adj[i, parent] = 1.0
            # Atom features: [atomic_num_proxy, valence_proxy, electronegativity_proxy]
            feats[:, 0] = 0.4 + 0.12 * rng.normal(size=n)
            feats[:, 1] = np.sum(adj, axis=1) / 4.0
            feats[:, 2] = 0.25 + 0.10 * rng.normal(size=n)
        else:
            # Cyclic ring (5- or 6-membered ring) + optional side substituent
            ring_len = min(n, int(rng.choice([5, 6])))
            for i in range(ring_len):
                j = (i + 1) % ring_len
                adj[i, j] = 1.0
                adj[j, i] = 1.0
            for i in range(ring_len, n):
                anchor = int(rng.integers(0, ring_len))
                adj[anchor, i] = 1.0
                adj[i, anchor] = 1.0
            feats[:, 0] = 0.65 + 0.12 * rng.normal(size=n)
            feats[:, 1] = np.sum(adj, axis=1) / 4.0
            feats[:, 2] = 0.55 + 0.10 * rng.normal(size=n)
        return adj, feats

    def _split(count: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
        gs: list[tuple[np.ndarray, np.ndarray]] = []
        ys = np.zeros(count, dtype=np.int64)
        for i in range(count):
            lbl = i % 2
            ys[i] = lbl
            gs.append(_make_graph(lbl))
        return gs, ys

    g_tr, y_tr = _split(n_train)
    g_te, y_te = _split(n_test)
    return g_tr, y_tr, g_te, y_te


class _QuantumMolecularGNN(nn.Module):
    """QGNN classifier built on ``QuantumGraphConv`` + global mean/max graph pooling."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 6,
        n_qubits: int = 4,
        n_layers: int = 1,
        device: Any = None,
    ) -> None:
        super().__init__()
        self.qgconv = QuantumGraphConv(
            in_features=in_features,
            out_features=hidden_dim,
            n_qubits=n_qubits,
            n_layers=n_layers,
            add_self_loops=True,
            device=device,
        )
        self.head = nn.Linear(2 * hidden_dim, 2)

    def forward_graph(self, node_features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.qgconv(node_features, adj)
        g_mean = torch.mean(h, dim=0)
        g_max = torch.max(h, dim=0).values
        pooled = torch.cat([g_mean, g_max], dim=-1)
        return self.head(pooled)


class MolecularGraphClassifier(DomainApplication):
    """Molecular graph classifier fusing ``QuantumWalk`` spectral node embeddings with ``QuantumGraphConv``.

    For every molecular graph ``(adj, node_features)``, runs continuous-time ``QuantumWalk``
    across multiple propagation times ``t`` to extract return probability, walk entropy,
    inverse participation ratio, and quantum-walk-diffused atom features, then classifies via
    ``QuantumGraphConv`` (QGNN) and benchmarks against a classical spectral ``RandomForestClassifier``.
    """

    app_name: str = "bio_molecular_graph_classifier"
    domain: str = "molecular_graphs"
    description: str = (
        "Molecular graph classifier combining continuous-time QuantumWalk spectral node "
        "embeddings with QuantumGraphConv (QGNN) vs classical spectral RandomForest."
    )

    def __init__(
        self,
        *,
        walk_times: Sequence[float] = (0.5, 1.0, 2.0),
        n_qubits: int = 4,
        n_layers: int = 1,
        hidden_dim: int = 6,
        epochs: int = 45,
        lr: float = 0.04,
        device: Any = None,
        random_state: int = 2026,
    ) -> None:
        self.walk_times: tuple[float, ...] = tuple(float(t) for t in walk_times)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.hidden_dim: int = int(hidden_dim)
        self.epochs: int = max(5, int(epochs))
        self.lr: float = float(lr)
        self.device: Any = device
        self.random_state: int = int(random_state)
        self.model_: _QuantumMolecularGNN | None = None

    def extract_quantum_walk_node_features(
        self,
        adj: np.ndarray,
        node_features: np.ndarray,
    ) -> np.ndarray:
        """Augment atom features with continuous-time ``QuantumWalk`` spectral descriptors."""
        a_sym = 0.5 * (np.asarray(adj, dtype=np.float64) + np.asarray(adj, dtype=np.float64).T)
        x_node = np.asarray(node_features, dtype=np.float64)
        if x_node.ndim == 1:
            x_node = x_node[:, None]
        n = a_sym.shape[0]
        blocks: list[np.ndarray] = [x_node]

        for t_val in self.walk_times:
            qw = QuantumWalk(a_sym, mode="continuous", time=t_val, gamma=1.0, initial_node=0).run()
            u_t = qw.evolution_unitary
            assert u_t is not None
            p_mat = np.real(np.abs(u_t) ** 2)  # transition probabilities P_{ij}(t) = |<i|exp(-iAt)|j>|^2
            ret_prob = np.diag(p_mat)[:, None]
            ipr = np.sum(p_mat * p_mat, axis=1, keepdims=True)
            pos = np.where(p_mat > 1e-15, p_mat, 1.0)
            ent = -np.sum(np.where(p_mat > 1e-15, p_mat * np.log(pos), 0.0), axis=1, keepdims=True) / max(math.log(float(n)), 1.0)
            diffused_mean = np.mean(p_mat @ x_node, axis=1, keepdims=True)
            blocks.append(np.hstack([ret_prob, ipr, ent, diffused_mean]))

        return np.hstack(blocks)

    @staticmethod
    def _classical_graph_descriptor(adj: np.ndarray, node_features: np.ndarray) -> np.ndarray:
        """Classical degree + adjacency spectrum + node-feature summary vector for RandomForest."""
        a_sym = 0.5 * (np.asarray(adj, dtype=np.float64) + np.asarray(adj, dtype=np.float64).T)
        deg = np.sum(a_sym, axis=1)
        evals = np.sort(np.linalg.eigvalsh(a_sym))[::-1]
        # Pad/truncate top-6 eigenvalues cleanly
        top_e = np.zeros(6, dtype=np.float64)
        k = min(6, evals.size)
        top_e[:k] = evals[:k]
        # Trace of A^3 / 6 counts triangles; Tr(A^2) / 2 counts edges; cyclomatic number = E - V + 1
        n_edges = 0.5 * float(np.sum(a_sym))
        x_mean = np.mean(node_features, axis=0)
        return np.concatenate([
            np.array([float(a_sym.shape[0]), n_edges, float(np.mean(deg)), float(np.std(deg)), float(np.max(deg))]),
            top_e,
            x_mean.reshape(-1),
        ])

    def fit(
        self,
        graphs: Sequence[tuple[np.ndarray, np.ndarray]],
        y: Sequence[int] | np.ndarray,
    ) -> MolecularGraphClassifier:
        torch.manual_seed(self.random_state)
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
        enriched = [
            (
                torch.tensor(self.extract_quantum_walk_node_features(adj, nf), dtype=torch.float32),
                torch.tensor(adj, dtype=torch.float32),
            )
            for adj, nf in graphs
        ]
        in_dim = int(enriched[0][0].shape[1])
        model = _QuantumMolecularGNN(
            in_features=in_dim,
            hidden_dim=self.hidden_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            device=self.device,
        )
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        ce = nn.CrossEntropyLoss()
        y_t = torch.tensor(y_arr, dtype=torch.long)

        for _ in range(self.epochs):
            opt.zero_grad()
            logits = torch.stack([model.forward_graph(nf_t, a_t) for nf_t, a_t in enriched], dim=0)
            loss = ce(logits, y_t)
            loss.backward()
            opt.step()

        self.model_ = model
        return self

    def predict(self, graphs: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("MolecularGraphClassifier must be fitted before predict()")
        preds: list[int] = []
        with torch.no_grad():
            for adj, nf in graphs:
                nf_t = torch.tensor(self.extract_quantum_walk_node_features(adj, nf), dtype=torch.float32)
                a_t = torch.tensor(adj, dtype=torch.float32)
                logits = self.model_.forward_graph(nf_t, a_t)
                preds.append(int(torch.argmax(logits).item()))
        return np.asarray(preds, dtype=np.int64)

    def run(
        self,
        graphs_train: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
        y_train: Sequence[int] | np.ndarray | None = None,
        graphs_test: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
        y_test: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Train and evaluate the QuantumWalk + QuantumGraphConv molecular classifier."""
        if graphs_train is None or y_train is None or graphs_test is None or y_test is None:
            graphs_train, y_train, graphs_test, y_test = _synthetic_molecular_graphs(
                seed=self.random_state
            )

        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y_te = np.asarray(y_test, dtype=np.int64).reshape(-1)
        self.fit(graphs_train, y_tr)
        tr_acc = float(np.mean(self.predict(graphs_train) == y_tr))
        te_acc = float(np.mean(self.predict(graphs_test) == y_te))

        return {
            "n_train_graphs": len(graphs_train),
            "n_test_graphs": len(graphs_test),
            "walk_times": list(self.walk_times),
            "train_accuracy": tr_acc,
            "test_accuracy": te_acc,
            "n_qubits": self.n_qubits,
        }

    def benchmark_vs_classical(
        self,
        graphs_train: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
        y_train: Sequence[int] | np.ndarray | None = None,
        graphs_test: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
        y_test: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compare QuantumWalk + QGNN against a classical degree/spectral RandomForest baseline."""
        if graphs_train is None or y_train is None or graphs_test is None or y_test is None:
            graphs_train, y_train, graphs_test, y_test = _synthetic_molecular_graphs(
                seed=self.random_state
            )
        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y_te = np.asarray(y_test, dtype=np.int64).reshape(-1)

        q_out = self.run(graphs_train, y_tr, graphs_test, y_te)
        x_cl_tr = np.vstack([self._classical_graph_descriptor(a, f) for a, f in graphs_train])
        x_cl_te = np.vstack([self._classical_graph_descriptor(a, f) for a, f in graphs_test])

        rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state).fit(x_cl_tr, y_tr)
        rf_acc = float(rf.score(x_cl_te, y_te))

        return {
            "quantum_walk_qgnn_accuracy": q_out["test_accuracy"],
            "classical_spectral_rf_accuracy": rf_acc,
            "accuracy_delta_qgnn_minus_rf": float(q_out["test_accuracy"] - rf_acc),
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="HYBRID_QUANTUM_WALK_QGNN",
            input_qubits=self.n_qubits,
            memory_qubits=0,
            copies_per_prediction=1,
            two_qubit_gates=max(1, (self.n_qubits - 1) * self.n_layers),
            non_clifford_cuts=max(1, (self.n_qubits - 1) * self.n_layers),
            execution_mode="TORCH_BACKPROP_STATEVECTOR",
            billed_shots=0,
        )


# ---------------------------------------------------------------------------
# 3. QuantumLoRAFineTuner (Frozen Foundation Backbone + QuantumLoRA vs Classical LoRA)
# ---------------------------------------------------------------------------


class _ClassicalLoRAAdapter(nn.Module):
    """Matched-rank classical LoRA baseline ``y = base_linear(x) + (alpha / r) * B(A(x))``."""

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        rank: int,
        alpha: float = 1.0,
        init_b_std: float = 1e-2,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.scaling = float(alpha) / float(self.rank)
        self.lora_A = nn.Linear(base_linear.in_features, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, base_linear.out_features, bias=False)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.lora_B.weight, mean=0.0, std=float(init_b_std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_linear(x) + self.scaling * self.lora_B(self.lora_A(x))


class QuantumLoRAFineTuner(DomainApplication):
    """Parameter-efficient foundation-model fine-tuner wrapping a frozen ``nn.Linear`` with ``QuantumLoRA``.

    Reports exact trainable parameter ratio (``< 10%`` on standard projection backbones),
    verifies zero drift on frozen base weights, and benchmarks directly against a matched-rank
    classical ``LoRA`` adapter (``B @ A``).
    """

    app_name: str = "nlp_quantum_lora_finetuner"
    domain: str = "foundation_model_adaptation"
    description: str = (
        "Quantum Low-Rank Adaptation (Q-LoRA) fine-tuner wrapping frozen classical nn.Linear "
        "backbones with <10% trainable parameters, benchmarked vs matched-rank classical LoRA."
    )

    def __init__(
        self,
        base_linear: nn.Linear | None = None,
        *,
        in_features: int = 64,
        out_features: int = 64,
        rank_qubits: int = 2,
        alpha: float = 2.0,
        n_layers: int = 1,
        epochs: int = 120,
        lr: float = 0.015,
        device: Any = None,
        random_state: int = 2026,
    ) -> None:
        torch.manual_seed(int(random_state))
        if base_linear is not None:
            if not isinstance(base_linear, nn.Linear):
                raise TypeError(f"base_linear must be nn.Linear, got {type(base_linear).__name__}")
            self.base_template: nn.Linear = copy.deepcopy(base_linear)
            self.in_features: int = int(base_linear.in_features)
            self.out_features: int = int(base_linear.out_features)
        else:
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.base_template = nn.Linear(self.in_features, self.out_features)

        self.rank_qubits: int = int(rank_qubits)
        self.alpha: float = float(alpha)
        self.n_layers: int = int(n_layers)
        self.epochs: int = max(10, int(epochs))
        self.lr: float = float(lr)
        self.device: Any = device
        self.random_state: int = int(random_state)
        self.adapter_: QuantumLoRA | None = None

    def _synthetic_adaptation_task(
        self,
        n_train: int = 180,
        n_test: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate a LayerNorm-scaled low-rank nonlinear downstream shift on the frozen base projection."""
        rng = np.random.default_rng(self.random_state + 11)
        scale = 1.0 / math.sqrt(float(self.in_features))
        x_tr_np = rng.normal(0.0, scale, size=(n_train, self.in_features)).astype(np.float32)
        x_te_np = rng.normal(0.0, scale, size=(n_test, self.in_features)).astype(np.float32)

        # Low-rank nonlinear domain shift: delta(x) = cos(x @ U) @ V
        u_true = rng.normal(0.0, 1.0, size=(self.in_features, self.rank_qubits)).astype(np.float32)
        v_true = rng.normal(0.0, 0.6, size=(self.rank_qubits, self.out_features)).astype(np.float32)

        x_tr = torch.tensor(x_tr_np, dtype=torch.float32)
        x_te = torch.tensor(x_te_np, dtype=torch.float32)
        with torch.no_grad():
            base_tr = self.base_template(x_tr)
            base_te = self.base_template(x_te)
            u_t = torch.tensor(u_true, dtype=torch.float32)
            v_t = torch.tensor(v_true, dtype=torch.float32)
            y_tr = base_tr + torch.cos(x_tr @ u_t) @ v_t
            y_te = base_te + torch.cos(x_te @ u_t) @ v_t
        return x_tr, y_tr, x_te, y_te

    def run(
        self,
        X_train: np.ndarray | torch.Tensor | None = None,
        Y_train: np.ndarray | torch.Tensor | None = None,
        X_test: np.ndarray | torch.Tensor | None = None,
        Y_test: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Fine-tune ``QuantumLoRA`` over the frozen base linear layer and verify zero base-weight drift."""
        if X_train is None or Y_train is None or X_test is None or Y_test is None:
            x_tr, y_tr, x_te, y_te = self._synthetic_adaptation_task()
        else:
            x_tr = torch.as_tensor(X_train, dtype=torch.float32)
            y_tr = torch.as_tensor(Y_train, dtype=torch.float32)
            x_te = torch.as_tensor(X_test, dtype=torch.float32)
            y_te = torch.as_tensor(Y_test, dtype=torch.float32)

        torch.manual_seed(self.random_state)
        base_copy = copy.deepcopy(self.base_template)
        w_before = base_copy.weight.detach().clone()
        b_before = base_copy.bias.detach().clone() if base_copy.bias is not None else None

        adapter = QuantumLoRA(
            base_copy,
            rank_qubits=self.rank_qubits,
            alpha=self.alpha,
            n_layers=self.n_layers,
            freeze_base=True,
            device=self.device,
        )
        self.adapter_ = adapter

        with torch.no_grad():
            base_only_test_mse = float(torch.mean((base_copy(x_te) - y_te) ** 2).item())

        trainable_params = [p for p in adapter.parameters() if p.requires_grad]
        opt = torch.optim.Adam(trainable_params, lr=self.lr, weight_decay=1e-4)
        mse = nn.MSELoss()

        initial_train_loss = float(mse(adapter(x_tr), y_tr).detach().item())
        final_train_loss = initial_train_loss
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = mse(adapter(x_tr), y_tr)
            loss.backward()
            opt.step()
            final_train_loss = float(loss.detach().item())

        with torch.no_grad():
            pred_te = adapter(x_te)
            test_mse = float(mse(pred_te, y_te).item())
            w_drift = float(torch.max(torch.abs(adapter.base_linear.weight - w_before)).item())
            b_drift = (
                float(torch.max(torch.abs(adapter.base_linear.bias - b_before)).item())
                if (b_before is not None and adapter.base_linear.bias is not None)
                else 0.0
            )

        base_frozen = bool(
            all((not p.requires_grad) and (p.grad is None) for p in adapter.base_linear.parameters())
            and max(w_drift, b_drift) == 0.0
        )
        n_total = int(sum(p.numel() for p in adapter.parameters()))
        n_trainable = int(sum(p.numel() for p in adapter.parameters() if p.requires_grad))
        n_frozen = n_total - n_trainable
        ratio = float(n_trainable) / float(max(1, n_total))

        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "rank_qubits": self.rank_qubits,
            "total_params": n_total,
            "trainable_params": n_trainable,
            "frozen_base_params": n_frozen,
            "trainable_param_ratio": ratio,
            "base_weights_frozen": base_frozen,
            "max_base_weight_drift": max(w_drift, b_drift),
            "base_only_test_mse": base_only_test_mse,
            "initial_train_mse": initial_train_loss,
            "final_train_mse": final_train_loss,
            "qlora_test_mse": test_mse,
            "mse_reduction_vs_frozen_base": float(base_only_test_mse - test_mse),
        }

    def benchmark_vs_classical(
        self,
        X_train: np.ndarray | torch.Tensor | None = None,
        Y_train: np.ndarray | torch.Tensor | None = None,
        X_test: np.ndarray | torch.Tensor | None = None,
        Y_test: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Compare ``QuantumLoRA`` directly against a matched-rank classical ``LoRA`` (``B @ A``) adapter."""
        if X_train is None or Y_train is None or X_test is None or Y_test is None:
            x_tr, y_tr, x_te, y_te = self._synthetic_adaptation_task()
        else:
            x_tr = torch.as_tensor(X_train, dtype=torch.float32)
            y_tr = torch.as_tensor(Y_train, dtype=torch.float32)
            x_te = torch.as_tensor(X_test, dtype=torch.float32)
            y_te = torch.as_tensor(Y_test, dtype=torch.float32)

        q_out = self.run(x_tr, y_tr, x_te, y_te)

        # Matched-rank classical LoRA adapter wrapping an identical frozen copy of base_template
        torch.manual_seed(self.random_state)
        base_cl = copy.deepcopy(self.base_template)
        cl_adapter = _ClassicalLoRAAdapter(
            base_cl,
            rank=self.rank_qubits,
            alpha=self.alpha,
        )
        opt_c = torch.optim.Adam(
            [p for p in cl_adapter.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=1e-4,
        )
        mse = nn.MSELoss()
        for _ in range(self.epochs):
            opt_c.zero_grad()
            loss_c = mse(cl_adapter(x_tr), y_tr)
            loss_c.backward()
            opt_c.step()

        with torch.no_grad():
            cl_test_mse = float(mse(cl_adapter(x_te), y_te).item())
        cl_trainable = int(sum(p.numel() for p in cl_adapter.parameters() if p.requires_grad))

        return {
            "quantum_lora": {
                "test_mse": q_out["qlora_test_mse"],
                "trainable_params": q_out["trainable_params"],
                "trainable_param_ratio": q_out["trainable_param_ratio"],
                "base_weights_frozen": q_out["base_weights_frozen"],
            },
            "classical_lora": {
                "test_mse": cl_test_mse,
                "trainable_params": cl_trainable,
                "rank": self.rank_qubits,
            },
            "frozen_base_test_mse": q_out["base_only_test_mse"],
            "mse_delta_classical_minus_quantum": float(cl_test_mse - q_out["qlora_test_mse"]),
            "qlora_improves_over_base": bool(q_out["qlora_test_mse"] < q_out["base_only_test_mse"]),
        }

    def resources(self) -> ResourceLedger:
        return ResourceLedger(
            access_model="HYBRID_QUANTUM_LORA_ADAPTER",
            input_qubits=self.rank_qubits,
            memory_qubits=0,
            copies_per_prediction=1,
            two_qubit_gates=max(0, (self.rank_qubits - 1) * self.n_layers),
            non_clifford_cuts=max(0, (self.rank_qubits - 1) * self.n_layers),
            execution_mode="TORCH_BACKPROP_STATEVECTOR",
            billed_shots=0,
        )


# Auto-register domain applications in qmemnet.hub
register_app(MedicalImageQCNN.app_name, MedicalImageQCNN)
register_app(MolecularGraphClassifier.app_name, MolecularGraphClassifier)
register_app(QuantumLoRAFineTuner.app_name, QuantumLoRAFineTuner)


__all__ = [
    "MedicalImageQCNN",
    "MolecularGraphClassifier",
    "QuantumLoRAFineTuner",
]
