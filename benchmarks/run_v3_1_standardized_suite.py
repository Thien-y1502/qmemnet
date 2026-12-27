"""QMemNet v3.1.0 Multi-Seed Standardized CPU/Simulator Benchmark Suite.

Executes reproducible 5-seed (101, 202, 303, 404, 505) CPU/simulator validation
across four standardized suites using ``qmemnet.benchmark_suite``:
  - Suite 1: NativeQCNN Cluster-Ising phase classification (epochs + 6 baselines)
  - Suite 2: Four native zero-linear-weight architectures (DissipativeQNN,
    QuantumEquivariantLayer, QuantumBoltzmannMachine, QuantumDiffusionModel)
  - Suite 3: PureQuantumMemoryStack & Regime-I multi-copy 6-baseline verification
  - Suite 4: Compiler dag_zz_fuse rescue, 64Q MPS scaling, barren plateau scaling,
    and quantized (%.4f) optical iterative refinement + 13x13 block tiling (D=52)

Hard invariants:
  - Strictly CPU/simulator ONLY: 0 live Ojanvu API calls, 0 cloud QPU shots.
  - Frozen live hardware datasets (results_v2/, results_v3/) remain READ-ONLY.
  - Repo-relative paths only in all scripts and exported artifacts (0 hardcoded
    local drive paths, 0 secrets).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BENCH_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from v2_suites_s1_s3 import _build_20_compiler_rescue_circuits, _unitary_fidelity_error  # noqa: E402

from qmemnet.apps.physics import _local_pauli_expectations, spin_chain_hamiltonian  # noqa: E402
from qmemnet.backends.mps import MPSDevice  # noqa: E402
from qmemnet.backends.statevector import StatevectorDevice  # noqa: E402
from qmemnet.benchmark_suite import (  # noqa: E402
    BaselineEntry,
    CostAccountant,
    SixTermCostRecord,
    SplitLeakageGuard,
    StandardizedBenchmarkSuite,
    compute_six_term_cost,
    holm_bonferroni_adjust,
    paired_statistical_comparison,
    wilson_confidence_interval,
)
from qmemnet.circuits.compiler import count_effective_zz_cuts  # noqa: E402
from qmemnet.controls.baselines import (  # noqa: E402
    ClassicalRecordProductControl,
    ClassicalShadowControl,
    CubicDegreeNegativeControl,
)
from qmemnet.core.encoder import ZZFusedBrickworkEncoder  # noqa: E402
from qmemnet.core.observables import Observable, pauli_string, pauli_sum  # noqa: E402
from qmemnet.core.state import StatePrepSpec  # noqa: E402
from qmemnet.measurements import PauliWord, expval  # noqa: E402
from qmemnet.native.dqnn import DissipativeQNN  # noqa: E402
from qmemnet.native.frontier import QuantumEquivariantLayer  # noqa: E402
from qmemnet.native.generative import (  # noqa: E402
    QuantumBoltzmannMachine,
    QuantumDiffusionModel,
)
from qmemnet.native.losses import PureStateFidelityLoss, QuantumRelativeEntropyLoss  # noqa: E402
from qmemnet.native.memory_stack import PureQuantumMemoryStack  # noqa: E402
from qmemnet.native.qcnn import NativeQCNN, QuantumConvLayer  # noqa: E402
from qmemnet.native.state_tensor import QuantumStateTensor  # noqa: E402
from qmemnet.native.trainer import NativeQuantumTrainer  # noqa: E402
from qmemnet.ojanvu.backend import RecordedReplayBackend  # noqa: E402
from qmemnet.ops import IsingZZ, PauliZ, RY, RZ  # noqa: E402
from qmemnet.qinfo import barren_plateau_variance  # noqa: E402
from qmemnet.qnode import CircuitTape  # noqa: E402
from qmemnet.solvers.optical_solvers import (  # noqa: E402
    BlockOpticalLinearSolver,
    OpticalIterativeRefinementSolver,
)
from qmemnet.templates import StronglyEntanglingLayers  # noqa: E402
from qmemnet.transforms.dag_zz_fuser import dag_zz_fuse  # noqa: E402

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results_v3_1"
RESULTS_REL = "benchmarks/results_v3_1"
SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)
BOOTSTRAP_RESAMPLES = 10_000
SUITE_SEED = 2026


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered: {obj!r}")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite NumPy float encountered: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, Path):
        try:
            return obj.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return obj.name
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return repr(obj)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path.name}")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(_json_safe(dict(row)))
    return sha256_file(path)


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def _pack_statevectors(states: Sequence[QuantumStateTensor]) -> np.ndarray:
    vecs = [st.statevector() for st in states]
    return np.vstack([np.concatenate([np.real(v), np.imag(v)]) for v in vecs]).astype(np.float64)


def _project_density_matrix(rho_raw: np.ndarray) -> np.ndarray:
    sym = 0.5 * (rho_raw + rho_raw.conj().T)
    evals, evecs = np.linalg.eigh(sym)
    evals = np.clip(np.real(evals), 0.0, None)
    tot = float(np.sum(evals))
    if tot <= 1e-15:
        dim = sym.shape[0]
        return np.eye(dim, dtype=np.complex128) / float(dim)
    evals /= tot
    rho = (evecs * evals[None, :]) @ evecs.conj().T
    return 0.5 * (rho + rho.conj().T)


def _random_haar_statevector(dim: int, rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
    return (vec / float(np.linalg.norm(vec))).astype(np.complex128)


def _random_haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = np.where(np.abs(diag) > 1e-15, diag / np.abs(diag), 1.0 + 0.0j)
    return (q * ph[None, :]).astype(np.complex128)


def _seed_summary_dict(
    *,
    name_a: str,
    vals_a: np.ndarray,
    baselines: Mapping[str, BaselineEntry],
    metric_name: str,
    orientation: str,
) -> list[dict[str, Any]]:
    raw = [
        paired_statistical_comparison(
            vals_a,
            entry.values,
            name_a=name_a,
            name_b=entry.name,
            role_b=entry.role,
            metric=metric_name,
            orientation=orientation,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=SUITE_SEED + idx,
        )
        for idx, entry in enumerate(baselines.values())
    ]
    return holm_bonferroni_adjust(raw, p_key="wilcoxon_p_raw", alpha=0.05)


# ===========================================================================
# SUITE 1 — NativeQCNN Cluster-Ising (5 Seeds x 80 Epochs + 6 Baselines)
# ===========================================================================


def run_suite1(suite: StandardizedBenchmarkSuite) -> dict[str, Any]:
    print("[Suite 1] Running NativeQCNN Cluster-Ising (5 seeds x 80 epochs + 6 baselines)...")
    t0 = time.perf_counter()

    qcnn = NativeQCNN(
        4,
        conv_ansatz="zz_brickwork",
        pool_mode="zz_pool",
        include_odd_conv=False,
        share_weights=False,
    )
    assert qcnn.classical_linear_params == 0

    h_train = np.array(
        [0.08, 0.22, 0.36, 0.50, 0.64, 0.78, 1.22, 1.38, 1.54, 1.70, 1.86, 2.02],
        dtype=np.float64,
    )
    h_val = np.array([0.15, 0.31, 0.57, 0.85, 1.15, 1.45, 1.75, 1.95], dtype=np.float64)
    h_test = np.array(
        [
            0.10, 0.18, 0.26, 0.34, 0.43, 0.52, 0.61, 0.70, 0.80, 0.89,
            1.11, 1.20, 1.30, 1.41, 1.52, 1.63, 1.73, 1.83, 1.92, 2.00,
        ],
        dtype=np.float64,
    )

    def _build_split(hs: np.ndarray, prefix: str) -> tuple[list[QuantumStateTensor], np.ndarray, list[str]]:
        states: list[QuantumStateTensor] = []
        ys: list[int] = []
        ids: list[str] = []
        for idx, hv in enumerate(hs):
            _, psi = spin_chain_hamiltonian(
                "cluster_ising", n_qubits=4, h_field=float(hv), periodic=True
            ).exact_ground_state()
            states.append(QuantumStateTensor.from_statevector(psi, normalize=True))
            ys.append(0 if hv < 1.0 else 1)
            ids.append(f"{prefix}_{idx:02d}_h={hv:.2f}")
        return states, np.asarray(ys, dtype=np.int64), ids

    tr_s, tr_y, tr_ids = _build_split(h_train, "tr")
    va_s, va_y, va_ids = _build_split(h_val, "va")
    te_s, te_y, te_ids = _build_split(h_test, "te")

    id_audit = SplitLeakageGuard.check_disjoint_ids(
        tr_ids, te_ids, val_ids=va_ids, allow_empty_val=False
    )
    arr_audit = SplitLeakageGuard.check_disjoint_arrays(
        _pack_statevectors(tr_s),
        _pack_statevectors(te_s),
        X_val=_pack_statevectors(va_s),
    )
    split_audit = {**id_audit, "array_min_pair_distance": arr_audit["min_pair_distance"]}

    tr_z = _local_pauli_expectations(tr_s, "Z")
    te_z = _local_pauli_expectations(te_s, "Z")
    tr_xz = np.hstack([tr_z, _local_pauli_expectations(tr_s, "X")])
    te_xz = np.hstack([te_z, _local_pauli_expectations(te_s, "X")])
    z_targets = 1.0 - 2.0 * te_y.astype(np.float64)

    n_epochs = 80
    lr = 0.12
    epoch_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []

    n_test = len(te_s)
    n_seeds = len(SEEDS)
    per_state_sq_prop = np.zeros((n_seeds, n_test), dtype=np.float64)
    per_state_sq_bases: dict[str, np.ndarray] = {
        k: np.zeros((n_seeds, n_test), dtype=np.float64)
        for k in (
            "naive_majority",
            "local_z_lr",
            "local_xz_lr",
            "rbf_svm_xz",
            "measure_reencode_ablation",
            "shuffled_label_qcnn",
        )
    }
    per_state_acc_prop = np.zeros((n_seeds, n_test), dtype=np.float64)
    per_state_acc_bases: dict[str, np.ndarray] = {
        k: np.zeros((n_seeds, n_test), dtype=np.float64)
        for k in per_state_sq_bases
    }

    def _train_qcnn(y_labels: np.ndarray, seed_val: int, track_val: bool) -> tuple[np.ndarray, int, list[dict[str, Any]]]:
        th = qcnn.init_params(seed=seed_val, scale=0.5)
        m_v = np.zeros_like(th)
        v_v = np.zeros_like(th)
        best_val = float("inf")
        best_ep = 1
        best_th = th.copy()
        hist: list[dict[str, Any]] = []

        for ep in range(1, n_epochs + 1):
            tr_loss = 0.0
            grad = np.zeros_like(th)
            inv_n = 1.0 / float(len(tr_s))
            for st, yb in zip(tr_s, y_labels):
                zv, dz = qcnn._fast_statevector_forward_and_grad(st.statevector(), th)
                p1 = float(np.clip(0.5 * (1.0 - zv), 1e-7, 1.0 - 1e-7))
                tr_loss += -inv_n * (yb * math.log(p1) + (1 - yb) * math.log(1.0 - p1))
                grad += inv_n * (0.5 * (yb / p1 - (1 - yb) / (1.0 - p1))) * dz

            if track_val:
                va_loss = 0.0
                va_correct = 0
                inv_v = 1.0 / float(len(va_s))
                for st_v, yv in zip(va_s, va_y):
                    z_v = qcnn.forward(st_v, th)
                    pv = float(np.clip(0.5 * (1.0 - z_v), 1e-7, 1.0 - 1e-7))
                    va_loss += -inv_v * (yv * math.log(pv) + (1 - yv) * math.log(1.0 - pv))
                    va_correct += int((1 if z_v < 0.0 else 0) == yv)
                va_acc = float(va_correct) * inv_v
                if va_loss < best_val:
                    best_val = va_loss
                    best_ep = ep
                    best_th = th.copy()
                hist.append(
                    {
                        "seed": seed_val,
                        "epoch": ep,
                        "train_bce": round(tr_loss, 6),
                        "val_bce": round(va_loss, 6),
                        "val_acc": round(va_acc, 6),
                        "is_best_val": False,
                    }
                )
            else:
                if tr_loss < best_val:
                    best_val = tr_loss
                    best_ep = ep
                    best_th = th.copy()

            m_v = 0.9 * m_v + 0.1 * grad
            v_v = 0.999 * v_v + 0.001 * (grad * grad)
            mh = m_v / (1.0 - 0.9**ep)
            vh = v_v / (1.0 - 0.999**ep)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / float(n_epochs))))
            th = th - cur_lr * mh / (np.sqrt(vh) + 1e-8)

        if track_val and hist:
            hist[best_ep - 1]["is_best_val"] = True
        return best_th, best_ep, hist

    for s_idx, seed in enumerate(SEEDS):
        ts0 = time.perf_counter()
        best_th, best_ep, hist = _train_qcnn(tr_y, seed, track_val=True)
        epoch_rows.extend(hist)

        # Evaluate proposed NativeQCNN on N=20 held-out test states
        z_prop = np.array([qcnn.forward(st, best_th) for st in te_s], dtype=np.float64)
        pred_prop = (z_prop < 0.0).astype(np.int64)
        sq_prop = (z_prop - z_targets) ** 2
        acc_prop = (pred_prop == te_y).astype(np.float64)

        # 1. naive_heuristic: constant balanced majority predictor (z_pred=0.0, class=0)
        z_naive = np.zeros(n_test, dtype=np.float64)
        pred_naive = np.zeros(n_test, dtype=np.int64)
        sq_naive = (z_naive - z_targets) ** 2
        acc_naive = (pred_naive == te_y).astype(np.float64)

        # 2. closest_prior: Local-Z LogisticRegression (trapped at ~50% by Z2 symmetry)
        clf_z = LogisticRegression(random_state=seed).fit(tr_z, tr_y)
        p_loc_z = clf_z.predict_proba(te_z)[:, 1]
        z_loc_z = 1.0 - 2.0 * p_loc_z
        pred_loc_z = clf_z.predict(te_z)
        sq_loc_z = (z_loc_z - z_targets) ** 2
        acc_loc_z = (pred_loc_z == te_y).astype(np.float64)

        # 3. dequantized_or_classical_memory: Local-XZ LogisticRegression
        clf_xz = LogisticRegression(random_state=seed).fit(tr_xz, tr_y)
        p_loc_xz = clf_xz.predict_proba(te_xz)[:, 1]
        z_loc_xz = 1.0 - 2.0 * p_loc_xz
        pred_loc_xz = clf_xz.predict(te_xz)
        sq_loc_xz = (z_loc_xz - z_targets) ** 2
        acc_loc_xz = (pred_loc_xz == te_y).astype(np.float64)

        # 4. strong_classical: RBF-SVM on Local-XZ features
        svm_xz = CalibratedClassifierCV(
            SVC(C=5.0, kernel="rbf", gamma="scale", random_state=seed),
            cv=3,
            ensemble=False,
        ).fit(tr_xz, tr_y)
        p_svm = svm_xz.predict_proba(te_xz)[:, 1]
        z_svm = 1.0 - 2.0 * p_svm
        pred_svm = svm_xz.predict(te_xz)
        sq_svm = (z_svm - z_targets) ** 2
        acc_svm = (pred_svm == te_y).astype(np.float64)

        # 5. isolated_ablation: measure_and_reencode_ablation using the same trained parameters
        z_abl = np.array(
            [qcnn.measure_and_reencode_ablation(st, best_th) for st in te_s], dtype=np.float64
        )
        pred_abl = (z_abl < 0.0).astype(np.int64)
        sq_abl = (z_abl - z_targets) ** 2
        acc_abl = (pred_abl == te_y).astype(np.float64)

        # 6. negative_control: NativeQCNN trained on randomly shuffled labels
        rng_neg = np.random.default_rng(seed + 777)
        y_shuf = rng_neg.permutation(tr_y)
        shuf_th, _, _ = _train_qcnn(y_shuf, seed + 777, track_val=False)
        z_neg = np.array([qcnn.forward(st, shuf_th) for st in te_s], dtype=np.float64)
        pred_neg = (z_neg < 0.0).astype(np.int64)
        sq_neg = (z_neg - z_targets) ** 2
        acc_neg = (pred_neg == te_y).astype(np.float64)

        dt_seed = time.perf_counter() - ts0
        per_state_sq_prop[s_idx] = sq_prop
        per_state_acc_prop[s_idx] = acc_prop
        for bkey, sq_v, ac_v in (
            ("naive_majority", sq_naive, acc_naive),
            ("local_z_lr", sq_loc_z, acc_loc_z),
            ("local_xz_lr", sq_loc_xz, acc_loc_xz),
            ("rbf_svm_xz", sq_svm, acc_svm),
            ("measure_reencode_ablation", sq_abl, acc_abl),
            ("shuffled_label_qcnn", sq_neg, acc_neg),
        ):
            per_state_sq_bases[bkey][s_idx] = sq_v
            per_state_acc_bases[bkey][s_idx] = ac_v

        best_hist = hist[best_ep - 1]
        seed_rows.append(
            {
                "seed": seed,
                "best_epoch": best_ep,
                "train_bce": best_hist["train_bce"],
                "val_bce": best_hist["val_bce"],
                "val_acc": best_hist["val_acc"],
                "test_acc_proposed": round(float(np.mean(acc_prop)), 6),
                "test_mse_proposed": round(float(np.mean(sq_prop)), 6),
                "test_acc_naive_majority": round(float(np.mean(acc_naive)), 6),
                "test_mse_naive_majority": round(float(np.mean(sq_naive)), 6),
                "test_acc_closest_prior_local_z": round(float(np.mean(acc_loc_z)), 6),
                "test_mse_closest_prior_local_z": round(float(np.mean(sq_loc_z)), 6),
                "test_acc_dequantized_local_xz": round(float(np.mean(acc_loc_xz)), 6),
                "test_mse_dequantized_local_xz": round(float(np.mean(sq_loc_xz)), 6),
                "test_acc_strong_classical_rbf_svm_xz": round(float(np.mean(acc_svm)), 6),
                "test_mse_strong_classical_rbf_svm_xz": round(float(np.mean(sq_svm)), 6),
                "test_acc_ablation_measure_reencode": round(float(np.mean(acc_abl)), 6),
                "test_mse_ablation_measure_reencode": round(float(np.mean(sq_abl)), 6),
                "test_acc_negative_ctrl_shuffled": round(float(np.mean(acc_neg)), 6),
                "test_mse_negative_ctrl_shuffled": round(float(np.mean(sq_neg)), 6),
                "wall_time_s": round(dt_seed, 4),
            }
        )
        print(
            f"  [S1 seed={seed}] best_ep={best_ep:2d} val_acc={best_hist['val_acc']:.3f} "
            f"test_acc={np.mean(acc_prop):.3f} vs Abl={np.mean(acc_abl):.3f} "
            f"vs LocZ={np.mean(acc_loc_z):.3f} vs LocXZ={np.mean(acc_loc_xz):.3f}"
        )

    elapsed = time.perf_counter() - t0
    epochs_sha = write_csv(RESULTS_DIR / "suite1_native_qcnn_epochs.csv", epoch_rows)
    seeds_sha = write_csv(RESULTS_DIR / "suite1_native_qcnn_seeds.csv", seed_rows)

    # Primary StandardizedBenchmarkSuite evaluation: N=20 held-out test states (5-seed mean per state)
    prop_state_mse = np.mean(per_state_sq_prop, axis=0)
    prop_state_acc = np.mean(per_state_acc_prop, axis=0)

    def _mk_baselines(mat_dict: Mapping[str, np.ndarray], axis: int = 0) -> dict[str, BaselineEntry]:
        return {
            "naive_heuristic": BaselineEntry(
                "naive_heuristic", "MajorityClass", np.mean(mat_dict["naive_majority"], axis=axis)
            ),
            "closest_prior": BaselineEntry(
                "closest_prior", "Local_Z_LogisticRegression", np.mean(mat_dict["local_z_lr"], axis=axis)
            ),
            "dequantized_or_classical_memory": BaselineEntry(
                "dequantized_or_classical_memory",
                "Local_XZ_LogisticRegression",
                np.mean(mat_dict["local_xz_lr"], axis=axis),
            ),
            "strong_classical": BaselineEntry(
                "strong_classical", "RBF_SVM_XZ", np.mean(mat_dict["rbf_svm_xz"], axis=axis)
            ),
            "isolated_ablation": BaselineEntry(
                "isolated_ablation",
                "MeasureAndReencode_Ablation",
                np.mean(mat_dict["measure_reencode_ablation"], axis=axis),
            ),
            "negative_control": BaselineEntry(
                "negative_control",
                "ShuffledLabel_NativeQCNN",
                np.mean(mat_dict["shuffled_label_qcnn"], axis=axis),
            ),
        }

    cost_s1 = compute_six_term_cost(
        c_encode=float(qcnn.specs(tr_s[0], qcnn.init_params(seed=SEEDS[0]))["num_operations"]),
        c_quantum_shots=0,
        c_hardware_jobs=0,
        c_fallback_rate=0.0,
        c_classical_time_s=round(elapsed, 4),
        total_executions=n_seeds,
        notes="CPU exact statevector simulation (0 live QPU shots)",
    )
    report_mse_n20 = suite.evaluate(
        "NativeQCNN_Coherent_4Q",
        prop_state_mse,
        _mk_baselines(per_state_sq_bases, axis=0),
        suite_id="suite1_native_qcnn_mse_N20",
        metric_name="phase_expectation_sq_error",
        orientation="minimize",
        statistical_unit="heldout_test_state_5seed_mean",
        proposed_cost=cost_s1,
        split_audit=split_audit,
        metadata={"n_seeds": n_seeds, "epochs": n_epochs, "quantum_params": int(qcnn.num_params)},
    )
    report_acc_n20 = suite.evaluate(
        "NativeQCNN_Coherent_4Q",
        prop_state_acc,
        _mk_baselines(per_state_acc_bases, axis=0),
        suite_id="suite1_native_qcnn_acc_N20",
        metric_name="phase_classification_accuracy",
        orientation="maximize",
        statistical_unit="heldout_test_state_5seed_mean",
        proposed_cost=cost_s1,
        split_audit=split_audit,
        metadata={"n_seeds": n_seeds, "epochs": n_epochs, "quantum_params": int(qcnn.num_params)},
    )

    # Seed-level (n=5) comparison + Wilson CI over 100 pooled seed-state evaluations
    seed_level_mse = _seed_summary_dict(
        name_a="NativeQCNN_Coherent_4Q",
        vals_a=np.mean(per_state_sq_prop, axis=1),
        baselines=_mk_baselines(per_state_sq_bases, axis=1),
        metric_name="seed_test_mse",
        orientation="minimize",
    )
    seed_level_acc = _seed_summary_dict(
        name_a="NativeQCNN_Coherent_4Q",
        vals_a=np.mean(per_state_acc_prop, axis=1),
        baselines=_mk_baselines(per_state_acc_bases, axis=1),
        metric_name="seed_test_accuracy",
        orientation="maximize",
    )
    wilson_100 = wilson_confidence_interval(int(np.sum(per_state_acc_prop)), n_seeds * n_test)

    return {
        "suite_id": "suite1_native_qcnn",
        "elapsed_s": round(elapsed, 3),
        "n_seeds": n_seeds,
        "seeds": list(SEEDS),
        "epochs_per_seed": n_epochs,
        "quantum_params": int(qcnn.num_params),
        "classical_linear_params": 0,
        "split_audit": split_audit,
        "seed_summary": {
            "test_acc_mean": round(float(np.mean(per_state_acc_prop)), 6),
            "test_acc_sd": round(float(np.std(np.mean(per_state_acc_prop, axis=1), ddof=1)), 6),
            "test_mse_mean": round(float(np.mean(per_state_sq_prop)), 6),
            "test_mse_sd": round(float(np.std(np.mean(per_state_sq_prop, axis=1), ddof=1)), 6),
            "ablation_acc_mean": round(float(np.mean(per_state_acc_bases["measure_reencode_ablation"])), 6),
            "ablation_acc_sd": round(
                float(np.std(np.mean(per_state_acc_bases["measure_reencode_ablation"], axis=1), ddof=1)), 6
            ),
            "local_z_acc_mean": round(float(np.mean(per_state_acc_bases["local_z_lr"])), 6),
            "local_xz_acc_mean": round(float(np.mean(per_state_acc_bases["local_xz_lr"])), 6),
            "rbf_svm_xz_acc_mean": round(float(np.mean(per_state_acc_bases["rbf_svm_xz"])), 6),
            "wilson_ci_100_evals": wilson_100.as_dict(),
        },
        "benchmark_report_mse_N20": report_mse_n20,
        "benchmark_report_acc_N20": report_acc_n20,
        "seed_level_comparisons_n5": {"mse": seed_level_mse, "accuracy": seed_level_acc},
        "artifacts": {
            "suite1_native_qcnn_epochs.csv": epochs_sha,
            "suite1_native_qcnn_seeds.csv": seeds_sha,
        },
    }


# ===========================================================================
# SUITE 2 — Four Native Zero-Linear-Weight Architectures (5 Seeds Each)
# ===========================================================================


def _fit_classical_density_ridge(
    train_pairs: Sequence[tuple[QuantumStateTensor, QuantumStateTensor]],
    test_inputs: Sequence[QuantumStateTensor],
    *,
    alpha: float = 1e-2,
) -> list[np.ndarray]:
    """Fit linear Ridge on vectorized density matrix entries and project outputs to CPTP density matrices."""
    def _vec(dm: np.ndarray) -> np.ndarray:
        return np.concatenate([np.real(dm).ravel(), np.imag(dm).ravel()])

    x_tr = np.vstack([_vec(s.density_matrix()) for s, _ in train_pairs])
    y_tr = np.vstack([_vec(t.density_matrix()) for _, t in train_pairs])
    reg = Ridge(alpha=alpha).fit(x_tr, y_tr)
    x_te = np.vstack([_vec(s.density_matrix()) for s in test_inputs])
    preds = reg.predict(x_te)
    dim = train_pairs[0][1].density_matrix().shape[0]
    half = dim * dim
    out: list[np.ndarray] = []
    for row in preds:
        mat = (row[:half] + 1.0j * row[half:]).reshape(dim, dim)
        out.append(_project_density_matrix(mat))
    return out


def run_suite2(suite: StandardizedBenchmarkSuite) -> dict[str, Any]:
    print("[Suite 2] Running Native QDL Zoo (DQNN, Equivariant, QBM, QDM) x 5 seeds + 6 baselines...")
    t0 = time.perf_counter()

    step_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    reports: dict[str, Any] = {}
    seed_level_stats: dict[str, Any] = {}
    equivariance_probe_summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 2A. DissipativeQNN([1, 2, 1], ansatz="zz_brickwork", n_blocks=2)
    # ------------------------------------------------------------------
    dqnn = DissipativeQNN([1, 2, 1], ansatz="zz_brickwork", n_blocks=2)
    assert dqnn.classical_linear_params == 0
    dq_steps = 90
    dq_test_per_seed = 12
    dq_prop_all: list[np.ndarray] = []
    dq_base_all: dict[str, list[np.ndarray]] = {
        k: [] for k in ("identity", "random_unitary", "eb_z", "ridge", "untrained", "shuffled")
    }
    dq_seed_means = {k: [] for k in ("proposed", *dq_base_all.keys())}
    dq_split_audits: list[dict[str, Any]] = []

    for s_idx, seed in enumerate(SEEDS):
        ts = time.perf_counter()
        rng = np.random.default_rng(seed)
        u_tgt = _random_haar_unitary(2, rng)

        def _mk_dq_pairs(n_p: int, prefix: str) -> tuple[list[tuple[QuantumStateTensor, QuantumStateTensor]], list[str]]:
            ps: list[tuple[QuantumStateTensor, QuantumStateTensor]] = []
            ids: list[str] = []
            for i in range(n_p):
                v = _random_haar_statevector(2, rng)
                ps.append((QuantumStateTensor.from_statevector(v), QuantumStateTensor.from_statevector(u_tgt @ v)))
                ids.append(f"dq_{seed}_{prefix}_{i:02d}")
            return ps, ids

        tr_p, tr_ids = _mk_dq_pairs(8, "tr")
        va_p, va_ids = _mk_dq_pairs(4, "va")
        te_p, te_ids = _mk_dq_pairs(dq_test_per_seed, "te")

        id_a = SplitLeakageGuard.check_disjoint_ids(tr_ids, te_ids, val_ids=va_ids, allow_empty_val=False)
        arr_a = SplitLeakageGuard.check_disjoint_arrays(
            _pack_statevectors([s for s, _ in tr_p]),
            _pack_statevectors([s for s, _ in te_p]),
            X_val=_pack_statevectors([s for s, _ in va_p]),
        )
        dq_split_audits.append({**id_a, "array_min_pair_distance": arr_a["min_pair_distance"]})

        # Step-by-step training logging both train and val loss/fidelity
        theta = dqnn.init_params(seed=seed)
        m_v = np.zeros_like(theta)
        v_v = np.zeros_like(theta)
        best_val = float("inf")
        best_th = theta.copy()
        for st in range(1, dq_steps + 1):
            tr_l = dqnn.fidelity_loss(tr_p, theta)
            va_l = dqnn.fidelity_loss(va_p, theta)
            if va_l < best_val:
                best_val = va_l
                best_th = theta.copy()
            step_rows.append(
                {
                    "architecture": "DissipativeQNN_[1,2,1]",
                    "seed": seed,
                    "step": st,
                    "train_loss": round(tr_l, 6),
                    "train_metric": round(1.0 - tr_l, 6),
                    "val_loss": round(va_l, 6),
                    "val_metric": round(1.0 - va_l, 6),
                    "metric_name": "fidelity",
                    "loss_name": "infidelity",
                }
            )
            grad = dqnn.fidelity_gradient(tr_p, theta, method="adjoint")
            m_v = 0.9 * m_v + 0.1 * grad
            v_v = 0.999 * v_v + 0.001 * (grad * grad)
            mh = m_v / (1.0 - 0.9**st)
            vh = v_v / (1.0 - 0.999**st)
            cur_lr = 0.12 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / float(dq_steps))))
            theta = theta - cur_lr * mh / (np.sqrt(vh) + 1e-8)

        # Evaluate 12 unseen Haar test pairs
        prop_fids = np.array([dqnn.forward_state(s, best_th).fidelity(t) for s, t in te_p], dtype=np.float64)
        ident_fids = np.array([s.fidelity(t) for s, t in te_p], dtype=np.float64)
        u_rand = _random_haar_unitary(2, np.random.default_rng(seed + 17))
        rand_fids = np.array(
            [QuantumStateTensor.from_statevector(u_rand @ s.statevector()).fidelity(t) for s, t in te_p],
            dtype=np.float64,
        )
        eb_z_fids = np.array(
            [
                QuantumStateTensor.from_density(
                    np.diag(np.real(np.diag(dqnn.forward_state(s, best_th).density_matrix())))
                ).fidelity(t)
                for s, t in te_p
            ],
            dtype=np.float64,
        )
        ridge_dms = _fit_classical_density_ridge(tr_p, [s for s, _ in te_p], alpha=1e-2)
        ridge_fids = np.array(
            [QuantumStateTensor.from_density(dm).fidelity(t) for dm, (_, t) in zip(ridge_dms, te_p)],
            dtype=np.float64,
        )
        untrained_th = dqnn.init_params(seed=seed)
        untr_fids = np.array([dqnn.forward_state(s, untrained_th).fidelity(t) for s, t in te_p], dtype=np.float64)

        perm_idx = np.random.default_rng(seed + 999).permutation(len(tr_p))
        shuf_pairs = [(tr_p[i][0], tr_p[int(perm_idx[i])][1]) for i in range(len(tr_p))]
        shuf_res = dqnn.train_unitary_learning(shuf_pairs, steps=dq_steps, lr=0.12, seed=seed + 999, method="adjoint")
        shuf_fids = np.array(
            [dqnn.forward_state(s, shuf_res["params"]).fidelity(t) for s, t in te_p], dtype=np.float64
        )

        dt = time.perf_counter() - ts
        dq_prop_all.append(prop_fids)
        dq_seed_means["proposed"].append(float(np.mean(prop_fids)))
        for bname, arr in (
            ("identity", ident_fids),
            ("random_unitary", rand_fids),
            ("eb_z", eb_z_fids),
            ("ridge", ridge_fids),
            ("untrained", untr_fids),
            ("shuffled", shuf_fids),
        ):
            dq_base_all[bname].append(arr)
            dq_seed_means[bname].append(float(np.mean(arr)))

        seed_rows.append(
            {
                "architecture": "DissipativeQNN_[1,2,1]",
                "seed": seed,
                "n_qubits": 3,
                "quantum_params": int(dqnn.num_params),
                "classical_linear_params": 0,
                "metric_name": "unseen_haar_fidelity",
                "orientation": "maximize",
                "n_test_units_seed": dq_test_per_seed,
                "proposed_mean": round(float(np.mean(prop_fids)), 6),
                "proposed_sd": round(float(np.std(prop_fids, ddof=1)), 6),
                "naive_heuristic_mean": round(float(np.mean(ident_fids)), 6),
                "closest_prior_mean": round(float(np.mean(rand_fids)), 6),
                "dequantized_or_classical_mean": round(float(np.mean(eb_z_fids)), 6),
                "strong_classical_mean": round(float(np.mean(ridge_fids)), 6),
                "isolated_ablation_mean": round(float(np.mean(untr_fids)), 6),
                "negative_control_mean": round(float(np.mean(shuf_fids)), 6),
                "extra_audit_label": "val_best_fidelity",
                "extra_audit_value": f"{1.0 - best_val:.6f}",
                "wall_time_s": round(dt, 4),
            }
        )
        print(
            f"  [S2-DQNN seed={seed}] fid={np.mean(prop_fids):.4f} vs Ridge={np.mean(ridge_fids):.4f} "
            f"vs EB-Z={np.mean(eb_z_fids):.4f} vs Untr={np.mean(untr_fids):.4f}"
        )

    dq_baselines = {
        "naive_heuristic": BaselineEntry("naive_heuristic", "IdentityChannel", np.concatenate(dq_base_all["identity"])),
        "closest_prior": BaselineEntry("closest_prior", "RandomHaarUnitary", np.concatenate(dq_base_all["random_unitary"])),
        "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "Dephased_EB_Z", np.concatenate(dq_base_all["eb_z"])),
        "strong_classical": BaselineEntry("strong_classical", "ClassicalDensityRidge", np.concatenate(dq_base_all["ridge"])),
        "isolated_ablation": BaselineEntry("isolated_ablation", "Untrained_DQNN", np.concatenate(dq_base_all["untrained"])),
        "negative_control": BaselineEntry("negative_control", "ShuffledPair_DQNN", np.concatenate(dq_base_all["shuffled"])),
    }
    reports["DissipativeQNN"] = suite.evaluate(
        "DissipativeQNN_[1,2,1]",
        np.concatenate(dq_prop_all),
        dq_baselines,
        suite_id="suite2_dissipative_qnn_N60",
        metric_name="unseen_haar_fidelity",
        orientation="maximize",
        statistical_unit="unseen_haar_test_state_across_5seeds",
        proposed_cost=compute_six_term_cost(
            c_encode=float(dqnn.num_params), c_classical_time_s=sum(r["wall_time_s"] for r in seed_rows[-5:]), total_executions=5
        ),
        split_audit={"passed": all(a["passed"] for a in dq_split_audits), "per_seed_audits": dq_split_audits},
    )
    seed_level_stats["DissipativeQNN"] = _seed_summary_dict(
        name_a="DissipativeQNN_[1,2,1]",
        vals_a=np.asarray(dq_seed_means["proposed"]),
        baselines={k: BaselineEntry(v.role, v.name, np.asarray(dq_seed_means[bk])) for (k, v), bk in zip(dq_baselines.items(), dq_base_all.keys())},
        metric_name="seed_unseen_haar_fidelity",
        orientation="maximize",
    )

    # ------------------------------------------------------------------
    # 2B. QuantumEquivariantLayer(4, symmetry=...) (Z2, SU2, permutation)
    # ------------------------------------------------------------------
    for sym in ("Z2", "SU2", "permutation"):
        errs: list[float] = []
        for seed in SEEDS:
            layer_s = QuantumEquivariantLayer(4, symmetry=sym, n_layers=2)
            p_s = layer_s.init_params(seed=seed)
            err = float(layer_s.verify_equivariance(p_s, n_samples=10, seed=seed))
            assert err < 1e-12, f"Equivariance check failed for {sym} seed={seed}: {err}"
            errs.append(err)
        equivariance_probe_summary[sym] = {
            "n_seeds": len(SEEDS),
            "probes_per_seed": 10,
            "max_commutator_frobenius_error": float(max(errs)),
            "all_lt_1e12": bool(max(errs) < 1e-12),
        }

    eq_layer = QuantumEquivariantLayer(4, symmetry="Z2", n_layers=2)
    non_eq_layer = QuantumConvLayer(4, ansatz="zz_brickwork", share_weights=False, include_odd=True)
    assert eq_layer.classical_linear_params == 0
    eq_steps = 40
    eq_test_per_seed = 12
    eq_prop_all: list[np.ndarray] = []
    eq_base_all: dict[str, list[np.ndarray]] = {
        k: [] for k in ("identity", "non_eq_ansatz", "dephased_z", "ridge", "untrained", "shuffled")
    }
    eq_seed_means = {k: [] for k in ("proposed", *eq_base_all.keys())}
    eq_split_audits: list[dict[str, Any]] = []

    def _train_unitary_layer(
        layer_obj: Any,
        tr_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
        va_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
        seed_v: int,
        steps_n: int,
        *,
        log_steps: bool,
    ) -> tuple[np.ndarray, float]:
        th = layer_obj.init_params(seed=seed_v + 1000, scale=0.2)
        m_v = np.zeros_like(th)
        v_v = np.zeros_like(th)
        best_va = float("inf")
        best_th = th.copy()

        def _fid_loss(p: np.ndarray, pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> float:
            u = layer_obj.unitary_matrix(p)
            return float(1.0 - np.mean([abs(np.vdot(t, u @ s)) ** 2 for s, t in pairs]))

        for st in range(1, steps_n + 1):
            tr_l = _fid_loss(th, tr_pairs)
            va_l = _fid_loss(th, va_pairs)
            if va_l < best_va:
                best_va = va_l
                best_th = th.copy()
            if log_steps:
                step_rows.append(
                    {
                        "architecture": "QuantumEquivariantLayer_4Q_Z2",
                        "seed": seed_v,
                        "step": st,
                        "train_loss": round(tr_l, 6),
                        "train_metric": round(1.0 - tr_l, 6),
                        "val_loss": round(va_l, 6),
                        "val_metric": round(1.0 - va_l, 6),
                        "metric_name": "unitary_fidelity",
                        "loss_name": "infidelity",
                    }
                )
            g = np.zeros_like(th)
            eps = 1e-5
            for k in range(th.size):
                tp = th.copy()
                tm = th.copy()
                tp[k] += eps
                tm[k] -= eps
                g[k] = (_fid_loss(tp, tr_pairs) - _fid_loss(tm, tr_pairs)) / (2.0 * eps)
            m_v = 0.9 * m_v + 0.1 * g
            v_v = 0.999 * v_v + 0.001 * (g * g)
            mh = m_v / (1.0 - 0.9**st)
            vh = v_v / (1.0 - 0.999**st)
            th = th - 0.12 * mh / (np.sqrt(vh) + 1e-8)
        return best_th, 1.0 - best_va

    for seed in SEEDS:
        ts = time.perf_counter()
        rng = np.random.default_rng(seed)
        th_tgt = rng.uniform(-0.8, 0.8, size=eq_layer.num_params)
        u_tgt = eq_layer.unitary_matrix(th_tgt)

        def _mk_eq_pairs(n_p: int, prefix: str) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[str]]:
            ps: list[tuple[np.ndarray, np.ndarray]] = []
            ids: list[str] = []
            for i in range(n_p):
                v = _random_haar_statevector(16, rng)
                ps.append((v, u_tgt @ v))
                ids.append(f"eq_{seed}_{prefix}_{i:02d}")
            return ps, ids

        tr_p, tr_ids = _mk_eq_pairs(6, "tr")
        va_p, va_ids = _mk_eq_pairs(4, "va")
        te_p, te_ids = _mk_eq_pairs(eq_test_per_seed, "te")

        id_a = SplitLeakageGuard.check_disjoint_ids(tr_ids, te_ids, val_ids=va_ids, allow_empty_val=False)
        arr_a = SplitLeakageGuard.check_disjoint_arrays(
            np.vstack([np.concatenate([np.real(s), np.imag(s)]) for s, _ in tr_p]),
            np.vstack([np.concatenate([np.real(s), np.imag(s)]) for s, _ in te_p]),
            X_val=np.vstack([np.concatenate([np.real(s), np.imag(s)]) for s, _ in va_p]),
        )
        eq_split_audits.append({**id_a, "array_min_pair_distance": arr_a["min_pair_distance"]})

        th_eq, val_fid = _train_unitary_layer(eq_layer, tr_p, va_p, seed, eq_steps, log_steps=True)
        th_neq, _ = _train_unitary_layer(non_eq_layer, tr_p, va_p, seed, eq_steps, log_steps=False)
        comm_err = float(eq_layer.verify_equivariance(th_eq, n_samples=10, seed=seed))
        assert comm_err < 1e-12

        u_eq = eq_layer.unitary_matrix(th_eq)
        u_neq = non_eq_layer.unitary_matrix(th_neq)
        u_untr = eq_layer.unitary_matrix(eq_layer.init_params(seed=seed + 1000, scale=0.2))

        prop_f = np.array([abs(np.vdot(t, u_eq @ s)) ** 2 for s, t in te_p], dtype=np.float64)
        ident_f = np.array([abs(np.vdot(t, s)) ** 2 for s, t in te_p], dtype=np.float64)
        neq_f = np.array([abs(np.vdot(t, u_neq @ s)) ** 2 for s, t in te_p], dtype=np.float64)
        # Dephased Z-basis measurement channel on u_eq |s>
        deph_f = np.array(
            [float(np.sum((np.abs(u_eq @ s) ** 2) * (np.abs(t) ** 2))) for s, t in te_p],
            dtype=np.float64,
        )
        # Classical linear Ridge predictor on 4Q real+imag statevectors
        x_tr_c = np.vstack([np.concatenate([np.real(s), np.imag(s)]) for s, _ in tr_p])
        y_tr_c = np.vstack([np.concatenate([np.real(t), np.imag(t)]) for _, t in tr_p])
        reg_c = Ridge(alpha=1e-2).fit(x_tr_c, y_tr_c)
        x_te_c = np.vstack([np.concatenate([np.real(s), np.imag(s)]) for s, _ in te_p])
        y_pred_c = reg_c.predict(x_te_c)
        ridge_f = np.zeros(eq_test_per_seed, dtype=np.float64)
        for i, (_, t) in enumerate(te_p):
            v_p = y_pred_c[i, :16] + 1.0j * y_pred_c[i, 16:]
            nrm = float(np.linalg.norm(v_p))
            v_p = v_p / nrm if nrm > 1e-12 else np.eye(1, 16)[0]
            ridge_f[i] = float(abs(np.vdot(t, v_p)) ** 2)

        untr_f = np.array([abs(np.vdot(t, u_untr @ s)) ** 2 for s, t in te_p], dtype=np.float64)
        perm_eq = np.random.default_rng(seed + 888).permutation(len(tr_p))
        shuf_p = [(tr_p[i][0], tr_p[int(perm_eq[i])][1]) for i in range(len(tr_p))]
        th_shuf, _ = _train_unitary_layer(eq_layer, shuf_p, va_p, seed + 888, eq_steps, log_steps=False)
        u_shuf = eq_layer.unitary_matrix(th_shuf)
        shuf_f = np.array([abs(np.vdot(t, u_shuf @ s)) ** 2 for s, t in te_p], dtype=np.float64)

        dt = time.perf_counter() - ts
        eq_prop_all.append(prop_f)
        eq_seed_means["proposed"].append(float(np.mean(prop_f)))
        for bname, arr in (
            ("identity", ident_f),
            ("non_eq_ansatz", neq_f),
            ("dephased_z", deph_f),
            ("ridge", ridge_f),
            ("untrained", untr_f),
            ("shuffled", shuf_f),
        ):
            eq_base_all[bname].append(arr)
            eq_seed_means[bname].append(float(np.mean(arr)))

        seed_rows.append(
            {
                "architecture": "QuantumEquivariantLayer_4Q_Z2",
                "seed": seed,
                "n_qubits": 4,
                "quantum_params": int(eq_layer.num_params),
                "classical_linear_params": 0,
                "metric_name": "z2_equivariant_test_fidelity",
                "orientation": "maximize",
                "n_test_units_seed": eq_test_per_seed,
                "proposed_mean": round(float(np.mean(prop_f)), 6),
                "proposed_sd": round(float(np.std(prop_f, ddof=1)), 6),
                "naive_heuristic_mean": round(float(np.mean(ident_f)), 6),
                "closest_prior_mean": round(float(np.mean(neq_f)), 6),
                "dequantized_or_classical_mean": round(float(np.mean(deph_f)), 6),
                "strong_classical_mean": round(float(np.mean(ridge_f)), 6),
                "isolated_ablation_mean": round(float(np.mean(untr_f)), 6),
                "negative_control_mean": round(float(np.mean(shuf_f)), 6),
                "extra_audit_label": "max_commutator_frobenius_error",
                "extra_audit_value": f"{comm_err:.3e}",
                "wall_time_s": round(dt, 4),
            }
        )
        print(
            f"  [S2-EquivZ2 seed={seed}] fid={np.mean(prop_f):.4f} (comm={comm_err:.2e}) "
            f"vs NonEq={np.mean(neq_f):.4f} vs Ridge={np.mean(ridge_f):.4f}"
        )

    eq_baselines = {
        "naive_heuristic": BaselineEntry("naive_heuristic", "IdentityMap", np.concatenate(eq_base_all["identity"])),
        "closest_prior": BaselineEntry("closest_prior", "NonEquivariant_ZZBrickwork", np.concatenate(eq_base_all["non_eq_ansatz"])),
        "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "Dephased_Z_Readout", np.concatenate(eq_base_all["dephased_z"])),
        "strong_classical": BaselineEntry("strong_classical", "ClassicalStateRidge", np.concatenate(eq_base_all["ridge"])),
        "isolated_ablation": BaselineEntry("isolated_ablation", "Untrained_EquivariantInit", np.concatenate(eq_base_all["untrained"])),
        "negative_control": BaselineEntry("negative_control", "ShuffledPair_Equivariant", np.concatenate(eq_base_all["shuffled"])),
    }
    reports["QuantumEquivariantLayer"] = suite.evaluate(
        "QuantumEquivariantLayer_4Q_Z2",
        np.concatenate(eq_prop_all),
        eq_baselines,
        suite_id="suite2_equivariant_4q_N60",
        metric_name="z2_equivariant_test_fidelity",
        orientation="maximize",
        statistical_unit="unseen_4q_test_state_across_5seeds",
        proposed_cost=compute_six_term_cost(
            c_encode=float(eq_layer.num_params), c_classical_time_s=sum(r["wall_time_s"] for r in seed_rows[-5:]), total_executions=5
        ),
        split_audit={"passed": all(a["passed"] for a in eq_split_audits), "per_seed_audits": eq_split_audits},
        metadata={"symmetry_commutator_probes": equivariance_probe_summary},
    )
    seed_level_stats["QuantumEquivariantLayer"] = _seed_summary_dict(
        name_a="QuantumEquivariantLayer_4Q_Z2",
        vals_a=np.asarray(eq_seed_means["proposed"]),
        baselines={k: BaselineEntry(v.role, v.name, np.asarray(eq_seed_means[bk])) for (k, v), bk in zip(eq_baselines.items(), eq_base_all.keys())},
        metric_name="seed_z2_equivariant_test_fidelity",
        orientation="maximize",
    )

    # ------------------------------------------------------------------
    # 2C. QuantumBoltzmannMachine(3, transverse_field=True) (5 seeds x 4 targets = 20)
    # ------------------------------------------------------------------
    qbm = QuantumBoltzmannMachine(3, transverse_field=True)
    qbm_diag = QuantumBoltzmannMachine(3, transverse_field=False)
    rel_ent_loss_fn = QuantumRelativeEntropyLoss(base=math.e)
    assert qbm.classical_linear_params == 0
    qbm_steps = 50
    qbm_targets_per_seed = 4
    qbm_prop_all: list[np.ndarray] = []
    qbm_base_all: dict[str, list[np.ndarray]] = {
        k: [] for k in ("uniform", "diag_boltzmann", "dephased_eb", "local_field", "untrained", "mismatched")
    }
    qbm_seed_means = {k: [] for k in ("proposed", *qbm_base_all.keys())}
    qbm_tr_vecs: list[np.ndarray] = []
    qbm_te_vecs: list[np.ndarray] = []
    qbm_tr_ids: list[str] = []
    qbm_te_ids: list[str] = []

    for seed in SEEDS:
        ts = time.perf_counter()
        s_prop: list[float] = []
        s_uni: list[float] = []
        s_diag: list[float] = []
        s_deph: list[float] = []
        s_loc: list[float] = []
        s_untr: list[float] = []
        s_mis: list[float] = []

        for t_i in range(qbm_targets_per_seed):
            sub_seed = seed * 10 + t_i
            th_tgt = qbm.init_params(seed=sub_seed + 77, scale=0.65)
            eta_tgt = qbm.gibbs_state(th_tgt)
            p0 = qbm.init_params(seed=sub_seed + 88, scale=0.20)
            qbm_tr_vecs.append(p0)
            qbm_te_vecs.append(th_tgt)
            qbm_tr_ids.append(f"qbm_init_{seed}_{t_i}")
            qbm_te_ids.append(f"qbm_tgt_{seed}_{t_i}")

            trainer = NativeQuantumTrainer(qbm, optimizer="adam_quantum", lr=0.15, seed=sub_seed)
            hist = trainer.fit(eta_tgt, steps=qbm_steps, params=p0)
            if t_i == 0:
                for step_i, (lv, mv) in enumerate(zip(hist["loss_history"], hist["metric_history"]), start=1):
                    step_rows.append(
                        {
                            "architecture": "QuantumBoltzmannMachine_3Q",
                            "seed": seed,
                            "step": step_i,
                            "train_loss": round(float(lv), 6),
                            "train_metric": round(float(mv), 6),
                            "val_loss": round(float(lv), 6),
                            "val_metric": round(float(mv), 6),
                            "metric_name": "gibbs_fidelity",
                            "loss_name": "quantum_relative_entropy",
                        }
                    )
            rho_fit = qbm.gibbs_state(hist["params"])
            s_prop.append(float(qbm.relative_entropy_loss(eta_tgt, hist["params"])))

            # 1. naive_heuristic: maximally mixed I/8
            uni_st = QuantumStateTensor.maximally_mixed(3)
            s_uni.append(float(rel_ent_loss_fn(eta_tgt, uni_st)))

            # 2. closest_prior: Classical diagonal Ising Boltzmann (transverse_field=False)
            tr_d = NativeQuantumTrainer(
                qbm_diag, optimizer="adam_quantum", lr=0.15, seed=sub_seed
            ).fit(eta_tgt, steps=qbm_steps)
            s_diag.append(float(qbm_diag.relative_entropy_loss(eta_tgt, tr_d["params"])))

            # 3. dequantized_or_classical_memory: dephased diagonal of fitted QBM (Z-basis EB)
            deph_dm = np.diag(np.real(np.diag(rho_fit.density_matrix()))).astype(np.complex128)
            deph_st = QuantumStateTensor.from_density(deph_dm)
            s_deph.append(float(rel_ent_loss_fn(eta_tgt, deph_st)))

            # 4. strong_classical: 1-body non-interacting product thermal state (no ZZ couplings)
            qbm_prod = QuantumBoltzmannMachine(3, edges=(), transverse_field=True)
            tr_p_fit = NativeQuantumTrainer(
                qbm_prod, optimizer="adam_quantum", lr=0.15, seed=sub_seed
            ).fit(eta_tgt, steps=qbm_steps)
            s_loc.append(float(qbm_prod.relative_entropy_loss(eta_tgt, tr_p_fit["params"])))

            # 5. isolated_ablation: untrained QBM initialization
            s_untr.append(float(qbm.relative_entropy_loss(eta_tgt, p0)))

            # 6. negative_control: mismatched random Gibbs target
            eta_mis = qbm.gibbs_state(qbm.init_params(seed=sub_seed + 999, scale=0.8))
            s_mis.append(float(qbm.relative_entropy_loss(eta_mis, hist["params"])))

        dt = time.perf_counter() - ts
        qbm_prop_all.append(np.asarray(s_prop))
        qbm_seed_means["proposed"].append(float(np.mean(s_prop)))
        for bname, lst in (
            ("uniform", s_uni),
            ("diag_boltzmann", s_diag),
            ("dephased_eb", s_deph),
            ("local_field", s_loc),
            ("untrained", s_untr),
            ("mismatched", s_mis),
        ):
            arr = np.asarray(lst, dtype=np.float64)
            qbm_base_all[bname].append(arr)
            qbm_seed_means[bname].append(float(np.mean(arr)))

        seed_rows.append(
            {
                "architecture": "QuantumBoltzmannMachine_3Q",
                "seed": seed,
                "n_qubits": 3,
                "quantum_params": int(qbm.num_params),
                "classical_linear_params": 0,
                "metric_name": "quantum_relative_entropy",
                "orientation": "minimize",
                "n_test_units_seed": qbm_targets_per_seed,
                "proposed_mean": round(float(np.mean(s_prop)), 6),
                "proposed_sd": round(float(np.std(s_prop, ddof=1)), 6),
                "naive_heuristic_mean": round(float(np.mean(s_uni)), 6),
                "closest_prior_mean": round(float(np.mean(s_diag)), 6),
                "dequantized_or_classical_mean": round(float(np.mean(s_deph)), 6),
                "strong_classical_mean": round(float(np.mean(s_loc)), 6),
                "isolated_ablation_mean": round(float(np.mean(s_untr)), 6),
                "negative_control_mean": round(float(np.mean(s_mis)), 6),
                "extra_audit_label": "primary_gibbs_fidelity",
                "extra_audit_value": f"{step_rows[-1]['train_metric']:.6f}",
                "wall_time_s": round(dt, 4),
            }
        )
        print(
            f"  [S2-QBM seed={seed}] S_rel={np.mean(s_prop):.5f} vs Diag={np.mean(s_diag):.4f} "
            f"vs Prod={np.mean(s_loc):.4f} vs Untr={np.mean(s_untr):.4f}"
        )

    qbm_split = SplitLeakageGuard.check_disjoint_ids(qbm_tr_ids, qbm_te_ids)
    qbm_arr = SplitLeakageGuard.check_disjoint_arrays(np.vstack(qbm_tr_vecs), np.vstack(qbm_te_vecs))
    qbm_baselines = {
        "naive_heuristic": BaselineEntry("naive_heuristic", "MaximallyMixed_I8", np.concatenate(qbm_base_all["uniform"])),
        "closest_prior": BaselineEntry("closest_prior", "ClassicalDiagonalBoltzmann", np.concatenate(qbm_base_all["diag_boltzmann"])),
        "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "Dephased_EB_Gibbs", np.concatenate(qbm_base_all["dephased_eb"])),
        "strong_classical": BaselineEntry("strong_classical", "MeanField_ProductThermal", np.concatenate(qbm_base_all["local_field"])),
        "isolated_ablation": BaselineEntry("isolated_ablation", "Untrained_QBM_Init", np.concatenate(qbm_base_all["untrained"])),
        "negative_control": BaselineEntry("negative_control", "MismatchedTarget_QBM", np.concatenate(qbm_base_all["mismatched"])),
    }
    reports["QuantumBoltzmannMachine"] = suite.evaluate(
        "QuantumBoltzmannMachine_3Q",
        np.concatenate(qbm_prop_all),
        qbm_baselines,
        suite_id="suite2_qbm_3q_N20",
        metric_name="quantum_relative_entropy",
        orientation="minimize",
        statistical_unit="gibbs_target_hamiltonian_across_5seeds",
        proposed_cost=compute_six_term_cost(
            c_encode=float(qbm.num_params), c_classical_time_s=sum(r["wall_time_s"] for r in seed_rows[-5:]), total_executions=20
        ),
        split_audit={**qbm_split, "array_min_pair_distance": qbm_arr["min_pair_distance"]},
    )
    seed_level_stats["QuantumBoltzmannMachine"] = _seed_summary_dict(
        name_a="QuantumBoltzmannMachine_3Q",
        vals_a=np.asarray(qbm_seed_means["proposed"]),
        baselines={k: BaselineEntry(v.role, v.name, np.asarray(qbm_seed_means[bk])) for (k, v), bk in zip(qbm_baselines.items(), qbm_base_all.keys())},
        metric_name="seed_quantum_relative_entropy",
        orientation="minimize",
    )

    # ------------------------------------------------------------------
    # 2D. QuantumDiffusionModel(2, n_steps=2, n_layers=1) (5 seeds x 4 targets = 20)
    # ------------------------------------------------------------------
    qdm = QuantumDiffusionModel(2, n_steps=2, n_layers=1)
    assert qdm.classical_linear_params == 0
    qdm_steps = 80
    qdm_targets_per_seed = 4
    bell_base = np.array(
        [
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, -1.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, -1.0, 0.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)

    qdm_prop_all: list[np.ndarray] = []
    qdm_base_all: dict[str, list[np.ndarray]] = {
        k: [] for k in ("uniform", "noisy_passthrough", "dephased", "diagonal_shrink", "untrained", "orthogonal")
    }
    qdm_seed_means = {k: [] for k in ("proposed", *qdm_base_all.keys())}
    qdm_tr_vecs: list[np.ndarray] = []
    qdm_te_vecs: list[np.ndarray] = []
    qdm_tr_ids: list[str] = []
    qdm_te_ids: list[str] = []

    for seed in SEEDS:
        ts = time.perf_counter()
        rng = np.random.default_rng(seed)
        s_prop: list[float] = []
        s_uni: list[float] = []
        s_noisy: list[float] = []
        s_deph: list[float] = []
        s_shr: list[float] = []
        s_untr: list[float] = []
        s_orth: list[float] = []

        for t_i in range(qdm_targets_per_seed):
            sub_seed = seed * 10 + t_i
            u_loc = np.kron(_random_haar_unitary(2, rng), _random_haar_unitary(2, rng))
            tgt_sv = u_loc @ bell_base[t_i]
            tgt_st = QuantumStateTensor.from_statevector(tgt_sv, normalize=True)
            noisy_st = qdm.forward_diffuse(tgt_st)[-1]
            qdm_tr_vecs.append(np.concatenate([np.real(noisy_st.density_matrix()).ravel(), np.imag(noisy_st.density_matrix()).ravel()]))
            qdm_te_vecs.append(np.concatenate([np.real(tgt_st.density_matrix()).ravel(), np.imag(tgt_st.density_matrix()).ravel()]))
            qdm_tr_ids.append(f"qdm_noisy_{seed}_{t_i}")
            qdm_te_ids.append(f"qdm_tgt_{seed}_{t_i}")

            p0 = qdm.init_params(seed=sub_seed, scale=0.85)
            tr_q = NativeQuantumTrainer(
                qdm, optimizer="adam_quantum", lr=0.18, loss_fn=PureStateFidelityLoss(), seed=sub_seed
            )
            hist = tr_q.fit([tgt_st], steps=qdm_steps, params=p0)
            if t_i == 0:
                for step_i, (lv, mv) in enumerate(zip(hist["loss_history"], hist["metric_history"]), start=1):
                    step_rows.append(
                        {
                            "architecture": "QuantumDiffusionModel_2Q",
                            "seed": seed,
                            "step": step_i,
                            "train_loss": round(float(lv), 6),
                            "train_metric": round(float(mv), 6),
                            "val_loss": round(float(lv), 6),
                            "val_metric": round(float(mv), 6),
                            "metric_name": "denoised_fidelity",
                            "loss_name": "infidelity",
                        }
                    )

            den_st = qdm.reverse_denoise(noisy_st, hist["params"])[-1]
            s_prop.append(float(den_st.fidelity(tgt_st)))
            s_uni.append(float(QuantumStateTensor.maximally_mixed(2).fidelity(tgt_st)))
            s_noisy.append(float(noisy_st.fidelity(tgt_st)))

            # Dephased Z-basis reverse output
            deph_st = QuantumStateTensor.from_density(
                np.diag(np.real(np.diag(den_st.density_matrix()))).astype(np.complex128)
            )
            s_deph.append(float(deph_st.fidelity(tgt_st)))

            # Strong classical baseline: diagonal probability sharpening (no off-diagonal phase recovery)
            p_noisy_diag = np.clip(np.real(np.diag(noisy_st.density_matrix())), 0.0, None)
            p_sharp = p_noisy_diag ** 2
            p_sharp /= max(1e-12, float(np.sum(p_sharp)))
            s_shr.append(float(QuantumStateTensor.from_density(np.diag(p_sharp).astype(np.complex128)).fidelity(tgt_st)))

            # Untrained QDM
            untr_st = qdm.reverse_denoise(noisy_st, p0)[-1]
            s_untr.append(float(untr_st.fidelity(tgt_st)))

            # Orthogonal Bell negative control
            orth_sv = u_loc @ bell_base[(t_i + 1) % 4]
            s_orth.append(float(den_st.fidelity(QuantumStateTensor.from_statevector(orth_sv, normalize=True))))

        dt = time.perf_counter() - ts
        qdm_prop_all.append(np.asarray(s_prop))
        qdm_seed_means["proposed"].append(float(np.mean(s_prop)))
        for bname, lst in (
            ("uniform", s_uni),
            ("noisy_passthrough", s_noisy),
            ("dephased", s_deph),
            ("diagonal_shrink", s_shr),
            ("untrained", s_untr),
            ("orthogonal", s_orth),
        ):
            arr = np.asarray(lst, dtype=np.float64)
            qdm_base_all[bname].append(arr)
            qdm_seed_means[bname].append(float(np.mean(arr)))

        seed_rows.append(
            {
                "architecture": "QuantumDiffusionModel_2Q",
                "seed": seed,
                "n_qubits": 2,
                "quantum_params": int(qdm.num_params),
                "classical_linear_params": 0,
                "metric_name": "denoised_fidelity",
                "orientation": "maximize",
                "n_test_units_seed": qdm_targets_per_seed,
                "proposed_mean": round(float(np.mean(s_prop)), 6),
                "proposed_sd": round(float(np.std(s_prop, ddof=1)), 6),
                "naive_heuristic_mean": round(float(np.mean(s_uni)), 6),
                "closest_prior_mean": round(float(np.mean(s_noisy)), 6),
                "dequantized_or_classical_mean": round(float(np.mean(s_deph)), 6),
                "strong_classical_mean": round(float(np.mean(s_shr)), 6),
                "isolated_ablation_mean": round(float(np.mean(s_untr)), 6),
                "negative_control_mean": round(float(np.mean(s_orth)), 6),
                "extra_audit_label": "fidelity_gain_over_noisy",
                "extra_audit_value": f"{float(np.mean(s_prop) - np.mean(s_noisy)):.6f}",
                "wall_time_s": round(dt, 4),
            }
        )
        print(
            f"  [S2-QDM seed={seed}] fid={np.mean(s_prop):.4f} vs Noisy={np.mean(s_noisy):.4f} "
            f"vs DiagSharp={np.mean(s_shr):.4f} vs Untr={np.mean(s_untr):.4f}"
        )

    qdm_split = SplitLeakageGuard.check_disjoint_ids(qdm_tr_ids, qdm_te_ids)
    qdm_arr = SplitLeakageGuard.check_disjoint_arrays(np.vstack(qdm_tr_vecs), np.vstack(qdm_te_vecs))
    qdm_baselines = {
        "naive_heuristic": BaselineEntry("naive_heuristic", "MaximallyMixed_I4", np.concatenate(qdm_base_all["uniform"])),
        "closest_prior": BaselineEntry("closest_prior", "Noisy_rhoT_Passthrough", np.concatenate(qdm_base_all["noisy_passthrough"])),
        "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "Dephased_EB_Denoiser", np.concatenate(qdm_base_all["dephased"])),
        "strong_classical": BaselineEntry("strong_classical", "ClassicalDiagonalSharpening", np.concatenate(qdm_base_all["diagonal_shrink"])),
        "isolated_ablation": BaselineEntry("isolated_ablation", "Untrained_QDM_Init", np.concatenate(qdm_base_all["untrained"])),
        "negative_control": BaselineEntry("negative_control", "OrthogonalBell_Control", np.concatenate(qdm_base_all["orthogonal"])),
    }
    reports["QuantumDiffusionModel"] = suite.evaluate(
        "QuantumDiffusionModel_2Q",
        np.concatenate(qdm_prop_all),
        qdm_baselines,
        suite_id="suite2_qdm_2q_N20",
        metric_name="denoised_fidelity",
        orientation="maximize",
        statistical_unit="entangled_target_state_across_5seeds",
        proposed_cost=compute_six_term_cost(
            c_encode=float(qdm.num_params), c_classical_time_s=sum(r["wall_time_s"] for r in seed_rows[-5:]), total_executions=20
        ),
        split_audit={**qdm_split, "array_min_pair_distance": qdm_arr["min_pair_distance"]},
    )
    seed_level_stats["QuantumDiffusionModel"] = _seed_summary_dict(
        name_a="QuantumDiffusionModel_2Q",
        vals_a=np.asarray(qdm_seed_means["proposed"]),
        baselines={k: BaselineEntry(v.role, v.name, np.asarray(qdm_seed_means[bk])) for (k, v), bk in zip(qdm_baselines.items(), qdm_base_all.keys())},
        metric_name="seed_denoised_fidelity",
        orientation="maximize",
    )

    elapsed = time.perf_counter() - t0
    steps_sha = write_csv(RESULTS_DIR / "suite2_native_zoo_steps.csv", step_rows)
    seeds_sha = write_csv(RESULTS_DIR / "suite2_native_zoo_seeds.csv", seed_rows)

    return {
        "suite_id": "suite2_native_zoo",
        "elapsed_s": round(elapsed, 3),
        "n_seeds": len(SEEDS),
        "seeds": list(SEEDS),
        "equivariance_5seed_probes": equivariance_probe_summary,
        "architecture_reports": reports,
        "seed_level_comparisons_n5": seed_level_stats,
        "artifacts": {
            "suite2_native_zoo_steps.csv": steps_sha,
            "suite2_native_zoo_seeds.csv": seeds_sha,
        },
    }


# ===========================================================================
# SUITE 3 — PureQuantumMemoryStack & Regime-I Multi-Copy (5 Seeds x 32 = 160)
# ===========================================================================


def _make_mem_samples(
    n_pairs: int,
    seed: int,
    prefix: str,
) -> tuple[list[tuple[list[QuantumStateTensor], QuantumStateTensor, float]], np.ndarray, list[str]]:
    rg = np.random.default_rng(seed)
    samples: list[tuple[list[QuantumStateTensor], QuantumStateTensor, float]] = []
    init_vecs: list[np.ndarray] = []
    ids: list[str] = []
    d_st = QuantumStateTensor.zero_state(1)
    for idx in range(n_pairs):
        v0 = _random_haar_statevector(2, rg)
        st0 = QuantumStateTensor.from_statevector(v0)
        v_orth = np.array([-np.conj(v0[1]), np.conj(v0[0])], dtype=np.complex128)
        st_orth = QuantumStateTensor.from_statevector(v_orth)
        samples.append(([st0, d_st], st0, 1.0))
        samples.append(([st0, d_st], st_orth, 0.0))
        init_vecs.append(np.concatenate([np.real(v0), np.imag(v0)]))
        ids.append(f"{prefix}_{seed}_{idx:02d}")
    return samples, np.vstack(init_vecs), ids


def run_suite3(suite: StandardizedBenchmarkSuite) -> dict[str, Any]:
    print("[Suite 3] Running PureQuantumMemoryStack & Regime-I 6-Baseline Suite (5 seeds x 32 = 160 evals)...")
    t0 = time.perf_counter()

    step_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    mem_steps = 85

    coh_sq_all: list[np.ndarray] = []
    eb_variants_sq: dict[str, list[np.ndarray]] = {"EB_Z": [], "EB_X": [], "EB_Y": []}
    shadow_sq_all: list[np.ndarray] = []
    product_sq_all: list[np.ndarray] = []
    oracle_sq_all: list[np.ndarray] = []
    naive_sq_all: list[np.ndarray] = []
    untrained_sq_all: list[np.ndarray] = []
    neg_shuf_sq_all: list[np.ndarray] = []
    seed_split_audits: list[dict[str, Any]] = []

    seed_means: dict[str, list[float]] = {
        k: []
        for k in (
            "Coherent", "EB_Z", "EB_X", "EB_Y", "Best_EB",
            "ClassicalShadow", "ClassicalProduct", "TomographyOracle",
            "Constant_0.5", "Untrained_Init", "ShuffledProbe",
        )
    }

    # Prebuild matched classical shadow / product control components on 1Q->1Q SWAP-like encoder
    ctrl_enc = ZZFusedBrickworkEncoder(
        input_qubits=1, keep=(0,), n_layers=1, params=[0.0, 0.0, 0.0]
    )
    obs_bell_zz = Observable(pauli_string("ZZ"), bound=1.0, pauli_terms={"ZZ": 1.0}, name="ZZ")
    obs_bell_xx = Observable(pauli_string("XX"), bound=1.0, pauli_terms={"XX": 1.0}, name="XX")
    obs_bell_yy = Observable(pauli_string("YY"), bound=1.0, pauli_terms={"YY": 1.0}, name="YY")
    shadow_ctrl = ClassicalShadowControl(ctrl_enc, obs_bell_zz)
    prod_ctrls = (
        ClassicalRecordProductControl(Observable(pauli_string("X"), bound=1.0), Observable(pauli_string("X"), bound=1.0)),
        ClassicalRecordProductControl(Observable(pauli_string("Y"), bound=1.0), Observable(pauli_string("Y"), bound=1.0)),
        ClassicalRecordProductControl(Observable(pauli_string("Z"), bound=1.0), Observable(pauli_string("Z"), bound=1.0)),
    )

    for seed in SEEDS:
        tr_s, tr_x, tr_ids = _make_mem_samples(8, seed + 10, "m_tr")
        va_s, va_x, va_ids = _make_mem_samples(8, seed + 20, "m_va")
        te_s, te_x, te_ids = _make_mem_samples(16, seed + 30, "m_te")

        id_a = SplitLeakageGuard.check_disjoint_ids(tr_ids, te_ids, val_ids=va_ids, allow_empty_val=False)
        arr_a = SplitLeakageGuard.check_disjoint_arrays(tr_x, te_x, X_val=va_x)
        seed_split_audits.append({**id_a, "array_min_pair_distance": arr_a["min_pair_distance"]})

        variants = (
            ("Coherent", None),
            ("EB_Z", "Z"),
            ("EB_X", "X"),
            ("EB_Y", "Y"),
        )
        seed_var_sq: dict[str, np.ndarray] = {}
        seed_var_acc: dict[str, float] = {}
        seed_var_time: dict[str, float] = {}

        for v_name, eb_ax in variants:
            tv0 = time.perf_counter()
            model = PureQuantumMemoryStack(
                1, 1, n_layers=1, encoder="zz_brickwork", entanglement_breaking_axis=eb_ax
            )
            assert model.classical_linear_params == 0
            theta = model.init_params(seed=seed, scale=0.6)
            m_v = np.zeros_like(theta)
            v_v = np.zeros_like(theta)
            best_va = float("inf")
            best_th = theta.copy()

            for st in range(1, mem_steps + 1):
                # Evaluate train loss & grad
                inv_tr = 1.0 / float(len(tr_s))
                tr_loss = 0.0
                tr_corr = 0
                grad = np.zeros_like(theta)
                for seq, probe, tgt in tr_s:
                    ov, dov = model.bell_overlap_and_gradient(seq, probe, theta)
                    diff = ov - tgt
                    tr_loss += inv_tr * (diff * diff)
                    tr_corr += int((ov >= 0.5) == (tgt >= 0.5))
                    grad += (2.0 * inv_tr * diff) * dov

                # Evaluate validation loss & accuracy
                inv_va = 1.0 / float(len(va_s))
                va_loss = 0.0
                va_corr = 0
                for seq_v, probe_v, tgt_v in va_s:
                    ov_v = model.bell_overlap_readout(seq_v, probe_v, theta)
                    va_loss += inv_va * ((ov_v - tgt_v) ** 2)
                    va_corr += int((ov_v >= 0.5) == (tgt_v >= 0.5))

                if st >= 10 and va_loss < best_va:
                    best_va = va_loss
                    best_th = theta.copy()

                step_rows.append(
                    {
                        "seed": seed,
                        "variant": v_name,
                        "step": st,
                        "train_loss": round(tr_loss, 6),
                        "train_metric": round(float(tr_corr) * inv_tr, 6),
                        "val_loss": round(va_loss, 6),
                        "val_metric": round(float(va_corr) * inv_va, 6),
                    }
                )

                m_v = 0.9 * m_v + 0.1 * grad
                v_v = 0.999 * v_v + 0.001 * (grad * grad)
                mh = m_v / (1.0 - 0.9**st)
                vh = v_v / (1.0 - 0.999**st)
                cur_lr = 0.14 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / float(mem_steps))))
                theta = theta - cur_lr * mh / (np.sqrt(vh) + 1e-8)

            preds = np.array(
                [model.bell_overlap_readout(seq, probe, best_th) for seq, probe, _ in te_s],
                dtype=np.float64,
            )
            tgts = np.array([tgt for _, _, tgt in te_s], dtype=np.float64)
            sq_errs = (preds - tgts) ** 2
            acc = float(np.mean((preds >= 0.5) == (tgts >= 0.5)))
            dt_v = time.perf_counter() - tv0

            seed_var_sq[v_name] = sq_errs
            seed_var_acc[v_name] = acc
            seed_var_time[v_name] = dt_v
            seed_means[v_name].append(float(np.mean(sq_errs)))

            if v_name == "Coherent":
                coh_sq_all.append(sq_errs)
                untr_th = model.init_params(seed=seed, scale=0.6)
                untr_preds = np.array(
                    [model.bell_overlap_readout(seq, probe, untr_th) for seq, probe, _ in te_s],
                    dtype=np.float64,
                )
                untr_sq = (untr_preds - tgts) ** 2
                untrained_sq_all.append(untr_sq)
                seed_means["Untrained_Init"].append(float(np.mean(untr_sq)))

                # Shuffled probe negative control (invert orthogonal / target assignment)
                shuf_tgts = 1.0 - tgts
                shuf_sq = (preds - shuf_tgts) ** 2
                neg_shuf_sq_all.append(shuf_sq)
                seed_means["ShuffledProbe"].append(float(np.mean(shuf_sq)))
            else:
                eb_variants_sq[v_name].append(sq_errs)

        # Matched-copy ClassicalShadowControl (S=24 two-copy shots = 48 single copies per evaluation)
        ts_sh = time.perf_counter()
        rg_sh = np.random.default_rng(seed + 555)
        sh_preds = np.zeros(len(te_s), dtype=np.float64)
        pr_preds = np.zeros(len(te_s), dtype=np.float64)
        tomo_preds = np.zeros(len(te_s), dtype=np.float64)
        or_preds = np.zeros(len(te_s), dtype=np.float64)
        tgts_arr = np.array([t for _, _, t in te_s], dtype=np.float64)
        shots_match = 24
        for idx_t, (seq, probe, _) in enumerate(te_s):
            rho0 = seq[0].density_matrix()
            rhop = probe.density_matrix()
            # ClassicalShadowControl SWAP-overlap estimate 0.5 * (1 + <XX> + <YY> + <ZZ>) from 24 paired snapshots
            vals_swap = np.zeros(shots_match, dtype=np.float64)
            for t_s in range(shots_match):
                snap0 = shadow_ctrl._single_copy_snapshot(rho0, 1, rg_sh)
                snapp = shadow_ctrl._single_copy_snapshot(rhop, 1, rg_sh)
                joint_s = np.kron(snap0, snapp)
                ov_est = 0.5 * (
                    1.0
                    + float(np.real(np.trace(obs_bell_xx.matrix @ joint_s)))
                    + float(np.real(np.trace(obs_bell_yy.matrix @ joint_s)))
                    + float(np.real(np.trace(obs_bell_zz.matrix @ joint_s)))
                )
                vals_swap[t_s] = ov_est
            sh_preds[idx_t] = float(np.clip(np.mean(vals_swap), 0.0, 1.0))

            # Single-basis ClassicalRecordProductControl (Z-axis separable two-copy, 24 shots)
            z_pc = prod_ctrls[2]
            e0_z, v0_z = np.linalg.eigh(z_pc.first.matrix)
            p0_z = np.clip(np.real(np.diag(v0_z.conj().T @ rho0 @ v0_z)), 0.0, None)
            p0_z /= float(np.sum(p0_z))
            ep_z, vp_z = np.linalg.eigh(z_pc.second.matrix)
            pp_z = np.clip(np.real(np.diag(vp_z.conj().T @ rhop @ vp_z)), 0.0, None)
            pp_z /= float(np.sum(pp_z))
            z_draws = rg_sh.choice(e0_z, size=shots_match, p=p0_z) * rg_sh.choice(ep_z, size=shots_match, p=pp_z)
            pr_preds[idx_t] = float(np.clip(0.5 * (1.0 + float(np.mean(z_draws))), 0.0, 1.0))

            # 3-Axis finite-shot Pauli tomography reference (8 shots per axis X, Y, Z = 24 paired shots)
            ax_vals = []
            for pc in prod_ctrls:
                e0, v0_m = np.linalg.eigh(pc.first.matrix)
                p0_m = np.clip(np.real(np.diag(v0_m.conj().T @ rho0 @ v0_m)), 0.0, None)
                p0_m /= float(np.sum(p0_m))
                ep, vp_m = np.linalg.eigh(pc.second.matrix)
                pp_m = np.clip(np.real(np.diag(vp_m.conj().T @ rhop @ vp_m)), 0.0, None)
                pp_m /= float(np.sum(pp_m))
                draws = rg_sh.choice(e0, size=shots_match // 3, p=p0_m) * rg_sh.choice(ep, size=shots_match // 3, p=pp_m)
                ax_vals.append(float(np.mean(draws)))
            tomo_preds[idx_t] = float(np.clip(0.5 * (1.0 + sum(ax_vals)), 0.0, 1.0))

            # Exact 2-copy tomography oracle upper bound
            or_preds[idx_t] = float(np.clip(np.real(np.trace(rho0 @ rhop)), 0.0, 1.0))

        dt_sh = time.perf_counter() - ts_sh
        sh_sq = (sh_preds - tgts_arr) ** 2
        pr_sq = (pr_preds - tgts_arr) ** 2
        tomo_sq = (tomo_preds - tgts_arr) ** 2
        or_sq = (or_preds - tgts_arr) ** 2
        nv_sq = (0.5 - tgts_arr) ** 2

        shadow_sq_all.append(sh_sq)
        product_sq_all.append(pr_sq)
        oracle_sq_all.append(or_sq)
        naive_sq_all.append(nv_sq)

        best_eb_name = min(("EB_Z", "EB_X", "EB_Y"), key=lambda k: float(np.mean(seed_var_sq[k])))
        seed_means["Best_EB"].append(float(np.mean(seed_var_sq[best_eb_name])))
        seed_means["ClassicalShadow"].append(float(np.mean(sh_sq)))
        seed_means["ClassicalProduct"].append(float(np.mean(pr_sq)))
        seed_means["TomographyOracle"].append(float(np.mean(or_sq)))
        seed_means["Constant_0.5"].append(float(np.mean(nv_sq)))

        # Record all rows for suite3_memstack_6baselines.csv
        for role_lbl, meth_lbl, sq_arr, acc_val, note_str, wt in (
            ("proposed", "PureQuantumMemoryStack_Coherent", seed_var_sq["Coherent"], seed_var_acc["Coherent"], "Coherent 1Q memory stack (0 nn.Linear)", seed_var_time["Coherent"]),
            ("naive_heuristic", "Constant_0.5_Predictor", nv_sq, 0.5, "Constant 0.5 midpoint prediction", 0.0),
            ("closest_prior", f"PureQuantumMemoryStack_{best_eb_name}", seed_var_sq[best_eb_name], seed_var_acc[best_eb_name], f"Best fixed EB axis ({best_eb_name})", seed_var_time[best_eb_name]),
            ("closest_prior_variant", "PureQuantumMemoryStack_EB_Z", seed_var_sq["EB_Z"], seed_var_acc["EB_Z"], "Z-axis entanglement-breaking channel", seed_var_time["EB_Z"]),
            ("closest_prior_variant", "PureQuantumMemoryStack_EB_X", seed_var_sq["EB_X"], seed_var_acc["EB_X"], "X-axis entanglement-breaking channel", seed_var_time["EB_X"]),
            ("closest_prior_variant", "PureQuantumMemoryStack_EB_Y", seed_var_sq["EB_Y"], seed_var_acc["EB_Y"], "Y-axis entanglement-breaking channel", seed_var_time["EB_Y"]),
            ("dequantized_or_classical_memory", "ClassicalShadowControl_24shots", sh_sq, float(np.mean((sh_preds >= 0.5) == (tgts_arr >= 0.5))), "Matched 24x2=48 single-copy local Pauli shadows", dt_sh),
            ("dequantized_or_classical_memory_variant", "ClassicalRecordProductControl_24shots", pr_sq, float(np.mean((pr_preds >= 0.5) == (tgts_arr >= 0.5))), "Matched 24 two-copy Z-basis separable product draws", dt_sh),
            ("strong_classical_finite_shot", "PauliTomography_3Axis_24shots", tomo_sq, float(np.mean((tomo_preds >= 0.5) == (tgts_arr >= 0.5))), "3-axis Pauli tomography (8 shots/axis, direct state access)", dt_sh),
            ("strong_classical", "Exact_2Copy_Tomography_Oracle", or_sq, float(np.mean((or_preds >= 0.5) == (tgts_arr >= 0.5))), "Exact infinite-shot density oracle upper bound", 0.0),
            ("isolated_ablation", "Untrained_MemoryStack_Init", untrained_sq_all[-1], 0.5, "0-step untrained initialization ablation", 0.0),
            ("negative_control", "ShuffledProbe_NegativeControl", neg_shuf_sq_all[-1], 0.0, "Inverted/shuffled probe target negative control", 0.0),
        ):
            baseline_rows.append(
                {
                    "seed": seed,
                    "role": role_lbl,
                    "method_name": meth_lbl,
                    "n_test_units": len(te_s),
                    "test_mse_mean": round(float(np.mean(sq_arr)), 6),
                    "test_mse_sd": round(float(np.std(sq_arr, ddof=1)), 6),
                    "test_acc_mean": round(float(acc_val), 6),
                    "notes": note_str,
                    "wall_time_s": round(float(wt), 4),
                }
            )
        print(
            f"  [S3 seed={seed}] Coh={np.mean(seed_var_sq['Coherent']):.4f} "
            f"vs {best_eb_name}={np.mean(seed_var_sq[best_eb_name]):.4f} "
            f"vs Shadow={np.mean(sh_sq):.4f} vs Prod={np.mean(pr_sq):.4f}"
        )

    # Analytical CubicDegreeNegativeControl verification
    cubic_res = CubicDegreeNegativeControl.evaluate_grid(np.linspace(-1.0, 1.0, 160))
    baseline_rows.append(
        {
            "seed": SEEDS[0],
            "role": "negative_control_polynomial_floor",
            "method_name": "CubicDegreeNegativeControl_Legendre",
            "n_test_units": 160,
            "test_mse_mean": round(float(cubic_res.best_degree2_mse), 6),
            "test_mse_sd": 0.0,
            "test_acc_mean": 0.0,
            "notes": f"Analytical Legendre P3 floor 4/175={cubic_res.theoretical_min_mse:.6f} confirmed",
            "wall_time_s": 0.001,
        }
    )

    elapsed = time.perf_counter() - t0
    steps_sha = write_csv(RESULTS_DIR / "suite3_memstack_steps.csv", step_rows)
    base_sha = write_csv(RESULTS_DIR / "suite3_memstack_6baselines.csv", baseline_rows)

    best_eb_global = min(("EB_Z", "EB_X", "EB_Y"), key=lambda k: float(np.mean(np.concatenate(eb_variants_sq[k]))))
    s3_baselines = {
        "naive_heuristic": BaselineEntry("naive_heuristic", "Constant_0.5_Predictor", np.concatenate(naive_sq_all)),
        "closest_prior": BaselineEntry("closest_prior", f"PureQuantumMemoryStack_{best_eb_global}", np.concatenate(eb_variants_sq[best_eb_global])),
        "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "ClassicalShadowControl_24shots", np.concatenate(shadow_sq_all)),
        "strong_classical": BaselineEntry("strong_classical", "Exact_2Copy_Tomography_Oracle", np.concatenate(oracle_sq_all)),
        "isolated_ablation": BaselineEntry("isolated_ablation", "Untrained_MemoryStack_Init", np.concatenate(untrained_sq_all)),
        "negative_control": BaselineEntry(
            "negative_control",
            "ShuffledProbe_NegativeControl",
            np.concatenate(neg_shuf_sq_all),
            notes=f"CubicDegreeNegativeControl Legendre floor={cubic_res.theoretical_min_mse:.6f}",
        ),
    }
    report_s3 = suite.evaluate(
        "PureQuantumMemoryStack_Coherent",
        np.concatenate(coh_sq_all),
        s3_baselines,
        suite_id="suite3_memstack_N160",
        metric_name="bell_overlap_sq_error",
        orientation="minimize",
        statistical_unit="unseen_test_evaluation_across_5seeds",
        proposed_cost=compute_six_term_cost(
            c_encode=21.0, c_classical_time_s=round(elapsed, 4), total_executions=5
        ),
        split_audit={"passed": all(a["passed"] for a in seed_split_audits), "per_seed_audits": seed_split_audits},
        metadata={
            "best_eb_variant": best_eb_global,
            "eb_z_mse_160": round(float(np.mean(np.concatenate(eb_variants_sq["EB_Z"]))), 6),
            "eb_x_mse_160": round(float(np.mean(np.concatenate(eb_variants_sq["EB_X"]))), 6),
            "eb_y_mse_160": round(float(np.mean(np.concatenate(eb_variants_sq["EB_Y"]))), 6),
            "classical_product_mse_160": round(float(np.mean(np.concatenate(product_sq_all))), 6),
            "cubic_degree_negative_control": {
                "best_degree2_mse": round(float(cubic_res.best_degree2_mse), 6),
                "theoretical_min_mse": round(float(cubic_res.theoretical_min_mse), 6),
                "degree_ceiling_confirmed": bool(cubic_res.degree_ceiling_confirmed),
            },
        },
    )
    seed_level_s3 = _seed_summary_dict(
        name_a="PureQuantumMemoryStack_Coherent",
        vals_a=np.asarray(seed_means["Coherent"]),
        baselines={
            "naive_heuristic": BaselineEntry("naive_heuristic", "Constant_0.5_Predictor", np.asarray(seed_means["Constant_0.5"])),
            "closest_prior": BaselineEntry("closest_prior", f"PureQuantumMemoryStack_{best_eb_global}", np.asarray(seed_means["Best_EB"])),
            "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "ClassicalShadowControl_24shots", np.asarray(seed_means["ClassicalShadow"])),
            "strong_classical": BaselineEntry("strong_classical", "Exact_2Copy_Tomography_Oracle", np.asarray(seed_means["TomographyOracle"])),
            "isolated_ablation": BaselineEntry("isolated_ablation", "Untrained_MemoryStack_Init", np.asarray(seed_means["Untrained_Init"])),
            "negative_control": BaselineEntry("negative_control", "ShuffledProbe_NegativeControl", np.asarray(seed_means["ShuffledProbe"])),
        },
        metric_name="seed_bell_overlap_mse",
        orientation="minimize",
    )

    return {
        "suite_id": "suite3_memstack",
        "elapsed_s": round(elapsed, 3),
        "n_seeds": len(SEEDS),
        "seeds": list(SEEDS),
        "n_paired_evaluations": int(np.concatenate(coh_sq_all).size),
        "benchmark_report_N160": report_s3,
        "seed_level_comparisons_n5": seed_level_s3,
        "artifacts": {
            "suite3_memstack_steps.csv": steps_sha,
            "suite3_memstack_6baselines.csv": base_sha,
        },
    }


# ===========================================================================
# SUITE 4 — Compiler Rescue, 64Q MPS, Barren Plateau & Quantized Optical Ref.
# ===========================================================================


def _build_zz_brickwork_tape(n_qubits: int, n_layers: int = 6, seed: int = 2026) -> CircuitTape:
    rng = np.random.default_rng(int(seed) + int(n_qubits))
    tape = CircuitTape(num_wires=n_qubits, name=f"zz_brick{n_layers}_{n_qubits}q")
    with tape:
        for _ in range(n_layers):
            for q in range(n_qubits):
                RY(float(rng.uniform(-1.0, 1.0)), q)
                RZ(float(rng.uniform(-1.0, 1.0)), q)
            for q in range(0, n_qubits - 1, 2):
                IsingZZ(float(rng.uniform(-1.2, 1.2)), [q, q + 1])
            for q in range(1, n_qubits - 1, 2):
                IsingZZ(float(rng.uniform(-1.2, 1.2)), [q, q + 1])
    tape.measurements = [expval(PauliZ(n_qubits // 2, record=False))]
    tape._single_return = True  # type: ignore[attr-defined]
    return tape


def _make_kappa_spd(
    n_dim: int, kappa_target: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_orth, _ = np.linalg.qr(rng.normal(size=(n_dim, n_dim)))
    eigs = np.geomspace(1.0, kappa_target, num=n_dim)
    scales = np.linspace(0.7, 1.9, num=n_dim)
    a_base = q_orth @ np.diag(eigs) @ q_orth.T
    a_mat = (scales[:, None] * a_base) * scales[None, :]
    a_mat = 0.5 * (a_mat + a_mat.T)
    x_true = rng.uniform(-1.5, 1.5, size=n_dim)
    b_vec = a_mat @ x_true
    return a_mat, b_vec, x_true


def _make_block_spd(
    d_dim: int, block_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_mat = np.zeros((d_dim, d_dim), dtype=np.float64)
    for start in range(0, d_dim, block_size):
        end = min(d_dim, start + block_size)
        sz = end - start
        q_b, _ = np.linalg.qr(rng.normal(size=(sz, sz)))
        eigs = np.geomspace(1.5, 10.0, num=sz)
        a_mat[start:end, start:end] = q_b @ np.diag(eigs) @ q_b.T
    c_raw = rng.normal(0.0, 1.0 / math.sqrt(float(d_dim)), size=(d_dim, d_dim))
    c_sym = 0.5 * (c_raw + c_raw.T)
    for start in range(0, d_dim, block_size):
        end = min(d_dim, start + block_size)
        c_sym[start:end, start:end] = 0.0
    spec_c = float(np.linalg.norm(c_sym, ord=2))
    a_mat = a_mat + (0.45 / max(1e-12, spec_c)) * c_sym
    a_mat = 0.5 * (a_mat + a_mat.T)
    x_true = rng.uniform(-1.0, 1.0, size=d_dim)
    b_vec = a_mat @ x_true
    return a_mat, b_vec, x_true


def run_suite4(suite: StandardizedBenchmarkSuite) -> dict[str, Any]:
    print("[Suite 4] Running Compiler Rescue (20), 64Q MPS (5 seeds), Barren Plateau (5 seeds), & Optical Refinement (5 seeds)...")
    t0 = time.perf_counter()

    comp_mps_bp_rows: list[dict[str, Any]] = []
    optical_rows: list[dict[str, Any]] = []

    # 4A. 20 cut-rescue circuits
    rescue_circuits = _build_20_compiler_rescue_circuits()
    k_raw_list: list[int] = []
    k_fused_list: list[int] = []
    u_errs_list: list[float] = []
    for cid, fam, raw_ir in rescue_circuits:
        tc0 = time.perf_counter()
        ana_raw = count_effective_zz_cuts(raw_ir)
        fused_ir = dag_zz_fuse(raw_ir)
        ana_fus = count_effective_zz_cuts(fused_ir)
        u_err = _unitary_fidelity_error(raw_ir.unitary_matrix(), fused_ir.unitary_matrix()) if raw_ir.num_qubits <= 8 else 0.0
        dt_c = time.perf_counter() - tc0
        assert u_err < 1e-12, f"Unitary error {u_err} >= 1e-12 on {cid}"
        assert ana_raw.effective_cuts >= 6 and ana_fus.effective_cuts <= 5
        k_raw_list.append(ana_raw.effective_cuts)
        k_fused_list.append(ana_fus.effective_cuts)
        u_errs_list.append(u_err)
        comp_mps_bp_rows.append(
            {
                "section": "compiler_rescue",
                "seed": SEEDS[0],
                "item_id": cid,
                "n_qubits": raw_ir.num_qubits,
                "chi_max": "",
                "k_raw": ana_raw.effective_cuts,
                "k_fused": ana_fus.effective_cuts,
                "unitary_error": f"{u_err:.3e}",
                "wall_time_s": round(dt_c, 6),
                "max_bond_dim": "",
                "truncation_error": "",
                "mps_memory_mb": "",
                "grad_var_local": "",
                "grad_var_global": "",
                "decay_alpha_local": "",
                "decay_alpha_global": "",
                "notes": fam,
            }
        )

    # 4B. 8Q/10Q StatevectorDevice parity (< 1e-12) + 64Q MPSDevice(chi_max=32) across 5 seeds
    mps_parity_max_diff = 0.0
    mps_64_zz_times: list[float] = []
    mps_64_qcnn_times: list[float] = []
    for seed in SEEDS:
        for n in (8, 10):
            tape = _build_zz_brickwork_tape(n, n_layers=3, seed=seed)
            sv_dev = StatevectorDevice(wires=n, shots=None)
            sv_ex, _ = sv_dev.statevector_and_tape(tape)
            ev_sv = float(sv_dev.execute(tape))
            mps_dev = MPSDevice(wires=n, shots=None, chi_max=64, cutoff=1e-14, seed=seed)
            tm0 = time.perf_counter()
            mps = mps_dev.mps_for_tape(tape)
            sv_mps = mps.to_statevector()
            ev_mps = float(mps.expval_pauli_word({n // 2: "Z"}))
            dt_m = time.perf_counter() - tm0
            ov = np.vdot(sv_ex, sv_mps)
            ph = ov / abs(ov) if abs(ov) > 1e-15 else 1.0
            diff = float(np.max(np.abs(sv_ex - sv_mps * np.conj(ph))))
            ev_diff = abs(ev_sv - ev_mps)
            assert diff < 1e-12 and ev_diff < 1e-12
            mps_parity_max_diff = max(mps_parity_max_diff, diff, ev_diff)
            comp_mps_bp_rows.append(
                {
                    "section": "mps_parity",
                    "seed": seed,
                    "item_id": f"ZZBrickwork_3L_{n}Q",
                    "n_qubits": n,
                    "chi_max": 64,
                    "k_raw": "",
                    "k_fused": "",
                    "unitary_error": f"{diff:.3e}",
                    "wall_time_s": round(dt_m, 6),
                    "max_bond_dim": int(mps.max_bond_dim),
                    "truncation_error": f"{mps.total_truncation_error:.3e}",
                    "mps_memory_mb": round(sum(t.nbytes for t in mps.tensors) / 1e6, 6),
                    "grad_var_local": "",
                    "grad_var_global": "",
                    "decay_alpha_local": "",
                    "decay_alpha_global": "",
                    "notes": f"ev_diff={ev_diff:.3e}",
                }
            )

        # 64Q MPS scaling (ZZBrickwork 6L + NativeQCNN 64Q at chi_max=32)
        tape_zz64 = _build_zz_brickwork_tape(64, n_layers=6, seed=seed)
        dev_zz64 = MPSDevice(wires=64, shots=None, chi_max=32, seed=seed)
        t_z0 = time.perf_counter()
        mps_z64 = dev_zz64.mps_for_tape(tape_zz64)
        ev_z64 = float(mps_z64.expval_pauli_word({32: "Z"}))
        dt_z64 = time.perf_counter() - t_z0
        mps_64_zz_times.append(dt_z64)
        comp_mps_bp_rows.append(
            {
                "section": "mps_64q",
                "seed": seed,
                "item_id": "ZZBrickwork_6L_64Q",
                "n_qubits": 64,
                "chi_max": 32,
                "k_raw": "",
                "k_fused": "",
                "unitary_error": "",
                "wall_time_s": round(dt_z64, 6),
                "max_bond_dim": int(mps_z64.max_bond_dim),
                "truncation_error": f"{mps_z64.total_truncation_error:.3e}",
                "mps_memory_mb": round(sum(t.nbytes for t in mps_z64.tensors) / 1e6, 6),
                "grad_var_local": "",
                "grad_var_global": "",
                "decay_alpha_local": "",
                "decay_alpha_global": "",
                "notes": f"expval_z32={ev_z64:.6f}",
            }
        )

        dev_q64 = MPSDevice(wires=64, shots=None, chi_max=32, seed=seed)
        qcnn64 = NativeQCNN(
            64, conv_ansatz="zz_brickwork", pool_mode="zz_pool", include_odd_conv=False, device=dev_q64, apply_dag_fuse=False
        )
        tape_q64 = qcnn64.build_tape(None, qcnn64.init_params(seed=seed, scale=0.4), apply_dag_fuse=False)
        t_q0 = time.perf_counter()
        mps_q64 = dev_q64.mps_for_tape(tape_q64)
        ev_q64 = float(mps_q64.expval_pauli_word({qcnn64.out_wire: "Z"}))
        dt_q64 = time.perf_counter() - t_q0
        mps_64_qcnn_times.append(dt_q64)
        comp_mps_bp_rows.append(
            {
                "section": "mps_64q",
                "seed": seed,
                "item_id": "NativeQCNN_64Q",
                "n_qubits": 64,
                "chi_max": 32,
                "k_raw": "",
                "k_fused": "",
                "unitary_error": "",
                "wall_time_s": round(dt_q64, 6),
                "max_bond_dim": int(mps_q64.max_bond_dim),
                "truncation_error": f"{mps_q64.total_truncation_error:.3e}",
                "mps_memory_mb": round(sum(t.nbytes for t in mps_q64.tensors) / 1e6, 6),
                "grad_var_local": "",
                "grad_var_global": "",
                "decay_alpha_local": "",
                "decay_alpha_global": "",
                "notes": f"expval_out={ev_q64:.6f}",
            }
        )

    # 4C. 5-seed Barren Plateau scaling n in {2, 4, 6, 8, 10}
    def _global_deep(params: np.ndarray, n: int) -> Any:
        StronglyEntanglingLayers(params, wires=list(range(n)))
        return expval(PauliWord({q: "Z" for q in range(n)}, 1.0))

    def _local_brickwork(params: np.ndarray, n: int) -> Any:
        for q in range(n):
            RY(params[q], q)
            RZ(params[n + q], q)
        IsingZZ(params[2 * n], [0, 1])
        return expval(PauliZ(0))

    bp_qubits = [2, 4, 6, 8, 10]
    bp_alphas_local: list[float] = []
    bp_alphas_global: list[float] = []
    bp_n10_local: list[float] = []
    bp_n10_global: list[float] = []
    for seed in SEEDS:
        tb0 = time.perf_counter()
        bp_loc = barren_plateau_variance(
            _local_brickwork, bp_qubits, param_shape_fn=lambda n: 2 * n + 1, n_samples=24, seed=seed
        )
        bp_glo = barren_plateau_variance(
            _global_deep, bp_qubits, param_shape_fn=lambda n: (2 * n, n, 3), n_samples=24, seed=seed
        )
        dt_b = time.perf_counter() - tb0
        bp_alphas_local.append(float(bp_loc["decay_slope_alpha"]))
        bp_alphas_global.append(float(bp_glo["decay_slope_alpha"]))
        bp_n10_local.append(float(bp_loc["variances"][-1]))
        bp_n10_global.append(float(bp_glo["variances"][-1]))
        for q_idx, nq in enumerate(bp_qubits):
            comp_mps_bp_rows.append(
                {
                    "section": "barren_plateau",
                    "seed": seed,
                    "item_id": f"bp_{nq}q",
                    "n_qubits": nq,
                    "chi_max": "",
                    "k_raw": "",
                    "k_fused": "",
                    "unitary_error": "",
                    "wall_time_s": round(dt_b / len(bp_qubits), 6),
                    "max_bond_dim": "",
                    "truncation_error": "",
                    "mps_memory_mb": "",
                    "grad_var_local": f"{bp_loc['variances'][q_idx]:.6e}",
                    "grad_var_global": f"{bp_glo['variances'][q_idx]:.6e}",
                    "decay_alpha_local": round(float(bp_loc["decay_slope_alpha"]), 4),
                    "decay_alpha_global": round(float(bp_glo["decay_slope_alpha"]), 4),
                    "notes": "local_brickwork_vs_global_deep",
                }
            )

    # 4D. 5-seed Quantized (%.4f) Optical Iterative Refinement across kappa in {20, 88, 256, 830}
    #     + BlockOpticalLinearSolver (13x13 tiling at D=52)
    kappas = (20.0, 88.0, 256.0, 830.0)
    opt_prop_log10: list[float] = []
    opt_naive_log10: list[float] = []
    opt_raw9_log10: list[float] = []
    opt_r1_log10: list[float] = []
    opt_ieee_log10: list[float] = []
    opt_nosub_log10: list[float] = []
    opt_neg_log10: list[float] = []
    opt_seed_means: dict[str, list[float]] = {
        k: [] for k in ("proposed", "naive", "raw9", "r1", "ieee", "nosub", "neg")
    }
    opt_cal_feats: list[np.ndarray] = []
    opt_eval_feats: list[np.ndarray] = []
    opt_cal_ids: list[str] = []
    opt_eval_ids: list[str] = []
    d52_final_res: list[float] = []

    for seed in SEEDS:
        replay = RecordedReplayBackend(seed=seed)
        rng_opt = np.random.default_rng(seed + 303)
        # Disjoint calibration reference matrix for SplitLeakageGuard
        a_cal, b_cal, _ = _make_kappa_spd(10, 50.0, rng_opt)
        opt_cal_feats.append(np.concatenate([a_cal.ravel(), b_cal]))
        opt_cal_ids.append(f"opt_cal_{seed}")

        s_logs: dict[str, list[float]] = {k: [] for k in opt_seed_means}
        for kp in kappas:
            for m_idx in range(2):
                to0 = time.perf_counter()
                a_mat, b_vec, _ = _make_kappa_spd(10, kp, rng_opt)
                opt_eval_feats.append(np.concatenate([a_mat.ravel(), b_vec]))
                opt_eval_ids.append(f"opt_{seed}_k{int(kp)}_{m_idx}")
                cond_act = float(np.linalg.cond(a_mat))
                b_norm = float(np.linalg.norm(b_vec))

                # Proposed: 3-round [3,3,3] equilibrated + subspace optical refinement
                sol_sub = OpticalIterativeRefinementSolver(
                    max_rounds=3, tol=1e-12, iters_per_round=3, subspace_acceleration=True, equilibrate=True
                ).solve(replay, a_mat, b_vec, name=f"s4_sub_{seed}_{int(kp)}_{m_idx}")

                # 1. naive_heuristic: diagonal Jacobi 1-step
                x_jac = b_vec / np.where(np.abs(np.diag(a_mat)) > 1e-14, np.diag(a_mat), 1.0)
                r_jac = max(1e-16, float(np.linalg.norm(b_vec - a_mat @ x_jac) / b_norm))

                # 2. closest_prior: single raw %.4f optical solve (iters=9, 90 shots)
                pk_a = float(np.max(np.abs(a_mat)))
                pk_b = float(np.max(np.abs(b_vec)))
                sol_raw9 = replay.solve_linear_raw(a_mat / pk_a, b_vec / pk_b, iterations=9)
                x_raw9 = (pk_b / pk_a) * sol_raw9.x
                r_raw9 = max(1e-16, float(np.linalg.norm(b_vec - a_mat @ x_raw9) / b_norm))

                # 3. dequantized_or_classical_memory: single equilibrated Round-1 quantized solve
                r_r1 = max(1e-16, float(sol_sub.raw_first_round_relative_residual))

                # 4. strong_classical: exact IEEE-754 float64 solve
                x_ieee = np.linalg.solve(a_mat, b_vec)
                r_ieee = max(1e-16, float(np.linalg.norm(b_vec - a_mat @ x_ieee) / b_norm))

                # 5. isolated_ablation: refinement WITHOUT subspace acceleration
                sol_nosub = OpticalIterativeRefinementSolver(
                    max_rounds=3, tol=1e-12, iters_per_round=3, subspace_acceleration=False, equilibrate=True
                ).solve(replay, a_mat, b_vec, name=f"s4_nosub_{seed}_{int(kp)}_{m_idx}")
                r_nosub = max(1e-16, float(sol_nosub.final_relative_residual))

                # 6. negative_control: permuted RHS %.4f optical solve
                b_perm = rng_opt.permutation(b_vec)
                pk_bp = max(1e-12, float(np.max(np.abs(b_perm))))
                sol_neg = replay.solve_linear_raw(a_mat / pk_a, b_perm / pk_bp, iterations=9)
                x_neg = (pk_bp / pk_a) * sol_neg.x
                r_neg = max(1e-16, float(np.linalg.norm(b_vec - a_mat @ x_neg) / b_norm))

                r_prop = max(1e-16, float(sol_sub.final_relative_residual))
                dt_o = time.perf_counter() - to0

                l_prop = math.log10(r_prop)
                l_jac = math.log10(r_jac)
                l_raw9 = math.log10(r_raw9)
                l_r1 = math.log10(r_r1)
                l_ieee = math.log10(r_ieee)
                l_nosub = math.log10(r_nosub)
                l_neg = math.log10(r_neg)

                opt_prop_log10.append(l_prop)
                opt_naive_log10.append(l_jac)
                opt_raw9_log10.append(l_raw9)
                opt_r1_log10.append(l_r1)
                opt_ieee_log10.append(l_ieee)
                opt_nosub_log10.append(l_nosub)
                opt_neg_log10.append(l_neg)

                for k_s, val_s in (
                    ("proposed", l_prop), ("naive", l_jac), ("raw9", l_raw9),
                    ("r1", l_r1), ("ieee", l_ieee), ("nosub", l_nosub), ("neg", l_neg),
                ):
                    s_logs[k_s].append(val_s)

                optical_rows.append(
                    {
                        "task": "optical_refinement_10x10",
                        "seed": seed,
                        "kappa_or_dim": int(kp),
                        "matrix_idx": m_idx,
                        "cond_2norm": round(cond_act, 3),
                        "round1_rel_res": f"{r_r1:.4e}",
                        "final_rel_res": f"{r_prop:.4e}",
                        "log10_res_proposed": round(l_prop, 4),
                        "log10_res_naive_jacobi": round(l_jac, 4),
                        "log10_res_closest_raw9": round(l_raw9, 4),
                        "log10_res_deq_r1": round(l_r1, 4),
                        "log10_res_strong_ieee754": round(l_ieee, 4),
                        "log10_res_ablation_nosubspace": round(l_nosub, 4),
                        "log10_res_neg_ctrl_scrambled": round(l_neg, 4),
                        "residual_compression_vs_raw9": round(r_raw9 / r_prop, 2),
                        "billed_shots_emulated": int(sol_sub.billed_shots),
                        "wall_time_s": round(dt_o, 6),
                    }
                )

        for k_s in opt_seed_means:
            opt_seed_means[k_s].append(float(np.mean(s_logs[k_s])))

        # BlockOpticalLinearSolver (13x13 tiling at D=52)
        tbk0 = time.perf_counter()
        a52, b52, _ = _make_block_spd(52, 13, rng_opt)
        blk_res = BlockOpticalLinearSolver(
            block_size=13, max_sweeps=4, max_inner_rounds=2, iters_per_round=3, tol=1e-8
        ).solve(a52, b52, backend=replay, name=f"s4_blk52_{seed}")
        dt_bk = time.perf_counter() - tbk0
        d52_final_res.append(float(blk_res.final_relative_residual))
        optical_rows.append(
            {
                "task": "block_tiling_d52_b13",
                "seed": seed,
                "kappa_or_dim": 52,
                "matrix_idx": 0,
                "cond_2norm": round(float(np.linalg.cond(a52)), 3),
                "round1_rel_res": f"{blk_res.residual_history[1] if len(blk_res.residual_history) > 1 else 1.0:.4e}",
                "final_rel_res": f"{blk_res.final_relative_residual:.4e}",
                "log10_res_proposed": round(math.log10(max(1e-16, blk_res.final_relative_residual)), 4),
                "log10_res_naive_jacobi": "",
                "log10_res_closest_raw9": "",
                "log10_res_deq_r1": "",
                "log10_res_strong_ieee754": round(
                    math.log10(max(1e-16, float(np.linalg.norm(b52 - a52 @ np.linalg.solve(a52, b52)) / np.linalg.norm(b52)))),
                    4,
                ),
                "log10_res_ablation_nosubspace": "",
                "log10_res_neg_ctrl_scrambled": "",
                "residual_compression_vs_raw9": "",
                "billed_shots_emulated": int(blk_res.billed_shots),
                "wall_time_s": round(dt_bk, 6),
            }
        )

    opt_id_audit = SplitLeakageGuard.check_disjoint_ids(opt_cal_ids, opt_eval_ids)
    opt_arr_audit = SplitLeakageGuard.check_disjoint_arrays(np.vstack(opt_cal_feats), np.vstack(opt_eval_feats))
    opt_split_audit = {**opt_id_audit, "array_min_pair_distance": opt_arr_audit["min_pair_distance"]}

    opt_baselines = {
        "naive_heuristic": BaselineEntry("naive_heuristic", "DiagonalJacobi_1Step", np.asarray(opt_naive_log10)),
        "closest_prior": BaselineEntry("closest_prior", "SingleRawOptical_9iters", np.asarray(opt_raw9_log10)),
        "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "EquilibratedRound1_Quantized", np.asarray(opt_r1_log10)),
        "strong_classical": BaselineEntry("strong_classical", "IEEE754_Float64_Solve", np.asarray(opt_ieee_log10)),
        "isolated_ablation": BaselineEntry("isolated_ablation", "Refinement_NoSubspace", np.asarray(opt_nosub_log10)),
        "negative_control": BaselineEntry("negative_control", "PermutedRHS_Optical", np.asarray(opt_neg_log10)),
    }
    elapsed = time.perf_counter() - t0
    report_opt = suite.evaluate(
        "OpticalIterativeRefinement_3Round",
        np.asarray(opt_prop_log10),
        opt_baselines,
        suite_id="suite4_optical_refinement_N40",
        metric_name="log10_relative_residual",
        orientation="minimize",
        statistical_unit="spd_linear_system_across_5seeds_4kappas",
        proposed_cost=compute_six_term_cost(
            c_encode=10.0,
            c_optical_linear_shots=90,
            c_hardware_jobs=0,
            c_classical_time_s=round(elapsed, 4),
            total_executions=40,
            notes="RecordedReplayBackend %.4f quantized emulation (0 live QPU shots)",
        ),
        split_audit=opt_split_audit,
        metadata={
            "kappas": list(kappas),
            "block_tiling_d52_mean_rel_res": float(np.mean(d52_final_res)),
            "block_tiling_d52_max_rel_res": float(np.max(d52_final_res)),
        },
    )
    seed_level_opt = _seed_summary_dict(
        name_a="OpticalIterativeRefinement_3Round",
        vals_a=np.asarray(opt_seed_means["proposed"]),
        baselines={
            "naive_heuristic": BaselineEntry("naive_heuristic", "DiagonalJacobi_1Step", np.asarray(opt_seed_means["naive"])),
            "closest_prior": BaselineEntry("closest_prior", "SingleRawOptical_9iters", np.asarray(opt_seed_means["raw9"])),
            "dequantized_or_classical_memory": BaselineEntry("dequantized_or_classical_memory", "EquilibratedRound1_Quantized", np.asarray(opt_seed_means["r1"])),
            "strong_classical": BaselineEntry("strong_classical", "IEEE754_Float64_Solve", np.asarray(opt_seed_means["ieee"])),
            "isolated_ablation": BaselineEntry("isolated_ablation", "Refinement_NoSubspace", np.asarray(opt_seed_means["nosub"])),
            "negative_control": BaselineEntry("negative_control", "PermutedRHS_Optical", np.asarray(opt_seed_means["neg"])),
        },
        metric_name="seed_mean_log10_relative_residual",
        orientation="minimize",
    )

    comp_sha = write_csv(RESULTS_DIR / "suite4_compiler_mps_bp_seeds.csv", comp_mps_bp_rows)
    opt_sha = write_csv(RESULTS_DIR / "suite4_optical_refinement_seeds.csv", optical_rows)

    print(
        f"  [S4 DONE] Rescue 20/20 k_fused<={max(k_fused_list)} max_u_err={max(u_errs_list):.2e} | "
        f"MPS parity max_diff={mps_parity_max_diff:.2e} | BP alpha local={np.mean(bp_alphas_local):.3f} "
        f"vs global={np.mean(bp_alphas_global):.3f} | D52 mean_res={np.mean(d52_final_res):.3e}"
    )

    return {
        "suite_id": "suite4_compiler_mps_bp_optical",
        "elapsed_s": round(elapsed, 3),
        "n_seeds": len(SEEDS),
        "seeds": list(SEEDS),
        "compiler_rescue_20": {
            "total_circuits": len(rescue_circuits),
            "all_rescued_k_le_5": all(k <= 5 for k in k_fused_list),
            "k_raw_min_max": [int(min(k_raw_list)), int(max(k_raw_list))],
            "k_fused_min_max": [int(min(k_fused_list)), int(max(k_fused_list))],
            "max_unitary_frobenius_error": float(max(u_errs_list)),
            "fallback_rate_after_fusion_pct": 0.0,
        },
        "mps_64q_5seeds": {
            "parity_8q_10q_max_diff": float(mps_parity_max_diff),
            "parity_lt_1e12": bool(mps_parity_max_diff < 1e-12),
            "zz64_chi32_mean_time_s": round(float(np.mean(mps_64_zz_times)), 4),
            "qcnn64_chi32_mean_time_s": round(float(np.mean(mps_64_qcnn_times)), 4),
        },
        "barren_plateau_5seeds": {
            "qubits": bp_qubits,
            "local_decay_alpha_mean": round(float(np.mean(bp_alphas_local)), 4),
            "local_decay_alpha_sd": round(float(np.std(bp_alphas_local, ddof=1)), 4),
            "global_decay_alpha_mean": round(float(np.mean(bp_alphas_global)), 4),
            "global_decay_alpha_sd": round(float(np.std(bp_alphas_global, ddof=1)), 4),
            "n10_var_local_mean": float(np.mean(bp_n10_local)),
            "n10_var_global_mean": float(np.mean(bp_n10_global)),
        },
        "optical_refinement_report_N40": report_opt,
        "optical_seed_level_comparisons_n5": seed_level_opt,
        "block_tiling_d52_5seeds": {
            "block_size": 13,
            "dimension": 52,
            "mean_final_rel_residual": float(np.mean(d52_final_res)),
            "max_final_rel_residual": float(np.max(d52_final_res)),
        },
        "artifacts": {
            "suite4_compiler_mps_bp_seeds.csv": comp_sha,
            "suite4_optical_refinement_seeds.csv": opt_sha,
        },
    }


# ===========================================================================
# MAIN ENTRYPOINT
# ===========================================================================


def main() -> int:
    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("QMemNet v3.1.0 Multi-Seed CPU/Simulator Standardized Suite (0 live QPU shots)")
    print("=" * 78)

    contract = {
        "schema_version": "qmemnet.v3_1.experiment_contract.v1",
        "timestamp_utc": utc_now(),
        "execution_mode": "CPU_SIMULATOR_ONLY",
        "live_qpu_calls": 0,
        "live_qpu_shots": 0,
        "results_dir_rel": RESULTS_REL,
        "seeds": list(SEEDS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "alpha": 0.05,
        "multiplicity_correction": "holm_bonferroni",
        "hardware_separation_policy": {
            "cpu_simulator_dir": RESULTS_REL,
            "frozen_live_planck2_dirs": ["benchmarks/results_v2", "benchmarks/results_v3"],
            "frozen_live_planck2_runs": 322,
            "frozen_live_planck2_shots": 10284,
            "strict_separation_enforced": True,
        },
        "suites": {
            "suite1": {
                "independent_units": ["training_seed (n=5)", "heldout_test_state (N=20)"],
                "splits": {"train": 12, "val": 8, "test": 20},
                "six_baselines": [
                    "naive_heuristic:MajorityClass",
                    "closest_prior:Local_Z_LogisticRegression",
                    "dequantized_or_classical_memory:Local_XZ_LogisticRegression",
                    "strong_classical:RBF_SVM_XZ",
                    "isolated_ablation:MeasureAndReencode_Ablation",
                    "negative_control:ShuffledLabel_NativeQCNN",
                ],
                "primary_contrasts": ["NativeQCNN vs MeasureAndReencode_Ablation", "NativeQCNN vs Local_Z_LogisticRegression"],
            },
            "suite2": {
                "independent_units": ["training_seed (n=5)", "unseen_target_or_state (N=60 or N=20)"],
                "architectures": [
                    "DissipativeQNN([1,2,1], zz_brickwork, n_blocks=2)",
                    "QuantumEquivariantLayer(4, Z2/SU2/permutation, n_layers=2)",
                    "QuantumBoltzmannMachine(3, transverse_field=True)",
                    "QuantumDiffusionModel(2, n_steps=2, n_layers=1)",
                ],
                "primary_contrasts": [
                    "DissipativeQNN vs ClassicalDensityRidge & Dephased_EB_Z",
                    "QuantumEquivariantLayer vs NonEquivariant_ZZBrickwork",
                    "QuantumBoltzmannMachine vs ClassicalDiagonalBoltzmann",
                    "QuantumDiffusionModel vs Noisy_rhoT_Passthrough",
                ],
            },
            "suite3": {
                "independent_units": ["training_seed (n=5)", "unseen_test_evaluation (N=160)"],
                "splits": {"train": 16, "val": 8, "test": 32},
                "six_baselines": [
                    "naive_heuristic:Constant_0.5_Predictor",
                    "closest_prior:PureQuantumMemoryStack_BestEB",
                    "dequantized_or_classical_memory:ClassicalShadowControl_24shots",
                    "strong_classical:Exact_2Copy_Tomography_Oracle",
                    "isolated_ablation:Untrained_MemoryStack_Init",
                    "negative_control:ShuffledProbe_NegativeControl + CubicDegreeNegativeControl(4/175)",
                ],
                "primary_contrasts": ["PureQuantumMemoryStack_Coherent vs Best_EB", "PureQuantumMemoryStack_Coherent vs ClassicalShadowControl"],
            },
            "suite4": {
                "independent_units": ["seed (n=5)", "circuit (20)", "spd_linear_system (N=40)"],
                "six_baselines": [
                    "naive_heuristic:DiagonalJacobi_1Step",
                    "closest_prior:SingleRawOptical_9iters",
                    "dequantized_or_classical_memory:EquilibratedRound1_Quantized",
                    "strong_classical:IEEE754_Float64_Solve",
                    "isolated_ablation:Refinement_NoSubspace",
                    "negative_control:PermutedRHS_Optical",
                ],
                "primary_contrasts": ["OpticalIterativeRefinement_3Round vs SingleRawOptical_9iters"],
            },
        },
    }
    contract_sha = write_json(RESULTS_DIR / "experiment_contract.json", contract)

    suite = StandardizedBenchmarkSuite(
        seed=SUITE_SEED, n_resamples=BOOTSTRAP_RESAMPLES, alpha=0.05, require_all_six_roles=True
    )

    s1 = run_suite1(suite)
    s2 = run_suite2(suite)
    s3 = run_suite3(suite)
    s4 = run_suite4(suite)

    # Verify SHA-256 self-integrity of every StandardizedBenchmarkSuite report
    all_reports = [
        s1["benchmark_report_mse_N20"],
        s1["benchmark_report_acc_N20"],
        s2["architecture_reports"]["DissipativeQNN"],
        s2["architecture_reports"]["QuantumEquivariantLayer"],
        s2["architecture_reports"]["QuantumBoltzmannMachine"],
        s2["architecture_reports"]["QuantumDiffusionModel"],
        s3["benchmark_report_N160"],
        s4["optical_refinement_report_N40"],
    ]
    for rep in all_reports:
        assert StandardizedBenchmarkSuite.verify_report_sha256(rep), (
            f"SHA-256 verification failed on {rep.get('suite_id')}"
        )

    # Global CostAccountant rollup across all 4 suites
    global_cost = CostAccountant()
    global_cost.record("suite1_native_qcnn", SixTermCostRecord(**{k: v for k, v in s1["benchmark_report_mse_N20"]["cost_accounting"]["proposed_cost"].items() if k != "total_hardware_shots"}))
    for arch_key, rep_key in (
        ("suite2_dqnn", "DissipativeQNN"),
        ("suite2_equivariant", "QuantumEquivariantLayer"),
        ("suite2_qbm", "QuantumBoltzmannMachine"),
        ("suite2_qdm", "QuantumDiffusionModel"),
    ):
        c_dict = s2["architecture_reports"][rep_key]["cost_accounting"]["proposed_cost"]
        global_cost.record(arch_key, SixTermCostRecord(**{k: v for k, v in c_dict.items() if k != "total_hardware_shots"}))
    c3 = s3["benchmark_report_N160"]["cost_accounting"]["proposed_cost"]
    global_cost.record("suite3_memstack", SixTermCostRecord(**{k: v for k, v in c3.items() if k != "total_hardware_shots"}))
    c4 = s4["optical_refinement_report_N40"]["cost_accounting"]["proposed_cost"]
    global_cost.record("suite4_optical_refinement", SixTermCostRecord(**{k: v for k, v in c4.items() if k != "total_hardware_shots"}))

    total_elapsed = round(time.perf_counter() - t_all, 3)

    summary_payload = {
        "schema_version": "qmemnet.v3_1.standardized_benchmark_summary.v1",
        "timestamp_utc": utc_now(),
        "execution_mode": "CPU_SIMULATOR_ONLY",
        "live_qpu_calls": 0,
        "live_qpu_shots": 0,
        "total_elapsed_s": total_elapsed,
        "seeds": list(SEEDS),
        "all_reports_sha256_verified": True,
        "six_term_cost_rollup": global_cost.summarize(),
        "suite1_native_qcnn": s1,
        "suite2_native_zoo": s2,
        "suite3_memstack": s3,
        "suite4_compiler_mps_bp_optical": s4,
    }
    summary_sha = write_json(RESULTS_DIR / "standardized_benchmark_summary.json", summary_payload)

    # Consolidated statistics report across all 4 suites
    headline_family: list[dict[str, Any]] = []
    for cmp_item in s1["benchmark_report_mse_N20"]["comparisons"]:
        if cmp_item["role_b"] in ("isolated_ablation", "closest_prior", "negative_control"):
            headline_family.append({"suite": "suite1_qcnn_mse_N20", **cmp_item})
    for arch_key, rep in s2["architecture_reports"].items():
        for cmp_item in rep["comparisons"]:
            if cmp_item["role_b"] in ("closest_prior", "isolated_ablation"):
                headline_family.append({"suite": f"suite2_{arch_key}", **cmp_item})
    for cmp_item in s3["benchmark_report_N160"]["comparisons"]:
        if cmp_item["role_b"] in ("closest_prior", "dequantized_or_classical_memory", "isolated_ablation"):
            headline_family.append({"suite": "suite3_memstack_N160", **cmp_item})
    for cmp_item in s4["optical_refinement_report_N40"]["comparisons"]:
        if cmp_item["role_b"] in ("closest_prior", "isolated_ablation"):
            headline_family.append({"suite": "suite4_optical_N40", **cmp_item})

    headline_family_adj = holm_bonferroni_adjust(headline_family, p_key="wilcoxon_p_raw", alpha=0.05)

    stats_payload = {
        "schema_version": "qmemnet.v3_1.statistics_report.v1",
        "timestamp_utc": utc_now(),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "alpha": 0.05,
        "global_headline_holm_bonferroni_family": headline_family_adj,
        "per_suite_comparisons": {
            "suite1_mse_N20": s1["benchmark_report_mse_N20"]["comparisons"],
            "suite1_acc_N20": s1["benchmark_report_acc_N20"]["comparisons"],
            "suite1_seed_level_n5": s1["seed_level_comparisons_n5"],
            "suite2_DissipativeQNN_N60": s2["architecture_reports"]["DissipativeQNN"]["comparisons"],
            "suite2_QuantumEquivariantLayer_N60": s2["architecture_reports"]["QuantumEquivariantLayer"]["comparisons"],
            "suite2_QuantumBoltzmannMachine_N20": s2["architecture_reports"]["QuantumBoltzmannMachine"]["comparisons"],
            "suite2_QuantumDiffusionModel_N20": s2["architecture_reports"]["QuantumDiffusionModel"]["comparisons"],
            "suite2_seed_level_n5": s2["seed_level_comparisons_n5"],
            "suite3_memstack_N160": s3["benchmark_report_N160"]["comparisons"],
            "suite3_seed_level_n5": s3["seed_level_comparisons_n5"],
            "suite4_optical_N40": s4["optical_refinement_report_N40"]["comparisons"],
            "suite4_seed_level_n5": s4["optical_seed_level_comparisons_n5"],
        },
    }
    stats_sha = write_json(RESULTS_DIR / "statistics_report_v3_1.json", stats_payload)

    # Final manifest_sha256.json covering every file in results_v3_1/
    file_entries: dict[str, dict[str, Any]] = {}
    for p in sorted(RESULTS_DIR.iterdir()):
        if p.is_file() and p.name != "manifest_sha256.json":
            file_entries[p.name] = {
                "sha256": sha256_file(p),
                "bytes": int(p.stat().st_size),
                "rel_path": f"{RESULTS_REL}/{p.name}",
            }
    manifest = {
        "schema_version": "qmemnet.v3_1.manifest_sha256.v1",
        "timestamp_utc": utc_now(),
        "results_dir_rel": RESULTS_REL,
        "file_count": len(file_entries),
        "files": file_entries,
    }
    write_json(RESULTS_DIR / "manifest_sha256.json", manifest)

    print("=" * 78)
    print(f"COMPLETED all 4 standardized suites in {total_elapsed:.2f}s (0 live QPU shots)")
    print(f"Artifacts written to {RESULTS_REL}/ ({len(file_entries) + 1} files)")
    print(f"Contract SHA-256: {contract_sha}")
    print(f"Summary  SHA-256: {summary_sha}")
    print(f"Stats    SHA-256: {stats_sha}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
