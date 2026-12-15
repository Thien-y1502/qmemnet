"""Execute the 4 live Ojanvu Planck 2 Flagship Benchmarks under ShotBudgetGuard (<= 4,484 shots).

Saves:
- ``benchmarks/results/bench1_qiskit_and_destructive_bell.csv``
- ``benchmarks/results/bench2_coherent_memory_vs_controls.csv``
- ``benchmarks/results/bench3_optical_iterative_refinement.csv``
- ``benchmarks/results/bench4_trimodal_pipeline.csv``
- ``benchmarks/results/planck2_flagship_summary.json``
- ``src/qmemnet/ojanvu/fixtures/recorded_planck2_replay.json`` (sanitized live ``oj_job_...`` receipts)
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile

from qmemnet import (
    ClassicalRecordProductControl,
    ClassicalShadowControl,
    CubicDegreeNegativeControl,
    CutBudgetExceededError,
    EntanglementBreakingControl,
    OjanvuProvider,
    OpticalIterativeRefinementSolver,
    Planck2CutCompiler,
    QuantumMemoryNeuron,
    SharedQuantumMemoryNetwork,
    StatePrepSpec,
    ZZFusedBrickworkEncoder,
    count_effective_zz_cuts,
    estimate_overlap,
    estimate_purity,
    pauli_string,
    pauli_sum,
    purified_bloch_state_spec,
    regress_state_property,
)
from qmemnet.core.observables import Observable
from qmemnet.ojanvu import redact_secret

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
FIXTURE_PATH = REPO_ROOT / "src" / "qmemnet" / "ojanvu" / "fixtures" / "recorded_planck2_replay.json"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark_1(provider: OjanvuProvider, backend: Any) -> dict[str, Any]:
    """Bench 1: Qiskit BackendV2 drop-in & 1-cut Destructive-Bell vs Naive CSWAP."""
    print("[Bench 1] Running Qiskit BackendV2 & Destructive-Bell vs Naive CSWAP...")
    rows: list[dict[str, Any]] = []

    # 1A: Qiskit BackendV2 4-qubit GHZ state (0 non-Clifford cuts -> NATIVE_CLIFFORD_MBQC)
    qk_backend = provider.get_qiskit_backend("planck2")
    # Share exact live backend instance so all receipts & guard events accumulate centrally
    qk_backend._ojanvu = backend

    qc_ghz = QuantumCircuit(4, name="qiskit_4q_ghz")
    qc_ghz.h(0)
    qc_ghz.cx(0, 1)
    qc_ghz.cx(1, 2)
    qc_ghz.cx(2, 3)
    qc_ghz.measure_all()
    tqc_ghz = transpile(qc_ghz, qk_backend, optimization_level=1)
    ghz_res = qk_backend.run(tqc_ghz, shots=128).result()
    ghz_counts = ghz_res.get_counts()
    assert isinstance(ghz_counts, dict)
    p0000 = ghz_counts.get("0000", 0) / 128.0
    p1111 = ghz_counts.get("1111", 0) / 128.0
    ideal_ghz = {"0000": 0.5, "1111": 0.5}
    all_keys = set(ghz_counts.keys()) | set(ideal_ghz.keys())
    tvd_ghz = 0.5 * sum(abs(ghz_counts.get(k, 0) / 128.0 - ideal_ghz.get(k, 0.0)) for k in all_keys)
    ghz_rec = ghz_res.receipt()
    assert isinstance(ghz_rec, dict)

    rows.append(
        {
            "case_id": "1A_Qiskit_4Q_GHZ",
            "protocol": "Qiskit_BackendV2_transpile",
            "num_physical_wires": 4,
            "non_clifford_cuts": int(ghz_rec["non_clifford_cuts"]),
            "execution_mode": str(ghz_rec["execution_mode"]),
            "exact_target": 1.0,
            "hardware_estimate": round(p0000 + p1111, 6),
            "abs_error_or_tvd": round(tvd_ghz, 6),
            "shots": 128,
            "job_id": str(ghz_rec["job_id"]),
        }
    )

    # 1B: Five two-copy purity & overlap tasks via Destructive-Bell (1 CX per pair)
    purity_specs = [
        ("1B_1Q_Pure_Plus", purified_bloch_state_spec(0.5 * np.pi, 0.0, purity=1.0, label="pure_plus")),
        ("1B_1Q_Tilted_Pure", purified_bloch_state_spec(1.10, 0.65, purity=1.0, label="tilted_pure")),
        ("1B_1Q_Purified_Mixed_082", purified_bloch_state_spec(0.85, 0.40, purity=0.82, label="mixed_082")),
        ("1B_1Q_Purified_Mixed_058", purified_bloch_state_spec(1.35, -0.50, purity=0.58, label="mixed_058")),
    ]
    for cid, sp in purity_specs:
        dm = sp.to_density()
        exact_p = float(np.real(np.trace(dm @ dm)))
        m_p = estimate_purity(1, shots=128, backend=backend)
        est = m_p.predict_one(sp)
        assert not isinstance(est, float)
        rows.append(
            {
                "case_id": cid,
                "protocol": "Destructive_Bell_1Cut",
                "num_physical_wires": 2 * sp.physical_wires_per_copy,
                "non_clifford_cuts": est.non_clifford_cuts,
                "execution_mode": est.execution_mode,
                "exact_target": round(exact_p, 6),
                "hardware_estimate": round(est.value, 6),
                "abs_error_or_tvd": round(abs(est.value - exact_p), 6),
                "shots": est.shots,
                "job_id": est.provider_job_ids[0],
            }
        )

    # 2-Qubit entangled ZZ-state overlap (4 wires, 2 ZZ blocks + 2 Bell CX = 4 cuts <= 5!)
    sp_2q_a = StatePrepSpec(
        num_qubits=2,
        gates=(("ry", 0, 0.9), ("ry", 1, 0.5), ("cx", 0, 1), ("rz", 1, 0.6), ("cx", 0, 1)),
        label="ent2q_a",
    )
    sp_2q_b = StatePrepSpec(
        num_qubits=2,
        gates=(("ry", 0, 0.7), ("ry", 1, 0.6), ("cx", 0, 1), ("rz", 1, 0.45), ("cx", 0, 1)),
        label="ent2q_b",
    )
    exact_ov2 = float(np.real(np.trace(sp_2q_a.to_density() @ sp_2q_b.to_density())))
    m_ov2 = estimate_overlap(2, shots=128, backend=backend)
    est_ov2 = m_ov2.predict_pair(sp_2q_a, sp_2q_b)
    assert not isinstance(est_ov2, float)
    rows.append(
        {
            "case_id": "1B_2Q_Entangled_Overlap",
            "protocol": "Destructive_Bell_2Pair",
            "num_physical_wires": 4,
            "non_clifford_cuts": est_ov2.non_clifford_cuts,
            "execution_mode": est_ov2.execution_mode,
            "exact_target": round(exact_ov2, 6),
            "hardware_estimate": round(est_ov2.value, 6),
            "abs_error_or_tvd": round(abs(est_ov2.value - exact_ov2), 6),
            "shots": est_ov2.shots,
            "job_id": est_ov2.provider_job_ids[0],
        }
    )

    # 1C: Naive textbook Hadamard-CSWAP on 1B_1Q_Tilted_Pure:
    # Step 1: Verify fail-closed CutBudgetExceededError when allow_bloch_fallback=False
    tilted_sp = purity_specs[1][1]
    strict_compiler = Planck2CutCompiler(max_cuts=5, allow_bloch_fallback=False)
    fail_closed_triggered = False
    try:
        strict_compiler.compile_naive_cswap_overlap(tilted_sp, tilted_sp)
    except CutBudgetExceededError:
        fail_closed_triggered = True
    assert fail_closed_triggered, "Expected fail-closed CutBudgetExceededError on naive CSWAP"

    # Step 2: Explicitly set allow_bloch_fallback=True ONLY for this baseline to measure fallback degradation live
    permissive_compiler = Planck2CutCompiler(max_cuts=5, allow_bloch_fallback=True)
    cswap_ir = permissive_compiler.compile_naive_cswap_overlap(tilted_sp, tilted_sp)
    cswap_cuts = count_effective_zz_cuts(cswap_ir)
    cswap_res = backend.run(cswap_ir, shots=128, allow_bloch_fallback=True, name="bench1_naive_cswap").result()
    cswap_counts = cswap_res.get_counts()
    assert isinstance(cswap_counts, dict)
    # Wire 0 is the Hadamard control ancilla -> rightmost character in Qiskit little-endian bitstring
    p_anc0 = sum(v for k, v in cswap_counts.items() if k[-1] == "0") / 128.0
    cswap_est = 2.0 * p_anc0 - 1.0
    cswap_rec = cswap_res.receipt()
    assert isinstance(cswap_rec, dict)
    rows.append(
        {
            "case_id": "1C_1Q_Tilted_Pure_CSWAP_Control",
            "protocol": "Naive_Hadamard_CSWAP_Fallback",
            "num_physical_wires": cswap_ir.num_qubits,
            "non_clifford_cuts": cswap_cuts.effective_cuts,
            "execution_mode": str(cswap_rec["execution_mode"]),
            "exact_target": 1.0,
            "hardware_estimate": round(cswap_est, 6),
            "abs_error_or_tvd": round(abs(cswap_est - 1.0), 6),
            "shots": 128,
            "job_id": str(cswap_rec["job_id"]),
        }
    )

    _write_csv(RESULTS_DIR / "bench1_qiskit_and_destructive_bell.csv", rows)
    bell_mae = float(np.mean([r["abs_error_or_tvd"] for r in rows if "Destructive_Bell" in r["protocol"]]))
    return {
        "ghz_tvd": round(tvd_ghz, 6),
        "destructive_bell_mae": round(bell_mae, 6),
        "naive_cswap_abs_error": round(abs(cswap_est - 1.0), 6),
        "naive_cswap_cuts": cswap_cuts.effective_cuts,
        "naive_cswap_mode": str(cswap_rec["execution_mode"]),
        "fail_closed_guard_verified": fail_closed_triggered,
        "rows": rows,
    }


def run_benchmark_2(backend: Any) -> dict[str, Any]:
    """Bench 2: Shared Quantum Memory (n=2 -> k=1) vs EB, Shadows, Product + z^3 Negative Control."""
    print("[Bench 2] Running Shared Quantum Memory (n=2 -> k=1) vs matched-budget controls...")
    enc = ZZFusedBrickworkEncoder(
        input_qubits=2,
        keep=(0,),
        n_layers=1,
        params=[0.35, -0.25, 0.50, 0.20, 0.45, -0.30],
    )
    # Two anticommuting memory-axis heads on (k=1 memory) + (n=2 copy 2) = 3 logical wires:
    # Head X reads X_M correlated with Copy 2 (1 QWC basis: XXZ)
    # Head Y reads Y_M correlated with Copy 2 (1 QWC basis: YZY)
    obs_x = pauli_sum({"XXZ": 0.65, "XIZ": 0.35}, name="head_x_corr")
    obs_y = pauli_sum({"YZY": 0.60, "YIY": 0.40}, name="head_y_corr")
    net = SharedQuantumMemoryNetwork(
        {
            "head_x": QuantumMemoryNeuron(enc, obs_x, name="head_x"),
            "head_y": QuantumMemoryNeuron(enc, obs_y, name="head_y"),
        }
    )

    # Matched-copy controls (each evaluated at exact same two-copy budget = 2 * 128 = 256 single copies!)
    shots_per_qwc = 64  # 2 QWC circuits * 64 shots = 128 two-copy shots total per state!
    total_two_copy_shots = 2 * shots_per_qwc

    eb_z_x = EntanglementBreakingControl(enc, obs_x, basis_axes="Z")
    eb_z_y = EntanglementBreakingControl(enc, obs_y, basis_axes="Z")
    eb_x_x = EntanglementBreakingControl(enc, obs_x, basis_axes="X")
    eb_x_y = EntanglementBreakingControl(enc, obs_y, basis_axes="X")
    eb_y_x = EntanglementBreakingControl(enc, obs_x, basis_axes="Y")
    eb_y_y = EntanglementBreakingControl(enc, obs_y, basis_axes="Y")
    shad_x = ClassicalShadowControl(enc, obs_x)
    shad_y = ClassicalShadowControl(enc, obs_y)
    prod_x = ClassicalRecordProductControl(
        Observable(pauli_string("XZ"), bound=1.0),
        Observable(pauli_string("XZ"), bound=1.0),
    )
    prod_y = ClassicalRecordProductControl(
        Observable(pauli_string("ZY"), bound=1.0),
        Observable(pauli_string("ZY"), bound=1.0),
    )

    angles = [
        (0.95, 0.40, 0.55, 0.25),
        (1.30, -0.70, 0.40, -0.35),
        (0.60, 1.15, -0.65, 0.50),
        (-0.85, 0.80, 0.70, 0.15),
        (1.50, 0.30, -0.45, 0.85),
        (0.45, -1.20, 0.60, -0.60),
        (-1.10, -0.55, -0.50, 0.40),
        (0.80, 0.90, 0.30, -0.75),
    ]
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261215)

    sq_planck2: list[float] = []
    sq_eb_z: list[float] = []
    sq_eb_x: list[float] = []
    sq_eb_y: list[float] = []
    sq_shadow: list[float] = []
    sq_product: list[float] = []

    for idx, (a0, a1, g_zz, p0) in enumerate(angles):
        sp = StatePrepSpec(
            num_qubits=2,
            gates=(
                ("ry", 0, a0),
                ("rz", 0, p0),
                ("ry", 1, a1),
                ("cx", 0, 1),
                ("rz", 1, g_zz),
                ("cx", 0, 1),
            ),
            label=f"b2_state_{idx}",
        )
        exact = net.predict_exact(sp)
        hw = net.predict_backend(sp, backend, shots=shots_per_qwc)

        # Controls at matched 2 * 128 = 256 state copies (split 64 + 64 two-copy draws per head)
        ebz_hx = eb_z_x.predict_shots(sp, shots_per_qwc, rng=rng).value
        ebz_hy = eb_z_y.predict_shots(sp, shots_per_qwc, rng=rng).value
        ebx_hx = eb_x_x.predict_shots(sp, shots_per_qwc, rng=rng).value
        ebx_hy = eb_x_y.predict_shots(sp, shots_per_qwc, rng=rng).value
        eby_hx = eb_y_x.predict_shots(sp, shots_per_qwc, rng=rng).value
        eby_hy = eb_y_y.predict_shots(sp, shots_per_qwc, rng=rng).value
        sh_hx = shad_x.predict_shots(sp, shots_per_qwc, rng=rng).value
        sh_hy = shad_y.predict_shots(sp, shots_per_qwc, rng=rng).value
        pr_hx = prod_x.predict_shots(sp, shots_per_qwc, rng=rng).value
        pr_hy = prod_y.predict_shots(sp, shots_per_qwc, rng=rng).value

        for t_true, p_hw, p_ebz, p_ebx, p_eby, p_sh, p_pr in (
            (exact["head_x"], hw["head_x"].value, ebz_hx, ebx_hx, eby_hx, sh_hx, pr_hx),
            (exact["head_y"], hw["head_y"].value, ebz_hy, ebx_hy, eby_hy, sh_hy, pr_hy),
        ):
            sq_planck2.append((p_hw - t_true) ** 2)
            sq_eb_z.append((p_ebz - t_true) ** 2)
            sq_eb_x.append((p_ebx - t_true) ** 2)
            sq_eb_y.append((p_eby - t_true) ** 2)
            sq_shadow.append((p_sh - t_true) ** 2)
            sq_product.append((p_pr - t_true) ** 2)

        rows.append(
            {
                "state_id": f"S{idx}",
                "exact_head_x": round(exact["head_x"], 6),
                "planck2_head_x": round(hw["head_x"].value, 6),
                "exact_head_y": round(exact["head_y"], 6),
                "planck2_head_y": round(hw["head_y"].value, 6),
                "eb_z_head_x": round(ebz_hx, 6),
                "eb_x_head_y": round(ebx_hy, 6),
                "shadow_head_x": round(sh_hx, 6),
                "shadow_head_y": round(sh_hy, 6),
                "non_clifford_cuts": hw["head_x"].non_clifford_cuts,
                "execution_mode": hw["head_x"].execution_mode,
                "billed_shots": total_two_copy_shots,
                "job_ids": ";".join(hw["head_x"].provider_job_ids),
            }
        )

    _write_csv(RESULTS_DIR / "bench2_coherent_memory_vs_controls.csv", rows)
    cubic = CubicDegreeNegativeControl.evaluate_grid(np.linspace(-1.0, 1.0, 201))

    return {
        "shared_memory_compression": "2_input_qubits -> 1_memory_qubit",
        "matched_two_copy_shots_per_state": total_two_copy_shots,
        "joint_mse_planck2_coherent_memory": round(float(np.mean(sq_planck2)), 6),
        "joint_mse_entanglement_breaking_Z": round(float(np.mean(sq_eb_z)), 6),
        "joint_mse_entanglement_breaking_X": round(float(np.mean(sq_eb_x)), 6),
        "joint_mse_entanglement_breaking_Y": round(float(np.mean(sq_eb_y)), 6),
        "joint_mse_best_fixed_EB": round(
            float(min(np.mean(sq_eb_z), np.mean(sq_eb_x), np.mean(sq_eb_y))), 6
        ),
        "joint_mse_classical_shadows_matched": round(float(np.mean(sq_shadow)), 6),
        "joint_mse_classical_product_record": round(float(np.mean(sq_product)), 6),
        "cubic_degree_negative_control": {
            "best_degree2_mse": round(cubic.best_degree2_mse, 6),
            "analytical_legendre_floor_4_over_175": round(cubic.theoretical_min_mse, 6),
            "degree_ceiling_confirmed": cubic.degree_ceiling_confirmed,
        },
        "rows": rows,
    }


def run_benchmark_3(backend: Any) -> dict[str, Any]:
    """Bench 3: Live Mixed-Precision Optical Iterative Refinement on /v1/solve/linear."""
    print("[Bench 3] Running Live Optical Iterative Refinement on /v1/solve/linear...")
    rng = np.random.default_rng(202603)
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for kappa_target in (80.0, 220.0, 480.0):
        n_dim = 10
        q_orth, _ = np.linalg.qr(rng.normal(size=(n_dim, n_dim)))
        eigs = np.geomspace(1.0, kappa_target, num=n_dim)
        # Mild diagonal scaling heterogeneity to stress %.4f quantization
        scales = np.linspace(0.7, 1.9, num=n_dim)
        a_base = q_orth @ np.diag(eigs) @ q_orth.T
        a_mat = (scales[:, None] * a_base) * scales[None, :]
        x_true = rng.uniform(-1.5, 1.5, size=n_dim)
        b_vec = a_mat @ x_true

        solver = OpticalIterativeRefinementSolver(
            max_rounds=3,
            tol=1e-10,
            iters_per_round=12,
            subspace_acceleration=True,
            equilibrate=True,
        )
        res = solver.solve(backend, a_mat, b_vec, name=f"bench3_k{int(kappa_target)}")
        sol_err = float(np.linalg.norm(res.x - x_true) / np.linalg.norm(x_true))
        raw_sol_err = float(np.linalg.norm(res.raw_first_round_x - x_true) / np.linalg.norm(x_true))

        for rd_idx, rel_r in enumerate(res.residual_history):
            rows.append(
                {
                    "target_kappa": kappa_target,
                    "actual_cond_2norm": round(res.condition_number_2norm, 3),
                    "dimension": n_dim,
                    "round": rd_idx,
                    "relative_residual_l2": float(rel_r),
                    "job_id": res.job_ids[rd_idx - 1] if 1 <= rd_idx <= len(res.job_ids) else "host_init",
                }
            )
        summaries.append(
            {
                "target_kappa": kappa_target,
                "actual_cond_2norm": round(res.condition_number_2norm, 2),
                "round1_raw_relative_residual": res.raw_first_round_relative_residual,
                "final_round3_relative_residual": res.final_relative_residual,
                "residual_improvement_factor": round(
                    res.raw_first_round_relative_residual / max(res.final_relative_residual, 1e-16), 2
                ),
                "round1_solution_rel_error": raw_sol_err,
                "final_solution_rel_error": sol_err,
                "residual_history": [float(v) for v in res.residual_history],
                "billed_shots": res.billed_shots,
                "job_ids": list(res.job_ids),
            }
        )

    _write_csv(RESULTS_DIR / "bench3_optical_iterative_refinement.csv", rows)
    return {"systems": summaries}


def run_benchmark_4(backend: Any) -> dict[str, Any]:
    """Bench 4: End-to-End Tri-Modal QMemNet (/v1/solve/qubo -> /v1/jobs -> /v1/solve/linear)."""
    print("[Bench 4] Running End-to-End Tri-Modal QMemNet learning pipeline...")
    rng = np.random.default_rng(202604)
    all_specs: list[StatePrepSpec] = []
    all_targets: list[float] = []

    enc = ZZFusedBrickworkEncoder(
        input_qubits=2,
        keep=(0,),
        n_layers=1,
        params=[0.30, -0.20, 0.45, -0.15, 0.50, 0.25],
    )
    # True underlying degree-2 two-copy target functional in the dictionary span
    true_obs = pauli_sum({"XXZ": 0.70, "ZZI": -0.45, "YZY": 0.35}, name="true_functional")
    true_neuron = QuantumMemoryNeuron(enc, true_obs, bias=0.12)

    for i in range(9):
        a0, a1, g_zz = rng.uniform(-1.3, 1.3, size=3)
        sp = StatePrepSpec(
            num_qubits=2,
            gates=(("ry", 0, float(a0)), ("ry", 1, float(a1)), ("cx", 0, 1), ("rz", 1, float(g_zz)), ("cx", 0, 1)),
            label=f"b4_s{i}",
        )
        all_specs.append(sp)
        all_targets.append(true_neuron.predict_exact(sp))

    train_specs, test_specs = all_specs[:6], all_specs[6:]
    y_train = np.asarray(all_targets[:6], dtype=np.float64)
    y_test = np.asarray(all_targets[6:], dtype=np.float64)

    model = regress_state_property(
        input_qubits=2,
        encoder=enc,
        num_features=3,
        max_candidates=48,
        ridge=5e-3,
        shots=32,
        backend=backend,
        selector="ojanvu_qubo",
        head_solver="ojanvu_linear_refined",
        linear_refinement_rounds=3,
        linear_iters_per_round=10,
        qubo_shots=20,
    ).fit(train_specs, y_train)

    train_preds = np.asarray(model.predict(train_specs), dtype=np.float64)
    test_preds = np.asarray(model.predict(test_specs), dtype=np.float64)
    res_meta = model.resources()

    rows: list[dict[str, Any]] = []
    for split, specs_s, yt, yp in (
        ("train", train_specs, y_train, train_preds),
        ("test", test_specs, y_test, test_preds),
    ):
        for sp, t_val, p_val in zip(specs_s, yt, yp):
            rows.append(
                {
                    "split": split,
                    "state_label": sp.label,
                    "exact_target": round(float(t_val), 6),
                    "trimodal_prediction": round(float(p_val), 6),
                    "abs_error": round(abs(float(p_val - t_val)), 6),
                }
            )
    _write_csv(RESULTS_DIR / "bench4_trimodal_pipeline.csv", rows)

    return {
        "qubo_candidate_variables": res_meta["optical_qubo_variables"],
        "selected_observables": res_meta["selected_observables"],
        "linear_refinement_rounds": res_meta["optical_linear_refinement_rounds"],
        "linear_residual_history": res_meta["linear_residual_history"],
        "train_mse": round(float(np.mean((train_preds - y_train) ** 2)), 6),
        "test_mse": round(float(np.mean((test_preds - y_test) ** 2)), 6),
        "test_mae": round(float(np.mean(np.abs(test_preds - y_test))), 6),
        "total_jobs_chained": len(res_meta["provider_job_ids"]),
        "provider_job_ids": res_meta["provider_job_ids"],
        "rows": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    provider = OjanvuProvider(max_session_shots=4484)
    health = provider.health()
    devices = provider.devices()
    quota_start = provider.quota()
    print(f"[Start] Quota remaining: {quota_start['remaining_shots']} (used={quota_start['used_shots']})")

    # Enable semantic circuit cache during Bench 4 train->evaluate so identical train specs aren't billed twice!
    backend = provider.get_backend("planck2", enable_cache=True)

    b1 = run_benchmark_1(provider, backend)
    q_after_b1 = provider.quota()
    print(f"[After Bench 1] Provider shots delta = {q_after_b1['used_shots'] - quota_start['used_shots']}")

    b2 = run_benchmark_2(backend)
    q_after_b2 = provider.quota()
    print(f"[After Bench 2] Provider shots delta = {q_after_b2['used_shots'] - q_after_b1['used_shots']}")

    b3 = run_benchmark_3(backend)
    q_after_b3 = provider.quota()
    print(f"[After Bench 3] Provider shots delta = {q_after_b3['used_shots'] - q_after_b2['used_shots']}")

    b4 = run_benchmark_4(backend)
    quota_end = provider.quota()
    print(f"[After Bench 4] Provider shots delta = {quota_end['used_shots'] - q_after_b3['used_shots']}")

    total_provider_billed = int(quota_end["used_shots"]) - int(quota_start["used_shots"])
    elapsed_s = round(time.perf_counter() - t0, 3)

    summary = {
        "campaign": "QMemNet v1.0 Flagship Live Validation on Ojanvu Planck 2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_wall_time_s": elapsed_s,
        "health": health,
        "device": {
            "id": devices[0].get("id") if devices else "planck2",
            "name": devices[0].get("name") if devices else "alpha",
            "model": devices[0].get("device_model") if devices else "Planck 2",
            "lab_name": devices[0].get("lab_name") if devices else "HYD-01",
            "max_qubits": devices[0].get("max_qubits") if devices else 336,
            "max_qubo_vars": devices[0].get("max_qubo_vars") if devices else 512,
        },
        "quota_audit": {
            "used_shots_before": quota_start["used_shots"],
            "used_shots_after": quota_end["used_shots"],
            "remaining_shots_after": quota_end["remaining_shots"],
            "authoritative_provider_billed_shots": total_provider_billed,
            "bench1_billed_shots": int(q_after_b1["used_shots"]) - int(quota_start["used_shots"]),
            "bench2_billed_shots": int(q_after_b2["used_shots"]) - int(q_after_b1["used_shots"]),
            "bench3_billed_shots": int(q_after_b3["used_shots"]) - int(q_after_b2["used_shots"]),
            "bench4_billed_shots": int(quota_end["used_shots"]) - int(q_after_b3["used_shots"]),
            "shot_budget_cap": 4500,
            "within_budget": total_provider_billed <= 4500,
        },
        "benchmark_1_qiskit_and_destructive_bell": b1,
        "benchmark_2_coherent_memory_vs_controls": b2,
        "benchmark_3_optical_iterative_refinement": b3,
        "benchmark_4_trimodal_pipeline": b4,
    }

    backend.export_replay_fixture(
        FIXTURE_PATH,
        summary={
            "timestamp_utc": summary["timestamp_utc"],
            "device": summary["device"],
            "authoritative_provider_billed_shots": total_provider_billed,
            "recorded_circuit_receipts": len(backend.recorded_circuits),
            "recorded_qubo_receipts": len(backend.recorded_qubo),
            "recorded_linear_receipts": len(backend.recorded_linear),
        },
    )

    clean_json = redact_secret(json.dumps(summary, indent=2))
    (RESULTS_DIR / "planck2_flagship_summary.json").write_text(clean_json + "\n", encoding="utf-8")
    provider.close()
    print(f"[DONE] Total live Planck 2 shots billed: {total_provider_billed} / 4500 in {elapsed_s}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
