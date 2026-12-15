"""Freeze QMemNet v2.0 Experiment Contract BEFORE executing any live Planck 2 campaign suites."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from qmemnet.ojanvu.job import canonical_sha256

from v2_common import AUDITS_DIR, FROZEN_SEED, HARD_SHOT_CAP, RESULTS_DIR, load_preflight, utc_now, write_json


def build_frozen_experiment_contract() -> dict[str, Any]:
    pf = load_preflight()
    split_seed_hash = canonical_sha256(
        {
            "seed": FROZEN_SEED,
            "s1_states": 24,
            "s3_kappas": [20, 88, 256, 830],
            "s4_dataset": "sklearn.datasets.load_digits(1797, 5-fold StratifiedKFold)",
            "s5_dataset": "sklearn.datasets.load_breast_cancer(569, 5-fold StratifiedKFold)",
            "s5_sequence": "phase_memory_T5_15_heldout_3_seeds",
        }
    )
    return {
        "experiment_id": "qmemnet_v2_planck2_frozen_campaign_20261215",
        "scientific_version": "2.0.0",
        "timestamp_frozen_utc": utc_now(),
        "frozen_before_final_test": True,
        "deviations_require_log": True,
        "test_set_reuse_policy": (
            "Strict zero-leakage single-evaluation lock: scalers, SVD projections, QUBO observable selectors, "
            "and neural/readout weights are fitted exclusively inside each training fold or disjoint calibration set; "
            "held-out test units (24 quantum states in S1, held-out CV test folds in S4/S5, 15 held-out trajectories in S5) "
            "are evaluated once without test-set hyperparameter tuning."
        ),
        "hardware_preflight_calibration": {
            "processor": "Ojanvu Planck 2 (HYD-01, alpha, qpu_254f9eac3455)",
            "max_qubits_firmware": 336,
            "max_qubo_vars": 512,
            "calibrated_bit_order": pf["canary_2q"]["endian_analysis"]["detected_bit_order"],
            "preflight_2q_job_id": pf["canary_2q"]["job_id"],
            "preflight_336q_job_id": pf["canary_336q"]["job_id"],
            "preflight_linear_job_id": pf["linear_probe"]["job_id"],
            "auth_me_used_before": pf["auth_me_before"]["used_shots"],
            "hard_shot_cap": HARD_SHOT_CAP,
            "planned_suite_shots": {
                "preflight": 62,
                "s1": 1600,
                "s2": 1552,
                "s3": 2520,
                "s4": 1272,
                "s5": 1080,
                "s6": 584,
                "total_planned": 8670,
            },
        },
        "research_questions": [
            {
                "id": "RQ1",
                "question": (
                    "In Regime I (quantum-native two-copy state property learning), does a 1-qubit coherent quantum memory "
                    "compiled via ZZFusedBrickworkEncoder and 1-circuit Bell-Frame readout on live Planck 2 strictly outperform "
                    "matched-copy entanglement-breaking (EB-X/Y/Z), classical shadow, and product-record baselines, and at what "
                    "depolarizing threshold p* does this separation vanish?"
                ),
                "claim_ids": ["C1", "C2"],
                "supporting_result": "Suite S1: suite_s1_memory_separation.csv, suite_s1_noise_crossover.csv, suite_s1_cubic_control.csv",
                "falsifier": (
                    "Claim C1 is falsified if 95% paired bootstrap CI of (MSE_QMemNet_Planck2 - MSE_EB_best) overlaps zero "
                    "or favors EB_best on the 24 held-out states, or if live Planck 2 fails to stay in HYBRID_CIRCUIT_CUTTING."
                ),
            },
            {
                "id": "RQ2",
                "question": (
                    "Does QMemNet v2.0's compiler and runtime stack (dag_zz_fuse, BellFrameEstimatorV2, and 336-qubit spatial "
                    "multiplexing) achieve zero-fallback execution on k_raw=6..18 circuits, up to 3x measurement circuit reduction "
                    "on paired Pauli Hamiltonians, and 84x shot compression across the newly flashed 336-qubit Planck 2 register?"
                ),
                "claim_ids": ["C3", "C4"],
                "supporting_result": "Suite S2: suite_s2_width_scaling_336q.csv, suite_s2_compiler_rescue.csv, suite_s2_bell_estimator.csv, suite_s2_barren_plateau.csv",
                "falsifier": (
                    "Claim C3/C4 is falsified if dag_zz_fuse introduces unitary error > 1e-12 or fails to rescue k_raw>=6 -> k_fused<=5 "
                    "live on Planck 2, or if 336Q multiplexed expectation error exceeds finite-shot binomial + hardware noise bounds."
                ),
            },
            {
                "id": "RQ3",
                "question": (
                    "Does sub-budget mixed-precision optical iterative refinement (Theorem 2) overcome /v1/solve/linear's %.4f "
                    "quantization floor across kappa in {20, 88, 256, 830} using fewer shots than single raw optical solves, and does "
                    "BlockOpticalLinearSolver scale live optical linear solving beyond the 26-dimension ceiling to D=52 and D=104?"
                ),
                "claim_ids": ["C5"],
                "supporting_result": "Suite S3: suite_s3_linear_kappa_sweep.csv, suite_s3_subbudget_showdown.csv, suite_s3_block_tiling_52_104.csv",
                "falsifier": (
                    "Claim C5 is falsified if sub-budget [3,3,3] (90 shots) fails to achieve strictly lower live relative residual "
                    "than single raw optical calls at equal (90 shots) and 3x-4x higher (270-360 shots) budgets, or if D=52/104 fails to converge."
                ),
            },
            {
                "id": "RQ4",
                "question": (
                    "In Regime II (classical-data hybrid QDL on UCI Optical Digits 8x8, Wisconsin Breast Cancer 569, and Phase-Memory "
                    "Sequences), how does QMemNet v2.0 (Sim-to-QPU PyTorch QDL, Tri-Modal QuantumClassifier, QBoost QUBO/Ising, "
                    "QuantumSequenceModel) perform relative to its own DequantizedClassicalSurrogate and strong tuned classical models "
                    "under full C_total accounting?"
                ),
                "claim_ids": ["C6", "C7"],
                "supporting_result": "Suites S4, S5, S6: suite_s4_digits_5fold.csv, suite_s5_breast_cancer_5fold.csv, suite_s5_sequence_phase_memory.csv, suite_s6_ablations.csv, suite_s6_pareto_cost.csv",
                "falsifier": (
                    "Any classical-data quantum advantage claim is explicitly falsified if DequantizedClassicalSurrogate or tuned "
                    "classical baselines (RBF-SVM, LogisticRegression, MLP, RandomForest, ClassicalConv2D, GRU) match or exceed QMemNet; "
                    "we report exact parity/gaps honestly without cherry-picking."
                ),
            },
        ],
        "datasets": [
            {
                "name": "Regime-I Isotropic 2-Qubit Entangled Quantum States",
                "version": "frozen-seed-20261215-N24",
                "provenance": "Deterministic Haar-isotropic single-qubit Bloch angles + ZZ entangling phase via StatePrepSpec",
                "license": "Apache-2.0 (generated in-code)",
                "population_or_system": "2-qubit pure entangled quantum states rho = |psi><psi| on H_4",
                "statistical_unit": "Independent quantum state rho_i (N = 24)",
                "split_policy": "Encoder parameters fixed prior to test state generation; all 24 test states strictly held out",
                "split_hash": split_seed_hash,
                "leakage_checks": [
                    "Encoder parameters fixed independently of test states",
                    "Matched total copy budget across coherent and control protocols",
                    "Independent random seed per control sampler",
                ],
                "known_biases": "Restricted to 1-ZZ-cut preparable 2-qubit states so two-copy circuit obeys Planck 2 k_eff <= 5 ceiling",
            },
            {
                "name": "UCI Optical Recognition of Handwritten Digits (8x8)",
                "version": "scikit-learn load_digits (1797 samples, 64 features, 10 classes)",
                "provenance": "NIST / UCI ML Repository distributed via scikit-learn.datasets.load_digits",
                "license": "CC BY 4.0 / BSD-3-Clause (scikit-learn)",
                "population_or_system": "8x8 grayscale handwritten digit images (classes 0-9)",
                "statistical_unit": "Stratified 5-fold held-out sample predictions (N = 1797) and fold-level accuracy (K = 5)",
                "split_policy": "StratifiedKFold(n_splits=5, shuffle=True, random_state=20261215)",
                "split_hash": split_seed_hash,
                "leakage_checks": [
                    "StandardScaler fitted exclusively on train fold",
                    "Validation split for early stopping carved strictly from train fold",
                    "Test fold never observed during Sim pretraining, BatchedSPSA, or OpticalLinearReadout fitting",
                ],
                "known_biases": "Low-resolution 8x8 digits are classically well-separable by RBF-SVM/MLP; serves as Regime-II hardware feasibility & dequantization benchmark, not quantum-advantage claim",
            },
            {
                "name": "Wisconsin Diagnostic Breast Cancer (WDBC)",
                "version": "scikit-learn load_breast_cancer (569 samples, 30 features, 2 classes)",
                "provenance": "UCI ML Repository / W. N. Street et al., distributed via scikit-learn.datasets.load_breast_cancer",
                "license": "CC BY 4.0 / BSD-3-Clause (scikit-learn)",
                "population_or_system": "Fine-needle aspirate cell-nucleus features for malignant vs benign tumor diagnosis",
                "statistical_unit": "Stratified 5-fold held-out patient predictions (N = 569) and fold-level accuracy/ROC-AUC (K = 5)",
                "split_policy": "StratifiedKFold(n_splits=5, shuffle=True, random_state=20261215)",
                "split_hash": split_seed_hash,
                "leakage_checks": [
                    "Scaler, SVD, StabilizerKernel standardization, and QUBO observable selection fitted strictly inside each training fold",
                    "Zero overlap between train and test patients across all 5 folds",
                ],
                "known_biases": "Small clinical tabular cohort (569 patients) where classical linear/SVM models already achieve ~97-98% accuracy",
            },
            {
                "name": "Nonlinear Phase-Memory Quantum Sequence Benchmark",
                "version": "frozen-seed-20261215-T4-3seeds",
                "provenance": "Synthetic coherent Bloch-phase write-distract-query sequences generated deterministically",
                "license": "Apache-2.0 (generated in-code)",
                "population_or_system": "Length-T trajectories encoding a latent quantum Bloch state across orthogonal X/Y/Z axes",
                "statistical_unit": "Independent held-out test trajectories (15 per seed x 3 seeds = 45 paired test evaluations)",
                "split_policy": "Disjoint train (60) and test (15) trajectory sets per seed across 3 independent seeds",
                "split_hash": split_seed_hash,
                "leakage_checks": [
                    "Disjoint trajectory generation RNG streams for train and test",
                    "RMS scaling and readout weights fitted strictly on train trajectories",
                ],
                "known_biases": "Synthetic task specifically engineered to probe coherent quantum phase retention vs measure-and-prepare EB collapse",
            },
        ],
        "method": {
            "name": "QMemNet v2.0",
            "scientific_identity": (
                "Hardware-compiled coherent quantum-memory & hybrid quantum deep learning framework integrating "
                "ZZFusedBrickworkEncoder, commutation-aware dag_zz_fuse, Bell-Frame measurement diagonalization, "
                "336-qubit spatial multiplexing, mixed-precision optical iterative linear refinement (<=26x26 + Block-GS FGMRES), "
                "optical QUBO/Ising selection, and PyTorch Sim-to-QPU hybrid layers."
            ),
            "config": {
                "max_cuts": 5,
                "max_wires": 336,
                "raw_provider_bit_order": pf["canary_2q"]["endian_analysis"]["detected_bit_order"],
                "allow_bloch_fallback": False,
                "linear_refinement_schedule": [3, 3, 3],
                "hard_shot_cap": HARD_SHOT_CAP,
            },
            "information_access": (
                "Regime I: two-copy coherent state access (rho tensor rho) with 1-qubit quantum memory; "
                "Regime II: classical feature vectors encoded via finite-shot / exact statevector / 336Q Clifford circuits plus optical QUBO/Ising/linear solvers."
            ),
        },
        "baselines": [
            {
                "name": "EntanglementBreakingControl (EB-X, EB-Y, EB-Z)",
                "role": "closest",
                "source": "qmemnet.controls.EntanglementBreakingControl (measure-and-prepare classical memory channel)",
                "tuning_budget": "Exact fixed basis axes X, Y, Z; best-of-3 oracle selected post-hoc as conservative competitor",
                "compute_budget": "Matched two-copy shot budget (identical state copies per prediction)",
                "information_access": "Two copies with 1-bit classical memory across temporal boundary (0 memory qubits)",
                "fairness_notes": "Uses identical encoder unitary before projective measurement; strictest test of coherence necessity",
            },
            {
                "name": "ClassicalShadowControl (Huang-Kueng-Preskill local Pauli)",
                "role": "best-known",
                "source": "Huang et al. Nature Physics 2020; qmemnet.controls.ClassicalShadowControl",
                "tuning_budget": "Fixed unbiased randomized Pauli estimator",
                "compute_budget": "Matched total single-copy budget (2*S copies per state)",
                "information_access": "Single-copy incoherent randomized Pauli measurements",
                "fairness_notes": "Zero quantum memory; exact unbiased estimator under identical copy count",
            },
            {
                "name": "DequantizedClassicalSurrogate",
                "role": "strong-recent",
                "source": "qmemnet.controls.DequantizedClassicalSurrogate (exact float64 classical simulation of low-magic/Clifford map)",
                "tuning_budget": "Identical hyperparameters and regularization as QMemNet model",
                "compute_budget": "0 QPU shots; CPU float64",
                "information_access": "Identical classical input vectors X_train, X_test",
                "fairness_notes": "Built-in scientific falsification control detecting classical dequantizability and hardware noise gaps",
            },
            {
                "name": "Tuned Classical ML Frontier (LogisticRegression, RBF-SVM, RandomForest, MLP, ClassicalConv2D, GRU)",
                "role": "best-known",
                "source": "scikit-learn & PyTorch matched-parameter baselines",
                "tuning_budget": "Matched cross-validation / epoch budget inside training folds",
                "compute_budget": "CPU float64 / PyTorch matched-parameter budget",
                "information_access": "Identical classical train/test folds",
                "fairness_notes": "Prevents weak-baseline inflation in Regime II",
            },
            {
                "name": "Raw Ojanvu API / Unfused Circuits / Naive QWC / Single-Shot Optical Linear",
                "role": "ablation",
                "source": "Direct Ojanvu API execution without QMemNet v2.0 compiler/solver transforms",
                "tuning_budget": "Matched or 3x-4x higher shot budgets",
                "compute_budget": "Live Planck 2 shots",
                "information_access": "Identical circuits, Hamiltonians, and linear systems",
                "fairness_notes": "Isolates exact hardware gain of each QMemNet v2.0 system component",
            },
        ],
        "metrics": {
            "primary": [
                "joint_mse_3head_coherent_vs_controls",
                "relative_residual_l2_optical_linear",
                "multiplexed_336q_stabilizer_fidelity_and_tvd",
                "stratified_5fold_classification_accuracy",
                "total_authoritative_billed_shots",
            ],
            "secondary": [
                "effective_non_clifford_cuts_k_eff",
                "unitary_fidelity_error_dag_zz_fuse",
                "bell_frame_circuit_compression_ratio",
                "noise_crossover_threshold_p_star",
                "roc_auc_binary_breast_cancer",
                "sequence_test_mse_and_r2",
                "barren_plateau_gradient_variance_alpha",
            ],
            "exploratory": [
                "wall_clock_execution_time_s",
                "end_to_end_C_total_components",
                "multi_domain_zoo_metrics_qgnn_qlora_pde",
            ],
            "direction": {
                "joint_mse_3head_coherent_vs_controls": "minimize",
                "relative_residual_l2_optical_linear": "minimize",
                "multiplexed_336q_stabilizer_fidelity_and_tvd": "maximize_fidelity_minimize_tvd",
                "stratified_5fold_classification_accuracy": "maximize",
                "total_authoritative_billed_shots": "minimize_under_cap_9500",
            },
        },
        "statistical_unit": (
            "S1: independent quantum state rho_i (N=24); S2: independent circuit instance (N=20 compiler, N=4 live rescue pairs, N=84 multiplexed subcircuits); "
            "S3: independent random orthogonal SPD matrix A_i (N=16 live, N=40 quantized model); "
            "S4/S5: held-out test sample prediction indicator (N=1797 Digits, N=569 WDBC) and stratified fold accuracy (K=5); "
            "S5 sequence: independent held-out trajectory (N=45 across 3 seeds)."
        ),
        "replication_plan": {
            "seeds_or_repetitions": [20261215, 20261216, 20261217, 20261218, 20261219],
            "paired_across_methods": True,
            "justification": (
                "All comparisons are strictly paired on identical states, matrices, circuits, or CV folds; "
                "5-fold stratified CV covers 100% of UCI Digits (1797) and WDBC (569), 24 independent quantum states in S1, "
                "16 live + 40 modeled SPD matrices in S3, and 3 seeds in S5 sequences."
            ),
        },
        "statistical_plan": {
            "estimand": "Paired mean difference (Proposed - Comparator) on primary metrics under matched resource budgets",
            "uncertainty": "95% percentile paired bootstrap confidence interval with 10,000 resamples (seed=20261215)",
            "tests": "Two-sided Wilcoxon signed-rank test on paired units",
            "effect_sizes": "Paired Cohen's d_z, small-sample Hedges' g_z, and multiplicative error/shot reduction ratio",
            "multiplicity": "Step-down Holm-Bonferroni adjusted p-values across headline comparison families",
            "resampling_unit": "Independent state (S1), matrix (S3), held-out sample/fold (S4/S5), or trajectory (S5 seq)",
        },
        "ablations": [
            "-BellFrame (revert to standard QWC measurement grouping)",
            "-dag_zz_fuse (allow unfused circuits to overflow k_eff > 5 -> NATIVE_BLOCH_FALLBACK)",
            "-336Q_SpatialMultiplex (unbatched 1-circuit-per-job execution)",
            "-CutBinPacker (unpacked non-Clifford execution without sum k_eff <= 5 packing)",
            "-OpticalQUBO (random unpruned observable subset instead of /v1/solve/qubo)",
            "-SubBudgetRefinement (single raw /v1/solve/linear call without iterative refinement)",
        ],
        "negative_controls": [
            "CubicDegreeNegativeControl: two-copy affine-output model predicting f*(rho_z) = z^3 cannot beat analytical Legendre floor 4/175 = 0.022857 (exact + live Planck 2)",
            "High-noise depolarizing regime p > p* in S1 where noisy coherent memory loses to EB-best",
            "DequantizedClassicalSurrogate falsification test in Regime II (Digits, Breast Cancer) proving classical dequantizability parity",
        ],
        "robustness": [
            "11-level depolarizing noise sweep p in [0.0, 1.0] with live hardware Pauli-twirl checkpoints (S1)",
            "Width scaling across 7 registers 4Q -> 336Q in 4 bases/topologies (Bell ZZ, XX, YY, 2D Cluster) (S2)",
            "4-regime condition-number stress test kappa in {20, 88, 256, 830} + large-scale D=52, 104 tiling (S3)",
            "Barren-plateau gradient variance scaling n in {2, 4, 6, 8, 10} (S2)",
        ],
        "cost_measurements": [
            "Authoritative GET /v1/auth/me shot delta before and after every suite (cap <= 9500)",
            "Per-job SHA-256 receipt ledger with exact execution_mode, billed_shots, and wall-clock execution_time_s",
            "6-component C_total accounting: C_encode, C_quantum, C_qubo, C_linear, C_classical, C_IO",
        ],
        "falsifiers": [
            "If authoritative used_shots_after - used_shots_before > 9500, campaign is invalid",
            "If live 336Q canary endianness fails or contradicts 2Q endianness, halt before S1",
            "If coherent memory fails to beat EB-best on S1 (95% CI includes 0), reject Regime-I separation claim",
            "If sub-budget [3,3,3] fails to beat single-call raw linear solve at 3x-4x higher shots, reject Theorem 2 hardware claim",
            "If Regime-II QMemNet fails to match DequantizedClassicalSurrogate or classical baselines, report hardware noise gap or parity honestly without inflating claims",
        ],
        "success_failure_rules": {
            "pass_criteria": (
                "All 6 suites complete with real SHA-256 live Planck 2 receipts, zero secrets leaked, authoritative total shots <= 9500, "
                "all 7 q1-research-os audit validators pass, and every claim is bounded strictly to verified evidence (including negative controls and parity)."
            ),
            "failure_policy": "Preserve and report all negative results, hardware noise gaps, and parity outcomes transparently; never cherry-pick or retune on test data.",
        },
        "claim_map": {
            "C1": ["RQ1"],
            "C2": ["RQ1"],
            "C3": ["RQ2"],
            "C4": ["RQ2"],
            "C5": ["RQ3"],
            "C6": ["RQ4"],
            "C7": ["RQ4"],
        },
    }


def freeze_contract() -> Path:
    contract = build_frozen_experiment_contract()
    p1 = RESULTS_DIR / "experiment_contract.json"
    p2 = AUDITS_DIR / "experiment_contract.json"
    write_json(p1, contract)
    write_json(p2, contract)
    return p1


if __name__ == "__main__":
    out = freeze_contract()
    print(f"[Contract Frozen] {out}")
