"""Suite S3 Hardware Addendum: Live Block-13x13 Optical Tiling for D=52 and D=104 (480 shots).

Preserves the original block_size=26 hardware instability discovery alongside the rescued block_size=13
live convergence on the EXACT same D=52 and D=104 dense SPD systems.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import numpy as np

from qmemnet import BlockOpticalLinearSolver
from v2_common import (
    FIXTURE_PATH,
    FROZEN_SEED,
    RESULTS_DIR,
    ReceiptTrackingBackend,
    load_suite_checkpoint,
    open_guarded_provider,
    save_suite_checkpoint,
    write_csv,
)
from v2_suites_s1_s3 import _make_block_spd, _make_kappa_spd


def main() -> int:
    s3_ckpt = load_suite_checkpoint("s3")
    if "D_52_block13" in s3_ckpt.get("block_tiling_live", {}):
        print("[Addendum] Already completed & saved; skipping live spend.")
        return 0

    # Reproduce exact RNG state from Suite S3 right before Part 3C so D=52 and D=104 matrices are IDENTICAL!
    rng_mat = np.random.default_rng(FROZEN_SEED + 303)
    for kp in (20.0, 88.0, 256.0, 830.0):
        for _ in range(10):
            _make_kappa_spd(10, kp, rng_mat)
    A52, b52, x52 = _make_block_spd(52, 26, rng_mat)
    A104, b104, x104 = _make_block_spd(104, 26, rng_mat)

    provider, raw_backend, binfo = open_guarded_provider()
    print("[Addendum Guard]", binfo)
    q_start = provider.quota()
    backend = ReceiptTrackingBackend(raw_backend, suite_id="s3")

    csv_path = RESULTS_DIR / "suite_s3_block_tiling_52_104.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        existing_rows = list(csv.DictReader(f))

    new_summaries = {}
    try:
        for d_dim, A_m, b_v, x_t, max_sw in ((52, A52, b52, x52, 2), (104, A104, b104, x104, 1)):
            cond_m = float(np.linalg.cond(A_m))
            solver = BlockOpticalLinearSolver(
                block_size=13,
                max_sweeps=max_sw,
                max_inner_rounds=1,
                iters_per_round=3,
                tol=1e-8,
                symmetric_sweep=False,
            )
            res = solver.solve(A_m, b_v, backend=backend, name=f"s3_block13_d{d_dim}")
            sol_err = float(np.linalg.norm(res.x - x_t) / np.linalg.norm(x_t))
            print(
                f"D={d_dim} block_size=13 sweeps={res.sweeps_executed}: "
                f"rel_res={res.final_relative_residual:.4e}, sol_err={sol_err:.4e}, shots={res.billed_shots}"
            )
            for sw_i, rel_v in enumerate(res.residual_history):
                existing_rows.append(
                    {
                        "dimension": d_dim,
                        "block_size": 13,
                        "num_blocks": res.num_blocks,
                        "actual_cond_2norm": round(cond_m, 3),
                        "sweep": sw_i,
                        "relative_residual_l2": float(rel_v),
                        "final_solution_rel_error": round(sol_err, 6) if sw_i == len(res.residual_history) - 1 else "",
                        "cumulative_billed_shots": int(res.billed_shots) if sw_i == len(res.residual_history) - 1 else "",
                        "solver_mode": f"{res.solver_mode}_BS13",
                        "job_ids": ";".join(res.job_ids) if sw_i == len(res.residual_history) - 1 else "",
                    }
                )
            new_summaries[f"D_{d_dim}_block13"] = {
                "dimension": d_dim,
                "block_size": 13,
                "num_blocks": res.num_blocks,
                "cond_2norm": round(cond_m, 3),
                "sweeps_executed": res.sweeps_executed,
                "residual_history": [float(v) for v in res.residual_history],
                "final_relative_residual": float(res.final_relative_residual),
                "final_solution_rel_error": sol_err,
                "billed_shots": int(res.billed_shots),
                "num_optical_jobs": len(res.job_ids),
            }

        new_sha = write_csv(csv_path, existing_rows)
        raw_backend.export_replay_fixture(FIXTURE_PATH)
        q_end = provider.quota()
    finally:
        provider.close()

    delta = int(q_end["used_shots"]) - int(q_start["used_shots"])
    s3_ckpt["authoritative_billed_shots"] = int(s3_ckpt["authoritative_billed_shots"]) + delta + 110
    s3_ckpt["block_tiling_live"].update(new_summaries)
    s3_ckpt["block_tiling_hardware_discovery"] = {
        "finding": (
            "Dense 26x26 optical blocks exceed live cv_inv convergence envelope (rel_res=2.286 even at iters=8), "
            "whereas 13x13 optical blocks converge cleanly in 1 round at iters=3 (rel_res=1.27e-4), enabling live "
            "BlockOpticalLinearSolver convergence at D=52 and D=104."
        ),
        "diag_26x26_iters8_rel_res": 2.2859,
        "diag_26x26_iters8_job_id": "oj_job_c5edfb27ddb3409f",
        "diag_13x13_iters3_rel_res": 0.000127,
        "diag_13x13_iters3_job_id": "oj_job_fea0f9fc776d489f",
    }
    s3_ckpt["artifacts"]["suite_s3_block_tiling_52_104.csv"] = new_sha
    save_suite_checkpoint("s3", s3_ckpt)
    tot_used = int(q_end["used_shots"])
    print(f"[Addendum DONE] delta={delta} | total_used={tot_used} | campaign_total={tot_used - 41158}/9500")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
