"""Resume-safe Orchestrator for the Frozen 6-Suite Live Ojanvu Planck 2 QMemNet v2.0 Campaign.

Usage:
    python benchmarks/run_planck2_v2_campaign.py --suite s1
    python benchmarks/run_planck2_v2_campaign.py --suite all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Ensure benchmarks/ sibling helpers are importable regardless of cwd
_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from v2_common import (
    FIXTURE_PATH,
    HARD_SHOT_CAP,
    RESULTS_DIR,
    is_suite_done,
    load_suite_checkpoint,
    open_guarded_provider,
    save_suite_checkpoint,
)
from v2_contract import freeze_contract
from v2_suites_s1_s3 import run_suite_s1, run_suite_s2, run_suite_s3
from v2_suites_s4_s6 import run_suite_s4, run_suite_s5, run_suite_s6


_SUITE_RUNNERS = {
    "s1": run_suite_s1,
    "s2": run_suite_s2,
    "s3": run_suite_s3,
    "s4": run_suite_s4,
    "s5": run_suite_s5,
    "s6": run_suite_s6,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute QMemNet v2.0 Frozen Live Planck 2 Campaign (<= 9,500 shots)")
    ap.add_argument(
        "--suite",
        required=True,
        choices=["s1", "s2", "s3", "s4", "s5", "s6", "all"],
        help="Suite to run (checks suite_sX_done.json so completed suites never double-spend shots)",
    )
    args = ap.parse_args(argv)

    # Ensure experiment_contract.json is frozen BEFORE executing any live suite
    contract_path = RESULTS_DIR / "experiment_contract.json"
    if not contract_path.is_file():
        freeze_contract()

    target_suites = ["s1", "s2", "s3", "s4", "s5", "s6"] if args.suite == "all" else [args.suite]
    pending = [s for s in target_suites if not is_suite_done(s)]
    if not pending:
        print(f"[Campaign] Requested suite(s) {target_suites} already completed & checkpointed; 0 shots spent.")
        return 0

    provider, backend, budget_info = open_guarded_provider()
    print(
        f"[Campaign Guard] base_used={budget_info['campaign_base_used_shots']} | "
        f"current_used={budget_info['current_used_shots']} | "
        f"already_spent={budget_info['already_spent_shots']}/{HARD_SHOT_CAP} | "
        f"remaining_cap={budget_info['remaining_campaign_cap']} | bit_order={budget_info['calibrated_bit_order']}"
    )

    try:
        for sid in pending:
            runner = _SUITE_RUNNERS[sid]
            summary = runner(provider, backend)
            save_suite_checkpoint(sid, summary)
            # Export sanitized zero-secret live receipts incrementally to replay fixture
            backend.export_replay_fixture(FIXTURE_PATH)

            q_chk = provider.quota()
            cum_spent = int(q_chk["used_shots"]) - int(budget_info["campaign_base_used_shots"])
            print(
                f"[Checkpoint Saved] suite_{sid}_done.json | "
                f"cumulative_campaign_shots={cum_spent}/{HARD_SHOT_CAP} (remaining={HARD_SHOT_CAP - cum_spent})"
            )
            if cum_spent > HARD_SHOT_CAP:
                raise RuntimeError(f"HARD SHOT CAP BREACHED: {cum_spent} > {HARD_SHOT_CAP}")
    finally:
        provider.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
