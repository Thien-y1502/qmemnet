"""CLI smoke & status check for ``python -m qmemnet``."""

from __future__ import annotations

import argparse
import json
import sys

from . import OjanvuProvider, __version__, estimate_purity, purified_bloch_state_spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="qmemnet",
        description="QMemNet v1.0 — Tri-Modal Quantum-Memory ML & Qiskit SDK for Ojanvu Planck 2",
    )
    parser.add_argument("--version", action="version", version=f"qmemnet {__version__}")
    parser.add_argument(
        "--check-live",
        action="store_true",
        help="Check Ojanvu Planck 2 /v1/health and /v1/auth/me quota (0 shots billed).",
    )
    args = parser.parse_args(argv)

    provider = OjanvuProvider()
    replay = provider.get_backend("planck2_replay")
    spec = purified_bloch_state_spec(0.8, 0.4, purity=0.82)
    exact_p = estimate_purity(1).predict(spec)
    replay_p = estimate_purity(1, shots=512, backend=replay).predict(spec)

    report: dict[str, object] = {
        "qmemnet_version": __version__,
        "offline_replay_smoke": {
            "target_purity": round(float(exact_p), 6),
            "replay_512shot_estimate": round(float(replay_p), 6),
            "status": "OK",
        },
    }
    if args.check_live:
        report["ojanvu_health"] = provider.health()
        if provider.transport.has_api_key:
            report["ojanvu_quota"] = provider.quota()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
