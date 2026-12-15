"""Pre-flight live Planck 2 calibration (<= 80 shots total, zero secrets).

Checks:
1. GET /v1/health, GET /v1/devices, GET /v1/auth/me (sanitized quota fields only).
2. 2Q bit-order canary (X q[0], 16 shots) — inspects RAW bitstrings before normalization.
3. 336Q bit-order canary (X q[0]; X q[1]; X q[5], 16 shots) — verifies newly flashed 336Q firmware & endianness.
4. Minimal iterations probe on POST /v1/solve/linear (8x8 SPD, iterations=3, fallback 5) + authoritative quota delta.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from qmemnet.circuits.compiler import QuantumCircuitIR
from qmemnet.ojanvu import OjanvuProvider
from qmemnet.ojanvu.backend import _extract_billed_shots, _extract_embedded_qasm_result, _extract_execution_mode
from qmemnet.ojanvu.job import redact_secret

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results_v2"
OUT_PATH = RESULTS_DIR / "preflight_calibration.json"


def _submit_raw_circuit(backend: Any, ir: QuantumCircuitIR, shots: int, name: str) -> dict[str, Any]:
    qasm2 = ir.to_openqasm2(include_measurements=True)
    backend.budget_guard.check_available(shots, endpoint="/v1/jobs")
    submit = backend.transport.request_json(
        "POST",
        "/v1/jobs",
        payload={"name": name, "circuit": qasm2, "shots": int(shots), "priority": 1},
    )
    jid = str(submit.get("job_id") or submit.get("id") or "")
    detail = backend._poll_job(jid, timeout_s=backend.timeout_s)
    billed = _extract_billed_shots(detail, shots)
    backend.budget_guard.record(billed, endpoint="/v1/jobs", job_id=jid)

    raw_res_blob = detail.get("raw_result") or (detail.get("result") or {}).get("raw_result")
    embedded = _extract_embedded_qasm_result(raw_res_blob)
    exec_mode = _extract_execution_mode(detail, embedded, "UNKNOWN")
    raw_counts = (
        detail.get("counts")
        or (detail.get("result") or {}).get("counts")
        or embedded.get("counts")
        or {}
    )
    return {
        "job_id": jid,
        "num_qubits": ir.num_qubits,
        "requested_shots": int(shots),
        "reported_billed_shots": int(billed),
        "execution_mode": exec_mode,
        "raw_counts": {str(k): int(v) for k, v in raw_counts.items()},
    }


def _detect_endianness(raw_counts: dict[str, int], num_qubits: int, flipped_wires: list[int]) -> dict[str, Any]:
    expected_little = ["0"] * num_qubits
    expected_big = ["0"] * num_qubits
    for w in flipped_wires:
        expected_little[num_qubits - 1 - w] = "1"
        expected_big[w] = "1"
    s_little = "".join(expected_little)
    s_big = "".join(expected_big)

    c_little = int(raw_counts.get(s_little, 0))
    c_big = int(raw_counts.get(s_big, 0))
    total = sum(raw_counts.values())
    top_keys = sorted(raw_counts.items(), key=lambda kv: -kv[1])[:5]
    top_one_indices = [
        {
            "bitstring_len": len(k),
            "count": v,
            "ones_from_left_idx": [i for i, ch in enumerate(k) if ch == "1"],
            "ones_from_right_idx": [len(k) - 1 - i for i, ch in enumerate(k) if ch == "1"],
        }
        for k, v in top_keys
    ]
    if c_little > c_big:
        detected = "little"
    elif c_big > c_little:
        detected = "big"
    else:
        detected = "ambiguous"
    return {
        "detected_bit_order": detected,
        "flipped_wires": flipped_wires,
        "count_matching_little": c_little,
        "count_matching_big": c_big,
        "total_counts": total,
        "top_keys_summary": top_one_indices,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.is_file():
        print(f"[Preflight] Already cached at {OUT_PATH}; skipping live spend.")
        return 0

    provider = OjanvuProvider(max_session_shots=200)
    try:
        health = provider.health()
        devices = provider.devices()
        q_start = provider.quota()
        print(
            f"[Preflight] Auth/Me before: used={q_start['used_shots']}, "
            f"quota={q_start['effective_quota']}, remaining={q_start['remaining_shots']}"
        )

        backend = provider.get_backend("planck2", enable_cache=False)

        # 1. 2Q bit-order canary (X q[0], 16 shots)
        ir_2q = QuantumCircuitIR(2, [("x", 0)], name="v2_preflight_2q_canary")
        c2 = _submit_raw_circuit(backend, ir_2q, shots=16, name="v2_preflight_2q_canary")
        q_after_2q = provider.quota()
        c2["auth_me_delta_shots"] = int(q_after_2q["used_shots"]) - int(q_start["used_shots"])
        c2["endian_analysis"] = _detect_endianness(c2["raw_counts"], 2, [0])
        print(
            f"[Preflight 2Q] job={c2['job_id']} mode={c2['execution_mode']} "
            f"endian={c2['endian_analysis']['detected_bit_order']} "
            f"delta_shots={c2['auth_me_delta_shots']} raw={c2['raw_counts']}"
        )

        # 2. 336Q bit-order canary (X q[0]; X q[1]; X q[5], 16 shots)
        ir_336 = QuantumCircuitIR(336, [("x", 0), ("x", 1), ("x", 5)], name="v2_preflight_336q_canary")
        c336 = _submit_raw_circuit(backend, ir_336, shots=16, name="v2_preflight_336q_canary")
        q_after_336 = provider.quota()
        c336["auth_me_delta_shots"] = int(q_after_336["used_shots"]) - int(q_after_2q["used_shots"])
        c336["endian_analysis"] = _detect_endianness(c336["raw_counts"], 336, [0, 1, 5])
        print(
            f"[Preflight 336Q] job={c336['job_id']} mode={c336['execution_mode']} "
            f"endian={c336['endian_analysis']['detected_bit_order']} "
            f"delta_shots={c336['auth_me_delta_shots']} "
            f"top={c336['endian_analysis']['top_keys_summary'][:2]}"
        )

        # 3. Minimal iterations probe on /v1/solve/linear (8x8 SPD, iterations=3, fallback 5)
        rng = np.random.default_rng(20261215)
        q_orth, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        a_mat = q_orth @ np.diag(np.geomspace(1.0, 20.0, 8)) @ q_orth.T
        a_mat = a_mat / float(np.max(np.abs(a_mat)))
        x_true = rng.uniform(-1.0, 1.0, size=8)
        b_vec = a_mat @ x_true
        b_vec = b_vec / float(np.max(np.abs(b_vec)))
        x_true_scaled = np.linalg.solve(a_mat, b_vec)

        linear_probe: dict[str, Any] = {}
        q_pre_lin = provider.quota()
        for cand_iters in (3, 5):
            try:
                lres = backend.solve_linear_raw(
                    a_mat,
                    b_vec,
                    iterations=cand_iters,
                    name=f"v2_preflight_lin_it{cand_iters}",
                )
                q_post_lin = provider.quota()
                delta_lin = int(q_post_lin["used_shots"]) - int(q_pre_lin["used_shots"])
                rel_res = float(np.linalg.norm(b_vec - a_mat @ lres.x) / np.linalg.norm(b_vec))
                sol_err = float(np.linalg.norm(lres.x - x_true_scaled) / np.linalg.norm(x_true_scaled))
                linear_probe = {
                    "accepted_iterations": cand_iters,
                    "job_id": lres.job_id,
                    "reported_billed_shots": int(lres.billed_shots),
                    "auth_me_delta_shots": delta_lin,
                    "shots_per_iteration": round(delta_lin / float(cand_iters), 4),
                    "relative_residual": rel_res,
                    "solution_rel_error": sol_err,
                    "execution_time_s": lres.execution_time_s,
                }
                print(
                    f"[Preflight Linear] iters={cand_iters} ACCEPTED job={lres.job_id} "
                    f"delta_shots={delta_lin} rel_res={rel_res:.3e} sol_err={sol_err:.3e}"
                )
                break
            except Exception as exc:
                print(f"[Preflight Linear] iters={cand_iters} rejected: {exc}")
                linear_probe[f"rejected_iters_{cand_iters}"] = str(exc)

        q_end = provider.quota()
        total_delta = int(q_end["used_shots"]) - int(q_start["used_shots"])
        print(f"[Preflight Done] Total authoritative shots spent = {total_delta}")

        # Keep device info sanitized
        sanitized_devices = [
            {
                "id": d.get("id"),
                "name": d.get("name"),
                "device_model": d.get("device_model"),
                "lab_name": d.get("lab_name"),
                "status": d.get("status"),
                "max_qubits": d.get("max_qubits"),
                "max_qubo_vars": d.get("max_qubo_vars"),
            }
            for d in devices
            if isinstance(d, dict)
        ]

        out = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "health": health,
            "devices": sanitized_devices,
            "auth_me_before": {
                "effective_quota": q_start["effective_quota"],
                "used_shots": q_start["used_shots"],
                "remaining_shots": q_start["remaining_shots"],
            },
            "auth_me_after_preflight": {
                "effective_quota": q_end["effective_quota"],
                "used_shots": q_end["used_shots"],
                "remaining_shots": q_end["remaining_shots"],
            },
            "preflight_total_billed_shots": total_delta,
            "canary_2q": {k: v for k, v in c2.items() if k != "raw_counts"},
            "canary_2q_raw_counts": c2["raw_counts"],
            "canary_336q": {k: v for k, v in c336.items() if k != "raw_counts"},
            "linear_probe": linear_probe,
        }
        OUT_PATH.write_text(redact_secret(json.dumps(out, indent=2)) + "\n", encoding="utf-8")
        return 0
    finally:
        provider.close()


if __name__ == "__main__":
    raise SystemExit(main())
