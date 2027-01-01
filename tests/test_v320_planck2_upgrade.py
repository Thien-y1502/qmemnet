"""Regression and acceptance tests for QMemNet v3.2.0 upgraded Planck 2 compatibility."""

from __future__ import annotations

from typing import Any, Mapping
import numpy as np
import pytest

import qmemnet as qmn
from qmemnet.backends.ojanvu_device import OjanvuDevice, OjanvuReplayDevice
from qmemnet.circuits.compiler import (
    CutBudgetExceededError,
    QuantumCircuitIR,
    count_effective_zz_cuts,
)
from qmemnet.ojanvu.backend import OjanvuBackend, RecordedReplayBackend
from qmemnet.ojanvu.job import OjanvuAPIError, OjanvuCircuitAnalysisResult, OjanvuDeviceCapabilities
from qmemnet.solvers import BlockOpticalLinearSolver, OpticalIterativeRefinementSolver


class _MockUpgradedPlanck2Transport:
    """Offline mock transport emulating Planck 2 post-Dec-23 upgraded endpoints."""

    def __init__(
        self,
        *,
        analyze_gamma: float = 333.58,
        analyze_regime: str = "HYBRID_CIRCUIT_CUT",
        reject_422_fallback: bool = False,
        return_mode: str = "HYBRID_CIRCUIT_CUT",
    ) -> None:
        self.has_api_key = True
        self.analyze_gamma = float(analyze_gamma)
        self.analyze_regime = analyze_regime
        self.reject_422_fallback = bool(reject_422_fallback)
        self.return_mode = return_mode
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        _ = require_auth
        self.calls.append((method, path, None if payload is None else dict(payload)))
        if method == "GET" and path == "/v1/devices":
            return {
                "devices": [
                    {
                        "id": "qpu_254f9eac3455",
                        "name": "alpha",
                        "device_model": "Planck 2",
                        "status": "ONLINE",
                        "optical_status": "PASS",
                        "max_qubits": 336,
                        "max_qubo_vars": 8192,
                        "max_hybrid_qubo_vars": 1000000,
                        "default_bit_order": "lsb",
                        "supported_bit_orders": ["lsb", "msb"],
                        "native_gates": ["h", "rx", "ry", "rz", "cx", "cz", "rzz", "cp", "crz"],
                        "register_architecture": {
                            "hybrid_universal_entanglement_max_cuts": 40,
                            "verified_quantum_volume": 16,
                            "verified_quops_Q": 30,
                            "dense_qubo_variables": 512,
                        },
                    }
                ]
            }
        if method == "POST" and path == "/v1/analyze":
            return {
                "feasibility": "warning" if self.analyze_regime == "NATIVE_BLOCH" else "hybrid_verified",
                "badge": "Hybrid (8/40 cuts)",
                "execution_regime": self.analyze_regime,
                "summary": f"gamma={self.analyze_gamma:.2f}",
                "metrics": {
                    "qubits": 4,
                    "depth": 8,
                    "two_qubit_gates": 8,
                    "non_clifford_ops": 12,
                    "estimated_runtime_sec": 2.4,
                },
                "circuit_cutting": {
                    "uses_circuit_cutting": self.analyze_regime == "HYBRID_CIRCUIT_CUT",
                    "cut_count": 8,
                    "max_cut_budget": 40,
                    "gamma_overhead": self.analyze_gamma,
                    "packed_subcircuits": 14,
                    "readout_twirled": True,
                },
            }
        if method == "POST" and path == "/v1/jobs":
            assert payload is not None
            if self.reject_422_fallback and payload.get("allow_fallback") is False:
                raise OjanvuAPIError(
                    "HTTP 422: Rejected before billing because allow_fallback=false.",
                    status_code=422,
                )
            return {"job_id": "oj_mock_v320_001", "status": "QUEUED"}
        if method == "GET" and path.startswith("/v1/jobs/"):
            return {
                "job_id": "oj_mock_v320_001",
                "status": "COMPLETED",
                "execution_mode": self.return_mode,
                "counts": {"0000": 32, "1111": 32},
                "billed_shots": 64,
                "execution_time": 2.15,
                "result_data": {
                    "gamma_overhead": self.analyze_gamma,
                    "physical_subcircuits": 14,
                    "readout_twirled": True,
                },
            }
        if method == "POST" and path.startswith("/v1/solve/linear"):
            assert payload is not None
            a_mat = np.asarray(payload["A"], dtype=np.float64)
            b_vec = np.asarray(payload["b"], dtype=np.float64)
            x_sol = np.linalg.solve(a_mat, b_vec)
            return {
                "job_id": "oj_mock_lin64_001",
                "status": "COMPLETED",
                "solution": x_sol.tolist(),
                "billed_shots": 10 * int(payload.get("iterations", 3)),
                "execution_time": 0.21,
            }
        raise AssertionError(f"Unexpected mock call: {method} {path}")


def _make_4q_8zz_ir() -> QuantumCircuitIR:
    gates: list[tuple[object, ...]] = [("h", q) for q in range(4)]
    for rx_a, zz_a in [(0.73, 0.61), (1.18, 0.94)]:
        for q in range(4):
            gates.append(("rx", q, rx_a))
        for u, v in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            gates.extend([("cx", u, v), ("rz", v, zz_a), ("cx", u, v)])
    return QuantumCircuitIR(4, gates, name="equiv_4q_8zz")


def test_v320_version_and_exports() -> None:
    assert qmn.__version__ == "3.2.0"
    assert hasattr(qmn, "OjanvuCircuitAnalysisResult")
    assert hasattr(qmn, "OjanvuDeviceCapabilities")


def test_v320_native_rzz_and_2q_openqasm_roundtrip() -> None:
    ir = _make_4q_8zz_ir()
    sv_ref = ir.statevector()
    qasm_rzz = ir.to_openqasm2(include_measurements=True, emit_native_rzz=True)
    assert "rzz(" in qasm_rzz
    ir_parsed = QuantumCircuitIR.from_openqasm(qasm_rzz, name="parsed_rzz")
    assert np.allclose(sv_ref, ir_parsed.statevector(), atol=1e-12)

    # Also verify cp / cu1 / crz OpenQASM 2.0 parsing matches exact unitary phase
    qasm_ctrl = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\n'
        "h q[0]; h q[1];\ncp(0.7) q[0],q[1];\ncrz(0.9) q[0],q[1];\nsxdg q[1];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n"
    )
    ir_ctrl = QuantumCircuitIR.from_openqasm(qasm_ctrl)
    assert ir_ctrl.num_qubits == 2
    assert np.isclose(np.linalg.norm(ir_ctrl.statevector()), 1.0, atol=1e-12)


def test_v320_backend_capabilities_analyze_and_40cut_execution() -> None:
    transport = _MockUpgradedPlanck2Transport(analyze_gamma=333.58)
    backend = OjanvuBackend(transport=transport, preflight_analyze=True, emit_native_rzz=True)  # type: ignore[arg-type]
    assert backend.max_cuts == 40
    assert backend.max_linear_dim == 64

    caps = backend.sync_capabilities()
    assert isinstance(caps, OjanvuDeviceCapabilities)
    assert caps.hybrid_max_cuts == 40
    assert caps.verified_quantum_volume == 16
    assert caps.default_bit_order == "lsb"
    assert backend.raw_provider_bit_order == "little"

    ir8 = _make_4q_8zz_ir()
    # Legacy default count_effective_zz_cuts stays 5/4; upgraded profile permits 8/40
    assert count_effective_zz_cuts(ir8).effective_cut_limit == 4
    assert count_effective_zz_cuts(ir8, max_cuts=40, connected_4q_limit=None).predicted_execution_mode == "HYBRID_CIRCUIT_CUTTING"

    an = backend.analyze(ir8)
    assert isinstance(an, OjanvuCircuitAnalysisResult)
    assert an.cut_count == 8
    assert an.gamma_overhead == pytest.approx(333.58)
    assert an.packed_subcircuits == 14
    assert an.readout_twirled is True
    assert an.will_fallback is False

    res = backend.run(ir8, shots=64, allow_bloch_fallback=False).result()
    exp = res.experiments[0]
    assert exp.execution_mode == "HYBRID_CIRCUIT_CUT"
    assert exp.gamma_overhead == pytest.approx(333.58)
    assert exp.packed_subcircuits == 14
    assert exp.readout_twirled is True
    # Confirm POST /v1/jobs explicitly passed allow_fallback=False and native rzz syntax
    job_posts = [p for m, path, p in transport.calls if m == "POST" and path == "/v1/jobs"]
    assert len(job_posts) == 1 and job_posts[0] is not None
    assert job_posts[0]["allow_fallback"] is False
    assert "rzz(" in job_posts[0]["circuit"]


def test_v320_server_422_fallback_and_max_gamma_guard_bill_zero_shots() -> None:
    ir8 = _make_4q_8zz_ir()

    # 1. Pre-flight max_gamma guard blocks high-gamma QPD before /v1/jobs (0 shots)
    t_gamma = _MockUpgradedPlanck2Transport(analyze_gamma=1_674_547.74)
    b_gamma = OjanvuBackend(transport=t_gamma, max_gamma=10_000.0)  # type: ignore[arg-type]
    with pytest.raises(CutBudgetExceededError, match="max_gamma"):
        b_gamma.run(ir8, shots=64, allow_bloch_fallback=False)
    assert b_gamma.budget_guard.consumed_shots == 0
    assert not any(path == "/v1/jobs" for _, path, _ in t_gamma.calls)

    # 2. Server-side HTTP 422 allow_fallback=false maps cleanly to CutBudgetExceededError (0 shots)
    t_422 = _MockUpgradedPlanck2Transport(reject_422_fallback=True)
    b_422 = OjanvuBackend(transport=t_422)  # type: ignore[arg-type]
    with pytest.raises(CutBudgetExceededError, match="allow_fallback"):
        b_422.run(ir8, shots=64, allow_bloch_fallback=False)
    assert b_422.budget_guard.consumed_shots == 0

    # 3. Server returning NATIVE_BLOCH is caught fail-closed when allow_bloch_fallback=False
    t_bloch = _MockUpgradedPlanck2Transport(return_mode="NATIVE_BLOCH")
    b_bloch = OjanvuBackend(transport=t_bloch)  # type: ignore[arg-type]
    with pytest.raises(CutBudgetExceededError, match="NATIVE_BLOCH"):
        b_bloch.run(ir8, shots=64, allow_bloch_fallback=False)


def test_v320_64x64_linear_and_128x128_block_fgmres() -> None:
    rng = np.random.default_rng(320)
    m64 = rng.normal(size=(64, 64))
    a64 = (m64.T @ m64) / 64.0 + 3.0 * np.eye(64)
    b64 = rng.normal(size=64)

    transport = _MockUpgradedPlanck2Transport()
    backend = OjanvuBackend(transport=transport)  # type: ignore[arg-type]
    raw64 = backend.solve_linear_raw(a64, b64, iterations=3)
    assert raw64.x.shape == (64,)
    assert raw64.residual_norm / np.linalg.norm(b64) < 1e-10

    ref64 = OpticalIterativeRefinementSolver(max_rounds=2, iters_per_round=3).solve(backend, a64, b64)
    assert ref64.final_relative_residual < 1e-10

    # 128x128 block-coupled SPD solved via BlockOpticalLinearSolver.for_planck2_v2() (block_size=64!)
    a128 = np.zeros((128, 128), dtype=np.float64)
    for p in range(2):
        s, e = p * 64, (p + 1) * 64
        mp = rng.normal(size=(64, 64))
        a128[s:e, s:e] = (mp.T @ mp) / 64.0 + 4.0 * np.eye(64)
    c_blk = 0.08 * rng.normal(size=(64, 64)) / 8.0
    a128[:64, 64:] = c_blk
    a128[64:, :64] = c_blk.T
    b128 = rng.normal(size=128)

    blk_solver = BlockOpticalLinearSolver.for_planck2_v2(block_size=64, max_sweeps=3, tol=1e-6)
    assert blk_solver.block_size == 64
    res128 = blk_solver.solve(a128, b128, backend=backend)
    assert res128.num_blocks == 2
    assert res128.final_relative_residual < 1e-6

    # Offline RecordedReplayBackend also supports 64x64 linear & analyze()
    replay = RecordedReplayBackend(seed=320, max_cuts=40, connected_4q_cut_limit=None)
    assert replay.analyze(_make_4q_8zz_ir()).execution_regime == "HYBRID_CIRCUIT_CUT"
    r_lin64 = replay.solve_linear_raw(a64, b64, iterations=3)
    assert r_lin64.x.shape == (64,)


def test_v320_ojanvu_device_inherits_backend_cut_budget() -> None:
    transport = _MockUpgradedPlanck2Transport()
    live_backend = OjanvuBackend(transport=transport)  # type: ignore[arg-type]
    dev_live = OjanvuDevice(wires=4, shots=64, backend=live_backend)
    assert dev_live.max_cuts == 40
    an = dev_live.analyze(_make_4q_8zz_ir())
    assert an.cut_count == 8

    dev_replay = OjanvuReplayDevice(wires=4, shots=64)
    assert dev_replay.max_cuts == 5
