"""Regression tests for QMemNet v3.0.1 live Planck 2 hardware safeguards."""

from __future__ import annotations

from typing import Any, Mapping
import numpy as np
import pytest

import qmemnet as qmn
from qmemnet.circuits.compiler import (
    CutBudgetExceededError,
    QuantumCircuitIR,
    count_effective_zz_cuts,
)
from qmemnet.ojanvu.backend import OjanvuBackend, RecordedReplayBackend
from qmemnet.solvers import BlockOpticalLinearSolver, OpticalIsingSolver


class _CapturingIsingTransport:
    """Offline mock transport capturing exact wire payloads sent to /v1/solve/ising."""

    def __init__(self, *, server_negates: bool = True) -> None:
        self.has_api_key = True
        self.server_negates = server_negates
        self.captured_payloads: list[dict[str, Any]] = []

    def request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        _ = (method, path, require_auth)
        assert payload is not None
        self.captured_payloads.append(dict(payload))
        j_wire = np.asarray(payload["J"], dtype=np.float64)
        h_wire = np.asarray(payload["h"], dtype=np.float64)
        n = h_wire.size
        # Exhaustively find optimal spin config under the server's objective
        best_s = None
        best_obj = float("inf")
        for mask in range(1 << n):
            s = np.array([1 if (mask >> i) & 1 else -1 for i in range(n)], dtype=np.float64)
            raw_val = float(s @ j_wire @ s + np.dot(h_wire, s))
            obj = -raw_val if self.server_negates else raw_val
            if obj < best_obj:
                best_obj = obj
                best_s = s.astype(int).tolist()
        return {
            "job_id": "oj_mock_ising_001",
            "status": "COMPLETED",
            "best_spins": best_s,
            "billed_shots": int(payload.get("shots", 20)),
        }


def test_v301_ising_wire_negation_default_and_override() -> None:
    """OjanvuBackend.solve_ising compensates Planck 2's -s^T J s - h^T s sign by default."""
    # Antiferromagnetic 4-spin ring: minimizing +s^T J s requires alternating spins (+1,-1,+1,-1)
    j_ring = np.array(
        [
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    h_vec = np.array([-0.2, 0.2, -0.2, 0.2], dtype=np.float64)

    # 1. Default OjanvuBackend (ising_energy_convention="negated") against negating Planck 2 server
    transport_neg = _CapturingIsingTransport(server_negates=True)
    backend_neg = OjanvuBackend(transport=transport_neg)  # type: ignore[arg-type]
    assert backend_neg.ising_energy_convention == "negated"
    res = backend_neg.solve_ising(j_ring, h_vec, shots=20)
    sent = transport_neg.captured_payloads[-1]
    assert np.allclose(sent["J"], -j_ring)
    assert np.allclose(sent["h"], -h_vec)
    # Exact ground state [+1, -1, +1, -1] gives s^T J s = -4.0, h^T s = -0.8 -> -4.8
    assert res.energy == pytest.approx(-4.8, abs=1e-9)

    # 2. OpticalIsingSolver on OjanvuBackend must NOT double-negate
    solver = OpticalIsingSolver(shots=20, local_polish=False)
    res_solver = solver.solve(0.5 * (j_ring + j_ring.T), h_vec, backend=backend_neg)
    assert res_solver.energy == pytest.approx(-4.8, abs=1e-9)

    # 3. Opt-out to hardware_convention="minimize" if Ojanvu updates server to +s^T J s + h^T s
    transport_std = _CapturingIsingTransport(server_negates=False)
    backend_std = OjanvuBackend(transport=transport_std, ising_energy_convention="minimize")  # type: ignore[arg-type]
    res_std = backend_std.solve_ising(j_ring, h_vec, shots=20)
    sent_std = transport_std.captured_payloads[-1]
    assert np.allclose(sent_std["J"], j_ring)
    assert np.allclose(sent_std["h"], h_vec)
    assert res_std.energy == pytest.approx(-4.8, abs=1e-9)


def test_v301_connected_4q_cut_ceiling_and_zero_angle_stripping() -> None:
    """Connected-4Q non-Clifford circuits enforce k_eff <= 4; zero-angle CX-RZ(0)-CX strips cleanly."""
    # 1. Zero-angle CX-RZ(0)-CX sandwich must strip cleanly in lower_to_planck2_basis()
    ir_zero = QuantumCircuitIR(
        4,
        [
            ("ry", 0, 0.3),
            ("cx", 0, 1),
            ("rz", 1, 0.0),
            ("cx", 0, 1),
            ("cx", 1, 2),
            ("rz", 2, 0.4),
            ("cx", 1, 2),
        ],
        name="zero_angle_strip",
    )
    lowered = ir_zero.lower_to_planck2_basis()
    assert ("rz", 1, 0.0) not in lowered.gates
    assert len(lowered.gates) == 4  # ry(0), cx(1,2), rz(2), cx(1,2)
    assert count_effective_zz_cuts(ir_zero).effective_cuts == 1

    # 2. Connected 4Q circuit with k_eff = 5 must trigger effective_cut_limit=4 and fail-closed
    gates_conn4_k5 = [
        ("ry", 0, 0.35),
        ("cx", 0, 1), ("rz", 1, 0.2), ("cx", 0, 1),  # cut 1
        ("cx", 1, 2), ("rz", 2, 0.2), ("cx", 1, 2),  # cut 2
        ("cx", 2, 3), ("rz", 3, 0.2), ("cx", 2, 3),  # cut 3
        ("cx", 0, 3), ("rz", 3, 0.2), ("cx", 0, 3),  # cut 4
        ("cx", 0, 2), ("rz", 2, 0.2), ("cx", 0, 2),  # cut 5
    ]
    ir_k5 = QuantumCircuitIR(4, gates_conn4_k5, name="conn4_k5")
    an_k5 = count_effective_zz_cuts(ir_k5)
    assert an_k5.effective_cuts == 5
    assert an_k5.max_connected_component_size == 4
    assert an_k5.effective_cut_limit == 4
    assert an_k5.predicted_execution_mode == "NATIVE_BLOCH_FALLBACK"

    replay = RecordedReplayBackend(seed=1)
    with pytest.raises(CutBudgetExceededError):
        replay.run(ir_k5, shots=32, allow_bloch_fallback=False)

    # 3. Connected 4Q circuit with k_eff = 4 must pass HYBRID_CIRCUIT_CUTTING
    ir_k4 = QuantumCircuitIR(4, gates_conn4_k5[:-3], name="conn4_k4")
    an_k4 = count_effective_zz_cuts(ir_k4)
    assert an_k4.effective_cuts == 4
    assert an_k4.predicted_execution_mode == "HYBRID_CIRCUIT_CUTTING"
    res_k4 = replay.run(ir_k4, shots=32, allow_bloch_fallback=False).result()
    assert res_k4.experiments[0].execution_mode == "HYBRID_CIRCUIT_CUTTING"

    # 4. Five disjoint 2Q pairs (total k_eff = 5, max component = 2) retain global limit 5
    gates_disconn_k5 = [
        ("ry", 0, 0.3),
        ("cx", 0, 1), ("rz", 1, 0.2), ("cx", 0, 1),  # cut 1
        ("cx", 2, 3), ("rz", 3, 0.3), ("cx", 2, 3),  # cut 2
        ("cx", 4, 5), ("rz", 5, 0.4), ("cx", 4, 5),  # cut 3
        ("cx", 6, 7), ("rz", 7, 0.2), ("cx", 6, 7),  # cut 4
        ("cx", 8, 9), ("rz", 9, 0.5), ("cx", 8, 9),  # cut 5
    ]
    ir_disc = QuantumCircuitIR(10, gates_disconn_k5, name="disconn_k5")
    an_disc = count_effective_zz_cuts(ir_disc)
    assert an_disc.effective_cuts == 5
    assert an_disc.max_connected_component_size == 2
    assert an_disc.effective_cut_limit == 5
    assert an_disc.predicted_execution_mode == "HYBRID_CIRCUIT_CUTTING"


def test_v301_calibrated_optical_linear_defaults() -> None:
    """BlockOpticalLinearSolver defaults to Planck 2 calibrated 13x13 tiling & 3-iter sub-budget."""
    assert qmn.__version__ == "3.0.1"
    solver = BlockOpticalLinearSolver()
    assert solver.block_size == 13
    assert solver.iters_per_round == 3
    assert solver.symmetric_sweep is False

    # Solve D = 52 using default settings on RecordedReplayBackend
    rng = np.random.default_rng(301)
    m_mat = rng.normal(size=(52, 52))
    a_mat = (m_mat.T @ m_mat) / 52.0 + 4.0 * np.eye(52)
    x_true = rng.normal(size=52)
    b_vec = a_mat @ x_true

    replay = RecordedReplayBackend(seed=301)
    res_blk = solver.solve(a_mat, b_vec, backend=replay)
    assert res_blk.block_size == 13
    assert res_blk.num_blocks == 4
    assert res_blk.final_relative_residual < 1e-5

    # Default solve_linear sub-budget schedule [3,3,3] -> <= 90 billed shots
    a10 = a_mat[:10, :10]
    b10 = b_vec[:10]
    res_lin = replay.solve_linear(a10, b10)
    assert res_lin.billed_shots <= 90
    assert res_lin.final_relative_residual < 1e-6
