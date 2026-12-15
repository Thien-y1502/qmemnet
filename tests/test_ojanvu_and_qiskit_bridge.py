"""Unit tests for qmemnet.ojanvu SDK, secret redaction, Qiskit BackendV2, SamplerV2, and EstimatorV2."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector

from qmemnet import (
    OjanvuEstimatorV2,
    OjanvuProvider,
    OjanvuSamplerV2,
    StatePrepSpec,
    regress_state_property,
)
from qmemnet.ojanvu import OjanvuAPIError, redact_secret


def test_secret_redaction_never_leaks_live_or_env_keys() -> None:
    fake_secret = "oj_" + "live_DummyUnitToken123456789"
    msg = f"Authorization: Bearer {fake_secret} failed on https://api.ojanvu.com"
    cleaned = redact_secret(msg)
    assert fake_secret not in cleaned
    assert "[REDACTED]" in cleaned

    err = OjanvuAPIError(f"Header X-API-Key={fake_secret}", status_code=401, api_key=fake_secret)
    assert fake_secret not in str(err)


def test_qiskit_backend_v2_transpile_and_run_on_replay() -> None:
    provider = OjanvuProvider()
    qk_backend = provider.get_qiskit_backend("planck2_replay", seed=101)

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure_all()

    tqc = transpile(qc, qk_backend, optimization_level=1)
    cuts = qk_backend.analyze_cuts(tqc)
    assert cuts.is_pure_clifford
    assert cuts.effective_cuts == 0

    result = qk_backend.run(tqc, shots=512).result()
    counts = result.get_counts()
    assert sum(counts.values()) == 512
    assert counts.get("000", 0) + counts.get("111", 0) == 512
    assert result.execution_mode() == "NATIVE_CLIFFORD_MBQC"
    assert "receipt_sha256" in result.receipt()


def test_qiskit_sampler_v2_and_estimator_v2_endianness_exact() -> None:
    provider = OjanvuProvider()
    qk_backend = provider.get_qiskit_backend("planck2_replay", seed=202)

    # Asymmetric circuit: wire 0 flipped to |1>, wire 1 in |0> -> Qiskit bitstring must be '01'!
    theta = Parameter("theta")
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.ry(0.6, 1)

    sampler = OjanvuSamplerV2(qk_backend, default_shots=512)
    qc_m = qc.copy()
    qc_m.measure_all()
    s_res = sampler.run([(qc_m, [np.pi], 256)]).result()
    s_counts = s_res[0].data.meas.get_counts()
    # q[0] is |1> -> rightmost bit of Qiskit bitstring is ALWAYS '1'
    assert all(k.endswith("1") for k in s_counts)

    # EstimatorV2 check against exact Qiskit Statevector.expectation_value on asymmetric SparsePauliOps!
    bound_qc = qc.assign_parameters([1.15])
    sv = Statevector.from_instruction(bound_qc)
    op_iz = SparsePauliOp.from_list([("IZ", 1.0)])  # Z on q[0]
    op_zi = SparsePauliOp.from_list([("ZI", 1.0)])  # Z on q[1]
    op_mix = SparsePauliOp.from_list([("XZ", 0.6), ("ZY", -0.4), ("II", 0.25)])

    exact_evs = np.array(
        [
            float(np.real(sv.expectation_value(op_iz))),
            float(np.real(sv.expectation_value(op_zi))),
            float(np.real(sv.expectation_value(op_mix))),
        ]
    )

    estimator = OjanvuEstimatorV2(qk_backend, default_shots=4096)
    e_res = estimator.run([(qc, [op_iz, op_zi, op_mix], [1.15])]).result()
    np.testing.assert_allclose(e_res[0].data.evs, exact_evs, atol=0.05)


def test_end_to_end_trimodal_pipeline_on_replay() -> None:
    provider = OjanvuProvider()
    replay = provider.get_backend("planck2_replay", seed=303)

    rng = np.random.default_rng(303)
    specs: list[StatePrepSpec] = []
    targets: list[float] = []
    for i in range(10):
        a, b, g = rng.uniform(-1.1, 1.1, size=3)
        sp = StatePrepSpec(
            num_qubits=2,
            gates=(("ry", 0, float(a)), ("ry", 1, float(b)), ("cx", 0, 1), ("rz", 1, float(g)), ("cx", 0, 1)),
            label=f"s_{i}",
        )
        dm = sp.to_density()
        specs.append(sp)
        # Nonlinear degree-2 target: subsystem purity Tr(rho_0^2)
        rho0 = np.array([[dm[0, 0] + dm[1, 1], dm[0, 2] + dm[1, 3]], [dm[2, 0] + dm[3, 1], dm[2, 2] + dm[3, 3]]])
        targets.append(float(np.real(np.trace(rho0 @ rho0))))

    model = regress_state_property(
        input_qubits=2,
        keep=(0,),
        num_features=4,
        max_candidates=24,
        shots=512,
        backend=replay,
        selector="ojanvu_qubo",
        head_solver="ojanvu_linear_refined",
        linear_refinement_rounds=3,
    ).fit(specs, targets)

    metrics = model.evaluate(specs, targets)
    res_info = model.resources()
    assert metrics["mse"] < 0.05
    assert res_info["optical_qubo_variables"] == 24
    assert res_info["optical_linear_refinement_rounds"] >= 1
    assert len(res_info["provider_job_ids"]) >= 3


def test_recorded_planck2_fixture_replays_authentic_hardware_receipts() -> None:
    provider = OjanvuProvider()
    replay = provider.get_backend("planck2_replay")
    circ_map = replay._fixture.get("circuits_by_qasm_sha256", {})
    assert len(circ_map) >= 20
    sample_rec = next(iter(circ_map.values()))
    assert str(sample_rec["job_id"]).startswith("oj_job_")
    assert len(str(sample_rec["receipt_sha256"])) == 64
