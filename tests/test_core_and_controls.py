"""Unit tests for QMemNet core quantum-memory primitives, scientific controls, and task APIs."""

from __future__ import annotations

import numpy as np
import pytest

from qmemnet import (
    ClassicalRecordProductControl,
    ClassicalShadowControl,
    CubicDegreeNegativeControl,
    DepolarizingMemoryEncoder,
    EntanglementBreakingControl,
    IdentityEncoder,
    KeepQubitsEncoder,
    Observable,
    QuantumMemoryNeuron,
    SharedQuantumMemoryNetwork,
    ShotBudgetExceededError,
    ShotBudgetGuard,
    ZZFusedBrickworkEncoder,
    bell_swap_observable,
    bloch_qubit,
    classify_classical,
    classify_states,
    estimate_observable_family,
    estimate_overlap,
    estimate_purity,
    estimate_renyi2_entropy,
    estimate_subsystem_purity,
    estimate_witness,
    maximally_mixed,
    multitask_states,
    pauli_string,
    pauli_sum,
    pure_state,
    purified_bloch_state_spec,
    quantum_kernel,
    random_density,
    regress_classical,
    regress_state_property,
    validate_density,
)


def test_purified_bloch_spec_matches_exact_density() -> None:
    for purity in (1.0, 0.92, 0.75, 0.5):
        for theta, phi in ((0.4, 0.9), (1.7, -0.5), (0.0, 0.0)):
            target = bloch_qubit(theta, phi, purity=purity)
            spec = purified_bloch_state_spec(theta, phi, purity=purity)
            np.testing.assert_allclose(spec.to_density(), target, atol=1e-12)


def test_zz_fused_brickwork_parameter_shift_matches_finite_difference() -> None:
    enc = ZZFusedBrickworkEncoder(input_qubits=2, keep=(0,), n_layers=1, seed=7)
    rng = np.random.default_rng(11)
    rho = random_density(2, rank=2, rng=rng)
    obs = pauli_sum({"XZX": 0.6, "ZZI": -0.4, "YIY": 0.3})

    def loss_fn(cand_enc: ZZFusedBrickworkEncoder) -> float:
        neuron = QuantumMemoryNeuron(cand_enc, obs, bias=0.1)
        return neuron.predict_exact(rho) ** 2

    ps_grads = enc.parameter_shift_gradients(loss_fn)
    eps = 1e-6
    fd_grads = np.zeros_like(ps_grads)
    for i in range(enc.num_parameters):
        p_hi = enc.params.copy()
        p_lo = enc.params.copy()
        p_hi[i] += eps
        p_lo[i] -= eps
        fd_grads[i] = (loss_fn(enc.with_parameters(p_hi)) - loss_fn(enc.with_parameters(p_lo))) / (2.0 * eps)

    np.testing.assert_allclose(ps_grads, fd_grads, atol=1e-7, rtol=1e-6)


def test_coherent_memory_beats_entanglement_breaking_and_product_on_bell_swap() -> None:
    # Single-qubit purity Tr(rho^2) = (1 + r_x^2 + r_y^2 + r_z^2)/2 requires coherent 3-axis memory
    enc = IdentityEncoder(1)
    swap_obs = bell_swap_observable(1)
    coherent = QuantumMemoryNeuron(enc, swap_obs)
    eb_z = EntanglementBreakingControl(enc, swap_obs, basis_axes="Z")
    prod_z = ClassicalRecordProductControl(
        Observable(pauli_string("Z"), bound=1.0),
        Observable(pauli_string("Z"), bound=1.0),
        bias=0.5,
    )

    # Along X-axis (theta = pi/2, phi = 0, purity = 1.0): Tr(rho^2) = 1.0, but Z-measured EB sees I/2 -> 0.5!
    plus_state = bloch_qubit(0.5 * np.pi, 0.0, purity=1.0)
    assert np.isclose(coherent.predict_exact(plus_state), 1.0, atol=1e-12)
    assert np.isclose(eb_z.predict_exact(plus_state), 0.5, atol=1e-12)
    assert np.isclose(prod_z.predict_exact(plus_state), 0.5, atol=1e-12)


def test_classical_shadow_control_unbiased_and_higher_variance_than_bell() -> None:
    rng = np.random.default_rng(42)
    rho = bloch_qubit(0.9, 0.6, purity=0.88)
    enc = IdentityEncoder(1)
    swap_obs = bell_swap_observable(1)
    neuron = QuantumMemoryNeuron(enc, swap_obs)
    shadow = ClassicalShadowControl(enc, swap_obs)

    exact = neuron.predict_exact(rho)
    bell_est = neuron.predict_shots(rho, shots=1500, rng=rng)
    shad_est = shadow.predict_shots(rho, shots=1500, rng=rng)

    assert abs(bell_est.value - exact) < 0.05
    assert abs(shad_est.value - exact) < 0.12
    assert shad_est.sample_variance > bell_est.sample_variance


def test_cubic_degree_negative_control_confirms_degree2_floor() -> None:
    audit = CubicDegreeNegativeControl.evaluate_grid(np.linspace(-1.0, 1.0, 201))
    assert audit.degree_ceiling_confirmed
    assert audit.best_degree2_mse > 0.022


def test_shot_budget_guard_blocks_overflow_fail_closed() -> None:
    guard = ShotBudgetGuard(max_shots=100)
    guard.check_available(60)
    guard.record(60, endpoint="/v1/jobs", job_id="oj_job_test1")
    with pytest.raises(ShotBudgetExceededError):
        guard.check_available(50)


def test_all_task_families_abc_contract() -> None:
    rng = np.random.default_rng(123)
    s1 = bloch_qubit(0.5, 0.2, purity=0.85)
    s2 = bloch_qubit(1.3, 0.9, purity=0.95)
    bell_dm = pure_state([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])

    # Family A
    m_pur = estimate_purity(1).fit()
    assert np.isclose(m_pur.predict(s1), 0.85, atol=1e-12)
    assert m_pur.evaluate([s1, s2])["mse"] < 1e-20
    assert m_pur.capabilities()["polynomial_degree_in_rho"] == 2

    m_ov = estimate_overlap(1)
    assert np.isclose(m_ov.predict((s1, s2)), float(np.real(np.trace(s1 @ s2))), atol=1e-12)

    m_sub = estimate_subsystem_purity(2, keep=(0,))
    assert np.isclose(m_sub.predict(bell_dm), 0.5, atol=1e-12)

    m_ren = estimate_renyi2_entropy(2, keep=(0,))
    assert np.isclose(m_ren.predict(bell_dm), 1.0, atol=1e-12)

    wit = pauli_sum({"XX": 0.5, "ZZ": 0.5})
    m_wit = estimate_witness(wit)
    assert np.isfinite(m_wit.predict(s1))

    m_fam = estimate_observable_family({"xx": pauli_sum({"XX": 1.0}), "zz": pauli_sum({"ZZ": 1.0})})
    fam_out = m_fam.predict(s1)
    assert set(fam_out.keys()) == {"xx", "zz"}

    # Family B
    states_2q = [random_density(2, rank=2, rng=rng) for _ in range(18)]
    y_reg = np.array([float(np.real(np.trace(r @ r))) for r in states_2q])
    y_cls = (y_reg > np.median(y_reg)).astype(int)
    y_multi = np.column_stack([y_reg, 1.0 - y_reg])

    reg_m = regress_state_property(input_qubits=2, keep=(0, 1), num_features=8, max_candidates=32).fit(states_2q, y_reg)
    assert reg_m.evaluate(states_2q, y_reg)["mse"] < 0.05

    cls_m = classify_states(input_qubits=2, keep=(0, 1), num_features=8, max_candidates=32).fit(states_2q, y_cls)
    assert cls_m.evaluate(states_2q, y_cls)["accuracy"] >= 0.75

    mt_m = multitask_states(input_qubits=2, keep=(0, 1), num_features=8, max_candidates=32).fit(states_2q, y_multi)
    assert mt_m.predict(states_2q).shape == (18, 2)

    # Family C
    X_cls = rng.normal(size=(20, 3))
    yc_cls = (X_cls[:, 0] * X_cls[:, 1] > 0).astype(int)
    c_mod = classify_classical(num_qubits=2, num_features=6).fit(X_cls, yc_cls)
    assert "classical_embedding_cost_per_copy" in c_mod.resources()
    assert c_mod.predict(X_cls).shape == (20,)

    r_mod = regress_classical(num_qubits=2, num_features=6).fit(X_cls, X_cls[:, 0] ** 2)
    assert r_mod.predict(X_cls).shape == (20,)

    k_mod = quantum_kernel(num_qubits=2).fit(X_cls[:6])
    k_eval = k_mod.evaluate(X_cls[:6])
    assert k_eval["psd_within_shot_noise"]

    dep_enc = DepolarizingMemoryEncoder(IdentityEncoder(1), noise_prob=1.0)
    np.testing.assert_allclose(dep_enc.encode(s1), maximally_mixed(1), atol=1e-12)
    _ = SharedQuantumMemoryNetwork
    _ = validate_density
