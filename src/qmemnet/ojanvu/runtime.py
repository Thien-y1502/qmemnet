"""Qiskit-IBM-Runtime compatible Service, Session, Batch, PassManager, and BellFrameEstimatorV2 for Ojanvu Planck 2."""

from __future__ import annotations

from typing import Any, Sequence
import uuid

import numpy as np

from ..circuits.compiler import (
    CutAnalysis,
    CutBudgetExceededError,
    QuantumCircuitIR,
    count_effective_zz_cuts,
)
from ..measurements import BellFrameGroup, Hamiltonian, bell_eigenvalue_from_bits
from ..transforms.dag_zz_fuser import dag_zz_fuse
from ..transforms.spatial_multiplexer import Planck2ExecutionPlanner, unpack_multiplexed_counts
from .backend import DEFAULT_OJANVU_BASE_URL, OjanvuBackend, RecordedReplayBackend
from .job import OjanvuCircuitExperimentResult, OjanvuJob, OjanvuResult, canonical_sha256
from .provider import OjanvuProvider
from .qiskit_bridge import (
    OjanvuEstimatorPubResult,
    OjanvuEstimatorV2,
    OjanvuPrimitiveResult,
    OjanvuQiskitBackendV2,
    OjanvuSamplerV2,
    _EstimatorDataBinCompat,
    _ImmediatePrimitiveJob,
    _bind_qiskit_params,
    _normalize_observable_to_wire0_pauli_dict,
)


def _unwrap_core_backend(mode_or_backend: Any) -> OjanvuBackend | RecordedReplayBackend:
    if isinstance(mode_or_backend, (Session, Batch)):
        return mode_or_backend.core_backend
    if isinstance(mode_or_backend, OjanvuQiskitBackendV2):
        return mode_or_backend.ojanvu_backend
    if isinstance(mode_or_backend, (OjanvuBackend, RecordedReplayBackend)):
        return mode_or_backend
    raise TypeError(
        f"Expected OjanvuBackend, RecordedReplayBackend, OjanvuQiskitBackendV2, Session, or Batch; got {type(mode_or_backend).__name__}"
    )


class OjanvuRuntimeService:
    """Drop-in ``qiskit_ibm_runtime.QiskitRuntimeService`` equivalent for Ojanvu Quantum Cloud."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        channel: str = "ojanvu_cloud",
        base_url: str = DEFAULT_OJANVU_BASE_URL,
        max_session_shots: int = 9500,
        timeout_s: float = 90.0,
    ) -> None:
        self.channel: str = str(channel)
        self.provider = OjanvuProvider(
            api_key=api_key,
            base_url=base_url,
            max_session_shots=int(max_session_shots),
            timeout_s=float(timeout_s),
        )
        self._submitted_jobs: list[dict[str, Any]] = []

    def close(self) -> None:
        self.provider.close()

    def __enter__(self) -> OjanvuRuntimeService:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def backend(
        self,
        name: str = "planck2",
        *,
        num_qubits: int = 336,
        **kwargs: Any,
    ) -> OjanvuQiskitBackendV2:
        """Retrieve a Qiskit ``BackendV2`` handle for ``'planck2'`` or ``'planck2_replay'``."""
        return self.provider.get_qiskit_backend(name=name, num_qubits=num_qubits, **kwargs)

    def backends(
        self,
        name: str | None = None,
        *,
        min_num_qubits: int | None = None,
        simulator: bool | None = None,
        **kwargs: Any,
    ) -> list[OjanvuQiskitBackendV2]:
        """List available Ojanvu Qiskit BackendV2 targets matching optional filters."""
        all_names = self.provider.backends()
        out: list[OjanvuQiskitBackendV2] = []
        for bname in all_names:
            if name is not None and bname != name:
                continue
            is_sim = bname == "planck2_replay"
            if simulator is not None and bool(simulator) != is_sim:
                continue
            if min_num_qubits is not None and int(min_num_qubits) > 336:
                continue
            out.append(self.backend(bname, **kwargs))
        return out

    def least_busy(
        self,
        *,
        min_num_qubits: int = 1,
        replay: bool = False,
        **kwargs: Any,
    ) -> OjanvuQiskitBackendV2:
        if int(min_num_qubits) > 336:
            raise ValueError(f"No Ojanvu device supports {min_num_qubits} qubits (max 336)")
        target = "planck2_replay" if (replay or not self.provider.transport.has_api_key) else "planck2"
        return self.backend(target, **kwargs)

    def health(self) -> dict[str, Any]:
        return self.provider.health()

    def quota(self) -> dict[str, Any]:
        return self.provider.quota()

    def usage(self) -> dict[str, Any]:
        return self.provider.budget_guard.summary()

    def jobs(self) -> list[dict[str, Any]]:
        return list(self._submitted_jobs)

    def record_job(self, entry: dict[str, Any]) -> None:
        self._submitted_jobs.append(dict(entry))

    def __repr__(self) -> str:
        return (
            f"OjanvuRuntimeService(channel={self.channel!r}, "
            f"remaining_guard_shots={self.provider.budget_guard.remaining_shots})"
        )


class Session:
    """Drop-in ``qiskit_ibm_runtime.Session`` context manager for iterative VQE/QML workflows."""

    def __init__(
        self,
        backend: OjanvuQiskitBackendV2 | OjanvuBackend | RecordedReplayBackend,
        *,
        max_time: int | str | None = None,
        service: OjanvuRuntimeService | None = None,
    ) -> None:
        self._backend_handle = backend
        self.core_backend: OjanvuBackend | RecordedReplayBackend = _unwrap_core_backend(backend)
        self.service: OjanvuRuntimeService | None = service
        self.max_time = max_time
        self.session_id: str = f"oj_sess_{uuid.uuid4().hex[:12]}"
        self._active: bool = True
        self._jobs: list[dict[str, Any]] = []

    def __enter__(self) -> Session:
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def backend(self) -> str:
        return getattr(self._backend_handle, "name", self.core_backend.name)

    def status(self) -> str:
        return "Open" if self._active else "Closed"

    def close(self) -> None:
        self._active = False

    def details(self) -> dict[str, Any]:
        return {
            "id": self.session_id,
            "mode": "dedicated_session",
            "backend_name": self.backend(),
            "status": self.status(),
            "max_time": self.max_time,
            "job_count": len(self._jobs),
            "remaining_guard_shots": self.core_backend.budget_guard.remaining_shots,
        }

    def record_job(self, job_info: dict[str, Any]) -> None:
        self._jobs.append(dict(job_info))
        if self.service is not None:
            self.service.record_job(job_info)

    def run(
        self,
        circuits: Any,
        *,
        shots: int = 256,
        allow_bloch_fallback: bool = False,
        priority: int = 1,
    ) -> OjanvuJob:
        if not self._active:
            raise RuntimeError(f"Session {self.session_id} is closed")
        job = self.core_backend.run(
            circuits,
            shots=int(shots),
            allow_bloch_fallback=bool(allow_bloch_fallback),
            priority=int(priority),
        )
        self.record_job({"session_id": self.session_id, "job_id": job.job_id(), "shots": int(shots)})
        return job


class Batch:
    """Drop-in ``qiskit_ibm_runtime.Batch`` context manager with automatic Planck 2 spatial multiplexing."""

    def __init__(
        self,
        backend: OjanvuQiskitBackendV2 | OjanvuBackend | RecordedReplayBackend,
        *,
        max_time: int | str | None = None,
        service: OjanvuRuntimeService | None = None,
        max_wires: int = 336,
        max_cuts: int = 5,
        spatial_multiplex: bool = True,
        allow_bloch_fallback: bool = False,
    ) -> None:
        self._backend_handle = backend
        self.core_backend: OjanvuBackend | RecordedReplayBackend = _unwrap_core_backend(backend)
        self.service: OjanvuRuntimeService | None = service
        self.max_time = max_time
        self.session_id: str = f"oj_batch_{uuid.uuid4().hex[:12]}"
        self.spatial_multiplex: bool = bool(spatial_multiplex)
        self.allow_bloch_fallback: bool = bool(allow_bloch_fallback)
        self.planner = Planck2ExecutionPlanner(
            max_wires=int(max_wires),
            max_cuts=int(max_cuts),
            fuse_zz=True,
            allow_bloch_fallback=self.allow_bloch_fallback,
        )
        self._active: bool = True
        self._jobs: list[dict[str, Any]] = []
        self.last_plan_summary: dict[str, Any] = {}

    def __enter__(self) -> Batch:
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def backend(self) -> str:
        return getattr(self._backend_handle, "name", self.core_backend.name)

    def status(self) -> str:
        return "Open" if self._active else "Closed"

    def close(self) -> None:
        self._active = False

    def details(self) -> dict[str, Any]:
        return {
            "id": self.session_id,
            "mode": "batch",
            "backend_name": self.backend(),
            "status": self.status(),
            "spatial_multiplex": self.spatial_multiplex,
            "job_count": len(self._jobs),
            "last_plan_summary": dict(self.last_plan_summary),
        }

    def run(
        self,
        circuits: Any,
        *,
        shots: int = 256,
        allow_bloch_fallback: bool | None = None,
        priority: int = 1,
    ) -> OjanvuJob:
        if not self._active:
            raise RuntimeError(f"Batch {self.session_id} is closed")
        fb = self.allow_bloch_fallback if allow_bloch_fallback is None else bool(allow_bloch_fallback)
        is_list = isinstance(circuits, (list, tuple))
        circ_list = list(circuits) if is_list else [circuits]

        if not self.spatial_multiplex or len(circ_list) <= 1:
            job = self.core_backend.run(
                circuits,
                shots=int(shots),
                allow_bloch_fallback=fb,
                priority=int(priority),
            )
            self._jobs.append({"batch_id": self.session_id, "job_id": job.job_id(), "shots": int(shots)})
            return job

        # Spatially multiplex across up to 336Q (Clifford) / sum(k_eff) <= 5 (non-Clifford)!
        batches = self.planner.plan(circ_list)
        self.last_plan_summary = dict(self.planner.last_plan_summary)

        exp_slots: list[OjanvuCircuitExperimentResult | None] = [None] * len(circ_list)
        all_jids: list[str] = []

        for mb in batches:
            job = self.core_backend.run(
                mb.combined_ir,
                shots=int(shots),
                allow_bloch_fallback=fb,
                priority=int(priority),
            )
            res = job.result()
            all_jids.extend(job.job_ids)
            combined_counts = dict(res.get_counts(0))
            bit_order = str(getattr(res, "bit_order", "little"))
            mode = res.execution_mode(0) or mb.execution_mode
            unpacked = unpack_multiplexed_counts(
                combined_counts,
                mb.slices,
                mb.total_wires,
                bit_order=bit_order,
            )
            for sl, sub_c in zip(mb.slices, unpacked):
                jid = job.job_id()
                exp_slots[sl.tape_index] = OjanvuCircuitExperimentResult(
                    name=f"batch_circ_{sl.tape_index}",
                    job_id=jid,
                    num_qubits=sl.num_wires,
                    shots=int(shots),
                    billed_shots=int(shots) if sl.wire_offset == 0 else 0,
                    counts=sub_c,
                    execution_mode=mode,
                    non_clifford_cuts=sl.effective_cuts,
                    qasm_sha256=canonical_sha256({"batch_job": jid, "slice": sl.tape_index}),
                    receipt_sha256=canonical_sha256({"batch_job": jid, "counts": sub_c}),
                    device_id=self.core_backend.name,
                )

        exps = tuple(e for e in exp_slots if e is not None)
        final_res = OjanvuResult(backend_name=self.core_backend.name, experiments=exps, bit_order="little")
        entry = {"batch_id": self.session_id, "job_ids": list(all_jids), "compression": self.last_plan_summary}
        self._jobs.append(entry)
        if self.service is not None:
            self.service.record_job(entry)
        return OjanvuJob(tuple(all_jids), backend_name=self.core_backend.name, resolver=lambda _t: final_res)


class Planck2PassManager:
    """Qiskit-compatible preset pass manager combining transpilation + DAG ZZ fusion + Planck 2 cut guard."""

    def __init__(
        self,
        *,
        optimization_level: int = 3,
        backend: OjanvuQiskitBackendV2 | OjanvuBackend | RecordedReplayBackend | None = None,
        fuse_zz: bool = True,
        allow_bloch_fallback: bool = False,
        max_cuts: int = 5,
    ) -> None:
        self.optimization_level = int(optimization_level)
        self.fuse_zz = bool(fuse_zz)
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.max_cuts = int(max_cuts)
        self.last_cut_analysis: CutAnalysis | None = None
        self.last_cut_analyses: list[CutAnalysis] = []

        if isinstance(backend, OjanvuQiskitBackendV2):
            self._qiskit_backend: OjanvuQiskitBackendV2 | None = backend
        elif isinstance(backend, (OjanvuBackend, RecordedReplayBackend)):
            self._qiskit_backend = OjanvuQiskitBackendV2(backend)
        else:
            self._qiskit_backend = None

    def _run_one(self, circuit: Any) -> Any:
        is_ir = isinstance(circuit, QuantumCircuitIR)
        is_str = isinstance(circuit, str)
        has_meas = False

        if is_ir:
            candidates = [circuit]
        elif is_str:
            candidates = [QuantumCircuitIR.from_openqasm(circuit)]
        else:
            # Qiskit QuantumCircuit: evaluate direct IR + level-1 + requested optimization_level
            # so Qiskit's KAK 2Q resynthesis never destroys Planck 2's 1-cut fused ZZ blocks!
            has_meas = any(inst.operation.name.lower() == "measure" for inst in circuit.data)
            from qiskit import transpile

            basis_gates = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "rx", "ry", "rz", "cx", "cz"]
            candidates = []
            try:
                candidates.append(QuantumCircuitIR.from_qiskit(circuit))
            except Exception:
                pass

            levels = [self.optimization_level] if self.optimization_level <= 1 else [1, self.optimization_level]
            for lvl in levels:
                if self._qiskit_backend is not None:
                    tqc = transpile(circuit, backend=self._qiskit_backend, optimization_level=lvl)
                else:
                    tqc = transpile(circuit, basis_gates=basis_gates, optimization_level=lvl)
                candidates.append(QuantumCircuitIR.from_qiskit(tqc))

        best_ir: QuantumCircuitIR | None = None
        best_ana: CutAnalysis | None = None
        best_key: tuple[int, int, int] | None = None
        for cand in candidates:
            opt_cand = dag_zz_fuse(cand) if self.fuse_zz else cand
            ana = count_effective_zz_cuts(opt_cand)
            key = (ana.effective_cuts, ana.two_qubit_gates, len(opt_cand.gates))
            if best_key is None or key < best_key:
                best_key = key
                best_ir = opt_cand
                best_ana = ana

        assert best_ir is not None and best_ana is not None
        ir = best_ir
        analysis = best_ana
        self.last_cut_analysis = analysis
        if not self.allow_bloch_fallback and analysis.effective_cuts > self.max_cuts:
            raise CutBudgetExceededError(
                f"Planck2PassManager blocked circuit {ir.name!r}: k_eff={analysis.effective_cuts} > max_cuts={self.max_cuts}."
            )

        if is_ir:
            return ir
        if is_str:
            return ir.to_openqasm2(include_measurements=True)
        return ir.to_qiskit(include_measurements=has_meas)

    def run(self, circuits: Any) -> Any:
        if isinstance(circuits, (list, tuple)):
            out = []
            analyses: list[CutAnalysis] = []
            for c in circuits:
                out.append(self._run_one(c))
                assert self.last_cut_analysis is not None
                analyses.append(self.last_cut_analysis)
            self.last_cut_analyses = analyses
            return out
        res = self._run_one(circuits)
        assert self.last_cut_analysis is not None
        self.last_cut_analyses = [self.last_cut_analysis]
        return res

    def __call__(self, circuits: Any) -> Any:
        return self.run(circuits)


def generate_planck2_pass_manager(
    optimization_level: int = 3,
    backend: OjanvuQiskitBackendV2 | OjanvuBackend | RecordedReplayBackend | None = None,
    *,
    fuse_zz: bool = True,
    allow_bloch_fallback: bool = False,
    max_cuts: int = 5,
) -> Planck2PassManager:
    """Drop-in equivalent of ``qiskit.transpiler.preset_passmanagers.generate_preset_pass_manager`` for Planck 2."""
    return Planck2PassManager(
        optimization_level=optimization_level,
        backend=backend,
        fuse_zz=fuse_zz,
        allow_bloch_fallback=allow_bloch_fallback,
        max_cuts=max_cuts,
    )


class BellFrameEstimatorV2(OjanvuEstimatorV2):
    """Qiskit Primitives V2 Estimator with zero-magic-overhead Bell-frame grouping (up to 3x fewer circuits!)."""

    def __init__(
        self,
        backend: Any = None,
        *,
        mode: Any = None,
        default_shots: int = 512,
        allow_bloch_fallback: bool = False,
        bell_frame_grouping: bool = True,
        pair_wires: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        target = mode if mode is not None else backend
        if target is None:
            raise ValueError("Must provide either backend=... or mode=... to BellFrameEstimatorV2")
        core = _unwrap_core_backend(target)
        super().__init__(core, default_shots=default_shots, allow_bloch_fallback=allow_bloch_fallback)
        self._mode = target
        self.bell_frame_grouping: bool = bool(bell_frame_grouping)
        self.pair_wires = None if pair_wires is None else tuple((int(a), int(b)) for a, b in pair_wires)

    def run(self, pubs: Sequence[Any], *, precision: float | None = None) -> _ImmediatePrimitiveJob:
        if not self.bell_frame_grouping:
            return super().run(pubs, precision=precision)

        if precision is not None and precision > 0:
            base_shots = max(64, min(4096, int(round(1.0 / (precision * precision)))))
        else:
            base_shots = self.default_shots

        pub_results: list[OjanvuEstimatorPubResult] = []
        all_jids: list[str] = []

        for pub in pubs:
            if not isinstance(pub, tuple) or len(pub) < 2:
                raise ValueError("Each EstimatorV2 PUB must be (circuit, observables[, parameter_values[, precision]])")
            circ = pub[0]
            obs_arg = pub[1]
            pvals = pub[2] if len(pub) >= 3 else None
            if len(pub) >= 4 and pub[3] is not None and float(pub[3]) > 0:
                p_shots = max(64, min(4096, int(round(1.0 / (float(pub[3]) ** 2)))))
            else:
                p_shots = base_shots

            bound = _bind_qiskit_params(circ, pvals)
            base_ir = QuantumCircuitIR.from_qiskit(bound) if not isinstance(bound, QuantumCircuitIR) else bound
            nq = base_ir.num_qubits
            id_lbl = "I" * nq

            is_scalar_obs = not isinstance(obs_arg, (list, tuple))
            obs_list = [obs_arg] if is_scalar_obs else list(obs_arg)
            pauli_dicts = [_normalize_observable_to_wire0_pauli_dict(o, nq) for o in obs_list]

            union_non_id: dict[str, float] = {}
            for pd in pauli_dicts:
                for lbl, c in pd.items():
                    if lbl != id_lbl:
                        union_non_id[lbl] = union_non_id.get(lbl, 0.0) + abs(c)

            groups: list[BellFrameGroup] = (
                Hamiltonian.from_pauli_dict(union_non_id).bell_frame_groups(
                    pair_wires=self.pair_wires,
                    num_qubits=nq,
                )
                if union_non_id
                else []
            )

            pub_jids: list[str] = []
            group_draws: list[tuple[dict[str, np.ndarray], int]] = []
            modes_seen: list[str] = []

            for g_idx, grp in enumerate(groups):
                ops = list(base_ir.gates)
                if grp.kind == "bell":
                    paired = set()
                    for a, b in grp.pair_wires:
                        ops.append(("cx", a, b))
                        ops.append(("h", a))
                        paired.add(a)
                        paired.add(b)
                    for w_idx, ax in enumerate(grp.basis):
                        if w_idx not in paired:
                            if ax == "X":
                                ops.append(("h", w_idx))
                            elif ax == "Y":
                                ops.extend([("sdg", w_idx), ("h", w_idx)])
                else:
                    for w_idx, ax in enumerate(grp.basis):
                        if ax == "X":
                            ops.append(("h", w_idx))
                        elif ax == "Y":
                            ops.extend([("sdg", w_idx), ("h", w_idx)])

                meas_ir = QuantumCircuitIR(nq, ops, name=f"{base_ir.name}_est_{grp.kind}{g_idx}")
                job = self._backend.run(meas_ir, shots=p_shots, allow_bloch_fallback=self.allow_bloch_fallback)
                res = job.result()
                pub_jids.extend(job.job_ids)
                all_jids.extend(job.job_ids)
                modes_seen.append(res.execution_mode(0))
                counts = res.get_counts(0)
                assert isinstance(counts, dict)
                tot = sum(counts.values())

                m_draws: dict[str, list[float]] = {m: [] for m in grp.terms}
                for bstr, cnt in counts.items():
                    w_bits = [1 if bstr[nq - 1 - w] == "1" else 0 for w in range(nq)]
                    for m_lbl in grp.terms:
                        if grp.kind == "bell":
                            ev = bell_eigenvalue_from_bits(w_bits, m_lbl, grp.pair_wires)
                        else:
                            par = 0
                            for w, ch in enumerate(m_lbl):
                                if ch != "I":
                                    par ^= w_bits[w]
                            ev = -1.0 if par else 1.0
                        m_draws[m_lbl].extend([ev] * int(cnt))
                group_draws.append(({m: np.asarray(v, dtype=np.float64) for m, v in m_draws.items()}, tot))

            evs = np.zeros(len(pauli_dicts), dtype=np.float64)
            stds = np.zeros(len(pauli_dicts), dtype=np.float64)
            for idx, pd in enumerate(pauli_dicts):
                mean_acc = float(pd.get(id_lbl, 0.0))
                se_sq = 0.0
                for g_map, tot in group_draws:
                    terms = [c * g_map[lbl] for lbl, c in pd.items() if lbl in g_map]
                    if terms:
                        g_arr = np.sum(terms, axis=0)
                        mean_acc += float(np.mean(g_arr))
                        g_var = float(np.var(g_arr, ddof=1)) if tot > 1 else 0.0
                        se_sq += g_var / max(1, tot)
                evs[idx] = mean_acc
                stds[idx] = float(np.sqrt(se_sq))

            n_bell = sum(1 for g in groups if g.kind == "bell")
            n_qwc = sum(1 for g in groups if g.kind == "qwc")
            data_bin = _EstimatorDataBinCompat(
                evs=np.asarray(evs[0]) if is_scalar_obs else evs,
                stds=np.asarray(stds[0]) if is_scalar_obs else stds,
            )
            pub_results.append(
                OjanvuEstimatorPubResult(
                    data=data_bin,
                    metadata={
                        "shots_per_group": p_shots,
                        "bell_frame_grouping": True,
                        "num_bell_groups": n_bell,
                        "num_qwc_groups": n_qwc,
                        "total_measurement_circuits": len(groups),
                        "execution_modes": modes_seen,
                        "job_ids": pub_jids,
                    },
                )
            )

        prim_res = OjanvuPrimitiveResult(
            tuple(pub_results),
            metadata={"backend": self._backend.name, "job_ids": all_jids},
        )
        return _ImmediatePrimitiveJob(all_jids, prim_res)


class RuntimeSamplerV2(OjanvuSamplerV2):
    """Qiskit-IBM-Runtime compatible SamplerV2 accepting ``mode=Session/Batch/Backend``."""

    def __init__(
        self,
        backend: Any = None,
        *,
        mode: Any = None,
        default_shots: int = 256,
        allow_bloch_fallback: bool = False,
    ) -> None:
        target = mode if mode is not None else backend
        if target is None:
            raise ValueError("Must provide either backend=... or mode=... to RuntimeSamplerV2")
        core = _unwrap_core_backend(target)
        super().__init__(core, default_shots=default_shots, allow_bloch_fallback=allow_bloch_fallback)
        self._mode = target


__all__ = [
    "Batch",
    "BellFrameEstimatorV2",
    "OjanvuRuntimeService",
    "Planck2PassManager",
    "RuntimeSamplerV2",
    "Session",
    "generate_planck2_pass_manager",
]
