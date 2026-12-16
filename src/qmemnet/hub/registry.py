"""Universal QMemNet v3.0 Plugin Ecosystem, Low-Shot Preflight Auditor, and Reproducible Benchmark Harness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..backends.ojanvu_device import _obs_to_hamiltonian_dev
from ..circuits.compiler import QuantumCircuitIR, count_effective_zz_cuts
from ..core.resources import ResourceLedger
from ..qnode import CircuitTape, QNode
from ..transforms.dag_zz_fuser import dag_zz_fuse


# ---------------------------------------------------------------------------
# Thread-Safe Universal Plugin Registries
# ---------------------------------------------------------------------------

_REGISTRY_LOCK = threading.RLock()

_APP_REGISTRY: dict[str, type[DomainApplication]] = {}
_ALGORITHM_REGISTRY: dict[str, Any] = {}
_NATIVE_LAYER_REGISTRY: dict[str, Any] = {}


def _norm_key(name: str, kind: str) -> str:
    key = str(name).strip().lower()
    if not key:
        raise ValueError(f"{kind} registry name must be a non-empty string")
    return key


class DomainApplication(ABC):
    """Standardized abstract base class for all QMemNet v3.0+ domain vertical applications.

    Every domain vertical (Finance, Chemistry, Materials, Genomics, Logistics, Security, ...)
    inherits from ``DomainApplication`` so it integrates uniformly with ``LowShotWorkflowAudit``,
    ``BenchmarkHarness``, and the universal hub registry.
    """

    app_name: str = "base_domain_application"
    domain: str = "general"
    description: str = ""
    supported_backends: tuple[str, ...] = (
        "default.statevector",
        "default.mps",
        "default.clifford",
        "ojanvu.replay",
        "ojanvu.planck2",
    )

    @classmethod
    def metadata(cls) -> dict[str, Any]:
        """Return canonical static metadata for registry discovery and audit ledgers."""
        return {
            "app_name": str(cls.app_name),
            "domain": str(cls.domain),
            "description": str(cls.description),
            "supported_backends": list(cls.supported_backends),
            "class_name": cls.__qualname__,
        }

    def preflight_audit(self, **kwargs: Any) -> dict[str, Any]:
        """Run zero-shot-cost ``LowShotWorkflowAudit`` before spending QPU shots.

        Subclasses with a dynamic tape/QNode may expose ``build_tape(**kwargs)``, ``tape``,
        or ``qnode``, or override this method directly.
        """
        return LowShotWorkflowAudit.inspect(self, kwargs=kwargs)

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Execute the domain workflow and return structured results."""

    def benchmark_vs_classical(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Run an apples-to-apples comparison against a same-budget classical baseline."""
        raise NotImplementedError(
            f"{self.__class__.__name__} should override benchmark_vs_classical(*args, **kwargs)"
        )

    @abstractmethod
    def resources(self) -> ResourceLedger:
        """Return an auditable ``ResourceLedger`` describing qubits, cuts, gates, and shots."""


def register_app(name: str, cls: type[DomainApplication]) -> type[DomainApplication]:
    """Register a ``DomainApplication`` subclass under ``name``."""
    key = _norm_key(name, "App")
    if not (isinstance(cls, type) and issubclass(cls, DomainApplication)):
        raise TypeError(
            f"register_app requires a DomainApplication subclass, got {cls!r}"
        )
    with _REGISTRY_LOCK:
        _APP_REGISTRY[key] = cls
    return cls


def get_app(name: str) -> type[DomainApplication]:
    """Retrieve a registered ``DomainApplication`` class by ``name``."""
    key = _norm_key(name, "App")
    with _REGISTRY_LOCK:
        if key not in _APP_REGISTRY:
            raise KeyError(
                f"Unknown application {name!r}. Registered apps: {sorted(_APP_REGISTRY.keys())}"
            )
        return _APP_REGISTRY[key]


def list_apps() -> list[str]:
    """Return sorted names of all registered domain applications."""
    with _REGISTRY_LOCK:
        return sorted(_APP_REGISTRY.keys())


def register_algorithm(name: str, cls: Any) -> Any:
    """Register a quantum algorithm class or callable under ``name``."""
    key = _norm_key(name, "Algorithm")
    if not (isinstance(cls, type) or callable(cls)):
        raise TypeError(f"register_algorithm requires a class or callable, got {cls!r}")
    with _REGISTRY_LOCK:
        _ALGORITHM_REGISTRY[key] = cls
    return cls


def get_algorithm(name: str) -> Any:
    """Retrieve a registered quantum algorithm by ``name``."""
    key = _norm_key(name, "Algorithm")
    with _REGISTRY_LOCK:
        if key not in _ALGORITHM_REGISTRY:
            raise KeyError(
                f"Unknown algorithm {name!r}. Registered algorithms: {sorted(_ALGORITHM_REGISTRY.keys())}"
            )
        return _ALGORITHM_REGISTRY[key]


def list_algorithms() -> list[str]:
    """Return sorted names of all registered quantum algorithms."""
    with _REGISTRY_LOCK:
        return sorted(_ALGORITHM_REGISTRY.keys())


def register_native_layer(name: str, cls: Any) -> Any:
    """Register a native quantum/hybrid neural layer class or factory under ``name``."""
    key = _norm_key(name, "NativeLayer")
    if not (isinstance(cls, type) or callable(cls)):
        raise TypeError(f"register_native_layer requires a class or callable, got {cls!r}")
    with _REGISTRY_LOCK:
        _NATIVE_LAYER_REGISTRY[key] = cls
    return cls


def get_native_layer(name: str) -> Any:
    """Retrieve a registered native layer by ``name``."""
    key = _norm_key(name, "NativeLayer")
    with _REGISTRY_LOCK:
        if key not in _NATIVE_LAYER_REGISTRY:
            raise KeyError(
                f"Unknown native layer {name!r}. Registered native layers: {sorted(_NATIVE_LAYER_REGISTRY.keys())}"
            )
        return _NATIVE_LAYER_REGISTRY[key]


def list_native_layers() -> list[str]:
    """Return sorted names of all registered native layers."""
    with _REGISTRY_LOCK:
        return sorted(_NATIVE_LAYER_REGISTRY.keys())


# ---------------------------------------------------------------------------
# LowShotWorkflowAudit (Zero-Shot-Spend Preflight Compiler & Resource Auditor)
# ---------------------------------------------------------------------------

def _estimate_measurement_circuits(tape: CircuitTape, n_wires: int) -> tuple[int, bool]:
    """Count distinct hardware measurement circuits required by ``tape`` (using Bell-frame grouping)."""
    if not tape.measurements:
        return 1, False
    n_circs = 0
    has_z_base = False
    sim_only = False
    id_lbl = "I" * n_wires

    for m in tape.measurements:
        rt = m.return_type
        if rt in ("state", "density_matrix", "purity", "mutual_info"):
            sim_only = True
            continue
        if rt in ("probs", "counts") or (rt == "sample" and m.obs is None):
            if not has_z_base:
                has_z_base = True
                n_circs += 1
        elif rt == "bell_overlap":
            n_circs += 1
        elif rt in ("expval", "var", "sample"):
            ham = _obs_to_hamiltonian_dev(m.obs)
            pdict = ham.pauli_dict(n_wires)
            non_id = {k: v for k, v in pdict.items() if k != id_lbl}
            if not non_id:
                continue
            groups = ham.bell_frame_groups(num_qubits=n_wires)
            for grp in groups:
                if grp.kind == "qwc" and all(ax == "Z" for ax in grp.basis):
                    if not has_z_base:
                        has_z_base = True
                        n_circs += 1
                else:
                    n_circs += 1

    return max(1, n_circs), sim_only


class LowShotWorkflowAudit:
    """Zero-shot-cost preflight auditor inspecting any QNode, CircuitTape, IR, or DomainApplication.

    Predicts Ojanvu Planck 2 execution mode (``NATIVE_CLIFFORD_MBQC``, ``HYBRID_CIRCUIT_CUTTING``,
    or ``NATIVE_BLOCH_FALLBACK``), fallback risk, estimated shots per run, optimal 336Q spatial
    multiplexing packing factor, local MPS feasibility, and a binary/tiered GO/NO-GO verdict
    strictly BEFORE spending a single cloud QPU shot.
    """

    def __init__(
        self,
        *,
        default_shots: int = 256,
        max_cuts: int = 5,
        max_wires_planck2: int = 336,
        mps_chi_max: int = 32,
        max_budget_shots: int | None = None,
    ) -> None:
        self.default_shots = int(default_shots)
        self.max_cuts = int(max_cuts)
        self.max_wires_planck2 = int(max_wires_planck2)
        self.mps_chi_max = int(mps_chi_max)
        self.max_budget_shots = None if max_budget_shots is None else int(max_budget_shots)

    def audit(
        self,
        target: QNode | CircuitTape | QuantumCircuitIR | DomainApplication,
        *,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        shots: int | None = None,
        num_evals: int = 1,
        max_cuts: int | None = None,
        max_budget_shots: int | None = None,
    ) -> dict[str, Any]:
        """Inspect ``target`` without executing any hardware job and return a full audit dict."""
        eff_max_cuts = self.max_cuts if max_cuts is None else int(max_cuts)
        eff_budget = self.max_budget_shots if max_budget_shots is None else int(max_budget_shots)
        eff_shots = self.default_shots if shots is None else int(shots)
        eff_evals = max(1, int(num_evals))
        kw = dict(kwargs or {})

        tape: CircuitTape | None = None
        ir_direct: QuantumCircuitIR | None = None
        ledger_fallback: ResourceLedger | None = None
        target_name = type(target).__name__

        if isinstance(target, CircuitTape):
            tape = target.unroll_batch()[0] if target.batch_size is not None else target
            target_name = tape.name
        elif isinstance(target, QNode):
            raw_tape = target.construct_tape(*args, **kw)
            if raw_tape.batch_size is not None:
                eff_evals = max(eff_evals, int(raw_tape.batch_size))
                tape = raw_tape.unroll_batch()[0]
            else:
                tape = raw_tape
            dev_shots = getattr(target.device, "shots", None)
            if shots is None and dev_shots is not None:
                eff_shots = int(dev_shots)
            if max_cuts is None:
                eff_max_cuts = int(target.max_cuts)
            target_name = target.__name__
        elif isinstance(target, QuantumCircuitIR):
            ir_direct = target
            target_name = target.name
        elif isinstance(target, DomainApplication):
            target_name = target.app_name
            if hasattr(target, "build_tape") and callable(target.build_tape):
                built = target.build_tape(*args, **kw)
                if isinstance(built, CircuitTape):
                    tape = built
                elif isinstance(built, QuantumCircuitIR):
                    ir_direct = built
            elif isinstance(getattr(target, "tape", None), CircuitTape):
                tape = getattr(target, "tape")
            elif isinstance(getattr(target, "qnode", None), QNode):
                qn = getattr(target, "qnode")
                tape = qn.construct_tape(*args, **kw)
                dev_shots = getattr(qn.device, "shots", None)
                if shots is None and dev_shots is not None:
                    eff_shots = int(dev_shots)
            else:
                ledger_fallback = target.resources()
        else:
            raise TypeError(
                f"LowShotWorkflowAudit expects QNode, CircuitTape, QuantumCircuitIR, or DomainApplication; "
                f"got {type(target).__name__}"
            )

        return self._analyze_extracted(
            target_name=target_name,
            tape=tape,
            ir_direct=ir_direct,
            ledger_fallback=ledger_fallback,
            eff_shots=eff_shots,
            eff_evals=eff_evals,
            eff_max_cuts=eff_max_cuts,
            eff_budget=eff_budget,
        )

    def _analyze_extracted(
        self,
        *,
        target_name: str,
        tape: CircuitTape | None,
        ir_direct: QuantumCircuitIR | None,
        ledger_fallback: ResourceLedger | None,
        eff_shots: int,
        eff_evals: int,
        eff_max_cuts: int,
        eff_budget: int | None,
    ) -> dict[str, Any]:
        has_channels = False
        sim_only_meas = False
        raw_cuts = 0
        fused_zz_blocks = 0
        two_q_gates = 0
        is_pure_clifford = False
        circuits_per_eval = 1

        if tape is not None:
            exp_tape = tape.expand()
            num_wires = int(exp_tape.num_wires)
            has_channels = any(op.is_channel for op in exp_tape.operations)
            circuits_per_eval, sim_only_meas = _estimate_measurement_circuits(tape, num_wires)

            if has_channels:
                two_q_gates = sum(1 for op in exp_tape.operations if op.num_wires >= 2)
                eff_cuts = two_q_gates
                mode = "MIXED_CHANNEL_SIMULATOR"
            elif num_wires > self.max_wires_planck2:
                two_q_gates = sum(1 for op in exp_tape.operations if op.num_wires >= 2)
                is_pure_clifford = all(op.is_clifford for op in exp_tape.operations)
                eff_cuts = 0 if is_pure_clifford else two_q_gates
                raw_cuts = eff_cuts
                mode = "OUT_OF_RANGE"
            else:
                ir = exp_tape.to_circuit_ir()
                raw_ana = count_effective_zz_cuts(ir)
                fused_ir = dag_zz_fuse(ir)
                fused_ana = count_effective_zz_cuts(fused_ir)
                raw_cuts = int(raw_ana.effective_cuts)
                eff_cuts = int(fused_ana.effective_cuts)
                fused_zz_blocks = int(fused_ana.fused_zz_blocks)
                two_q_gates = int(fused_ana.two_qubit_gates)
                is_pure_clifford = bool(fused_ana.is_pure_clifford)
                if is_pure_clifford:
                    mode = "NATIVE_CLIFFORD_MBQC"
                elif eff_cuts <= eff_max_cuts:
                    mode = "HYBRID_CIRCUIT_CUTTING"
                else:
                    mode = "NATIVE_BLOCH_FALLBACK"
        elif ir_direct is not None:
            num_wires = int(ir_direct.num_qubits)
            raw_ana = count_effective_zz_cuts(ir_direct)
            fused_ir = dag_zz_fuse(ir_direct)
            fused_ana = count_effective_zz_cuts(fused_ir)
            raw_cuts = int(raw_ana.effective_cuts)
            eff_cuts = int(fused_ana.effective_cuts)
            fused_zz_blocks = int(fused_ana.fused_zz_blocks)
            two_q_gates = int(fused_ana.two_qubit_gates)
            is_pure_clifford = bool(fused_ana.is_pure_clifford)
            if num_wires > self.max_wires_planck2:
                mode = "OUT_OF_RANGE"
            elif is_pure_clifford:
                mode = "NATIVE_CLIFFORD_MBQC"
            elif eff_cuts <= eff_max_cuts:
                mode = "HYBRID_CIRCUIT_CUTTING"
            else:
                mode = "NATIVE_BLOCH_FALLBACK"
        else:
            assert ledger_fallback is not None
            num_wires = int(
                ledger_fallback.input_qubits
                + ledger_fallback.memory_qubits
                + ledger_fallback.ancilla_qubits
            )
            eff_cuts = int(ledger_fallback.non_clifford_cuts)
            raw_cuts = eff_cuts
            two_q_gates = int(ledger_fallback.two_qubit_gates or 0)
            if ledger_fallback.shots_per_prediction is not None:
                eff_shots = int(ledger_fallback.shots_per_prediction)
            is_pure_clifford = (eff_cuts == 0)
            if num_wires > self.max_wires_planck2:
                mode = "OUT_OF_RANGE"
            elif is_pure_clifford:
                mode = "NATIVE_CLIFFORD_MBQC"
            elif eff_cuts <= eff_max_cuts:
                mode = "HYBRID_CIRCUIT_CUTTING"
            else:
                mode = "NATIVE_BLOCH_FALLBACK"

        # Fallback risk classification
        if mode == "NATIVE_CLIFFORD_MBQC":
            fallback_risk = "NONE"
        elif mode == "HYBRID_CIRCUIT_CUTTING":
            fallback_risk = "ELEVATED" if eff_cuts == eff_max_cuts else "LOW"
        else:
            fallback_risk = "CRITICAL"

        # Spatial packing recommendation for Planck 2 (336Q ceiling + max_cuts ceiling)
        if mode == "NATIVE_CLIFFORD_MBQC" and 1 <= num_wires <= self.max_wires_planck2:
            circuits_per_job = self.max_wires_planck2 // num_wires
            packed_wires = circuits_per_job * num_wires
            packed_cuts = 0
        elif mode == "HYBRID_CIRCUIT_CUTTING" and 1 <= num_wires <= self.max_wires_planck2:
            wire_cap = self.max_wires_planck2 // num_wires
            cut_cap = (eff_max_cuts // eff_cuts) if eff_cuts > 0 else wire_cap
            circuits_per_job = max(1, min(wire_cap, cut_cap))
            packed_wires = circuits_per_job * num_wires
            packed_cuts = circuits_per_job * eff_cuts
        else:
            circuits_per_job = 0
            packed_wires = 0
            packed_cuts = 0

        total_logical_circuits = circuits_per_eval * eff_evals
        estimated_shots_per_run = int(total_logical_circuits * eff_shots)
        if circuits_per_job > 0:
            packed_jobs = int(math.ceil(total_logical_circuits / float(circuits_per_job)))
            packed_shots_per_run = int(packed_jobs * eff_shots)
        else:
            packed_jobs = None
            packed_shots_per_run = None

        recommended_spatial_packing = {
            "circuits_per_job": int(circuits_per_job),
            "packed_wires": int(packed_wires),
            "packed_cuts": int(packed_cuts),
            "max_wires_planck2": self.max_wires_planck2,
            "max_cuts": eff_max_cuts,
            "packed_jobs_per_run": packed_jobs,
            "packed_shots_per_run": packed_shots_per_run,
            "shot_reduction_factor": float(circuits_per_job) if circuits_per_job > 0 else 0.0,
        }

        # Local MPS feasibility estimation (exact memory bound for complex128 tensors)
        est_mps_mem_mb = (num_wires * 2 * (self.mps_chi_max**2) * 16.0) / (1024.0 * 1024.0)
        mps_local_feasible = (
            (not has_channels)
            and (num_wires <= 128)
            and (est_mps_mem_mb <= 512.0)
            and (two_q_gates <= 4000)
        )

        # Decisive GO/NO-GO verdict
        if has_channels:
            verdict = "FAIL_NON_UNITARY_CHANNEL"
        elif mode in ("NATIVE_BLOCH_FALLBACK", "OUT_OF_RANGE"):
            verdict = "FAIL_BLOCK_FALLBACK"
        elif eff_budget is not None and estimated_shots_per_run > eff_budget:
            verdict = "FAIL_BUDGET_EXCEEDED"
        elif mode == "NATIVE_CLIFFORD_MBQC":
            verdict = "PASS_CLIFFORD_336Q"
        elif fallback_risk == "ELEVATED":
            verdict = "WARN_BOUNDARY_CUTS"
        else:
            verdict = "PASS_HYBRID_EXACT"

        return {
            "target": target_name,
            "num_wires": int(num_wires),
            "effective_cuts": int(eff_cuts),
            "raw_effective_cuts": int(raw_cuts),
            "fused_zz_blocks": int(fused_zz_blocks),
            "two_qubit_gates": int(two_q_gates),
            "is_pure_clifford": bool(is_pure_clifford),
            "predicted_planck2_mode": mode,
            "fallback_risk": fallback_risk,
            "circuits_per_eval": int(circuits_per_eval),
            "estimated_shots_per_run": int(estimated_shots_per_run),
            "recommended_spatial_packing": recommended_spatial_packing,
            "mps_local_feasible": bool(mps_local_feasible),
            "estimated_mps_memory_mb": round(est_mps_mem_mb, 4),
            "simulator_only_measurements": bool(sim_only_meas),
            "verdict": verdict,
        }

    @classmethod
    def inspect(
        cls,
        target: QNode | CircuitTape | QuantumCircuitIR | DomainApplication,
        *,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        shots: int | None = None,
        num_evals: int = 1,
        max_cuts: int = 5,
        max_wires_planck2: int = 336,
        mps_chi_max: int = 32,
        max_budget_shots: int | None = None,
    ) -> dict[str, Any]:
        """Convenience one-shot classmethod wrapper around ``LowShotWorkflowAudit(...).audit(...)``."""
        auditor = cls(
            default_shots=256 if shots is None else int(shots),
            max_cuts=max_cuts,
            max_wires_planck2=max_wires_planck2,
            mps_chi_max=mps_chi_max,
            max_budget_shots=max_budget_shots,
        )
        return auditor.audit(
            target,
            args=args,
            kwargs=kwargs,
            shots=shots,
            num_evals=num_evals,
            max_cuts=max_cuts,
            max_budget_shots=max_budget_shots,
        )


# ---------------------------------------------------------------------------
# Deterministic Canonical JSON & SHA-256 Integrity Helpers
# ---------------------------------------------------------------------------

def _to_json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays, dataclasses, tuples, sets, and Paths into canonical JSON types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Benchmark report contains non-finite float: {obj!r}")
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Benchmark report contains non-finite NumPy float: {val!r}")
        return val
    if isinstance(obj, complex) or isinstance(obj, np.complexfloating):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, ResourceLedger):
        return _to_json_safe(obj.as_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_to_json_safe(x) for x in obj), key=lambda x: json.dumps(x, sort_keys=True))
    return repr(obj)


def _canonical_sha256(payload: Any) -> str:
    canonical = json.dumps(
        _to_json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# BenchmarkHarness (Reproducible SHA-256 Verified Publication Audit Runner)
# ---------------------------------------------------------------------------

class BenchmarkHarness:
    """Standardized reproducible benchmark runner for ``DomainApplication`` or ``(model, dataset)``.

    Executes the full audit pipeline ``preflight_audit -> run -> benchmark_vs_classical ->
    ResourceLedger``, hashes canonicalized inputs & outputs with SHA-256, and returns a
    clean JSON-serializable publication audit report.
    """

    SCHEMA_VERSION: str = "qmemnet.benchmark.v3.0"

    def __init__(
        self,
        *,
        seed: int = 2026,
        max_budget_shots: int | None = None,
        strict_preflight: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.max_budget_shots = None if max_budget_shots is None else int(max_budget_shots)
        self.strict_preflight = bool(strict_preflight)

    def run_application(
        self,
        app: DomainApplication,
        *,
        run_args: Sequence[Any] = (),
        run_kwargs: Mapping[str, Any] | None = None,
        benchmark_args: Sequence[Any] | None = None,
        benchmark_kwargs: Mapping[str, Any] | None = None,
        preflight_kwargs: Mapping[str, Any] | None = None,
        dataset_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the full reproducible audit pipeline on a ``DomainApplication`` instance."""
        if not isinstance(app, DomainApplication):
            raise TypeError(f"Expected DomainApplication instance, got {type(app).__name__}")

        r_kw = dict(run_kwargs or {})
        b_args = run_args if benchmark_args is None else benchmark_args
        b_kw = r_kw if benchmark_kwargs is None else dict(benchmark_kwargs)
        p_kw = dict(preflight_kwargs or {})

        input_payload = {
            "application": app.metadata(),
            "seed": self.seed,
            "run_args": run_args,
            "run_kwargs": r_kw,
            "benchmark_args": b_args,
            "benchmark_kwargs": b_kw,
            "preflight_kwargs": p_kw,
            "dataset_meta": dict(dataset_meta or {}),
        }
        input_sha256 = _canonical_sha256(input_payload)

        t0 = time.perf_counter()
        preflight = app.preflight_audit(**p_kw)
        t1 = time.perf_counter()

        verdict = str(preflight.get("verdict", ""))
        if self.strict_preflight and verdict.startswith("FAIL"):
            raise RuntimeError(
                f"BenchmarkHarness blocked execution of {app.app_name!r}: preflight verdict={verdict!r}"
            )
        if self.max_budget_shots is not None:
            est_shots = int(preflight.get("estimated_shots_per_run", 0))
            if est_shots > self.max_budget_shots:
                raise RuntimeError(
                    f"BenchmarkHarness blocked execution of {app.app_name!r}: "
                    f"estimated_shots_per_run={est_shots} > max_budget_shots={self.max_budget_shots}"
                )

        run_result = app.run(*run_args, **r_kw)
        t2 = time.perf_counter()

        classical_cmp = app.benchmark_vs_classical(*b_args, **b_kw)
        t3 = time.perf_counter()

        ledger = app.resources()
        if not isinstance(ledger, ResourceLedger):
            raise TypeError(
                f"{app.__class__.__name__}.resources() must return ResourceLedger, got {type(ledger).__name__}"
            )

        output_payload = _to_json_safe(
            {
                "preflight_audit": preflight,
                "run_result": run_result,
                "classical_comparison": classical_cmp,
                "resource_ledger": ledger.as_dict(),
            }
        )
        output_sha256 = _canonical_sha256(output_payload)

        report_core = {
            "schema_version": self.SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": self.seed,
            "application": app.metadata(),
            "dataset_meta": _to_json_safe(dict(dataset_meta or {})),
            "preflight_audit": output_payload["preflight_audit"],
            "run_result": output_payload["run_result"],
            "classical_comparison": output_payload["classical_comparison"],
            "resource_ledger": output_payload["resource_ledger"],
            "timing": {
                "preflight_seconds": round(t1 - t0, 6),
                "run_seconds": round(t2 - t1, 6),
                "benchmark_seconds": round(t3 - t2, 6),
                "total_seconds": round(t3 - t0, 6),
            },
        }
        report_sha256 = _canonical_sha256(report_core)
        report = dict(report_core)
        report["integrity"] = {
            "algorithm": "sha256",
            "input_sha256": input_sha256,
            "output_sha256": output_sha256,
            "report_sha256": report_sha256,
        }
        return report

    def run_model_dataset(
        self,
        model: Any,
        dataset: Mapping[str, Any],
        *,
        classical_baseline: Any | None = None,
        metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        app_name: str | None = None,
        domain: str = "quantum_ml",
    ) -> dict[str, Any]:
        """Standardized runner wrapping an arbitrary ``(model, dataset)`` pair into a full audit report."""
        x_train = np.asarray(dataset["X_train"], dtype=np.float64)
        y_train = np.asarray(dataset["y_train"])
        x_test = np.asarray(dataset.get("X_test", x_train), dtype=np.float64)
        y_test = np.asarray(dataset.get("y_test", y_train))

        if metric_fn is None:
            def _default_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
                if y_true.dtype.kind in ("i", "u", "b"):
                    return float(np.mean(np.asarray(y_pred) == y_true))
                return float(-np.mean((np.asarray(y_pred, dtype=np.float64) - y_true.astype(np.float64)) ** 2))

            eval_metric = _default_metric
        else:
            eval_metric = metric_fn

        harness_budget = self.max_budget_shots
        resolved_app_name = app_name or type(model).__name__
        resolved_domain = domain
        resolved_desc = f"BenchmarkHarness adapter for {type(model).__name__}"

        class _ModelDatasetAdapter(DomainApplication):
            app_name = resolved_app_name
            domain = resolved_domain
            description = resolved_desc

            def preflight_audit(self_app, **kwargs: Any) -> dict[str, Any]:
                qn = getattr(model, "qnode", None)
                if isinstance(qn, QNode):
                    return LowShotWorkflowAudit.inspect(qn, max_budget_shots=harness_budget)
                return LowShotWorkflowAudit.inspect(self_app, max_budget_shots=harness_budget)

            def run(self_app, *args: Any, **kwargs: Any) -> dict[str, Any]:
                if hasattr(model, "fit") and callable(model.fit):
                    model.fit(x_train, y_train)
                if hasattr(model, "predict") and callable(model.predict):
                    preds = np.asarray(model.predict(x_test))
                elif callable(model):
                    preds = np.asarray(model(x_test))
                else:
                    raise TypeError(f"Model {type(model).__name__} must implement .predict() or be callable")
                score = float(eval_metric(y_test, preds))
                return {"metric_score": score, "n_test": int(len(y_test))}

            def benchmark_vs_classical(self_app, *args: Any, **kwargs: Any) -> dict[str, Any]:
                if classical_baseline is None:
                    # Minimal zero-dependency deterministic majority / mean baseline
                    if y_train.dtype.kind in ("i", "u", "b"):
                        vals, cnts = np.unique(y_train, return_counts=True)
                        pred_c = np.full_like(y_test, vals[int(np.argmax(cnts))])
                    else:
                        pred_c = np.full_like(y_test, float(np.mean(y_train)), dtype=np.float64)
                    c_name = "deterministic_null_baseline"
                else:
                    if hasattr(classical_baseline, "fit") and callable(classical_baseline.fit):
                        classical_baseline.fit(x_train, y_train)
                    pred_c = np.asarray(
                        classical_baseline.predict(x_test)
                        if hasattr(classical_baseline, "predict")
                        else classical_baseline(x_test)
                    )
                    c_name = type(classical_baseline).__name__
                return {
                    "classical_baseline": c_name,
                    "classical_metric_score": float(eval_metric(y_test, pred_c)),
                }

            def resources(self_app) -> ResourceLedger:
                if hasattr(model, "resources") and callable(model.resources):
                    r = model.resources()
                    if isinstance(r, ResourceLedger):
                        return r
                n_q = int(getattr(model, "n_qubits", getattr(model, "wires", max(1, x_train.shape[-1]))))
                return ResourceLedger(
                    access_model="HYBRID_QUANTUM_CLASSICAL",
                    input_qubits=max(1, n_q),
                    memory_qubits=0,
                    copies_per_prediction=1,
                    execution_mode="EXACT_SIMULATOR",
                )

        adapter = _ModelDatasetAdapter()
        return self.run_application(
            adapter,
            dataset_meta={
                "train_shape": list(x_train.shape),
                "test_shape": list(x_test.shape),
                "data_sha256": _canonical_sha256(
                    {"X_train": x_train, "y_train": y_train, "X_test": x_test, "y_test": y_test}
                ),
            },
        )

    def run(self, target: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Dispatch to ``run_application`` for ``DomainApplication`` or ``run_model_dataset`` for ``(model, dataset)``."""
        if isinstance(target, DomainApplication):
            return self.run_application(target, *args, **kwargs)
        if args and isinstance(args[0], Mapping):
            return self.run_model_dataset(target, args[0], **kwargs)
        if "dataset" in kwargs:
            ds = kwargs.pop("dataset")
            return self.run_model_dataset(target, ds, **kwargs)
        raise TypeError(
            "BenchmarkHarness.run expects a DomainApplication or (model, dataset_dict)"
        )

    @staticmethod
    def verify_report_integrity(report: Mapping[str, Any]) -> bool:
        """Recompute SHA-256 digests over ``report`` and return ``True`` iff completely untampered."""
        integrity = report.get("integrity")
        if not isinstance(integrity, Mapping):
            return False
        expected_out = integrity.get("output_sha256")
        expected_rep = integrity.get("report_sha256")
        if not expected_out or not expected_rep:
            return False

        output_payload = {
            "preflight_audit": report.get("preflight_audit"),
            "run_result": report.get("run_result"),
            "classical_comparison": report.get("classical_comparison"),
            "resource_ledger": report.get("resource_ledger"),
        }
        actual_out = _canonical_sha256(output_payload)
        if actual_out != expected_out:
            return False

        core = {k: v for k, v in report.items() if k != "integrity"}
        actual_rep = _canonical_sha256(core)
        return actual_rep == expected_rep

    @staticmethod
    def to_json(report: Mapping[str, Any], *, indent: int = 2) -> str:
        """Serialize a benchmark report to deterministic publication-ready JSON."""
        return json.dumps(_to_json_safe(report), indent=indent, sort_keys=True, allow_nan=False)


__all__ = [
    "BenchmarkHarness",
    "DomainApplication",
    "LowShotWorkflowAudit",
    "_ALGORITHM_REGISTRY",
    "_APP_REGISTRY",
    "_NATIVE_LAYER_REGISTRY",
    "get_algorithm",
    "get_app",
    "get_native_layer",
    "list_algorithms",
    "list_apps",
    "list_native_layers",
    "register_algorithm",
    "register_app",
    "register_native_layer",
]
