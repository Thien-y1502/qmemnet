"""HTTP/2 Keep-Alive Ojanvu Planck 2 backend and zero-API-key RecordedReplayBackend."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

import numpy as np

from ..circuits.compiler import (
    CutBudgetExceededError,
    QuantumCircuitIR,
    count_effective_zz_cuts,
)
from ..core.observables import Observable
from ..core.resources import ShotBudgetGuard
from ..solvers.optical_solvers import (
    OpticalIterativeRefinementSolver,
    OpticalLinearRefinementResult,
)
from .job import (
    OjanvuAPIError,
    OjanvuCircuitAnalysisResult,
    OjanvuCircuitExperimentResult,
    OjanvuDeviceCapabilities,
    OjanvuHamiltonianResult,
    OjanvuIsingResult,
    OjanvuJob,
    OjanvuLinearRawResult,
    OjanvuQUBOResult,
    OjanvuResult,
    canonical_sha256,
    redact_secret,
)

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

DEFAULT_OJANVU_BASE_URL = "https://api.ojanvu.com"
_BITSTRING_RE = re.compile(r"^[01]+$")
_TERMINAL_STATUSES = frozenset(
    {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "REJECTED", "ERROR", "TIMED_OUT"}
)
_DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "recorded_planck2_replay.json"


_FALLBACK_EXECUTION_MODES = frozenset(
    {
        "NATIVE_BLOCH",
        "NATIVE_BLOCH_FALLBACK",
        "CQO_BLOCH_OPTICAL",
        "BLOCH_FALLBACK",
    }
)


def _coerce_circuit_ir(circuit: Any, *, default_name: str = "circuit") -> QuantumCircuitIR:
    if isinstance(circuit, QuantumCircuitIR):
        return circuit
    if isinstance(circuit, str):
        return QuantumCircuitIR.from_openqasm(circuit, name=default_name)
    return QuantumCircuitIR.from_qiskit(circuit)


def _extract_embedded_qasm_result(raw_result: Any) -> dict[str, Any]:
    if not isinstance(raw_result, str) or not raw_result.strip():
        return {}
    for line in reversed(raw_result.splitlines()):
        s = line.strip()
        if s.startswith("{") and '"qasm_result"' in s:
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict) and isinstance(parsed.get("qasm_result"), dict):
                    return dict(parsed["qasm_result"])
            except Exception:
                continue
    return {}


def _extract_execution_mode(resp: Mapping[str, Any], embedded: Mapping[str, Any], fallback: str) -> str:
    for src in (resp, resp.get("result"), resp.get("metadata"), embedded):
        if isinstance(src, Mapping):
            val = src.get("execution_mode")
            if isinstance(val, str) and val.strip():
                return val.strip()
    return fallback


def _extract_exec_time_s(resp: Mapping[str, Any]) -> float | None:
    for src in (resp, resp.get("result")):
        if isinstance(src, Mapping):
            for k in ("execution_time", "execution_time_s", "solve_time_s"):
                v = src.get(k)
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                    return float(v)
            for k in ("elapsed_ms", "execution_time_ms"):
                v = src.get(k)
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                    return float(v) / 1000.0
    return None


def _extract_billed_shots(resp: Mapping[str, Any], default_shots: int) -> int:
    for src in (resp, resp.get("result"), resp.get("metadata")):
        if isinstance(src, Mapping):
            for k in ("billed_shots", "shots_billed", "shots_used", "charged_shots"):
                v = src.get(k)
                if not isinstance(v, bool) and isinstance(v, (int, float)) and v >= 0:
                    return int(round(float(v)))
    return max(0, int(default_shots))


class OjanvuHTTPTransport:
    """Persistent HTTP/2 Keep-Alive transport with stdlib fallback and secret redaction."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OJANVU_BASE_URL,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = (api_key or os.environ.get("OJANVU_API_KEY") or "").strip() or None
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self._client: Any = None
        if httpx is not None:
            try:
                self._client = httpx.Client(base_url=self.base_url, http2=True, timeout=self.timeout_s)
            except Exception:
                self._client = httpx.Client(base_url=self.base_url, http2=False, timeout=self.timeout_s)

    @property
    def has_api_key(self) -> bool:
        return self._api_key is not None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _headers(self, require_auth: bool) -> dict[str, str]:
        hdrs = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "qmemnet-ojanvu-sdk/3.2.0",
        }
        if require_auth:
            if not self._api_key:
                raise OjanvuAPIError(
                    "Missing Ojanvu API key. Export OJANVU_API_KEY or pass api_key=... (or use 'planck2_replay')."
                )
            hdrs["Authorization"] = f"Bearer {self._api_key}"
            hdrs["X-API-Key"] = self._api_key
        elif self._api_key:
            hdrs["Authorization"] = f"Bearer {self._api_key}"
            hdrs["X-API-Key"] = self._api_key
        return hdrs

    def request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        hdrs = self._headers(require_auth=require_auth)
        body_bytes = None if payload is None else json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                if self._client is not None:
                    resp = self._client.request(method.upper(), path, headers=hdrs, content=body_bytes)
                    status = int(resp.status_code)
                    raw_text = resp.text
                    retry_hdr = resp.headers.get("Retry-After")
                else:
                    req = urllib.request.Request(
                        f"{self.base_url}{path}",
                        data=body_bytes,
                        headers=hdrs,
                        method=method.upper(),
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=self.timeout_s) as uresp:
                            status = int(uresp.status)
                            raw_text = uresp.read().decode("utf-8", errors="replace")
                            retry_hdr = uresp.headers.get("Retry-After")
                    except urllib.error.HTTPError as herr:
                        status = int(herr.code)
                        raw_text = herr.read().decode("utf-8", errors="replace")
                        retry_hdr = herr.headers.get("Retry-After") if herr.headers else None

                if status in (429, 502, 503, 504) and attempt < self.max_retries:
                    wait_s = min(8.0, 0.6 * (2**attempt))
                    if retry_hdr:
                        try:
                            wait_s = min(15.0, max(wait_s, float(retry_hdr)))
                        except ValueError:
                            pass
                    time.sleep(wait_s)
                    continue

                if status < 200 or status >= 300:
                    raise OjanvuAPIError(
                        f"Ojanvu {method.upper()} {path} failed with HTTP {status}: {raw_text[:400]}",
                        status_code=status,
                        api_key=self._api_key,
                    )

                parsed = json.loads(raw_text) if raw_text.strip() else {}
                if not isinstance(parsed, dict):
                    return {"data": parsed}
                return parsed
            except OjanvuAPIError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise OjanvuAPIError(
                    f"Transport failure on {method.upper()} {path}: {exc}",
                    api_key=self._api_key,
                ) from None

        raise OjanvuAPIError(f"Exhausted retries on {path}: {last_err}", api_key=self._api_key)

    def __repr__(self) -> str:
        key_state = "[SET:REDACTED]" if self._api_key else "[UNSET]"
        proto = "httpx-http2" if self._client is not None else "urllib"
        return f"OjanvuHTTPTransport(base_url={self.base_url!r}, auth={key_state}, proto={proto})"


class OjanvuBackend:
    """Live Ojanvu Planck 2 gate-model & native optical solver backend (Qiskit-idiomatic)."""

    name: str = "planck2"
    max_qubits: int = 336

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_OJANVU_BASE_URL,
        device_id: str | None = None,
        budget_guard: ShotBudgetGuard | None = None,
        max_shots: int = 4500,
        max_cuts: int = 40,
        connected_4q_cut_limit: int | None = None,
        max_gamma: float | None = None,
        max_linear_dim: int = 64,
        preflight_analyze: bool = False,
        emit_native_rzz: bool = False,
        raw_provider_bit_order: str = "little",
        ising_energy_convention: str = "negated",
        enable_cache: bool = False,
        poll_interval_s: float = 0.35,
        timeout_s: float = 90.0,
        transport: OjanvuHTTPTransport | None = None,
    ) -> None:
        if raw_provider_bit_order not in ("little", "big"):
            raise ValueError("raw_provider_bit_order must be 'little' or 'big'")
        conv = str(ising_energy_convention).strip().lower()
        if conv not in ("negated", "minimize"):
            raise ValueError("ising_energy_convention must be 'negated' or 'minimize'")
        if int(max_cuts) < 1:
            raise ValueError("max_cuts must be >= 1")
        if int(max_linear_dim) < 1 or int(max_linear_dim) > 64:
            raise ValueError("max_linear_dim must lie in [1, 64]")
        if max_gamma is not None and float(max_gamma) < 1.0:
            raise ValueError("max_gamma must be >= 1.0 when provided")
        self.transport = (
            OjanvuHTTPTransport(base_url=base_url, api_key=api_key, timeout_s=timeout_s)
            if transport is None
            else transport
        )
        self.device_id = device_id
        self.budget_guard = ShotBudgetGuard(max_shots=max_shots) if budget_guard is None else budget_guard
        self.max_cuts = int(max_cuts)
        self.connected_4q_cut_limit = None if connected_4q_cut_limit is None else int(connected_4q_cut_limit)
        self.max_gamma = None if max_gamma is None else float(max_gamma)
        self.max_linear_dim = int(max_linear_dim)
        self.preflight_analyze = bool(preflight_analyze)
        self.emit_native_rzz = bool(emit_native_rzz)
        self.raw_provider_bit_order = raw_provider_bit_order
        self.ising_energy_convention = conv
        self.enable_cache = bool(enable_cache)
        self.poll_interval_s = float(poll_interval_s)
        self.timeout_s = float(timeout_s)
        self._circuit_cache: dict[tuple[str, int], OjanvuCircuitExperimentResult] = {}
        self.recorded_circuits: dict[str, dict[str, Any]] = {}
        self.recorded_qubo: dict[str, dict[str, Any]] = {}
        self.recorded_linear: dict[str, dict[str, Any]] = {}

    def get_device_capabilities(self) -> OjanvuDeviceCapabilities:
        """Fetch live processor capabilities from ``GET /v1/devices`` (0 billed shots)."""
        resp = self.transport.request_json("GET", "/v1/devices")
        devices = resp.get("devices") if isinstance(resp, Mapping) else None
        if not isinstance(devices, list) or not devices:
            raise OjanvuAPIError(f"No devices returned by GET /v1/devices: {list(resp.keys())}")
        chosen: Mapping[str, Any] = devices[0]
        if self.device_id:
            for d in devices:
                if isinstance(d, Mapping) and str(d.get("id") or d.get("name")) == self.device_id:
                    chosen = d
                    break
        arch = chosen.get("register_architecture") if isinstance(chosen.get("register_architecture"), Mapping) else {}
        return OjanvuDeviceCapabilities(
            device_id=str(chosen.get("id") or "planck2"),
            name=str(chosen.get("name") or "alpha"),
            device_model=str(chosen.get("device_model") or "Planck 2"),
            status=str(chosen.get("status") or "UNKNOWN"),
            optical_status=str(chosen.get("optical_status") or "UNKNOWN"),
            max_qubits=int(chosen.get("max_qubits") or 336),
            max_qubo_vars=int(chosen.get("max_qubo_vars") or 8192),
            max_hybrid_qubo_vars=int(chosen.get("max_hybrid_qubo_vars") or 1_000_000),
            default_bit_order=str(chosen.get("default_bit_order") or "lsb").strip().lower(),
            supported_bit_orders=tuple(str(x).strip().lower() for x in (chosen.get("supported_bit_orders") or ("lsb", "msb"))),
            native_gates=tuple(str(x).strip().lower() for x in (chosen.get("native_gates") or ())),
            hybrid_max_cuts=int(arch.get("hybrid_universal_entanglement_max_cuts") or 40),
            verified_quantum_volume=int(arch.get("verified_quantum_volume") or 16),
            verified_quops_q=int(arch.get("verified_quops_Q") or 30),
            dense_qubo_vars=int(arch.get("dense_qubo_variables") or 512),
            max_linear_dim=64,
            raw=dict(chosen),
        )

    def sync_capabilities(self) -> OjanvuDeviceCapabilities:
        """Query ``GET /v1/devices`` and synchronize cut budget, bit order, and qubit cap live (0 shots)."""
        caps = self.get_device_capabilities()
        self.max_qubits = caps.max_qubits
        self.max_cuts = caps.hybrid_max_cuts
        self.max_linear_dim = caps.max_linear_dim
        if caps.default_bit_order == "msb":
            self.raw_provider_bit_order = "big"
        elif caps.default_bit_order == "lsb":
            self.raw_provider_bit_order = "little"
        return caps

    def analyze(
        self,
        circuit: Any,
        *,
        emit_native_rzz: bool | None = None,
    ) -> OjanvuCircuitAnalysisResult:
        """Run zero-shot server pre-flight analysis via ``POST /v1/analyze``."""
        if isinstance(circuit, str):
            qasm2 = circuit
        else:
            ir = _coerce_circuit_ir(circuit)
            use_rzz = self.emit_native_rzz if emit_native_rzz is None else bool(emit_native_rzz)
            qasm2 = ir.to_openqasm2(include_measurements=True, emit_native_rzz=use_rzz)
        resp = self.transport.request_json("POST", "/v1/analyze", payload={"circuit": qasm2})
        metrics = resp.get("metrics") if isinstance(resp.get("metrics"), Mapping) else {}
        cutting = resp.get("circuit_cutting") if isinstance(resp.get("circuit_cutting"), Mapping) else {}
        gamma_raw = cutting.get("gamma_overhead")
        gamma_val = float(gamma_raw) if isinstance(gamma_raw, (int, float)) and not isinstance(gamma_raw, bool) else None
        packed_raw = cutting.get("packed_subcircuits")
        packed_val = int(packed_raw) if isinstance(packed_raw, (int, float)) and not isinstance(packed_raw, bool) else None
        twirled_raw = cutting.get("readout_twirled")
        twirled_val = bool(twirled_raw) if isinstance(twirled_raw, bool) else None
        rt_raw = metrics.get("estimated_runtime_sec")
        rt_val = float(rt_raw) if isinstance(rt_raw, (int, float)) and not isinstance(rt_raw, bool) else None
        return OjanvuCircuitAnalysisResult(
            feasibility=str(resp.get("feasibility") or "unknown"),
            badge=str(resp.get("badge") or ""),
            execution_regime=str(resp.get("execution_regime") or "UNKNOWN"),
            summary=str(resp.get("summary") or ""),
            qubits=int(metrics.get("qubits") or 0),
            depth=int(metrics.get("depth") or 0),
            two_qubit_gates=int(metrics.get("two_qubit_gates") or 0),
            non_clifford_ops=int(metrics.get("non_clifford_ops") or 0),
            uses_circuit_cutting=bool(cutting.get("uses_circuit_cutting", False)),
            cut_count=int(cutting.get("cut_count") or 0),
            max_cut_budget=int(cutting.get("max_cut_budget") or self.max_cuts),
            gamma_overhead=gamma_val,
            packed_subcircuits=packed_val,
            readout_twirled=twirled_val,
            estimated_runtime_sec=rt_val,
            raw=dict(resp),
        )

    def __repr__(self) -> str:
        return (
            f"OjanvuBackend(name={self.name!r}, max_qubits={self.max_qubits}, "
            f"remaining_guard_shots={self.budget_guard.remaining_shots})"
        )

    def calibrate_bit_order(self, *, shots: int = 16) -> str:
        """Verify live Planck 2 bitstring endianness using an asymmetric 2-qubit ``X q[0]`` circuit."""
        ir = QuantumCircuitIR(2, [("x", 0)], name="qmemnet_endian_probe")
        qasm2 = ir.to_openqasm2(include_measurements=True)
        self.budget_guard.check_available(shots, endpoint="/v1/jobs")
        submit = self.transport.request_json(
            "POST",
            "/v1/jobs",
            payload={"name": "qmemnet_endian_probe", "circuit": qasm2, "shots": int(shots), "priority": 1},
        )
        jid = str(submit.get("job_id") or submit.get("id") or "")
        detail = self._poll_job(jid, timeout_s=self.timeout_s)
        billed = _extract_billed_shots(detail, shots)
        self.budget_guard.record(billed, endpoint="/v1/jobs", job_id=jid)
        raw_counts = detail.get("counts") or (detail.get("result") or {}).get("counts") or {}
        c01 = int(raw_counts.get("01", 0))
        c10 = int(raw_counts.get("10", 0))
        self.raw_provider_bit_order = "big" if c10 > c01 else "little"
        return self.raw_provider_bit_order

    def _poll_job(self, job_id: str, *, timeout_s: float) -> dict[str, Any]:
        if not job_id:
            raise OjanvuAPIError("Ojanvu submit response did not return a job_id")
        deadline = time.monotonic() + max(1.0, float(timeout_s))
        while True:
            detail = self.transport.request_json("GET", f"/v1/jobs/{job_id}")
            status = str(detail.get("status") or (detail.get("result") or {}).get("status") or "").upper()
            if status == "COMPLETED":
                return detail
            if status in _TERMINAL_STATUSES:
                err_msg = detail.get("error") or detail.get("message") or status
                raise OjanvuAPIError(f"Planck 2 job {job_id} terminated with {status}: {err_msg}")
            if time.monotonic() >= deadline:
                raise OjanvuAPIError(f"Timed out waiting for Planck 2 job {job_id} (last status={status!r})")
            time.sleep(self.poll_interval_s)

    def _normalize_counts_to_qiskit_little_endian(
        self,
        raw_counts: Mapping[str, Any],
        num_qubits: int,
    ) -> dict[str, int]:
        if not isinstance(raw_counts, Mapping) or not raw_counts:
            raise OjanvuAPIError("Provider returned empty measurement counts")
        out: dict[str, int] = {}
        for k, v in raw_counts.items():
            bstr = str(k).strip()
            if not _BITSTRING_RE.fullmatch(bstr) or len(bstr) != num_qubits:
                raise OjanvuAPIError(f"Invalid bitstring key {k!r} for {num_qubits}-qubit circuit")
            norm_key = bstr[::-1] if self.raw_provider_bit_order == "big" else bstr
            out[norm_key] = out.get(norm_key, 0) + int(v)
        return dict(sorted(out.items()))

    def _execute_one_circuit_sync(
        self,
        ir: QuantumCircuitIR,
        *,
        shots: int,
        allow_bloch_fallback: bool,
        priority: int,
        timeout_s: float,
    ) -> OjanvuCircuitExperimentResult:
        analysis = count_effective_zz_cuts(
            ir,
            max_cuts=self.max_cuts,
            connected_4q_limit=self.connected_4q_cut_limit,
        )
        if not allow_bloch_fallback and analysis.effective_cuts > analysis.effective_cut_limit:
            raise CutBudgetExceededError(
                f"Circuit {ir.name!r} requires k_eff={analysis.effective_cuts} cuts "
                f"(> limit={analysis.effective_cut_limit}; connected_component={analysis.max_connected_component_size}) "
                f"while allow_bloch_fallback=False"
            )
        qasm2 = ir.to_openqasm2(include_measurements=True, emit_native_rzz=self.emit_native_rzz)
        qasm_hash = canonical_sha256({"qasm2": qasm2})
        cache_key = (qasm_hash, int(shots))
        if self.enable_cache and cache_key in self._circuit_cache:
            return self._circuit_cache[cache_key]

        if self.preflight_analyze or self.max_gamma is not None:
            pre = self.analyze(qasm2)
            if not allow_bloch_fallback and pre.will_fallback:
                raise CutBudgetExceededError(
                    f"Pre-flight /v1/analyze predicts fallback {pre.execution_regime!r} "
                    f"({pre.badge}) for {ir.name!r} while allow_bloch_fallback=False (0 shots billed)."
                )
            if self.max_gamma is not None and pre.gamma_overhead is not None and pre.gamma_overhead > self.max_gamma:
                raise CutBudgetExceededError(
                    f"Pre-flight /v1/analyze gamma_overhead={pre.gamma_overhead:.2f} exceeds "
                    f"max_gamma={self.max_gamma:.2f} for {ir.name!r} (0 shots billed)."
                )

        self.budget_guard.check_available(shots, endpoint="/v1/jobs")
        payload: dict[str, Any] = {
            "name": ir.name[:64] or "qmemnet_job",
            "circuit": qasm2,
            "shots": int(shots),
            "priority": int(priority),
            "allow_fallback": bool(allow_bloch_fallback),
        }
        if self.device_id:
            payload["device_id"] = self.device_id

        try:
            submit = self.transport.request_json("POST", "/v1/jobs", payload=payload)
        except OjanvuAPIError as exc:
            if not allow_bloch_fallback and exc.status_code == 422 and "fallback" in str(exc).lower():
                raise CutBudgetExceededError(str(exc)) from None
            raise

        jid = str(submit.get("job_id") or submit.get("id") or "")
        detail = self._poll_job(jid, timeout_s=timeout_s)
        billed = _extract_billed_shots(detail, shots)
        self.budget_guard.record(billed, endpoint="/v1/jobs", job_id=jid)

        raw_res_blob = detail.get("raw_result") or (detail.get("result") or {}).get("raw_result")
        embedded = _extract_embedded_qasm_result(raw_res_blob)
        exec_mode = _extract_execution_mode(detail, embedded, analysis.predicted_execution_mode)
        if not allow_bloch_fallback and exec_mode.upper() in _FALLBACK_EXECUTION_MODES:
            raise CutBudgetExceededError(
                f"Planck 2 job {jid} executed in fallback mode {exec_mode!r} while allow_bloch_fallback=False"
            )

        raw_counts = (
            detail.get("counts")
            or (detail.get("result") or {}).get("counts")
            or embedded.get("counts")
            or {}
        )
        counts = self._normalize_counts_to_qiskit_little_endian(raw_counts, ir.num_qubits)
        res_data = detail.get("result_data") if isinstance(detail.get("result_data"), Mapping) else {}
        res_obj = detail.get("result") if isinstance(detail.get("result"), Mapping) else {}
        qec_tel = embedded.get("qec_telemetry") or res_obj.get("qec_telemetry") or {}
        if not isinstance(qec_tel, dict):
            qec_tel = {}

        def _pick_meta(key: str) -> Any:
            for src in (res_data, res_obj, embedded, detail):
                if isinstance(src, Mapping) and src.get(key) is not None:
                    return src.get(key)
            return None

        gamma_v = _pick_meta("gamma_overhead")
        gamma_overhead = float(gamma_v) if isinstance(gamma_v, (int, float)) and not isinstance(gamma_v, bool) else None
        sub_v = _pick_meta("physical_subcircuits") or _pick_meta("packed_subcircuits")
        packed_subcircuits = int(sub_v) if isinstance(sub_v, (int, float)) and not isinstance(sub_v, bool) else None
        twirl_v = _pick_meta("readout_twirled")
        readout_twirled = bool(twirl_v) if isinstance(twirl_v, bool) else None

        dev_id = str(detail.get("device_id") or self.device_id or "planck2")
        exec_t = _extract_exec_time_s(detail)
        rec_hash = canonical_sha256(
            {
                "job_id": jid,
                "qasm_sha256": qasm_hash,
                "counts": counts,
                "execution_mode": exec_mode,
                "billed_shots": billed,
            }
        )
        exp_res = OjanvuCircuitExperimentResult(
            name=ir.name,
            job_id=jid,
            num_qubits=ir.num_qubits,
            shots=int(shots),
            billed_shots=billed,
            counts=counts,
            execution_mode=exec_mode,
            non_clifford_cuts=analysis.effective_cuts,
            qasm_sha256=qasm_hash,
            receipt_sha256=rec_hash,
            qec_telemetry=qec_tel,
            execution_time_s=exec_t,
            device_id=dev_id,
            gamma_overhead=gamma_overhead,
            packed_subcircuits=packed_subcircuits,
            readout_twirled=readout_twirled,
        )
        self._circuit_cache[cache_key] = exp_res
        self.recorded_circuits[qasm_hash] = exp_res.receipt()
        return exp_res

    def run(
        self,
        circuits: Any,
        *,
        shots: int = 256,
        allow_bloch_fallback: bool = False,
        name: str | None = None,
        priority: int = 1,
    ) -> OjanvuJob:
        """Submit one or more circuits (OpenQASM 2/3, QuantumCircuitIR, or Qiskit QuantumCircuit)."""
        is_batch = isinstance(circuits, (list, tuple))
        raw_list = list(circuits) if is_batch else [circuits]
        irs = [
            _coerce_circuit_ir(c, default_name=(name or f"qmemnet_circ_{idx}"))
            for idx, c in enumerate(raw_list)
        ]
        if name and len(irs) == 1:
            irs[0] = QuantumCircuitIR(irs[0].num_qubits, irs[0].gates, name=name)

        exps = [
            self._execute_one_circuit_sync(
                ir,
                shots=int(shots),
                allow_bloch_fallback=bool(allow_bloch_fallback),
                priority=int(priority),
                timeout_s=self.timeout_s,
            )
            for ir in irs
        ]
        result = OjanvuResult(backend_name=self.name, experiments=tuple(exps), bit_order="little")
        jids = tuple(e.job_id for e in exps)
        return OjanvuJob(jids, backend_name=self.name, resolver=lambda _t: result)

    def _resolve_solver_response(self, resp: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        jid = str(resp.get("job_id") or resp.get("id") or (resp.get("result") or {}).get("job_id") or "")
        status = str(resp.get("status") or "").upper()
        if status and status not in ("COMPLETED", "SUCCESS", "OK") and jid:
            resp = self._poll_job(jid, timeout_s=self.timeout_s)
        return jid or "oj_sync_call", resp

    def solve_qubo(
        self,
        matrix: np.ndarray | Sequence[Sequence[float]],
        *,
        shots: int = 20,
        annealing_steps: int = 30,
        algo_type: str = "coherent",
        name: str = "qmemnet_qubo",
    ) -> OjanvuQUBOResult:
        """Solve ``min_{x in {0,1}^N} x^T Q x`` (``N <= 512``) on Planck 2 ``POST /v1/solve/qubo``."""
        q_mat = np.asarray(matrix, dtype=np.float64)
        if q_mat.ndim != 2 or q_mat.shape[0] != q_mat.shape[1] or not (1 <= q_mat.shape[0] <= 512):
            raise ValueError("QUBO matrix must be square with 1 <= N <= 512")
        n_vars = int(q_mat.shape[0])
        eff_shots = max(10, int(shots))
        self.budget_guard.check_available(eff_shots, endpoint="/v1/solve/qubo")

        payload = {
            "name": name,
            "n_vars": n_vars,
            "matrix": np.round(q_mat, 6).tolist(),
            "shots": eff_shots,
            "annealing_steps": int(annealing_steps),
            "algo_type": str(algo_type),
        }
        payload_hash = canonical_sha256({"n_vars": n_vars, "matrix": payload["matrix"]})
        raw_resp = self.transport.request_json("POST", "/v1/solve/qubo?sync=true", payload=payload)
        jid, resp = self._resolve_solver_response(raw_resp)
        billed = _extract_billed_shots(resp, eff_shots)
        self.budget_guard.record(billed, endpoint="/v1/solve/qubo", job_id=jid)

        sol_raw: Any = None
        for src in (resp, resp.get("result")):
            if isinstance(src, Mapping):
                for key in ("best_bitstring", "bitstring", "best_solution", "solution", "x"):
                    if src.get(key) is not None:
                        sol_raw = src[key]
                        break
            if sol_raw is not None:
                break

        if isinstance(sol_raw, str) and _BITSTRING_RE.fullmatch(sol_raw.strip()):
            bstr = sol_raw.strip()
            x_vec = np.array([1.0 if ch == "1" else 0.0 for ch in bstr], dtype=np.float64)
        elif isinstance(sol_raw, (list, tuple)):
            x_vec = np.array([1.0 if float(v) > 0.5 else 0.0 for v in sol_raw], dtype=np.float64)
            bstr = "".join("1" if v > 0.5 else "0" for v in x_vec)
        else:
            raise OjanvuAPIError(f"Unable to parse QUBO solution from response keys={list(resp.keys())}")

        if x_vec.size != n_vars:
            raise OjanvuAPIError(f"QUBO solution length {x_vec.size} != n_vars={n_vars}")

        energy = float(x_vec @ q_mat @ x_vec)
        exec_t = _extract_exec_time_s(resp)
        rec_hash = canonical_sha256({"job_id": jid, "payload_sha256": payload_hash, "bitstring": bstr})
        out = OjanvuQUBOResult(
            job_id=jid,
            bitstring=bstr,
            solution=x_vec,
            energy=energy,
            billed_shots=billed,
            execution_time_s=exec_t,
            receipt_sha256=rec_hash,
        )
        self.recorded_qubo[payload_hash] = out.receipt()
        return out

    def solve_bqm_hybrid(
        self,
        *,
        n_vars: int,
        linear: Sequence[float],
        edges: Sequence[Sequence[float]],
        block_size: int = 256,
        sweeps: int = 2,
        max_blocks: int = 4,
        annealing_steps: int = 30,
        shots_per_block: int = 10,
        name: str = "qmemnet_bqm_hybrid",
    ) -> OjanvuQUBOResult:
        """Solve large-scale sparse BQM via ``POST /v1/solve/qubo/hybrid``."""
        est_shots = int(sweeps) * int(max_blocks) * max(10, int(shots_per_block))
        self.budget_guard.check_available(est_shots, endpoint="/v1/solve/qubo/hybrid")
        payload = {
            "name": name,
            "n_vars": int(n_vars),
            "linear": [float(v) for v in linear],
            "edges": [[int(e[0]), int(e[1]), float(e[2])] for e in edges],
            "block_size": int(block_size),
            "sweeps": int(sweeps),
            "max_blocks": int(max_blocks),
            "annealing_steps": int(annealing_steps),
            "shots_per_block": max(10, int(shots_per_block)),
        }
        raw_resp = self.transport.request_json("POST", "/v1/solve/qubo/hybrid?sync=true", payload=payload)
        jid, resp = self._resolve_solver_response(raw_resp)
        billed = _extract_billed_shots(resp, est_shots)
        self.budget_guard.record(billed, endpoint="/v1/solve/qubo/hybrid", job_id=jid)

        sol_raw: Any = None
        for src in (resp, resp.get("result")):
            if isinstance(src, Mapping):
                for key in ("best_bitstring", "bitstring", "best_solution", "solution"):
                    if src.get(key) is not None:
                        sol_raw = src[key]
                        break
            if sol_raw is not None:
                break
        if isinstance(sol_raw, str):
            bstr = sol_raw.strip()
            x_vec = np.array([1.0 if ch == "1" else 0.0 for ch in bstr], dtype=np.float64)
        else:
            x_vec = np.array([1.0 if float(v) > 0.5 else 0.0 for v in sol_raw], dtype=np.float64)
            bstr = "".join("1" if v > 0.5 else "0" for v in x_vec)
        energy = float(np.dot(payload["linear"], x_vec)) + sum(
            float(w) * x_vec[int(u)] * x_vec[int(v)] for u, v, w in payload["edges"]
        )
        return OjanvuQUBOResult(
            job_id=jid,
            bitstring=bstr,
            solution=x_vec,
            energy=energy,
            billed_shots=billed,
            execution_time_s=_extract_exec_time_s(resp),
            receipt_sha256=canonical_sha256({"job_id": jid, "bitstring": bstr}),
        )

    def solve_ising(
        self,
        J: np.ndarray | Sequence[Sequence[float]],
        h: np.ndarray | Sequence[float],
        *,
        shots: int = 20,
        annealing_steps: int = 30,
        algo_type: str = "coherent",
        hardware_convention: str | None = None,
        name: str = "qmemnet_ising",
    ) -> OjanvuIsingResult:
        """Minimize ``H(s) = s^T J s + h^T s`` (``s_i in {-1, +1}``) on ``POST /v1/solve/ising``.

        When ``hardware_convention`` (defaulting to ``self.ising_energy_convention``, ``'negated'``)
        is ``'negated'``, the wire payload sends ``(-J, -h)`` to compensate for Planck 2's
        ``-s^T J s - h^T s`` endpoint sign convention while always returning ``energy = s^T J s + h^T s``.
        Set ``hardware_convention='minimize'`` (or ``ising_energy_convention='minimize'``) if the
        server endpoint natively minimizes ``+s^T J s + h^T s``.
        """
        j_mat = np.asarray(J, dtype=np.float64)
        h_vec = np.asarray(h, dtype=np.float64).reshape(-1)
        n_spins = int(h_vec.size)
        if j_mat.shape != (n_spins, n_spins):
            raise ValueError("J must have shape (len(h), len(h))")
        hw_conv = self.ising_energy_convention if hardware_convention is None else str(hardware_convention).strip().lower()
        if hw_conv not in ("negated", "minimize"):
            raise ValueError(f"hardware_convention must be 'negated' or 'minimize', got {hardware_convention!r}")
        wire_sign = -1.0 if hw_conv == "negated" else 1.0
        eff_shots = max(10, int(shots))
        self.budget_guard.check_available(eff_shots, endpoint="/v1/solve/ising")
        payload = {
            "name": name,
            "J": np.round(wire_sign * j_mat, 6).tolist(),
            "h": np.round(wire_sign * h_vec, 6).tolist(),
            "shots": eff_shots,
            "annealing_steps": int(annealing_steps),
            "algo_type": str(algo_type),
        }
        raw_resp = self.transport.request_json("POST", "/v1/solve/ising?sync=true", payload=payload)
        jid, resp = self._resolve_solver_response(raw_resp)
        billed = _extract_billed_shots(resp, eff_shots)
        self.budget_guard.record(billed, endpoint="/v1/solve/ising", job_id=jid)

        raw_s: Any = None
        for src in (resp, resp.get("result")):
            if isinstance(src, Mapping):
                for key in ("best_spins", "spins", "best_bitstring", "bitstring", "best_solution", "solution"):
                    if src.get(key) is not None:
                        raw_s = src[key]
                        break
            if raw_s is not None:
                break
        if isinstance(raw_s, str):
            bstr = raw_s.strip()
            spins = np.array([1 if ch == "1" else -1 for ch in bstr], dtype=np.int64)
        else:
            vals = [int(round(float(v))) for v in raw_s]
            if all(v in (-1, 1) for v in vals):
                spins = np.asarray(vals, dtype=np.int64)
                bstr = "".join("1" if s > 0 else "0" for s in spins)
            else:
                spins = np.array([1 if v > 0 else -1 for v in vals], dtype=np.int64)
                bstr = "".join("1" if s > 0 else "0" for s in spins)
        energy = float((spins @ j_mat @ spins) + np.dot(h_vec, spins))
        return OjanvuIsingResult(
            job_id=jid,
            spins=spins,
            bitstring=bstr,
            energy=energy,
            billed_shots=billed,
            execution_time_s=_extract_exec_time_s(resp),
            receipt_sha256=canonical_sha256({"job_id": jid, "bitstring": bstr}),
        )

    def solve_linear_raw(
        self,
        A: np.ndarray | Sequence[Sequence[float]],
        b: np.ndarray | Sequence[float],
        *,
        iterations: int = 15,
        algo_type: str = "cv_inv",
        name: str = "qmemnet_linear_raw",
    ) -> OjanvuLinearRawResult:
        """Execute one raw coherent optical linear solve ``A x = b`` (``1 <= N <= 64``) on ``/v1/solve/linear``."""
        a_mat = np.asarray(A, dtype=np.float64)
        b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
        n = int(b_vec.size)
        if a_mat.shape != (n, n) or not (1 <= n <= self.max_linear_dim):
            raise ValueError(f"Linear solver requires square A of dimension 1 <= N <= {self.max_linear_dim}")
        iters = max(1, int(iterations))
        est_shots = 10 * iters
        self.budget_guard.check_available(est_shots, endpoint="/v1/solve/linear")

        payload = {
            "name": name,
            "A": [[float(v) for v in row] for row in a_mat],
            "b": [float(v) for v in b_vec],
            "iterations": iters,
            "algo_type": str(algo_type),
        }
        p_hash = canonical_sha256({"A": np.round(a_mat, 6).tolist(), "b": np.round(b_vec, 6).tolist(), "iters": iters})
        raw_resp = self.transport.request_json("POST", "/v1/solve/linear?sync=true", payload=payload)
        jid, resp = self._resolve_solver_response(raw_resp)
        billed = _extract_billed_shots(resp, est_shots)
        self.budget_guard.record(billed, endpoint="/v1/solve/linear", job_id=jid)

        raw_x: Any = None
        for src in (resp, resp.get("result")):
            if isinstance(src, Mapping):
                for key in ("x", "solution", "best_solution"):
                    if src.get(key) is not None:
                        raw_x = src[key]
                        break
            if raw_x is not None:
                break
        if not isinstance(raw_x, (list, tuple)) or len(raw_x) != n:
            raise OjanvuAPIError(f"Invalid linear solution vector from /v1/solve/linear: {raw_x!r}")
        x_sol = np.asarray(raw_x, dtype=np.float64)
        res_norm = float(np.linalg.norm(b_vec - a_mat @ x_sol))
        rec_hash = canonical_sha256({"job_id": jid, "payload_sha256": p_hash, "x": np.round(x_sol, 8).tolist()})
        out = OjanvuLinearRawResult(
            job_id=jid,
            x=x_sol,
            residual_norm=res_norm,
            iterations=iters,
            billed_shots=billed,
            execution_time_s=_extract_exec_time_s(resp),
            receipt_sha256=rec_hash,
        )
        self.recorded_linear[p_hash] = {**out.receipt(), "x": x_sol.tolist()}
        return out

    def solve_linear(
        self,
        A: np.ndarray | Sequence[Sequence[float]],
        b: np.ndarray | Sequence[float],
        *,
        refine: bool = True,
        max_rounds: int = 3,
        tol: float = 1e-8,
        iterations: int = 3,
        name: str = "qmemnet_linear",
    ) -> OpticalLinearRefinementResult | OjanvuLinearRawResult:
        """Solve ``A x = b`` on Planck 2, applying sub-budget [3,3,3] mixed-precision refinement by default."""
        if not refine:
            return self.solve_linear_raw(A, b, iterations=iterations, name=name)
        solver = OpticalIterativeRefinementSolver(
            max_rounds=max_rounds,
            tol=tol,
            iters_per_round=iterations,
        )
        return solver.solve(self, np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64), name=name)

    def solve_hamiltonian(
        self,
        hamiltonian: Observable | Mapping[str, float],
        *,
        layers: int = 2,
        max_iter: int = 25,
        shots: int = 64,
        name: str = "qmemnet_hamiltonian",
    ) -> OjanvuHamiltonianResult:
        """Estimate ground-state energy via ``POST /v1/solve/hamiltonian``."""
        terms = hamiltonian.decompose_pauli() if isinstance(hamiltonian, Observable) else dict(hamiltonian)
        if not terms:
            raise ValueError("Hamiltonian Pauli terms must not be empty")
        est_shots = int(max_iter) * int(shots)
        self.budget_guard.check_available(est_shots, endpoint="/v1/solve/hamiltonian")
        pauli_list = [{"pauli": str(k).upper(), "coeff": float(v)} for k, v in terms.items()]
        payload = {
            "name": name,
            "pauli_terms": pauli_list,
            "layers": int(layers),
            "max_iter": int(max_iter),
            "shots": int(shots),
        }
        raw_resp = self.transport.request_json("POST", "/v1/solve/hamiltonian?sync=true", payload=payload)
        jid, resp = self._resolve_solver_response(raw_resp)
        billed = _extract_billed_shots(resp, est_shots)
        self.budget_guard.record(billed, endpoint="/v1/solve/hamiltonian", job_id=jid)

        energy_val: float | None = None
        opt_params: tuple[float, ...] = ()
        for src in (resp, resp.get("result")):
            if isinstance(src, Mapping):
                for ek in ("ground_energy", "best_energy", "energy", "eigenvalue"):
                    if isinstance(src.get(ek), (int, float)):
                        energy_val = float(src[ek])
                        break
                for pk in ("optimal_params", "parameters", "angles"):
                    if isinstance(src.get(pk), (list, tuple)):
                        opt_params = tuple(float(x) for x in src[pk])
                        break
        if energy_val is None:
            raise OjanvuAPIError(f"Missing ground energy in /v1/solve/hamiltonian response")
        return OjanvuHamiltonianResult(
            job_id=jid,
            ground_energy=energy_val,
            optimal_params=opt_params,
            billed_shots=billed,
            execution_time_s=_extract_exec_time_s(resp),
            receipt_sha256=canonical_sha256({"job_id": jid, "energy": energy_val}),
        )

    def export_replay_fixture(self, path: str | Path = _DEFAULT_FIXTURE_PATH, *, summary: Mapping[str, Any] | None = None) -> Path:
        """Persist sanitized hardware receipts (zero secrets) for offline ``RecordedReplayBackend``."""
        target = Path(path)
        existing: dict[str, Any] = {}
        if target.is_file():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        circs = dict(existing.get("circuits_by_qasm_sha256") or {})
        circs.update(self.recorded_circuits)
        qubos = dict(existing.get("qubo_by_payload_sha256") or {})
        qubos.update(self.recorded_qubo)
        lins = dict(existing.get("linear_by_payload_sha256") or {})
        lins.update(self.recorded_linear)

        blob = {
            "schema_version": "qmemnet.planck2_replay.v1",
            "processor": "Ojanvu Planck 2",
            "api_origin": DEFAULT_OJANVU_BASE_URL,
            "circuits_by_qasm_sha256": circs,
            "qubo_by_payload_sha256": qubos,
            "linear_by_payload_sha256": lins,
            "campaign_summary": dict(summary or existing.get("campaign_summary") or {}),
        }
        serialized = redact_secret(json.dumps(blob, indent=2, sort_keys=True))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized + "\n", encoding="utf-8")
        return target


class RecordedReplayBackend:
    """Zero-API-key offline backend replaying recorded Planck 2 receipts & emulating Planck 2 boundaries.

    - Exact match on ``qasm_sha256`` / solver payload hash returns the recorded ``oj_job_...`` receipt.
    - Unseen circuits/matrices execute deterministically with Planck 2's ``k <= 5`` cut rules and
      ``%.4f`` single-round linear quantization, tagged honestly with ``oj_replay_...`` IDs.
    """

    name: str = "planck2_replay"
    max_qubits: int = 336
    ising_energy_convention: str = "minimize"

    def __init__(
        self,
        *,
        fixture_path: str | Path = _DEFAULT_FIXTURE_PATH,
        seed: int = 2026,
        strict_fixture_only: bool = False,
        max_cuts: int = 5,
        connected_4q_cut_limit: int | None = 4,
        max_linear_dim: int = 64,
    ) -> None:
        self.fixture_path = Path(fixture_path)
        self.rng = np.random.default_rng(seed)
        self.strict_fixture_only = bool(strict_fixture_only)
        self.max_cuts = int(max_cuts)
        self.connected_4q_cut_limit = None if connected_4q_cut_limit is None else int(connected_4q_cut_limit)
        self.max_linear_dim = int(max_linear_dim)
        self.budget_guard = ShotBudgetGuard(max_shots=1_000_000)
        self._fixture: dict[str, Any] = {}
        if self.fixture_path.is_file():
            self._fixture = json.loads(self.fixture_path.read_text(encoding="utf-8"))
        self._counter = 0

    def analyze(self, circuit: Any) -> OjanvuCircuitAnalysisResult:
        """Offline deterministic emulation of ``POST /v1/analyze``."""
        ir = _coerce_circuit_ir(circuit)
        ana = count_effective_zz_cuts(
            ir,
            max_cuts=self.max_cuts,
            connected_4q_limit=self.connected_4q_cut_limit,
        )
        if ana.is_pure_clifford:
            feas, regime, badge = "optimal", "NATIVE_CLIFFORD", "Optimal (Offline Replay Clifford)"
        elif ana.effective_cuts <= ana.effective_cut_limit:
            feas, regime, badge = "hybrid_verified", "HYBRID_CIRCUIT_CUT", f"Hybrid ({ana.effective_cuts}/{ana.effective_cut_limit} cuts)"
        else:
            feas, regime, badge = "warning", "NATIVE_BLOCH", "Roll-Off Risk (Exceeds Replay Cut Budget)"
        return OjanvuCircuitAnalysisResult(
            feasibility=feas,
            badge=badge,
            execution_regime=regime,
            summary=f"Offline replay analysis: {ana.effective_cuts} cuts (limit={ana.effective_cut_limit}).",
            qubits=ana.num_qubits,
            two_qubit_gates=ana.two_qubit_gates,
            non_clifford_ops=ana.non_clifford_rotations,
            uses_circuit_cutting=(not ana.is_pure_clifford and ana.effective_cuts <= ana.effective_cut_limit),
            cut_count=ana.effective_cuts,
            max_cut_budget=ana.effective_cut_limit,
        )

    def _next_replay_id(self) -> str:
        self._counter += 1
        return f"oj_replay_{self._counter:06d}"

    def run(
        self,
        circuits: Any,
        *,
        shots: int = 256,
        allow_bloch_fallback: bool = False,
        name: str | None = None,
        priority: int = 1,
    ) -> OjanvuJob:
        _ = priority
        is_batch = isinstance(circuits, (list, tuple))
        raw_list = list(circuits) if is_batch else [circuits]
        irs = [_coerce_circuit_ir(c, default_name=(name or f"replay_circ_{i}")) for i, c in enumerate(raw_list)]
        rec_map = self._fixture.get("circuits_by_qasm_sha256") or {}

        exps: list[OjanvuCircuitExperimentResult] = []
        for ir in irs:
            analysis = count_effective_zz_cuts(
                ir,
                max_cuts=self.max_cuts,
                connected_4q_limit=self.connected_4q_cut_limit,
            )
            if not allow_bloch_fallback and analysis.effective_cuts > analysis.effective_cut_limit:
                raise CutBudgetExceededError(
                    f"Circuit {ir.name!r} requires k_eff={analysis.effective_cuts} cuts "
                    f"(> limit={analysis.effective_cut_limit}; connected_component={analysis.max_connected_component_size}) "
                    f"while allow_bloch_fallback=False"
                )
            qasm2 = ir.to_openqasm2(include_measurements=True)
            qhash = canonical_sha256({"qasm2": qasm2})
            if qhash in rec_map:
                rec = rec_map[qhash]
                exps.append(
                    OjanvuCircuitExperimentResult(
                        name=ir.name,
                        job_id=str(rec["job_id"]),
                        num_qubits=int(rec["num_qubits"]),
                        shots=int(rec["shots"]),
                        billed_shots=int(rec["billed_shots"]),
                        counts={str(k): int(v) for k, v in rec["counts"].items()},
                        execution_mode=str(rec["execution_mode"]),
                        non_clifford_cuts=int(rec["non_clifford_cuts"]),
                        qasm_sha256=qhash,
                        receipt_sha256=str(rec["receipt_sha256"]),
                        qec_telemetry=dict(rec.get("qec_telemetry") or {}),
                        execution_time_s=rec.get("execution_time_s"),
                        device_id=str(rec.get("device_id") or "planck2_recorded"),
                    )
                )
                continue

            if self.strict_fixture_only:
                raise KeyError(f"Circuit qasm_sha256={qhash} not present in recorded Planck 2 fixture")

            counts = ir.sample_counts(int(shots), rng=self.rng, bit_order="little")
            jid = self._next_replay_id()
            exps.append(
                OjanvuCircuitExperimentResult(
                    name=ir.name,
                    job_id=jid,
                    num_qubits=ir.num_qubits,
                    shots=int(shots),
                    billed_shots=int(shots),
                    counts=counts,
                    execution_mode=analysis.predicted_execution_mode,
                    non_clifford_cuts=analysis.effective_cuts,
                    qasm_sha256=qhash,
                    receipt_sha256=canonical_sha256({"job_id": jid, "counts": counts}),
                    device_id="planck2_replay_emulator",
                )
            )

        res = OjanvuResult(backend_name=self.name, experiments=tuple(exps), bit_order="little")
        return OjanvuJob(tuple(e.job_id for e in exps), backend_name=self.name, resolver=lambda _t: res)

    def solve_qubo(
        self,
        matrix: np.ndarray | Sequence[Sequence[float]],
        *,
        shots: int = 20,
        annealing_steps: int = 30,
        algo_type: str = "coherent",
        name: str = "replay_qubo",
    ) -> OjanvuQUBOResult:
        _ = (annealing_steps, algo_type, name)
        q_mat = np.asarray(matrix, dtype=np.float64)
        n_vars = int(q_mat.shape[0])
        phash = canonical_sha256({"n_vars": n_vars, "matrix": np.round(q_mat, 6).tolist()})
        rec_map = self._fixture.get("qubo_by_payload_sha256") or {}
        if phash in rec_map:
            rec = rec_map[phash]
            bstr = str(rec["bitstring"])
            x_vec = np.array([1.0 if c == "1" else 0.0 for c in bstr], dtype=np.float64)
            return OjanvuQUBOResult(
                job_id=str(rec["job_id"]),
                bitstring=bstr,
                solution=x_vec,
                energy=float(x_vec @ q_mat @ x_vec),
                billed_shots=int(rec["billed_shots"]),
                execution_time_s=rec.get("execution_time_s"),
                receipt_sha256=str(rec["receipt_sha256"]),
            )

        # Multi-start simulated annealing with 1-bit flip & 2-bit swap moves emulating coherent QUBO solver
        best_x = np.zeros(n_vars, dtype=np.float64)
        best_e = float("inf")
        n_restarts = max(6, min(20, int(shots)))
        n_steps = max(40, int(annealing_steps) * 3)
        for _ in range(n_restarts):
            x = self.rng.integers(0, 2, size=n_vars).astype(np.float64)
            e = float(x @ q_mat @ x)
            for step in range(n_steps):
                temp = max(0.01, 1.2 * (1.0 - step / max(1, n_steps)))
                if step % 2 == 0 or n_vars < 2:
                    idx = int(self.rng.integers(0, n_vars))
                    cross = float(np.dot(q_mat[idx], x) - q_mat[idx, idx] * x[idx])
                    delta = (1.0 - 2.0 * x[idx]) * (float(q_mat[idx, idx]) + 2.0 * cross)
                    if delta <= 0.0 or self.rng.random() < math.exp(-min(50.0, delta / temp)):
                        x[idx] = 1.0 - x[idx]
                        e += delta
                else:
                    ones = np.flatnonzero(x > 0.5)
                    zeros = np.flatnonzero(x < 0.5)
                    if ones.size > 0 and zeros.size > 0:
                        i_on = int(ones[self.rng.integers(0, ones.size)])
                        j_off = int(zeros[self.rng.integers(0, zeros.size)])
                        cand = x.copy()
                        cand[i_on] = 0.0
                        cand[j_off] = 1.0
                        cand_e = float(cand @ q_mat @ cand)
                        delta = cand_e - e
                        if delta <= 0.0 or self.rng.random() < math.exp(-min(50.0, delta / temp)):
                            x = cand
                            e = cand_e
            if e < best_e:
                best_e = e
                best_x = x.copy()
        bstr = "".join("1" if v > 0.5 else "0" for v in best_x)
        jid = self._next_replay_id()
        return OjanvuQUBOResult(
            job_id=jid,
            bitstring=bstr,
            solution=best_x,
            energy=best_e,
            billed_shots=int(shots),
            receipt_sha256=canonical_sha256({"job_id": jid, "bitstring": bstr}),
        )

    def solve_ising(
        self,
        J: np.ndarray | Sequence[Sequence[float]],
        h: np.ndarray | Sequence[float],
        *,
        shots: int = 20,
        annealing_steps: int = 30,
        algo_type: str = "coherent",
        name: str = "replay_ising",
    ) -> OjanvuIsingResult:
        j_mat = np.asarray(J, dtype=np.float64)
        h_vec = np.asarray(h, dtype=np.float64).reshape(-1)
        # Map s_i = 2 x_i - 1 into equivalent QUBO for H(s) = s^T J s + h^T s
        ones = np.ones(h_vec.size, dtype=np.float64)
        q_mat = 4.0 * j_mat
        diag_add = -2.0 * ((j_mat + j_mat.T) @ ones) + 2.0 * h_vec
        q_mat = q_mat + np.diag(diag_add)
        q_res = self.solve_qubo(q_mat, shots=shots, annealing_steps=annealing_steps, algo_type=algo_type, name=name)
        spins = np.array([1 if c == "1" else -1 for c in q_res.bitstring], dtype=np.int64)
        energy = float((spins @ j_mat @ spins) + np.dot(h_vec, spins))
        return OjanvuIsingResult(
            job_id=q_res.job_id,
            spins=spins,
            bitstring=q_res.bitstring,
            energy=energy,
            billed_shots=q_res.billed_shots,
            receipt_sha256=q_res.receipt_sha256,
        )

    def solve_linear_raw(
        self,
        A: np.ndarray | Sequence[Sequence[float]],
        b: np.ndarray | Sequence[float],
        *,
        iterations: int = 15,
        algo_type: str = "cv_inv",
        name: str = "replay_linear_raw",
    ) -> OjanvuLinearRawResult:
        _ = (algo_type, name)
        a_mat = np.asarray(A, dtype=np.float64)
        b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
        n = int(b_vec.size)
        if a_mat.shape != (n, n) or not (1 <= n <= self.max_linear_dim):
            raise ValueError(f"Linear solver requires square A of dimension 1 <= N <= {self.max_linear_dim}")
        iters = max(1, int(iterations))
        phash = canonical_sha256({"A": np.round(a_mat, 6).tolist(), "b": np.round(b_vec, 6).tolist(), "iters": iters})
        rec_map = self._fixture.get("linear_by_payload_sha256") or {}
        if phash in rec_map:
            rec = rec_map[phash]
            x_rec = np.asarray(rec["x"], dtype=np.float64)
            return OjanvuLinearRawResult(
                job_id=str(rec["job_id"]),
                x=x_rec,
                residual_norm=float(np.linalg.norm(b_vec - a_mat @ x_rec)),
                iterations=iters,
                billed_shots=int(rec["billed_shots"]),
                execution_time_s=rec.get("execution_time_s"),
                receipt_sha256=str(rec["receipt_sha256"]),
            )

        # Faithfully emulate Planck 2's %.4f input quantization + optical analog readout precision
        a_q = np.round(a_mat, 4)
        b_q = np.round(b_vec, 4)
        x_q, _, _, _ = np.linalg.lstsq(a_q, b_q, rcond=1e-6)
        x_q = np.round(x_q, 4)
        jid = self._next_replay_id()
        return OjanvuLinearRawResult(
            job_id=jid,
            x=x_q,
            residual_norm=float(np.linalg.norm(b_vec - a_mat @ x_q)),
            iterations=iters,
            billed_shots=10 * iters,
            receipt_sha256=canonical_sha256({"job_id": jid, "x": x_q.tolist()}),
        )

    def solve_linear(
        self,
        A: np.ndarray | Sequence[Sequence[float]],
        b: np.ndarray | Sequence[float],
        *,
        refine: bool = True,
        max_rounds: int = 3,
        tol: float = 1e-8,
        iterations: int = 3,
        name: str = "replay_linear",
    ) -> OpticalLinearRefinementResult | OjanvuLinearRawResult:
        if not refine:
            return self.solve_linear_raw(A, b, iterations=iterations, name=name)
        solver = OpticalIterativeRefinementSolver(
            max_rounds=max_rounds,
            tol=tol,
            iters_per_round=iterations,
        )
        return solver.solve(self, np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64), name=name)

    def solve_hamiltonian(
        self,
        hamiltonian: Observable | Mapping[str, float],
        *,
        layers: int = 2,
        max_iter: int = 25,
        shots: int = 64,
        name: str = "replay_hamiltonian",
    ) -> OjanvuHamiltonianResult:
        _ = (layers, name)
        from ..core.observables import pauli_sum

        obs = hamiltonian if isinstance(hamiltonian, Observable) else pauli_sum(dict(hamiltonian))
        e0 = float(np.min(np.linalg.eigvalsh(obs.matrix)))
        jid = self._next_replay_id()
        return OjanvuHamiltonianResult(
            job_id=jid,
            ground_energy=e0,
            optimal_params=(),
            billed_shots=int(max_iter) * int(shots),
            receipt_sha256=canonical_sha256({"job_id": jid, "energy": e0}),
        )
