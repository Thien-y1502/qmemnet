"""Native Qiskit BackendV2, SamplerV2, and EstimatorV2 bridge for Ojanvu Planck 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ..circuits.compiler import QuantumCircuitIR, count_effective_zz_cuts
from ..core.observables import Observable, group_qwc_pauli_terms
from .backend import OjanvuBackend, RecordedReplayBackend
from .job import OjanvuJob

try:
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import (
        CXGate,
        CZGate,
        HGate,
        IGate,
        Measure,
        RXGate,
        RYGate,
        RZGate,
        SdgGate,
        SGate,
        TdgGate,
        TGate,
        XGate,
        YGate,
        ZGate,
    )
    from qiskit.providers import BackendV2, Options
    from qiskit.transpiler import Target

    _HAS_QISKIT = True
except ImportError:  # pragma: no cover
    BackendV2 = object  # type: ignore[assignment,misc]
    _HAS_QISKIT = False


def _require_qiskit() -> None:
    if not _HAS_QISKIT:
        raise ImportError(
            "Qiskit bridge requires qiskit>=1.1. Install via: pip install \"qmemnet[qiskit]\""
        )


class OjanvuQiskitBackendV2(BackendV2):  # type: ignore[misc]
    """Drop-in ``qiskit.providers.BackendV2`` target for Ojanvu Planck 2 & Replay.

    Supports ``qiskit.transpile(qc, backend)`` across up to 336 optical modes with O(1)
    variadic ``Target`` registration and fail-closed ``allow_bloch_fallback=False`` protection.
    """

    def __init__(
        self,
        ojanvu_backend: OjanvuBackend | RecordedReplayBackend,
        *,
        num_qubits: int = 336,
    ) -> None:
        _require_qiskit()
        super().__init__(
            name=f"ojanvu_{ojanvu_backend.name}",
            description="Ojanvu Planck 2 Optical Quantum Processor (QMemNet BackendV2 Bridge)",
            backend_version="1.0.0",
        )
        self._ojanvu = ojanvu_backend
        nq = int(num_qubits)
        if not (1 <= nq <= 336):
            raise ValueError("Planck 2 num_qubits must lie in [1, 336]")

        theta = Parameter("theta")
        target = Target(
            description="Ojanvu Planck 2 All-to-All Optical Manifold",
            num_qubits=nq,
        )
        for gate_cls in (IGate, XGate, YGate, ZGate, HGate, SGate, SdgGate, TGate, TdgGate):
            target.add_instruction(gate_cls(), properties=None)
        for rot_cls in (RXGate, RYGate, RZGate):
            target.add_instruction(rot_cls(theta), properties=None)
        target.add_instruction(CXGate(), properties=None)
        target.add_instruction(CZGate(), properties=None)
        target.add_instruction(Measure(), properties=None)
        self._target = target

    @property
    def target(self) -> Any:
        return self._target

    @property
    def max_circuits(self) -> int | None:
        return 64

    @property
    def ojanvu_backend(self) -> OjanvuBackend | RecordedReplayBackend:
        return self._ojanvu

    @classmethod
    def _default_options(cls) -> Any:
        _require_qiskit()
        return Options(shots=256, allow_bloch_fallback=False, priority=1)

    def analyze_cuts(self, circuit: Any) -> Any:
        """Inspect effective Planck 2 ZZ-fused non-Clifford cuts before submitting."""
        return count_effective_zz_cuts(circuit)

    def run(self, run_input: Any, **options: Any) -> OjanvuJob:
        shots = int(options.get("shots", self.options.shots))
        allow_fallback = bool(options.get("allow_bloch_fallback", self.options.allow_bloch_fallback))
        priority = int(options.get("priority", self.options.priority))
        return self._ojanvu.run(
            run_input,
            shots=shots,
            allow_bloch_fallback=allow_fallback,
            priority=priority,
        )


# ---------------------------------------------------------------------------
# Qiskit Primitives V2 Compatible SamplerV2 & EstimatorV2
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MeasBitArrayCompat:
    """Provides ``result[i].data.meas.get_counts()`` matching Qiskit SamplerV2 conventions."""

    _counts: dict[str, int]
    num_shots: int

    def get_counts(self) -> dict[str, int]:
        return dict(self._counts)


@dataclass(frozen=True)
class _SamplerDataBinCompat:
    meas: _MeasBitArrayCompat


@dataclass(frozen=True)
class OjanvuSamplerPubResult:
    """Single PUB result returned by ``OjanvuSamplerV2``."""

    data: _SamplerDataBinCompat
    metadata: dict[str, Any]

    def get_counts(self) -> dict[str, int]:
        return self.data.meas.get_counts()

    def quasi_dist(self) -> dict[str, float]:
        c = self.data.meas.get_counts()
        tot = max(1, sum(c.values()))
        return {k: float(v) / tot for k, v in c.items()}


@dataclass(frozen=True)
class OjanvuPrimitiveResult:
    """Indexable PrimitiveResult container matching Qiskit Primitives V2 ``result[i]``."""

    _pub_results: tuple[Any, ...]
    metadata: dict[str, Any]

    def __getitem__(self, index: int) -> Any:
        return self._pub_results[index]

    def __len__(self) -> int:
        return len(self._pub_results)

    def __iter__(self):
        return iter(self._pub_results)


class _ImmediatePrimitiveJob:
    def __init__(self, job_ids: Sequence[str], result: OjanvuPrimitiveResult) -> None:
        self._job_ids = tuple(job_ids)
        self._result = result

    def job_id(self) -> str:
        return ",".join(self._job_ids)

    def status(self) -> str:
        return "COMPLETED"

    def done(self) -> bool:
        return True

    def result(self) -> OjanvuPrimitiveResult:
        return self._result


def _bind_qiskit_params(circuit: Any, param_values: Any) -> Any:
    if param_values is None:
        return circuit
    if hasattr(circuit, "parameters") and len(circuit.parameters) > 0:
        if isinstance(param_values, Mapping):
            return circuit.assign_parameters(param_values, inplace=False)
        arr = np.asarray(param_values, dtype=np.float64).reshape(-1)
        return circuit.assign_parameters(arr.tolist(), inplace=False)
    return circuit


class OjanvuSamplerV2:
    """Qiskit Primitives V2-style Sampler executing PUBs on Ojanvu Planck 2 or Replay."""

    def __init__(
        self,
        backend: OjanvuQiskitBackendV2 | OjanvuBackend | RecordedReplayBackend,
        *,
        default_shots: int = 256,
        allow_bloch_fallback: bool = False,
    ) -> None:
        self._backend = backend.ojanvu_backend if isinstance(backend, OjanvuQiskitBackendV2) else backend
        self.default_shots = int(default_shots)
        self.allow_bloch_fallback = bool(allow_bloch_fallback)

    def run(self, pubs: Sequence[Any], *, shots: int | None = None) -> _ImmediatePrimitiveJob:
        base_shots = self.default_shots if shots is None else int(shots)
        pub_results: list[OjanvuSamplerPubResult] = []
        job_ids: list[str] = []

        for pub in pubs:
            if isinstance(pub, tuple):
                circ = pub[0]
                pvals = pub[1] if len(pub) >= 2 else None
                pshots = int(pub[2]) if len(pub) >= 3 and pub[2] is not None else base_shots
            else:
                circ = pub
                pvals = None
                pshots = base_shots

            bound = _bind_qiskit_params(circ, pvals)
            job = self._backend.run(bound, shots=pshots, allow_bloch_fallback=self.allow_bloch_fallback)
            res = job.result()
            counts = res.get_counts(0)
            assert isinstance(counts, dict)
            rec = res.receipt(0)
            assert isinstance(rec, dict)
            job_ids.extend(job.job_ids)
            meas = _MeasBitArrayCompat(_counts=counts, num_shots=sum(counts.values()))
            pub_results.append(
                OjanvuSamplerPubResult(
                    data=_SamplerDataBinCompat(meas=meas),
                    metadata=rec,
                )
            )

        prim_res = OjanvuPrimitiveResult(
            tuple(pub_results),
            metadata={"backend": self._backend.name, "job_ids": list(job_ids)},
        )
        return _ImmediatePrimitiveJob(job_ids, prim_res)


@dataclass(frozen=True)
class _EstimatorDataBinCompat:
    evs: np.ndarray
    stds: np.ndarray


@dataclass(frozen=True)
class OjanvuEstimatorPubResult:
    """Single PUB result returned by ``OjanvuEstimatorV2`` (``.data.evs`` & ``.data.stds``)."""

    data: _EstimatorDataBinCompat
    metadata: dict[str, Any]


def _normalize_observable_to_wire0_pauli_dict(obs: Any, num_qubits: int) -> dict[str, float]:
    """Convert SparsePauliOp (Qiskit right-to-left!), Pauli string, or Observable into wire-0-first Pauli terms."""
    if isinstance(obs, Observable):
        if obs.qubits != num_qubits:
            raise ValueError(f"Observable qubit count {obs.qubits} != circuit qubits {num_qubits}")
        return obs.decompose_pauli()
    if isinstance(obs, Mapping):
        return {str(k).strip().upper(): float(v) for k, v in obs.items()}
    if isinstance(obs, str):
        # String directly passed follows Qiskit convention q_{n-1}...q_0 -> reverse to wire 0..n-1
        s = obs.strip().upper()
        if len(s) != num_qubits:
            raise ValueError(f"Pauli string length {len(s)} != circuit qubits {num_qubits}")
        return {s[::-1]: 1.0}
    if hasattr(obs, "to_list"):
        # Qiskit SparsePauliOp / Pauli: labels are little-endian q_{n-1}...q_0!
        out: dict[str, float] = {}
        for lbl, coeff in obs.to_list():
            c_real = float(np.real(complex(coeff)))
            w0_lbl = str(lbl).strip().upper()[::-1]
            if len(w0_lbl) != num_qubits:
                raise ValueError(f"SparsePauliOp qubits {len(w0_lbl)} != circuit qubits {num_qubits}")
            out[w0_lbl] = out.get(w0_lbl, 0.0) + c_real
        return out
    raise TypeError(f"Unsupported observable type for OjanvuEstimatorV2: {type(obs).__name__}")


class OjanvuEstimatorV2:
    """Qiskit Primitives V2-style Estimator with automatic QWC Pauli pooling on Planck 2."""

    def __init__(
        self,
        backend: OjanvuQiskitBackendV2 | OjanvuBackend | RecordedReplayBackend,
        *,
        default_shots: int = 512,
        allow_bloch_fallback: bool = False,
    ) -> None:
        self._backend = backend.ojanvu_backend if isinstance(backend, OjanvuQiskitBackendV2) else backend
        self.default_shots = int(default_shots)
        self.allow_bloch_fallback = bool(allow_bloch_fallback)

    def run(self, pubs: Sequence[Any], *, precision: float | None = None) -> _ImmediatePrimitiveJob:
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

            non_id: list[str] = []
            for pd in pauli_dicts:
                for lbl in pd:
                    if lbl != id_lbl and lbl not in non_id:
                        non_id.append(lbl)

            qwc_groups = group_qwc_pauli_terms(non_id)
            pub_jids: list[str] = []
            group_draws: list[tuple[dict[str, np.ndarray], int]] = []
            modes_seen: list[str] = []

            for g_idx, (basis_str, members) in enumerate(qwc_groups):
                ops = list(base_ir.gates)
                for w_idx, ax in enumerate(basis_str):
                    if ax == "X":
                        ops.append(("h", w_idx))
                    elif ax == "Y":
                        ops.extend([("sdg", w_idx), ("h", w_idx)])
                qwc_ir = QuantumCircuitIR(nq, ops, name=f"{base_ir.name}_est_qwc{g_idx}")
                job = self._backend.run(qwc_ir, shots=p_shots, allow_bloch_fallback=self.allow_bloch_fallback)
                res = job.result()
                pub_jids.extend(job.job_ids)
                all_jids.extend(job.job_ids)
                modes_seen.append(res.execution_mode(0))
                counts = res.get_counts(0)
                assert isinstance(counts, dict)
                tot = sum(counts.values())
                m_draws: dict[str, list[float]] = {m: [] for m in members}
                for bstr, cnt in counts.items():
                    # bstr is Qiskit little-endian c[nq-1]...c[0]
                    w_bits = [1 if bstr[nq - 1 - w] == "1" else 0 for w in range(nq)]
                    for m_lbl in members:
                        par = 0
                        for w, ch in enumerate(m_lbl):
                            if ch != "I":
                                par ^= w_bits[w]
                        m_draws[m_lbl].extend([-1.0 if par else 1.0] * int(cnt))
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

            data_bin = _EstimatorDataBinCompat(
                evs=np.asarray(evs[0]) if is_scalar_obs else evs,
                stds=np.asarray(stds[0]) if is_scalar_obs else stds,
            )
            pub_results.append(
                OjanvuEstimatorPubResult(
                    data=data_bin,
                    metadata={
                        "shots_per_qwc_group": p_shots,
                        "num_qwc_groups": len(qwc_groups),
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
