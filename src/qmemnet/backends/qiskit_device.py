"""Qiskit BackendV2 & Primitives V2 QuantumDevice bridge ('qiskit.backend')."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..circuits.compiler import QuantumCircuitIR
from ..core.observables import group_qwc_pauli_terms
from ..measurements import BellFrameGroup, Hamiltonian, bell_eigenvalue_from_bits
from ..qnode import CircuitTape
from .base import QuantumDevice
from .ojanvu_device import (
    _counts_to_probs,
    _counts_to_wire_order_dict,
    _little_to_wire_bits,
    _obs_to_hamiltonian_dev,
)


def _run_qiskit_circuit(
    qc: Any,
    backend: Any,
    shots: int,
    transpile_level: int,
) -> dict[str, int]:
    """Execute a Qiskit QuantumCircuit on any BackendV2 or Primitives V2 Sampler."""
    # Check if backend is a Qiskit Primitives V2 Sampler (e.g. StatevectorSampler, OjanvuSamplerV2)
    cls_name = type(backend).__name__.lower()
    if "sampler" in cls_name and not hasattr(backend, "target"):
        job = backend.run([qc], shots=int(shots))
        pub_res = job.result()[0]
        if hasattr(pub_res, "get_counts"):
            return dict(pub_res.get_counts())
        data = pub_res.data
        for attr in ("meas", "c", "cr"):
            if hasattr(data, attr):
                return dict(getattr(data, attr).get_counts())
        # Fallback: inspect first BitArray attribute on data bin
        for attr in dir(data):
            if not attr.startswith("_"):
                val = getattr(data, attr)
                if hasattr(val, "get_counts"):
                    return dict(val.get_counts())
        raise RuntimeError(f"Could not extract counts from Qiskit sampler result {pub_res!r}")

    # Standard Qiskit BackendV2 path (BasicSimulator, OjanvuQiskitBackendV2, IBM, Aer, IonQ...)
    to_run = qc
    if transpile_level > 0 and getattr(backend, "target", None) is not None:
        from qiskit import transpile

        to_run = transpile(qc, backend=backend, optimization_level=int(transpile_level))

    job = backend.run(to_run, shots=int(shots))
    res = job.result()
    raw_counts = res.get_counts()
    if isinstance(raw_counts, list):
        raw_counts = raw_counts[0]
    # Strip any spaces Qiskit may insert between classical registers
    return {str(k).replace(" ", ""): int(v) for k, v in dict(raw_counts).items()}


class QiskitBackendDevice(QuantumDevice):
    """Execute any QMemNet ``@qnode`` on any Qiskit ``BackendV2`` or Primitives V2 Sampler."""

    name: str = "qiskit.backend"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = 1024,
        backend: Any = None,
        transpile_level: int = 1,
        use_bell_frame: bool = True,
        seed: int | None = None,
    ) -> None:
        eff_shots = 1024 if shots is None else int(shots)
        super().__init__(wires=wires, shots=eff_shots, seed=seed)
        if backend is None:
            from qiskit.providers.basic_provider import BasicSimulator

            self.backend: Any = BasicSimulator()
        else:
            self.backend = backend
        self.transpile_level: int = int(transpile_level)
        self.use_bell_frame: bool = bool(use_bell_frame)

    def _run_ir(self, ir: QuantumCircuitIR) -> dict[str, int]:
        qc = ir.to_qiskit(include_measurements=True)
        return _run_qiskit_circuit(qc, self.backend, int(self.shots or 1024), self.transpile_level)

    def execute(self, tape: CircuitTape) -> Any:
        n = max(self.wires, tape.num_wires)
        base_ir = tape.to_circuit_ir()
        if base_ir.num_qubits < n:
            base_ir = QuantumCircuitIR(n, base_ir.gates, name=base_ir.name)
        id_lbl = "I" * n

        z_counts_cache: dict[str, int] | None = None

        def _get_z_counts() -> dict[str, int]:
            nonlocal z_counts_cache
            if z_counts_cache is None:
                z_counts_cache = self._run_ir(base_ir)
            return z_counts_cache

        results: list[Any] = []
        for m in tape.measurements:
            rt = m.return_type
            if rt == "probs":
                w = m.wires if m.wires else tuple(range(n))
                results.append(_counts_to_probs(_get_z_counts(), w, n, "little"))
            elif rt == "counts":
                w = m.wires if m.wires else tuple(range(n))
                results.append(_counts_to_wire_order_dict(_get_z_counts(), w, n, "little"))
            elif rt == "sample" and m.obs is None:
                w = m.wires if m.wires else tuple(range(n))
                rows: list[list[int]] = []
                for bstr, cnt in _get_z_counts().items():
                    bits = _little_to_wire_bits(bstr, n, "little")
                    row = [bits[wire] for wire in w]
                    rows.extend([row] * int(cnt))
                results.append(np.asarray(rows, dtype=np.int64))
            elif rt == "bell_overlap":
                wa: tuple[int, ...] = m.extra["wires_a"]
                wb: tuple[int, ...] = m.extra["wires_b"]
                ops = list(base_ir.gates)
                for a, b in zip(wa, wb):
                    ops.append(("cx", a, b))
                    ops.append(("h", a))
                counts = self._run_ir(QuantumCircuitIR(n, ops, name=f"{base_ir.name}_bell"))
                tot = max(1, sum(counts.values()))
                acc = 0.0
                for bstr, cnt in counts.items():
                    bits = _little_to_wire_bits(bstr, n, "little")
                    par = 0
                    for a, b in zip(wa, wb):
                        par ^= (bits[a] & bits[b])
                    acc += (-1.0 if par else 1.0) * float(cnt)
                results.append(float(acc / float(tot)))
            elif rt in ("expval", "var", "sample"):
                ham = _obs_to_hamiltonian_dev(m.obs)
                pdict = ham.pauli_dict(n)
                const_val = float(pdict.get(id_lbl, 0.0))
                non_id = {k: v for k, v in pdict.items() if k != id_lbl}
                if not non_id:
                    if rt == "expval":
                        results.append(const_val)
                    elif rt == "var":
                        results.append(0.0)
                    else:
                        results.append(np.full(int(self.shots or 1024), const_val, dtype=np.float64))
                    continue

                if self.use_bell_frame:
                    groups: list[BellFrameGroup] = ham.bell_frame_groups(num_qubits=n)
                else:
                    qwc = group_qwc_pauli_terms(list(non_id.keys()))
                    groups = [
                        BellFrameGroup("qwc", (), b, {lbl: non_id[lbl] for lbl in mems})
                        for b, mems in qwc
                    ]

                mean_acc = const_val
                var_acc = 0.0
                last_draws = np.zeros(0, dtype=np.float64)
                for g_idx, grp in enumerate(groups):
                    if grp.kind == "qwc" and all(ax == "Z" for ax in grp.basis):
                        counts = _get_z_counts()
                    else:
                        ops = list(base_ir.gates)
                        if grp.kind == "bell":
                            paired = set()
                            for a, b in grp.pair_wires:
                                ops.append(("cx", a, b))
                                ops.append(("h", a))
                                paired.add(a)
                                paired.add(b)
                            for w, ax in enumerate(grp.basis):
                                if w not in paired:
                                    if ax == "X":
                                        ops.append(("h", w))
                                    elif ax == "Y":
                                        ops.extend([("sdg", w), ("h", w)])
                        else:
                            for w, ax in enumerate(grp.basis):
                                if ax == "X":
                                    ops.append(("h", w))
                                elif ax == "Y":
                                    ops.extend([("sdg", w), ("h", w)])
                        counts = self._run_ir(QuantumCircuitIR(n, ops, name=f"{base_ir.name}_{grp.kind}{g_idx}"))

                    draws: list[float] = []
                    for bstr, cnt in counts.items():
                        bits = _little_to_wire_bits(bstr, n, "little")
                        val = 0.0
                        for lbl, coeff in grp.terms.items():
                            if grp.kind == "bell":
                                ev = bell_eigenvalue_from_bits(bits, lbl, grp.pair_wires)
                            else:
                                par = 0
                                for w, ch in enumerate(lbl):
                                    if ch != "I":
                                        par ^= bits[w]
                                ev = -1.0 if par else 1.0
                            val += coeff * ev
                        draws.extend([val] * int(cnt))
                    arr = np.asarray(draws, dtype=np.float64)
                    mean_acc += float(np.mean(arr)) if arr.size else 0.0
                    var_acc += float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0
                    last_draws = arr

                if rt == "expval":
                    results.append(mean_acc)
                elif rt == "var":
                    results.append(max(0.0, var_acc))
                else:
                    results.append(last_draws)
            else:
                raise ValueError(f"Measurement {rt!r} is not supported on 'qiskit.backend'")

        return self._unwrap_results(tape, results)


__all__ = ["QiskitBackendDevice"]
