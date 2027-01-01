"""Ojanvu Planck 2 & Offline Replay QuantumDevice backends ('ojanvu.planck2', 'ojanvu.replay')."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..circuits.compiler import (
    CutBudgetExceededError,
    QuantumCircuitIR,
    count_effective_zz_cuts,
)
from ..core.observables import Observable, group_qwc_pauli_terms
from ..core.resources import ShotBudgetGuard
from ..measurements import (
    BellFrameGroup,
    Hamiltonian,
    MeasurementProcess,
    PauliWord,
    bell_eigenvalue_from_bits,
)
from ..ojanvu.backend import DEFAULT_OJANVU_BASE_URL, OjanvuBackend, RecordedReplayBackend
from ..ojanvu.provider import OjanvuProvider
from ..ops import Operation
from ..qnode import CircuitTape
from ..transforms.dag_zz_fuser import dag_zz_fuse
from ..transforms.spatial_multiplexer import (
    MultiplexBatch,
    Planck2ExecutionPlanner,
    unpack_multiplexed_counts,
)
from .base import QuantumDevice
from .clifford import CliffordTableau


_FALLBACK_MODES = frozenset({"NATIVE_BLOCH", "NATIVE_BLOCH_FALLBACK", "CQO_BLOCH_OPTICAL", "BLOCH_FALLBACK"})


def _obs_to_hamiltonian_dev(obs: Any) -> Hamiltonian:
    if isinstance(obs, Hamiltonian):
        return obs
    if isinstance(obs, PauliWord):
        return Hamiltonian([obs.coeff], [PauliWord(obs.paulis, 1.0)])
    if isinstance(obs, Operation):
        pw = obs._as_pauli_word()
        return Hamiltonian([pw.coeff], [PauliWord(pw.paulis, 1.0)])
    if isinstance(obs, Observable):
        return Hamiltonian.from_pauli_dict(obs.decompose_pauli())
    if isinstance(obs, str):
        return Hamiltonian.from_pauli_dict({obs.strip().upper(): 1.0})
    raise TypeError(f"Unsupported observable type for OjanvuDevice: {type(obs).__name__}")


def _little_to_wire_bits(bstr: str, num_qubits: int, bit_order: str) -> list[int]:
    if bit_order == "little":
        return [1 if bstr[num_qubits - 1 - w] == "1" else 0 for w in range(num_qubits)]
    return [1 if bstr[w] == "1" else 0 for w in range(num_qubits)]


def _counts_to_wire_order_dict(
    counts: Mapping[str, int],
    wires: Sequence[int],
    num_qubits: int,
    bit_order: str,
) -> dict[str, int]:
    out: dict[str, int] = {}
    for bstr, cnt in counts.items():
        bits = _little_to_wire_bits(bstr, num_qubits, bit_order)
        key = "".join("1" if bits[w] else "0" for w in wires)
        out[key] = out.get(key, 0) + int(cnt)
    return dict(sorted(out.items()))


def _counts_to_probs(
    counts: Mapping[str, int],
    wires: Sequence[int],
    num_qubits: int,
    bit_order: str,
) -> np.ndarray:
    k = len(wires)
    probs = np.zeros(1 << k, dtype=np.float64)
    tot = max(1, sum(counts.values()))
    for bstr, cnt in counts.items():
        bits = _little_to_wire_bits(bstr, num_qubits, bit_order)
        idx = 0
        for w in wires:
            idx = (idx << 1) | bits[w]
        probs[idx] += float(cnt) / float(tot)
    return probs


class OjanvuDevice(QuantumDevice):
    """QMemNet QuantumDevice targeting Ojanvu Planck 2 (or offline RecordedReplayBackend)."""

    name: str = "ojanvu.planck2"
    supports_channels: bool = False
    supports_adjoint: bool = False

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = 256,
        backend: OjanvuBackend | RecordedReplayBackend | None = None,
        api_key: str | None = None,
        base_url: str = DEFAULT_OJANVU_BASE_URL,
        max_session_shots: int = 4500,
        max_cuts: int | None = None,
        allow_bloch_fallback: bool = False,
        optimize_cuts: bool = True,
        use_bell_frame: bool = True,
        spatial_multiplex: bool = True,
        replay: bool = False,
        fixture_path: str | Path | None = None,
        seed: int = 2026,
    ) -> None:
        eff_shots = 256 if shots is None else int(shots)
        super().__init__(wires=wires, shots=eff_shots, seed=seed)
        if self.wires > 336:
            raise ValueError(f"Ojanvu Planck 2 supports at most 336 wires, got {self.wires}")

        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.optimize_cuts = bool(optimize_cuts)
        self.use_bell_frame = bool(use_bell_frame)
        self.spatial_multiplex = bool(spatial_multiplex)
        self.replay = bool(replay)
        self._rng = np.random.default_rng(seed)
        self.receipts: list[dict[str, Any]] = []

        if backend is not None:
            self.backend: OjanvuBackend | RecordedReplayBackend = backend
            self.budget_guard: ShotBudgetGuard = getattr(backend, "budget_guard", ShotBudgetGuard(max_shots=max_session_shots))
            if isinstance(backend, RecordedReplayBackend):
                self.replay = True
        elif self.replay:
            kwargs: dict[str, Any] = {"seed": seed}
            if fixture_path is not None:
                kwargs["fixture_path"] = fixture_path
            if max_cuts is not None:
                kwargs["max_cuts"] = int(max_cuts)
            self.backend = RecordedReplayBackend(**kwargs)
            self.budget_guard = self.backend.budget_guard
        else:
            provider = OjanvuProvider(
                api_key=api_key,
                base_url=base_url,
                max_session_shots=max_session_shots,
            )
            self.backend = provider.get_backend("planck2")
            self.budget_guard = provider.budget_guard

        default_cuts = int(getattr(self.backend, "max_cuts", 5 if self.replay else 40))
        self.max_cuts = default_cuts if max_cuts is None else int(max_cuts)

        self.planner = Planck2ExecutionPlanner(
            max_wires=336,
            max_cuts=self.max_cuts,
            fuse_zz=self.optimize_cuts,
            allow_bloch_fallback=self.allow_bloch_fallback,
        )

    def analyze(self, circuit_or_tape: Any) -> Any:
        """Run zero-shot pre-flight ``POST /v1/analyze`` on a ``CircuitTape``, ``QuantumCircuitIR``, or QASM."""
        target = circuit_or_tape.to_circuit_ir() if isinstance(circuit_or_tape, CircuitTape) else circuit_or_tape
        if self.optimize_cuts and isinstance(target, QuantumCircuitIR):
            target = dag_zz_fuse(target)
        return self.backend.analyze(target)

    def _run_ir_list(
        self,
        irs: Sequence[QuantumCircuitIR],
        shots: int,
    ) -> list[tuple[dict[str, int], str, dict[str, Any]]]:
        """Execute a list of IRs with optional spatial multiplexing and strict fail-closed cut guards."""
        if not irs:
            return []
        prepared = [dag_zz_fuse(ir) if self.optimize_cuts else ir for ir in irs]

        # Validate every circuit against fail-closed cut ceiling
        conn_4q_lim = getattr(self.backend, "connected_4q_cut_limit", 4 if self.replay else None)
        analyses = [
            count_effective_zz_cuts(ir, max_cuts=self.max_cuts, connected_4q_limit=conn_4q_lim)
            for ir in prepared
        ]
        for ir, ana in zip(prepared, analyses):
            if not self.allow_bloch_fallback and ana.effective_cuts > self.max_cuts:
                raise CutBudgetExceededError(
                    f"Circuit {ir.name!r} requires k_eff={ana.effective_cuts} cuts (> max_cuts={self.max_cuts}) "
                    f"while allow_bloch_fallback=False."
                )

        if self.spatial_multiplex and len(prepared) > 1:
            batches: list[MultiplexBatch] = self.planner.plan(prepared)
            out_slots: list[tuple[dict[str, int], str, dict[str, Any]] | None] = [None] * len(prepared)
            for batch in batches:
                counts, bit_order, rec = self._dispatch_single_ir(
                    batch.combined_ir,
                    shots=shots,
                    predicted_mode=batch.execution_mode,
                    predicted_cuts=batch.total_effective_cuts,
                )
                unpacked = unpack_multiplexed_counts(
                    counts,
                    batch.slices,
                    batch.total_wires,
                    bit_order=bit_order,
                )
                for sl, sub_c in zip(batch.slices, unpacked):
                    sub_rec = dict(rec)
                    sub_rec["multiplexed_batch_wires"] = batch.total_wires
                    sub_rec["multiplexed_subcircuits"] = len(batch.slices)
                    out_slots[sl.tape_index] = (sub_c, bit_order, sub_rec)
            return [x for x in out_slots if x is not None]

        out: list[tuple[dict[str, int], str, dict[str, Any]]] = []
        for ir, ana in zip(prepared, analyses):
            out.append(
                self._dispatch_single_ir(
                    ir,
                    shots=shots,
                    predicted_mode=ana.predicted_execution_mode,
                    predicted_cuts=ana.effective_cuts,
                )
            )
        return out

    def _dispatch_single_ir(
        self,
        ir: QuantumCircuitIR,
        *,
        shots: int,
        predicted_mode: str,
        predicted_cuts: int,
    ) -> tuple[dict[str, int], str, dict[str, Any]]:
        # For >16Q pure-Clifford replay circuits (e.g. 336Q spatially multiplexed), emulate via CliffordTableau!
        if self.replay and ir.num_qubits > 16 and predicted_cuts == 0:
            tab = CliffordTableau(ir.num_qubits)
            for g in ir.lower_to_planck2_basis().gates:
                tab.apply_ir_gate(g)
            bits = tab.sample_bitstrings(range(ir.num_qubits), shots, rng=self._rng)
            counts_little: dict[str, int] = {}
            for row in bits:
                # Emit Qiskit little-endian c[n-1]...c[0]
                key = "".join("1" if b else "0" for b in row[::-1])
                counts_little[key] = counts_little.get(key, 0) + 1
            rec = {
                "name": ir.name,
                "job_id": f"oj_replay_cliff_{ir.num_qubits}q",
                "num_qubits": ir.num_qubits,
                "shots": int(shots),
                "billed_shots": int(shots),
                "execution_mode": "NATIVE_CLIFFORD_MBQC",
                "non_clifford_cuts": 0,
                "device_id": "planck2_replay_clifford_mbqc",
            }
            self.last_receipt = rec
            self.receipts.append(rec)
            return dict(sorted(counts_little.items())), "little", rec

        job = self.backend.run(
            ir,
            shots=int(shots),
            allow_bloch_fallback=self.allow_bloch_fallback,
        )
        res = job.result()
        counts = dict(res.get_counts(0))
        bit_order = str(getattr(res, "bit_order", "little"))
        raw_mode = res.execution_mode(0) if callable(getattr(res, "execution_mode", None)) else None
        # Gracefully handle execution_mode: null via cut analysis + telemetry
        resolved_mode = str(raw_mode).strip() if (isinstance(raw_mode, str) and raw_mode.strip()) else predicted_mode
        if not self.allow_bloch_fallback and resolved_mode.upper() in _FALLBACK_MODES:
            raise CutBudgetExceededError(
                f"Backend returned approximate fallback mode {resolved_mode!r} while allow_bloch_fallback=False"
            )
        rec = dict(res.receipt(0)) if callable(getattr(res, "receipt", None)) else {}
        rec["execution_mode"] = resolved_mode
        self.last_receipt = rec
        self.receipts.append(rec)
        return counts, bit_order, rec

    def _build_measurement_plan(
        self,
        tape: CircuitTape,
    ) -> tuple[list[QuantumCircuitIR], list[tuple[str, Any]]]:
        """Convert a ``CircuitTape`` into concrete Z-basis ``QuantumCircuitIR`` jobs + decoder descriptors."""
        n = max(self.wires, tape.num_wires)
        base_ir = tape.to_circuit_ir()
        if base_ir.num_qubits < n:
            base_ir = QuantumCircuitIR(n, base_ir.gates, name=base_ir.name)
        if self.optimize_cuts:
            base_ir = dag_zz_fuse(base_ir)

        irs: list[QuantumCircuitIR] = []
        decoders: list[tuple[str, Any]] = []
        id_lbl = "I" * n

        # Reuse identical computational-basis circuit if multiple Z-basis measurements appear
        z_base_slot: int | None = None

        def _ensure_z_base() -> int:
            nonlocal z_base_slot
            if z_base_slot is None:
                z_base_slot = len(irs)
                irs.append(base_ir)
            return z_base_slot

        for m in tape.measurements:
            rt = m.return_type
            if rt in ("probs", "counts") or (rt == "sample" and m.obs is None):
                slot = _ensure_z_base()
                w = m.wires if m.wires else tuple(range(n))
                decoders.append((rt, (slot, w, n)))
            elif rt == "bell_overlap":
                wa: tuple[int, ...] = m.extra["wires_a"]
                wb: tuple[int, ...] = m.extra["wires_b"]
                ops = list(base_ir.gates)
                for a, b in zip(wa, wb):
                    ops.append(("cx", a, b))
                    ops.append(("h", a))
                slot = len(irs)
                irs.append(QuantumCircuitIR(n, ops, name=f"{base_ir.name}_bell"))
                decoders.append(("bell_overlap", (slot, wa, wb, n)))
            elif rt in ("expval", "var", "sample"):
                ham = _obs_to_hamiltonian_dev(m.obs)
                pdict = ham.pauli_dict(n)
                const_val = float(pdict.get(id_lbl, 0.0))
                non_id = {k: v for k, v in pdict.items() if k != id_lbl}
                if not non_id:
                    decoders.append((rt, ("const", const_val, n)))
                    continue
                if self.use_bell_frame:
                    groups: list[BellFrameGroup] = ham.bell_frame_groups(num_qubits=n)
                else:
                    qwc = group_qwc_pauli_terms(list(non_id.keys()))
                    groups = [
                        BellFrameGroup("qwc", (), b, {lbl: non_id[lbl] for lbl in mems})
                        for b, mems in qwc
                    ]
                group_slots: list[tuple[int, BellFrameGroup]] = []
                for g_idx, grp in enumerate(groups):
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
                        if all(ax == "Z" for ax in grp.basis):
                            group_slots.append((_ensure_z_base(), grp))
                            continue
                        for w, ax in enumerate(grp.basis):
                            if ax == "X":
                                ops.append(("h", w))
                            elif ax == "Y":
                                ops.extend([("sdg", w), ("h", w)])
                    slot = len(irs)
                    irs.append(QuantumCircuitIR(n, ops, name=f"{base_ir.name}_{grp.kind}{g_idx}"))
                    group_slots.append((slot, grp))
                decoders.append((rt, ("groups", const_val, group_slots, n)))
            else:
                raise ValueError(
                    f"Measurement {rt!r} is not executable on hardware QPU device {self.name!r}"
                )

        return irs, decoders

    def _decode_measurement(
        self,
        kind: str,
        spec: Any,
        exec_results: Sequence[tuple[dict[str, int], str, dict[str, Any]]],
    ) -> Any:
        if kind == "probs":
            slot, w, n = spec
            counts, bo, _ = exec_results[slot]
            return _counts_to_probs(counts, w, n, bo)

        if kind == "counts":
            slot, w, n = spec
            counts, bo, _ = exec_results[slot]
            return _counts_to_wire_order_dict(counts, w, n, bo)

        if kind == "sample" and isinstance(spec, tuple) and len(spec) == 3 and isinstance(spec[0], int):
            slot, w, n = spec
            counts, bo, _ = exec_results[slot]
            rows: list[list[int]] = []
            for bstr, cnt in counts.items():
                bits = _little_to_wire_bits(bstr, n, bo)
                row = [bits[wire] for wire in w]
                rows.extend([row] * int(cnt))
            return np.asarray(rows, dtype=np.int64)

        if kind == "bell_overlap":
            slot, wa, wb, n = spec
            counts, bo, _ = exec_results[slot]
            tot = max(1, sum(counts.values()))
            acc = 0.0
            for bstr, cnt in counts.items():
                bits = _little_to_wire_bits(bstr, n, bo)
                par = 0
                for a, b in zip(wa, wb):
                    par ^= (bits[a] & bits[b])
                acc += (-1.0 if par else 1.0) * float(cnt)
            return float(acc / float(tot))

        # Observable expval / var / sample
        if spec[0] == "const":
            _, cval, _ = spec
            if kind == "expval":
                return float(cval)
            if kind == "var":
                return 0.0
            return np.full(int(self.shots or 256), float(cval), dtype=np.float64)

        _, const_val, group_slots, n = spec
        mean_acc = float(const_val)
        var_acc = 0.0
        last_draws = np.zeros(0, dtype=np.float64)

        for slot, grp in group_slots:
            counts, bo, _ = exec_results[slot]
            draws: list[float] = []
            for bstr, cnt in counts.items():
                bits = _little_to_wire_bits(bstr, n, bo)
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

        if kind == "expval":
            return mean_acc
        if kind == "var":
            return max(0.0, var_acc)
        return last_draws

    def execute(self, tape: CircuitTape) -> Any:
        return self.batch_execute([tape])[0]

    def batch_execute(self, tapes: Sequence[CircuitTape]) -> list[Any]:
        if not tapes:
            return []
        all_irs: list[QuantumCircuitIR] = []
        tape_plans: list[tuple[CircuitTape, int, int, list[tuple[str, Any]]]] = []
        for tape in tapes:
            irs, decoders = self._build_measurement_plan(tape)
            start = len(all_irs)
            all_irs.extend(irs)
            tape_plans.append((tape, start, len(all_irs), decoders))

        exec_results = self._run_ir_list(all_irs, shots=int(self.shots or 256))
        outputs: list[Any] = []
        for tape, start, end, decoders in tape_plans:
            sub_exec = exec_results[start:end]
            vals = [self._decode_measurement(kind, spec, sub_exec) for kind, spec in decoders]
            outputs.append(self._unwrap_results(tape, vals))
        return outputs


class OjanvuReplayDevice(OjanvuDevice):
    """Zero-API-key offline Planck 2 Replay QuantumDevice ('ojanvu.replay')."""

    name: str = "ojanvu.replay"

    def __init__(
        self,
        wires: int = 4,
        *,
        shots: int | None = 256,
        fixture_path: str | Path | None = None,
        seed: int = 2026,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("replay", None)
        super().__init__(
            wires=wires,
            shots=shots,
            replay=True,
            fixture_path=fixture_path,
            seed=seed,
            **kwargs,
        )


__all__ = [
    "OjanvuDevice",
    "OjanvuReplayDevice",
]
