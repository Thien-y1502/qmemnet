"""Planck 2 Spatial Multiplexer (336Q Clifford packing + k_eff <= 5 non-Clifford bin packing)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..circuits.compiler import (
    CutBudgetExceededError,
    Planck2CutCompiler,
    QuantumCircuitIR,
    count_effective_zz_cuts,
)
from ..qnode import CircuitTape
from .dag_zz_fuser import dag_zz_fuse


@dataclass(frozen=True)
class MultiplexSlice:
    """Wire-range provenance slice for one subcircuit inside a multiplexed batch."""

    tape_index: int
    wire_offset: int
    num_wires: int
    effective_cuts: int
    is_pure_clifford: bool


@dataclass(frozen=True)
class MultiplexBatch:
    """One spatially multiplexed hardware job obeying Planck 2 wire & cut ceilings."""

    combined_ir: QuantumCircuitIR
    slices: tuple[MultiplexSlice, ...]
    total_wires: int
    total_effective_cuts: int
    execution_mode: str


def _coerce_ir(item: CircuitTape | QuantumCircuitIR | Any, idx: int) -> QuantumCircuitIR:
    if isinstance(item, QuantumCircuitIR):
        return item
    if isinstance(item, CircuitTape):
        return item.to_circuit_ir()
    if isinstance(item, str):
        return QuantumCircuitIR.from_openqasm(item, name=f"circ_{idx}")
    return QuantumCircuitIR.from_qiskit(item)


def unpack_multiplexed_counts(
    combined_counts: Mapping[str, int],
    slices: Sequence[MultiplexSlice],
    total_wires: int,
    *,
    bit_order: str = "little",
) -> list[dict[str, int]]:
    """Extract exact per-subcircuit marginal counts from a multiplexed bitstring histogram.

    Preserves ``bit_order`` (``'little'`` = Qiskit ``c[w-1]...c[0]``, ``'big'`` = ``c[0]...c[w-1]``)
    with zero bit-ordering inversion.
    """
    if bit_order not in ("little", "big"):
        raise ValueError("bit_order must be 'little' or 'big'")
    tot_w = int(total_wires)
    out: list[dict[str, int]] = [{} for _ in slices]

    for bstr, cnt in combined_counts.items():
        clean = str(bstr).strip()
        if len(clean) != tot_w:
            raise ValueError(f"Bitstring length {len(clean)} != total_wires={tot_w}")
        c_int = int(cnt)
        if c_int <= 0:
            continue
        for s_idx, sl in enumerate(slices):
            off = sl.wire_offset
            w = sl.num_wires
            if bit_order == "little":
                sub_key = clean[tot_w - off - w : tot_w - off]
            else:
                sub_key = clean[off : off + w]
            bucket = out[s_idx]
            bucket[sub_key] = bucket.get(sub_key, 0) + c_int

    return [dict(sorted(d.items())) for d in out]


def _pack_bin_to_batch(
    entries: Sequence[tuple[int, QuantumCircuitIR, int, bool]],
    batch_idx: int,
    mode: str,
) -> MultiplexBatch:
    offset = 0
    combined_gates: list[tuple[object, ...]] = []
    slices: list[MultiplexSlice] = []
    total_cuts = 0
    for orig_idx, ir, eff_cuts, is_cliff in entries:
        shifted = Planck2CutCompiler._shift_gates(ir.gates, offset)
        combined_gates.extend(shifted)
        slices.append(
            MultiplexSlice(
                tape_index=orig_idx,
                wire_offset=offset,
                num_wires=ir.num_qubits,
                effective_cuts=eff_cuts,
                is_pure_clifford=is_cliff,
            )
        )
        offset += ir.num_qubits
        total_cuts += eff_cuts

    combined_ir = QuantumCircuitIR(
        offset,
        combined_gates,
        name=f"planck2_mux_{mode.lower()}_{batch_idx}",
    )
    return MultiplexBatch(
        combined_ir=combined_ir,
        slices=tuple(slices),
        total_wires=offset,
        total_effective_cuts=total_cuts,
        execution_mode=mode,
    )


def spatial_multiplex(
    tapes: Sequence[CircuitTape | QuantumCircuitIR | Any],
    *,
    max_wires: int = 336,
    max_cuts: int = 5,
    fuse_zz: bool = True,
    allow_bloch_fallback: bool = False,
) -> list[MultiplexBatch]:
    """Pack a batch of circuits into minimal Planck 2 spatially multiplexed jobs.

    - Pure Clifford circuits (``k_eff == 0``): First-Fit Decreasing wire packing up to ``max_wires`` (336Q)
      executing in ``NATIVE_CLIFFORD_MBQC``.
    - Non-Clifford circuits (``k_eff >= 1``): ``dag_zz_fuse`` optimization followed by First-Fit Decreasing
      packing strictly obeying ``sum(wires) <= max_wires`` AND ``sum(k_eff) <= max_cuts`` (default 5,
      guaranteeing ``0%`` ``NATIVE_BLOCH_FALLBACK``).
    """
    mw = int(max_wires)
    mc = int(max_cuts)
    if mw < 1 or mw > 336:
        raise ValueError(f"max_wires must lie in [1, 336], got {mw}")
    if mc < 0:
        raise ValueError(f"max_cuts must be >= 0, got {mc}")
    if not tapes:
        return []

    clifford_items: list[tuple[int, QuantumCircuitIR, int, bool]] = []
    non_clifford_items: list[tuple[int, QuantumCircuitIR, int, bool]] = []

    for idx, item in enumerate(tapes):
        ir = _coerce_ir(item, idx)
        if ir.num_qubits > mw:
            raise ValueError(f"Circuit {idx} requires {ir.num_qubits} qubits > max_wires={mw}")
        if fuse_zz:
            ir = dag_zz_fuse(ir)
        analysis = count_effective_zz_cuts(ir)
        if analysis.is_pure_clifford:
            clifford_items.append((idx, ir, 0, True))
        else:
            if not allow_bloch_fallback and analysis.effective_cuts > mc:
                raise CutBudgetExceededError(
                    f"Circuit {idx} ({ir.name!r}) still requires k_eff={analysis.effective_cuts} cuts (> max_cuts={mc}) "
                    f"after dag_zz_fuse while allow_bloch_fallback=False."
                )
            non_clifford_items.append((idx, ir, analysis.effective_cuts, False))

    batches: list[MultiplexBatch] = []

    # 1. Pure Clifford lane: FFD bin-packing by wire count up to max_wires (336Q)
    if clifford_items:
        sorted_c = sorted(clifford_items, key=lambda x: (-x[1].num_qubits, x[0]))
        c_bins: list[tuple[int, list[tuple[int, QuantumCircuitIR, int, bool]]]] = []
        for entry in sorted_c:
            w = entry[1].num_qubits
            placed = False
            for b_i, (used_w, items) in enumerate(c_bins):
                if used_w + w <= mw:
                    items.append(entry)
                    c_bins[b_i] = (used_w + w, items)
                    placed = True
                    break
            if not placed:
                c_bins.append((w, [entry]))
        for _, items in c_bins:
            batches.append(_pack_bin_to_batch(items, len(batches), "NATIVE_CLIFFORD_MBQC"))

    # 2. Non-Clifford hybrid lane: FFD bin-packing strictly obeying sum(wires) <= mw AND sum(k_eff) <= mc
    if non_clifford_items:
        sorted_nc = sorted(non_clifford_items, key=lambda x: (-x[2], -x[1].num_qubits, x[0]))
        nc_bins: list[tuple[int, int, list[tuple[int, QuantumCircuitIR, int, bool]]]] = []
        for entry in sorted_nc:
            w = entry[1].num_qubits
            k = entry[2]
            placed = False
            for b_i, (used_w, used_k, items) in enumerate(nc_bins):
                if used_w + w <= mw and (used_k + k <= mc or (allow_bloch_fallback and k > mc and not items)):
                    items.append(entry)
                    nc_bins[b_i] = (used_w + w, used_k + k, items)
                    placed = True
                    break
            if not placed:
                nc_bins.append((w, k, [entry]))
        for _, used_k, items in nc_bins:
            mode = "HYBRID_CIRCUIT_CUTTING" if used_k <= mc else "NATIVE_BLOCH_FALLBACK"
            batches.append(_pack_bin_to_batch(items, len(batches), mode))

    return batches


class Planck2ExecutionPlanner:
    """High-level batch execution planner minimizing Planck 2 cloud jobs via spatial multiplexing."""

    def __init__(
        self,
        *,
        max_wires: int = 336,
        max_cuts: int = 5,
        fuse_zz: bool = True,
        allow_bloch_fallback: bool = False,
    ) -> None:
        self.max_wires = int(max_wires)
        self.max_cuts = int(max_cuts)
        self.fuse_zz = bool(fuse_zz)
        self.allow_bloch_fallback = bool(allow_bloch_fallback)
        self.last_plan_summary: dict[str, Any] = {}

    def plan(self, circuits: Sequence[CircuitTape | QuantumCircuitIR | Any]) -> list[MultiplexBatch]:
        batches = spatial_multiplex(
            circuits,
            max_wires=self.max_wires,
            max_cuts=self.max_cuts,
            fuse_zz=self.fuse_zz,
            allow_bloch_fallback=self.allow_bloch_fallback,
        )
        n_in = len(circuits)
        n_jobs = len(batches)
        self.last_plan_summary = {
            "input_circuits": n_in,
            "multiplexed_jobs": n_jobs,
            "compression_ratio": float(n_in) / max(1, n_jobs),
            "clifford_jobs": sum(1 for b in batches if b.execution_mode == "NATIVE_CLIFFORD_MBQC"),
            "hybrid_jobs": sum(1 for b in batches if b.execution_mode == "HYBRID_CIRCUIT_CUTTING"),
            "fallback_jobs": sum(1 for b in batches if b.execution_mode == "NATIVE_BLOCH_FALLBACK"),
            "max_batch_wires": max((b.total_wires for b in batches), default=0),
            "max_batch_cuts": max((b.total_effective_cuts for b in batches), default=0),
        }
        return batches

    def execute(
        self,
        circuits: Sequence[CircuitTape | QuantumCircuitIR | Any],
        backend: Any,
        *,
        shots: int = 256,
    ) -> list[dict[str, int]]:
        """Plan, execute multiplexed jobs on ``backend``, and unpack marginals in original input order."""
        batches = self.plan(circuits)
        results: list[dict[str, int]] = [{} for _ in range(len(circuits))]

        for batch in batches:
            if hasattr(backend, "run"):
                job = backend.run(
                    batch.combined_ir,
                    shots=int(shots),
                    allow_bloch_fallback=self.allow_bloch_fallback,
                )
                res = job.result()
                combined_counts = dict(res.get_counts())
                bit_order = str(getattr(res, "bit_order", "little"))
            else:
                raise TypeError(f"Unsupported backend {type(backend).__name__} in Planck2ExecutionPlanner")

            unpacked = unpack_multiplexed_counts(
                combined_counts,
                batch.slices,
                batch.total_wires,
                bit_order=bit_order,
            )
            for sl, sub_counts in zip(batch.slices, unpacked):
                results[sl.tape_index] = sub_counts

        return results


__all__ = [
    "MultiplexBatch",
    "MultiplexSlice",
    "Planck2ExecutionPlanner",
    "spatial_multiplex",
    "unpack_multiplexed_counts",
]
