"""Native Quantum Convolutional Neural Network (Cong-Choi-Lukin Nat. Phys. 2019) on ONE coherent CircuitTape."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..backends.base import QuantumDevice
from ..backends.statevector import (
    StatevectorDevice,
    apply_matrix_to_state,
    apply_observable_to_state,
    apply_op_to_state,
)
from ..core.state import StatePrepSpec
from ..gradients.adjoint import adjoint_diff, op_param_derivative_matrices
from ..gradients.parameter_shift import execute_tapes_cut_packed, shift_rules_for_op
from ..measurements import expval
from ..ops import CRX, CRZ, IsingXX, IsingZZ, PauliZ, RY, RZ, _normalize_wires, pause_recording
from ..qnode import CircuitTape, _flatten_numeric_result
from .containers import (
    NativeQuantumLayer,
    QuantumCircuitSequential,
    queue_input_on_tape,
    resolve_native_device,
)
from .state_tensor import QuantumStateTensor, coerce_state_tensor


# ---------------------------------------------------------------------------
# 1. QuantumConvLayer — Translationally Invariant 2-Qubit Convolutional Filter
# ---------------------------------------------------------------------------


class QuantumConvLayer(NativeQuantumLayer):
    """Translationally invariant 2-qubit quantum convolutional layer across even & odd wire pairs.

    - ``ansatz="zz_brickwork"``: Planck 2 cut-optimal 1-cut/bond filter (7 angles/block:
      ``RY, RZ`` on each wire, ``IsingZZ``, post ``RY`` on each wire).
    - ``ansatz="su4"``: General 6-parameter 2-qubit entangler (``RY, RZ`` on each wire,
      ``IsingXX``, ``IsingZZ``).
    """

    def __init__(
        self,
        wires: int | Sequence[int],
        *,
        ansatz: str = "zz_brickwork",
        share_weights: bool = True,
        include_odd: bool = True,
    ) -> None:
        if isinstance(wires, (int, np.integer)) and not isinstance(wires, bool):
            n = int(wires)
            if n < 2:
                raise ValueError(f"QuantumConvLayer requires >= 2 wires, got {n}")
            w = tuple(range(n))
        else:
            w = _normalize_wires(wires)
            if len(w) < 2:
                raise ValueError(f"QuantumConvLayer requires >= 2 wires, got {w}")

        mode = str(ansatz).strip().lower()
        if mode not in ("zz_brickwork", "su4"):
            raise ValueError(f"ansatz must be 'zz_brickwork' or 'su4', got {ansatz!r}")

        self.wires: tuple[int, ...] = w
        self.ansatz: str = mode
        self.share_weights: bool = bool(share_weights)
        self.include_odd: bool = bool(include_odd)

        n = len(w)
        self._even_pos: tuple[tuple[int, int], ...] = tuple((i, i + 1) for i in range(0, n - 1, 2))
        self._odd_pos: tuple[tuple[int, int], ...] = (
            tuple((i, i + 1) for i in range(1, n - 1, 2)) if (self.include_odd and n >= 3) else ()
        )
        self._block_params: int = 7 if self.ansatz == "zz_brickwork" else 6

        if self.share_weights:
            n_groups = (1 if self._even_pos else 0) + (1 if self._odd_pos else 0)
            self._num_params: int = n_groups * self._block_params
        else:
            self._num_params = (len(self._even_pos) + len(self._odd_pos)) * self._block_params

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return len(self.wires)

    @property
    def out_qubits(self) -> int:
        return len(self.wires)

    def _emit_pair_block(self, u: int, v: int, block: np.ndarray) -> None:
        if self.ansatz == "zz_brickwork":
            RY(float(block[0]), u)
            RZ(float(block[1]), u)
            RY(float(block[2]), v)
            RZ(float(block[3]), v)
            IsingZZ(float(block[4]), [u, v])
            RY(float(block[5]), u)
            RY(float(block[6]), v)
        else:
            RY(float(block[0]), u)
            RZ(float(block[1]), u)
            RY(float(block[2]), v)
            RZ(float(block[3]), v)
            IsingXX(float(block[4]), [u, v])
            IsingZZ(float(block[5]), [u, v])

    def param_use_indices(self) -> list[int]:
        """Return the local parameter index in ``0..num_params-1`` consumed by each emitted gate."""
        bp = self._block_params
        uses: list[int] = []
        if self.share_weights:
            for _ in self._even_pos:
                uses.extend(range(0, bp))
            if self._odd_pos:
                for _ in self._odd_pos:
                    uses.extend(range(bp, 2 * bp))
        else:
            cursor = 0
            for _ in self._even_pos:
                uses.extend(range(cursor, cursor + bp))
                cursor += bp
            for _ in self._odd_pos:
                uses.extend(range(cursor, cursor + bp))
                cursor += bp
        return uses

    def apply_to_tape(
        self,
        wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        w = _normalize_wires(wires, expected=len(self.wires))
        theta = self._validate_params(params)
        bp = self._block_params

        if self.share_weights:
            even_block = theta[0:bp]
            for a, b in self._even_pos:
                self._emit_pair_block(w[a], w[b], even_block)
            if self._odd_pos:
                odd_block = theta[bp : 2 * bp]
                for a, b in self._odd_pos:
                    self._emit_pair_block(w[a], w[b], odd_block)
        else:
            cursor = 0
            for a, b in self._even_pos:
                self._emit_pair_block(w[a], w[b], theta[cursor : cursor + bp])
                cursor += bp
            for a, b in self._odd_pos:
                self._emit_pair_block(w[a], w[b], theta[cursor : cursor + bp])
                cursor += bp
        return w


# ---------------------------------------------------------------------------
# 2. QuantumPoolLayer — Coherent 2m -> m Wire Compression
# ---------------------------------------------------------------------------


class QuantumPoolLayer(NativeQuantumLayer):
    """Coherent quantum pooling layer compressing ``2m -> m`` active wires without measurement collapse.

    - ``mode="coherent_controlled"``: Applies parameterized ``RY(ctrl), CRZ(ctrl->tgt), CRX(ctrl->tgt), RY(tgt)``.
    - ``mode="zz_pool"``: Planck 2 1-cut/pair pooling via ``RY(ctrl), RY(tgt), IsingZZ(ctrl, tgt), RY(tgt), RZ(tgt)``.
    """

    def __init__(
        self,
        wires: int | Sequence[int],
        *,
        mode: str = "coherent_controlled",
        share_weights: bool = True,
    ) -> None:
        if isinstance(wires, (int, np.integer)) and not isinstance(wires, bool):
            n = int(wires)
            if n < 2:
                raise ValueError(f"QuantumPoolLayer requires >= 2 wires, got {n}")
            w = tuple(range(n))
        else:
            w = _normalize_wires(wires)
            if len(w) < 2:
                raise ValueError(f"QuantumPoolLayer requires >= 2 wires, got {w}")

        m = str(mode).strip().lower()
        if m not in ("coherent_controlled", "zz_pool"):
            raise ValueError(f"mode must be 'coherent_controlled' or 'zz_pool', got {mode!r}")

        self.wires: tuple[int, ...] = w
        self.mode: str = m
        self.share_weights: bool = bool(share_weights)

        n = len(w)
        self._pair_pos: tuple[tuple[int, int], ...] = tuple((2 * k, 2 * k + 1) for k in range(n // 2))
        kept = [2 * k + 1 for k in range(n // 2)]
        if n % 2 == 1:
            kept.append(n - 1)
        self._kept_pos: tuple[int, ...] = tuple(kept)
        self._block_params: int = 4 if self.mode == "coherent_controlled" else 5
        self._num_params: int = self._block_params if self.share_weights else len(self._pair_pos) * self._block_params

    @property
    def num_params(self) -> int:
        return self._num_params

    @property
    def in_qubits(self) -> int:
        return len(self.wires)

    @property
    def out_qubits(self) -> int:
        return len(self._kept_pos)

    @property
    def kept_wires(self) -> tuple[int, ...]:
        return tuple(self.wires[i] for i in self._kept_pos)

    def _emit_pool_pair(self, ctrl: int, tgt: int, block: np.ndarray) -> None:
        if self.mode == "coherent_controlled":
            RY(float(block[0]), ctrl)
            CRZ(float(block[1]), [ctrl, tgt])
            CRX(float(block[2]), [ctrl, tgt])
            RY(float(block[3]), tgt)
        else:
            RY(float(block[0]), ctrl)
            RY(float(block[1]), tgt)
            IsingZZ(float(block[2]), [ctrl, tgt])
            RY(float(block[3]), tgt)
            RZ(float(block[4]), tgt)

    def param_use_indices(self) -> list[int]:
        bp = self._block_params
        uses: list[int] = []
        if self.share_weights:
            for _ in self._pair_pos:
                uses.extend(range(0, bp))
        else:
            cursor = 0
            for _ in self._pair_pos:
                uses.extend(range(cursor, cursor + bp))
                cursor += bp
        return uses

    def apply_to_tape(
        self,
        wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        w = _normalize_wires(wires, expected=len(self.wires))
        theta = self._validate_params(params)
        bp = self._block_params

        if self.share_weights:
            block = theta[0:bp]
            for c_pos, t_pos in self._pair_pos:
                self._emit_pool_pair(w[c_pos], w[t_pos], block)
        else:
            cursor = 0
            for c_pos, t_pos in self._pair_pos:
                self._emit_pool_pair(w[c_pos], w[t_pos], theta[cursor : cursor + bp])
                cursor += bp
        return tuple(w[i] for i in self._kept_pos)


class _SingleQubitReadoutLayer(NativeQuantumLayer):
    """Final 1-qubit ``RY, RZ`` readout basis alignment layer (0 two-qubit cuts, 0 linear params)."""

    def __init__(self, wire: int) -> None:
        self.wire: int = int(wire)

    @property
    def num_params(self) -> int:
        return 2

    @property
    def in_qubits(self) -> int:
        return 1

    @property
    def out_qubits(self) -> int:
        return 1

    def param_use_indices(self) -> list[int]:
        return [0, 1]

    def apply_to_tape(
        self,
        wires: Sequence[int],
        params: Sequence[Any] | np.ndarray,
    ) -> tuple[int, ...]:
        w = _normalize_wires(wires, expected=1)
        theta = self._validate_params(params)
        RY(float(theta[0]), w[0])
        RZ(float(theta[1]), w[0])
        return w


# ---------------------------------------------------------------------------
# 3. NativeQCNN — Hierarchical Conv -> Pool Pyramid on ONE Coherent Circuit
# ---------------------------------------------------------------------------


class NativeQCNN:
    """Native Quantum Convolutional Neural Network (Cong-Choi-Lukin Nat. Phys. 2019).

    Builds the full hierarchical ``Conv -> Pool`` pyramid (``n -> ceil(n/2) -> ... -> 1``)
    onto ONE single coherent ``CircuitTape`` with ZERO inter-layer measurement collapse
    and ZERO classical ``nn.Linear`` weights.
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        conv_ansatz: str = "zz_brickwork",
        pool_mode: str = "coherent_controlled",
        share_weights: bool = True,
        device: QuantumDevice | str | None = None,
        include_odd_conv: bool = True,
        apply_dag_fuse: bool = True,
    ) -> None:
        n = int(n_qubits)
        if n < 2:
            raise ValueError(f"NativeQCNN requires n_qubits >= 2, got {n_qubits}")

        self.n_qubits: int = n
        self.conv_ansatz: str = str(conv_ansatz).strip().lower()
        self.pool_mode: str = str(pool_mode).strip().lower()
        self.share_weights: bool = bool(share_weights)
        self.include_odd_conv: bool = bool(include_odd_conv)
        self.apply_dag_fuse: bool = bool(apply_dag_fuse)

        layers: list[NativeQuantumLayer] = []
        stages: list[tuple[QuantumConvLayer, QuantumPoolLayer, tuple[int, ...], tuple[int, ...]]] = []
        cur_wires = tuple(range(n))

        while len(cur_wires) > 1:
            conv = QuantumConvLayer(
                cur_wires,
                ansatz=self.conv_ansatz,
                share_weights=self.share_weights,
                include_odd=self.include_odd_conv,
            )
            pool = QuantumPoolLayer(
                cur_wires,
                mode=self.pool_mode,
                share_weights=self.share_weights,
            )
            next_wires = pool.kept_wires
            layers.extend([conv, pool])
            stages.append((conv, pool, cur_wires, next_wires))
            cur_wires = next_wires

        readout_layer = _SingleQubitReadoutLayer(cur_wires[0])
        layers.append(readout_layer)

        self.stages = tuple(stages)
        self.readout_layer: _SingleQubitReadoutLayer = readout_layer
        self.out_wire: int = int(cur_wires[0])

        with pause_recording():
            meas = expval(PauliZ(self.out_wire, record=False))
        self.circuit: QuantumCircuitSequential = QuantumCircuitSequential(
            layers,
            measurement=meas,
            device=device,
            apply_dag_fuse=self.apply_dag_fuse,
            name=f"native_qcnn_{n}q",
        )
        self.device: QuantumDevice = self.circuit.device

        # Exact mapping from each recorded QCNN gate parameter -> flat QCNN parameter index in [0, num_params)
        use_map: list[int] = []
        for layer, sl in zip(self.circuit.layers, self.circuit.param_slices):
            assert hasattr(layer, "param_use_indices")
            for local_idx in layer.param_use_indices():  # type: ignore[attr-defined]
                use_map.append(sl.start + local_idx)
        self._gate_to_param_idx: tuple[int, ...] = tuple(use_map)

    @property
    def num_params(self) -> int:
        return self.circuit.num_params

    @property
    def in_qubits(self) -> int:
        return self.n_qubits

    @property
    def out_qubits(self) -> int:
        return 1

    @property
    def classical_linear_params(self) -> int:
        return 0

    def init_params(self, *, seed: int = 0, scale: float = 0.25) -> np.ndarray:
        return self.circuit.init_params(seed=seed, scale=scale)

    def _check_params(self, params: Sequence[Any] | np.ndarray) -> np.ndarray:
        return self.circuit._check_params(params)

    def build_tape(
        self,
        input_state_or_features: Any = None,
        params: Sequence[Any] | np.ndarray | None = None,
        *,
        apply_dag_fuse: bool | None = None,
    ) -> CircuitTape:
        """Build the single coherent QCNN ``CircuitTape`` (optionally DAG ZZ-fused)."""
        return self.circuit.build_tape(
            input_state_or_features,
            params,
            apply_dag_fuse=apply_dag_fuse,
        )

    def _qcnn_only_tape(self, params: np.ndarray) -> CircuitTape:
        return self.circuit.build_tape(None, params, apply_dag_fuse=False)

    def _extract_pure_init_state(self, x_or_state: Any) -> np.ndarray | None:
        """Return exact initial statevector ``|psi_in>`` when analytic fast-path applies."""
        if x_or_state is None:
            sv = np.zeros(1 << self.n_qubits, dtype=np.complex128)
            sv[0] = 1.0 + 0.0j
            return sv
        if isinstance(x_or_state, QuantumStateTensor) and x_or_state.is_pure:
            return x_or_state.statevector()
        if isinstance(x_or_state, StatePrepSpec):
            if x_or_state.purified_total_qubits is None and x_or_state.ensemble_branches is None:
                return QuantumStateTensor.from_prep_spec(x_or_state).statevector()
            return None
        if isinstance(x_or_state, (np.ndarray, list, tuple)):
            arr = np.asarray(x_or_state)
            if arr.ndim == 1 and arr.size == (1 << self.n_qubits) and (np.iscomplexobj(arr) or arr.size > self.n_qubits):
                vec = arr.astype(np.complex128)
                norm = float(np.linalg.norm(vec))
                return vec / norm if norm > 1e-15 else None
        return None

    def _fast_statevector_forward_and_grad(
        self,
        init_sv: np.ndarray,
        params: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Exact O(G * 2^n) forward + reverse-mode adjoint gradient starting directly from ``|psi_in>``."""
        tape = self._qcnn_only_tape(params)
        n = self.n_qubits
        psi = init_sv.astype(np.complex128, copy=True)
        for op in tape.operations:
            psi = apply_op_to_state(psi, op, n)

        with pause_recording():
            obs = PauliZ(self.out_wire, record=False)
        bra = apply_observable_to_state(psi, obs, n)
        exp_val = float(np.real(np.vdot(psi, bra)))

        t_params = tape.trainable_params
        if len(t_params) != len(self._gate_to_param_idx):
            raise RuntimeError(
                f"Internal QCNN parameter mapping mismatch: {len(t_params)} != {len(self._gate_to_param_idx)}"
            )
        op_to_pidx: dict[int, int] = {
            op_idx: self._gate_to_param_idx[col] for col, (op_idx, _local) in enumerate(t_params)
        }

        grad = np.zeros(self.num_params, dtype=np.float64)
        ket = psi.copy()
        for op_idx in range(len(tape.operations) - 1, -1, -1):
            op = tape.operations[op_idx]
            inv_op = op.adjoint()
            ket = apply_op_to_state(ket, inv_op, n)
            if op_idx in op_to_pidx:
                p_idx = op_to_pidx[op_idx]
                gen = op.generator()
                if gen is not None:
                    g_mat, s = gen
                    bra = apply_op_to_state(bra, inv_op, n)
                    g_ket = apply_matrix_to_state(ket, (-1.0j * float(s)) * g_mat, op.wires, n)
                    grad[p_idx] += 2.0 * float(np.real(np.vdot(bra, g_ket)))
                else:
                    derivs = op_param_derivative_matrices(op)
                    if derivs is None:
                        raise ValueError(f"No analytic derivative for QCNN op {op.name!r}")
                    d_ket = apply_matrix_to_state(ket, derivs[0], op.wires, n)
                    grad[p_idx] += 2.0 * float(np.real(np.vdot(bra, d_ket)))
                    bra = apply_op_to_state(bra, inv_op, n)
            else:
                bra = apply_op_to_state(bra, inv_op, n)

        return exp_val, grad

    def forward(
        self,
        x_or_state: Any,
        params: Sequence[Any] | np.ndarray,
        *,
        device: QuantumDevice | str | None = None,
    ) -> float:
        """Evaluate coherent QCNN expectation ``<Z_out>`` in ``[-1, 1]``."""
        theta = self._check_params(params)
        dev = self.device if device is None else resolve_native_device(device, self.n_qubits)

        # Analytic statevector fast path avoids redundant Mottonen synthesis during training
        if isinstance(dev, StatevectorDevice) and getattr(dev, "shots", None) is None:
            init_sv = self._extract_pure_init_state(x_or_state)
            if init_sv is not None:
                tape = self._qcnn_only_tape(theta)
                psi = init_sv.copy()
                for op in tape.operations:
                    psi = apply_op_to_state(psi, op, self.n_qubits)
                with pause_recording():
                    obs = PauliZ(self.out_wire, record=False)
                return float(np.real(np.vdot(psi, apply_observable_to_state(psi, obs, self.n_qubits))))

        val = self.circuit.forward(x_or_state, theta, device=dev)
        return float(np.asarray(val, dtype=np.float64).reshape(-1)[0])

    def predict_proba(
        self,
        x_or_state: Any,
        params: Sequence[Any] | np.ndarray,
        *,
        device: QuantumDevice | str | None = None,
    ) -> float:
        """Return class-1 probability ``(1 - <Z_out>) / 2`` in ``[0, 1]``."""
        z = self.forward(x_or_state, params, device=device)
        return float(np.clip(0.5 * (1.0 - z), 0.0, 1.0))

    def predict(
        self,
        x_or_state: Any,
        params: Sequence[Any] | np.ndarray,
        *,
        device: QuantumDevice | str | None = None,
    ) -> int:
        """Return predicted binary class in ``{0, 1}``."""
        return 1 if self.predict_proba(x_or_state, params, device=device) >= 0.5 else 0

    def gradient(
        self,
        x_or_state: Any,
        params: Sequence[Any] | np.ndarray,
        *,
        method: str = "adjoint",
        device: QuantumDevice | str | None = None,
    ) -> np.ndarray:
        """Exact gradient ``d <Z_out> / d theta`` supporting ``adjoint``, ``parameter-shift``, and ``cut-packed-parameter-shift``."""
        theta = self._check_params(params)
        dm = str(method).strip().lower()
        if dm not in ("adjoint", "parameter-shift", "cut-packed-parameter-shift"):
            raise ValueError(
                f"method must be 'adjoint', 'parameter-shift', or 'cut-packed-parameter-shift', got {method!r}"
            )
        dev = self.device if device is None else resolve_native_device(device, self.n_qubits)

        if dm == "adjoint":
            if isinstance(dev, StatevectorDevice) and getattr(dev, "shots", None) is None:
                init_sv = self._extract_pure_init_state(x_or_state)
                if init_sv is not None:
                    _, g = self._fast_statevector_forward_and_grad(init_sv, theta)
                    return g
            # Full-tape adjoint path (e.g. angle-encoded classical features)
            full_tape = self.build_tape(x_or_state, theta, apply_dag_fuse=False)
            jac_full = adjoint_diff(full_tape, dev).reshape(-1)
            n_qcnn_gates = len(self._gate_to_param_idx)
            offset = jac_full.size - n_qcnn_gates
            grad = np.zeros(self.num_params, dtype=np.float64)
            for k, p_idx in enumerate(self._gate_to_param_idx):
                grad[p_idx] += jac_full[offset + k]
            return grad

        # Parameter-shift / cut-packed parameter-shift over QCNN gate parameters ONLY (exact chain rule for shared weights)
        full_tape = self.build_tape(x_or_state, theta, apply_dag_fuse=False)
        t_params = full_tape.trainable_params
        base_params = full_tape.get_parameters(as_float=True)
        n_qcnn_gates = len(self._gate_to_param_idx)
        offset = len(t_params) - n_qcnn_gates

        shifted_tapes: list[CircuitTape] = []
        plan: list[tuple[int, list[tuple[int, float]]]] = []
        eps = 1e-6

        for k, p_idx in enumerate(self._gate_to_param_idx):
            tape_col = offset + k
            op_idx, _ = t_params[tape_col]
            op = full_tape.operations[op_idx]
            rules = shift_rules_for_op(op, order=1)
            entries: list[tuple[int, float]] = []
            if rules is not None:
                for coeff, sh in rules:
                    p_new = list(base_params)
                    p_new[tape_col] = p_new[tape_col] + sh
                    entries.append((len(shifted_tapes), coeff))
                    shifted_tapes.append(full_tape.copy_with_params(p_new))
            else:
                p_plus = list(base_params)
                p_minus = list(base_params)
                p_plus[tape_col] += eps
                p_minus[tape_col] -= eps
                entries.append((len(shifted_tapes), 0.5 / eps))
                shifted_tapes.append(full_tape.copy_with_params(p_plus))
                entries.append((len(shifted_tapes), -0.5 / eps))
                shifted_tapes.append(full_tape.copy_with_params(p_minus))
            plan.append((p_idx, entries))

        if dm == "cut-packed-parameter-shift":
            max_cuts = int(getattr(dev, "max_cuts", 5))
            raw_res, _stats = execute_tapes_cut_packed(shifted_tapes, dev, max_cuts=max_cuts)
        else:
            raw_res = dev.batch_execute(shifted_tapes)

        vals = [float(_flatten_numeric_result(r)[0][0]) for r in raw_res]
        grad = np.zeros(self.num_params, dtype=np.float64)
        for p_idx, entries in plan:
            acc = 0.0
            for t_idx, coeff in entries:
                acc += coeff * vals[t_idx]
            grad[p_idx] += acc
        return grad

    def measure_and_reencode_ablation(
        self,
        state: Any,
        params: Sequence[Any] | np.ndarray,
    ) -> float:
        """Theorem 4 ablation: measure surviving wires in Z-basis and classically re-encode between QCNN stages.

        Destroys all inter-qubit entanglement and X/Y coherence across pooling boundaries,
        demonstrating why coherent quantum-to-quantum state passing outperforms measure-and-reencode.
        """
        theta = self._check_params(params)

        # Prepare initial n-qubit QuantumStateTensor
        if isinstance(state, (QuantumStateTensor, StatePrepSpec)):
            cur = coerce_state_tensor(state, num_qubits=self.n_qubits)
        else:
            arr = np.asarray(state)
            if arr.ndim == 1 and arr.size == (1 << self.n_qubits) and (np.iscomplexobj(arr) or arr.size > self.n_qubits):
                cur = QuantumStateTensor.from_statevector(arr, normalize=True)
            else:
                # Angle-encode features on |0...0>
                prep_tape = CircuitTape(num_wires=self.n_qubits, name="ablation_prep")
                with prep_tape:
                    queue_input_on_tape(state, tuple(range(self.n_qubits)))
                dev_sim = StatevectorDevice(wires=self.n_qubits, shots=None)
                sv, _ = dev_sim.statevector_and_tape(prep_tape)
                cur = QuantumStateTensor.from_statevector(sv, normalize=False)

        z_mat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        layer_idx = 0
        for conv, pool, _in_w, _out_w in self.stages:
            p_conv = theta[self.circuit.param_slices[layer_idx]]
            p_pool = theta[self.circuit.param_slices[layer_idx + 1]]
            layer_idx += 2

            cur = conv.apply_to_state(cur, p_conv)
            cur = pool.apply_to_state(cur, p_pool)

            # Inter-layer measurement collapse + classical product re-encoding when >1 wires remain
            k = cur.num_qubits
            if k > 1:
                reencoded_sv = np.array([1.0 + 0.0j], dtype=np.complex128)
                for q in range(k):
                    rho_q = cur.partial_trace([q]).density_matrix()
                    z_exp = float(np.clip(np.real(np.trace(z_mat @ rho_q)), -1.0, 1.0))
                    angle = math.acos(z_exp)
                    q_sv = np.array([math.cos(0.5 * angle), math.sin(0.5 * angle)], dtype=np.complex128)
                    reencoded_sv = np.kron(reencoded_sv, q_sv)
                cur = QuantumStateTensor.from_statevector(reencoded_sv, normalize=True)

        p_ro = theta[self.circuit.param_slices[layer_idx]]
        cur = self.readout_layer.apply_to_state(cur, p_ro)
        rho_final = cur.density_matrix()
        return float(np.clip(np.real(np.trace(z_mat @ rho_final)), -1.0, 1.0))

    def specs(
        self,
        input_state_or_features: Any = None,
        params: Sequence[Any] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        return self.circuit.specs(input_state_or_features, params)

    def draw(
        self,
        input_state_or_features: Any = None,
        params: Sequence[Any] | np.ndarray | None = None,
        *,
        show_params: bool = True,
        decimals: int = 2,
    ) -> str:
        return self.circuit.draw(input_state_or_features, params, show_params=show_params, decimals=decimals)


__all__ = [
    "NativeQCNN",
    "QuantumConvLayer",
    "QuantumPoolLayer",
]
