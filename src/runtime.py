# Artifact scope: this is the representative execution path shared by all
# reported workloads. Model- and length-specific choices enter through FrozenPlan.
"""CUDA execution core for checkpoint-backed optional materialization.

This module contains the mechanisms that carry the paper's idea into an actual
PyTorch execution path:

* GPU-tier objects remain compressed in HBM.
* CPU-tier objects are encoded once and copied to pinned host memory.
* A bounded restore bank prefetches admitted CPU objects asynchronously.
* Replay consumes a CPU object only after a non-blocking readiness query.
* A late or absent object immediately follows the checkpoint recompute path.

The code is intentionally reader-facing. Campaign scheduling, data preparation,
logging, plotting, and deprecated dynamic-window controllers are not included.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

from .codec import decode, encode
from .planner import FrozenPlan


@dataclass
class RuntimeStats:
    gpu_materializations: int = 0
    cpu_materializations: int = 0
    prefetches_issued: int = 0
    gpu_hits: int = 0
    cpu_hits: int = 0
    fallback_recomputes: int = 0
    bank_rejections: int = 0
    explicit_restore_waits: int = 0
    d2h_bytes: int = 0
    h2d_bytes: int = 0


@dataclass
class GpuPayload:
    encoded: torch.Tensor
    scale: torch.Tensor
    original_dtype: torch.dtype
    encode_done: torch.cuda.Event


@dataclass
class CpuPayload:
    host_encoded: torch.Tensor
    host_scale: torch.Tensor
    original_dtype: torch.dtype
    device: torch.device
    d2h_done: torch.cuda.Event
    restored_encoded: torch.Tensor | None = None
    restored_scale: torch.Tensor | None = None
    h2d_done: torch.cuda.Event | None = None


@dataclass
class KeptPayload:
    value: Any


Payload = GpuPayload | CpuPayload | KeptPayload


@dataclass
class MaterializedTree:
    group: int
    tier: str
    payload_tree: Any
    restore_slot: "RestoreSlot | None" = None
    prefetch_issued: bool = False
    consumed: bool = False


@dataclass
class RestoreSlot:
    signatures: tuple[tuple[tuple[int, ...], torch.dtype], ...] = ()
    encoded_buffers: list[torch.Tensor] = field(default_factory=list)
    scale_buffers: list[torch.Tensor] = field(default_factory=list)
    allocated_bytes: int = 0
    owner_group: int | None = None
    release_event: torch.cuda.Event | None = None


def _is_payload(value: Any) -> bool:
    return isinstance(value, (GpuPayload, CpuPayload, KeptPayload))


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


class RestoreBank:
    """A bounded set of reusable HBM buffers for CPU-tier restoration."""

    def __init__(self, *, slot_count: int, byte_budget: int) -> None:
        if slot_count <= 0 or byte_budget <= 0:
            raise ValueError("restore bank limits must be positive")
        self.slot_count = slot_count
        self.byte_budget = byte_budget
        self.slots: list[RestoreSlot] = []
        self.allocated_bytes = 0

    def acquire(
        self,
        payloads: list[CpuPayload],
        *,
        group: int,
        stream: torch.cuda.Stream,
    ) -> RestoreSlot | None:
        signatures = tuple(
            (tuple(payload.host_encoded.shape), payload.host_encoded.dtype)
            for payload in payloads
        )
        slot = next(
            (
                item
                for item in self.slots
                if item.owner_group is None
                and (not item.signatures or item.signatures == signatures)
            ),
            None,
        )
        required = sum(
            _tensor_bytes(payload.host_encoded) + _tensor_bytes(payload.host_scale)
            for payload in payloads
        )
        if slot is None:
            if len(self.slots) >= self.slot_count:
                return None
            if self.allocated_bytes + required > self.byte_budget:
                return None
            slot = RestoreSlot()
            self.slots.append(slot)

        if slot.release_event is not None:
            stream.wait_event(slot.release_event)
            slot.release_event = None
        if not slot.encoded_buffers:
            with torch.cuda.stream(stream):
                slot.encoded_buffers = [
                    torch.empty(
                        payload.host_encoded.shape,
                        dtype=payload.host_encoded.dtype,
                        device=payload.device,
                    )
                    for payload in payloads
                ]
                slot.scale_buffers = [
                    torch.empty(
                        payload.host_scale.shape,
                        dtype=payload.host_scale.dtype,
                        device=payload.device,
                    )
                    for payload in payloads
                ]
            slot.signatures = signatures
            slot.allocated_bytes = required
            self.allocated_bytes += required
        slot.owner_group = group
        return slot

    @staticmethod
    def release(
        slot: RestoreSlot,
        *,
        stream: torch.cuda.Stream,
    ) -> None:
        released = torch.cuda.Event()
        released.record(stream)
        slot.release_event = released
        slot.owner_group = None


class ReMatBankRuntime:
    """Execute a frozen GPU/CPU/checkpoint plan without CPU restore waiting."""

    def __init__(
        self,
        plan: FrozenPlan,
        *,
        restore_slots: int = 2,
        bank_budget_bytes: int = 512 * 1024**2,
        prefetch_layer_gap: int = 8,
        minimum_tensor_bytes: int = 8 * 1024**2,
        prefer_triton: bool = True,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("ReMatBankRuntime requires CUDA")
        if prefetch_layer_gap <= 0:
            raise ValueError("prefetch_layer_gap must be positive")
        self.plan = plan
        self.prefetch_layer_gap = prefetch_layer_gap
        self.minimum_tensor_bytes = minimum_tensor_bytes
        self.prefer_triton = prefer_triton
        self.d2h_stream = torch.cuda.Stream()
        self.h2d_stream = torch.cuda.Stream(priority=-1)
        self.bank = RestoreBank(
            slot_count=restore_slots,
            byte_budget=bank_budget_bytes,
        )
        self.records: dict[int, MaterializedTree] = {}
        self.prefetch_issued: set[int] = set()
        self.retired: list[MaterializedTree] = []
        self.stats = RuntimeStats()

    def begin_step(self) -> None:
        self._reap_retired()
        if self.records:
            raise RuntimeError("the previous step left unresolved materializations")
        self.prefetch_issued.clear()

    def _materialize_tensor(self, group: int, value: Any) -> Payload | Any:
        if not isinstance(value, torch.Tensor):
            return value
        if not value.is_cuda or not torch.is_floating_point(value):
            return KeptPayload(value.detach())
        if _tensor_bytes(value) < self.minimum_tensor_bytes:
            return KeptPayload(value.detach())

        source = value.detach().contiguous()
        current = torch.cuda.current_stream(source.device)
        encoded, scale = encode(source, prefer_triton=self.prefer_triton)
        encode_done = torch.cuda.Event()
        encode_done.record(current)

        if group in self.plan.gpu_groups:
            self.stats.gpu_materializations += 1
            return GpuPayload(encoded, scale, value.dtype, encode_done)

        if group not in self.plan.cpu_groups:
            raise RuntimeError("checkpoint-only groups must not materialize payloads")
        host_encoded = torch.empty_like(encoded, device="cpu", pin_memory=True)
        host_scale = torch.empty_like(scale, device="cpu", pin_memory=True)
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(encode_done)
            host_encoded.copy_(encoded, non_blocking=True)
            host_scale.copy_(scale, non_blocking=True)
            d2h_done = torch.cuda.Event()
            d2h_done.record(self.d2h_stream)
        encoded.record_stream(self.d2h_stream)
        scale.record_stream(self.d2h_stream)
        self.stats.cpu_materializations += 1
        self.stats.d2h_bytes += _tensor_bytes(host_encoded) + _tensor_bytes(host_scale)
        return CpuPayload(
            host_encoded=host_encoded,
            host_scale=host_scale,
            original_dtype=value.dtype,
            device=value.device,
            d2h_done=d2h_done,
        )

    def materialize_tree(self, group: int, output: Any) -> MaterializedTree | None:
        """Encode one admitted operator output during the original forward pass."""

        tier = self.plan.tier(group)
        if tier == "checkpoint":
            return None
        if group in self.records:
            raise RuntimeError("the reader-facing runtime supports one candidate per group")
        payload_tree = tree_map(lambda value: self._materialize_tensor(group, value), output)
        record = MaterializedTree(group=group, tier=tier, payload_tree=payload_tree)
        self.records[group] = record
        return record

    @staticmethod
    def _cpu_payloads(record: MaterializedTree) -> list[CpuPayload]:
        return [
            value
            for value in tree_leaves(record.payload_tree, is_leaf=_is_payload)
            if isinstance(value, CpuPayload)
        ]

    def _prefetch(self, record: MaterializedTree) -> bool:
        payloads = self._cpu_payloads(record)
        if not payloads:
            return False
        slot = self.bank.acquire(
            payloads,
            group=record.group,
            stream=self.h2d_stream,
        )
        if slot is None:
            self.stats.bank_rejections += 1
            return False

        with torch.cuda.stream(self.h2d_stream):
            for payload, encoded_buffer, scale_buffer in zip(
                payloads, slot.encoded_buffers, slot.scale_buffers
            ):
                self.h2d_stream.wait_event(payload.d2h_done)
                encoded_buffer.copy_(payload.host_encoded, non_blocking=True)
                scale_buffer.copy_(payload.host_scale, non_blocking=True)
                payload.restored_encoded = encoded_buffer
                payload.restored_scale = scale_buffer
            h2d_done = torch.cuda.Event()
            h2d_done.record(self.h2d_stream)

        for payload in payloads:
            payload.h2d_done = h2d_done
            self.stats.h2d_bytes += (
                _tensor_bytes(payload.host_encoded) + _tensor_bytes(payload.host_scale)
            )
        record.restore_slot = slot
        record.prefetch_issued = True
        self.stats.prefetches_issued += 1
        return True

    def on_backward_boundary(self, boundary_group: int) -> int | None:
        """Prefetch one nearest eligible CPU object at a backward boundary."""

        self._reap_retired()
        latest_eligible = boundary_group - self.prefetch_layer_gap
        candidates = [
            group
            for group in self.plan.cpu_groups
            if group <= latest_eligible
            and group in self.records
            and group not in self.prefetch_issued
        ]
        if not candidates:
            return None
        group = max(candidates)
        if not self._prefetch(self.records[group]):
            return None
        self.prefetch_issued.add(group)
        return group

    @staticmethod
    def _record_ready(record: MaterializedTree) -> bool:
        for value in tree_leaves(record.payload_tree, is_leaf=_is_payload):
            if isinstance(value, CpuPayload):
                if value.h2d_done is None or not value.h2d_done.query():
                    return False
        return True

    @staticmethod
    def _decode_tree(record: MaterializedTree) -> Any:
        current = torch.cuda.current_stream()

        def restore(value: Any) -> Any:
            if isinstance(value, KeptPayload):
                return value.value
            if isinstance(value, GpuPayload):
                current.wait_event(value.encode_done)
                return decode(value.encoded, value.scale, value.original_dtype)
            if isinstance(value, CpuPayload):
                if value.h2d_done is None:
                    raise RuntimeError("CPU payload was not prefetched")
                current.wait_event(value.h2d_done)
                assert value.restored_encoded is not None
                assert value.restored_scale is not None
                return decode(
                    value.restored_encoded,
                    value.restored_scale,
                    value.original_dtype,
                )
            return value

        return tree_map(restore, record.payload_tree, is_leaf=_is_payload)

    def _release(self, record: MaterializedTree, *, consumed: bool) -> None:
        if record.restore_slot is not None:
            stream = torch.cuda.current_stream() if consumed else self.h2d_stream
            self.bank.release(record.restore_slot, stream=stream)
            record.restore_slot = None
        record.consumed = consumed
        self.records.pop(record.group, None)

        pending = False
        for value in tree_leaves(record.payload_tree, is_leaf=_is_payload):
            if isinstance(value, CpuPayload):
                event = value.h2d_done or value.d2h_done
                pending = pending or not event.query()
        if pending:
            self.retired.append(record)

    def _reap_retired(self) -> None:
        live: list[MaterializedTree] = []
        for record in self.retired:
            events = []
            for value in tree_leaves(record.payload_tree, is_leaf=_is_payload):
                if isinstance(value, CpuPayload):
                    events.append(value.h2d_done or value.d2h_done)
            if events and not all(event.query() for event in events):
                live.append(record)
        self.retired = live

    def resolve_or_recompute(
        self,
        record: MaterializedTree | None,
        recompute: Callable[[], Any],
    ) -> Any:
        """Use a ready object; otherwise recompute without an explicit CPU wait."""

        if record is None:
            self.stats.fallback_recomputes += 1
            return recompute()
        if record.tier == "gpu" or self._record_ready(record):
            restored = self._decode_tree(record)
            if record.tier == "gpu":
                self.stats.gpu_hits += 1
            else:
                self.stats.cpu_hits += 1
            self._release(record, consumed=True)
            return restored

        self.stats.fallback_recomputes += 1
        self._release(record, consumed=False)
        return recompute()

    def contexts(
        self,
        group: int,
        candidate_ops: Iterable[Any],
    ) -> tuple[TorchDispatchMode, TorchDispatchMode]:
        """Return forward-cache and checkpoint-replay contexts for one group."""

        import torch.utils.checkpoint as checkpoint_impl

        runtime = self
        ops = set(candidate_ops)
        storage: dict[Any, list[MaterializedTree | None]] = defaultdict(list)

        class CacheMode(TorchDispatchMode):
            def __torch_dispatch__(self, func: Any, types: Any, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                if func in checkpoint_impl.SAC_IGNORED_OPS:
                    return func(*args, **kwargs)
                output = func(*args, **kwargs)
                if func in ops:
                    storage[func].append(runtime.materialize_tree(group, output))
                return output

        class ReplayMode(TorchDispatchMode):
            boundary_observed = False

            def __torch_dispatch__(self, func: Any, types: Any, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                if not self.boundary_observed:
                    runtime.on_backward_boundary(group)
                    self.boundary_observed = True
                if func in checkpoint_impl.SAC_IGNORED_OPS or func not in ops:
                    return func(*args, **kwargs)
                record = storage[func].pop(0) if storage[func] else None
                return runtime.resolve_or_recompute(
                    record,
                    lambda: func(*args, **kwargs),
                )

        return CacheMode(), ReplayMode()
