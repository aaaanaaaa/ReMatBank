# Artifact scope: this planner is shared by all reported sequence lengths and
# both model families. Workloads differ only in their measured profile inputs.
"""Profile-guided tier planning for ReMatBank.

The planner performs two decisions without an empirical throughput grid search:

1. It places the largest memory-feasible shortest-deadline suffix in GPU HBM.
2. It admits a remaining CPU candidate only when its conservative expected
   deadline value is positive.

Every candidate not selected by either decision remains on checkpoint replay.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


GIB = 1024**3


@dataclass(frozen=True)
class MemoryProfile:
    """Allocated-memory terms measured by matched physical profile runs."""

    logical_cap_gib: float
    safety_gib: float
    shadow_peak_allocated_gib: float
    codec_workspace_gib: float
    compressed_bytes_per_object: int
    bank_peak_owned_bytes: int


@dataclass(frozen=True)
class CostProfile:
    """Per-object critical-path-equivalent costs measured by the profiler."""

    encode_issue_ms: float
    d2h_issue_ms: float
    h2d_on_hit_ms: float
    decode_on_hit_ms: float
    recompute_benefit_ms: float

    @property
    def unconditional_issue_ms(self) -> float:
        return self.encode_issue_ms + self.d2h_issue_ms

    @property
    def conditional_hit_value_ms(self) -> float:
        return (
            self.recompute_benefit_ms
            - self.h2d_on_hit_ms
            - self.decode_on_hit_ms
        )


@dataclass(frozen=True)
class CandidateProfile:
    group: int
    conservative_restore_probability: float


@dataclass(frozen=True)
class MemoryFrontierPoint:
    gpu_count: int
    cpu_candidate_count: int
    predicted_peak_allocated_gib: float
    predicted_feasibility_gib: float
    feasible: bool


@dataclass(frozen=True)
class AdmissionDecision:
    group: int
    conservative_restore_probability: float
    expected_net_ms: float
    eligible: bool


@dataclass(frozen=True)
class FrozenPlan:
    depth: int
    gpu_groups: tuple[int, ...]
    cpu_groups: tuple[int, ...]
    checkpoint_groups: tuple[int, ...]
    encoded_plan: str
    memory_frontier: tuple[MemoryFrontierPoint, ...]
    cpu_admission: tuple[AdmissionDecision, ...]

    def tier(self, group: int) -> str:
        if group in self.gpu_groups:
            return "gpu"
        if group in self.cpu_groups:
            return "cpu"
        return "checkpoint"

    def as_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["memory_frontier"] = [asdict(row) for row in self.memory_frontier]
        value["cpu_admission"] = [asdict(row) for row in self.cpu_admission]
        return value


def _ordered_groups(groups: Iterable[int]) -> tuple[int, ...]:
    ordered = tuple(sorted({int(group) for group in groups}))
    if not ordered:
        raise ValueError("at least one candidate group is required")
    return ordered


def memory_frontier(
    candidate_groups: Iterable[int], profile: MemoryProfile
) -> tuple[MemoryFrontierPoint, ...]:
    """Enumerate the O(N) GPU-suffix feasibility frontier.

    Peak allocated memory contains the checkpoint shadow, codec workspace,
    compressed GPU objects, and the bounded GPU restore bank used by CPU-tier
    objects. The explicit safety term is applied before declaring a point
    feasible.
    """

    groups = _ordered_groups(candidate_groups)
    if profile.logical_cap_gib <= 0:
        raise ValueError("logical memory cap must be positive")
    if profile.safety_gib < 0:
        raise ValueError("safety margin must be non-negative")
    if profile.compressed_bytes_per_object <= 0:
        raise ValueError("compressed object size must be positive")

    rows: list[MemoryFrontierPoint] = []
    for gpu_count in range(len(groups) + 1):
        cpu_count = len(groups) - gpu_count
        gpu_bytes = gpu_count * profile.compressed_bytes_per_object
        restore_bytes = min(
            profile.bank_peak_owned_bytes,
            cpu_count * profile.compressed_bytes_per_object,
        )
        peak = (
            profile.shadow_peak_allocated_gib
            + profile.codec_workspace_gib
            + (gpu_bytes + restore_bytes) / GIB
        )
        certified = peak + profile.safety_gib
        rows.append(
            MemoryFrontierPoint(
                gpu_count=gpu_count,
                cpu_candidate_count=cpu_count,
                predicted_peak_allocated_gib=peak,
                predicted_feasibility_gib=certified,
                feasible=certified <= profile.logical_cap_gib + 1e-9,
            )
        )
    return tuple(rows)


def largest_feasible_gpu_suffix(
    candidate_groups: Iterable[int], profile: MemoryProfile
) -> tuple[tuple[int, ...], tuple[MemoryFrontierPoint, ...]]:
    """Choose the largest feasible suffix, whose objects have nearest deadlines."""

    groups = _ordered_groups(candidate_groups)
    frontier = memory_frontier(groups, profile)
    feasible = [row for row in frontier if row.feasible]
    if not feasible:
        raise ValueError("no tier split is feasible under the supplied cap")
    selected_count = max(row.gpu_count for row in feasible)
    suffix = groups[-selected_count:] if selected_count else ()
    return suffix, frontier


def positive_value_cpu_admission(
    candidates: Iterable[CandidateProfile],
    costs: CostProfile,
    *,
    minimum_restore_probability: float,
    minimum_expected_net_ms: float = 0.0,
    maximum: int | None = None,
) -> tuple[tuple[int, ...], tuple[AdmissionDecision, ...]]:
    """Admit candidates whose conservative deadline value exceeds issue cost."""

    if not 0.0 <= minimum_restore_probability <= 1.0:
        raise ValueError("minimum restore probability must be in [0, 1]")
    if maximum is not None and maximum < 0:
        raise ValueError("maximum must be non-negative")

    decisions: list[AdmissionDecision] = []
    for candidate in candidates:
        probability = float(candidate.conservative_restore_probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("restore probabilities must be in [0, 1]")
        expected = (
            probability * costs.conditional_hit_value_ms
            - costs.unconditional_issue_ms
        )
        decisions.append(
            AdmissionDecision(
                group=int(candidate.group),
                conservative_restore_probability=probability,
                expected_net_ms=expected,
                eligible=(
                    probability >= minimum_restore_probability
                    and expected > minimum_expected_net_ms
                ),
            )
        )

    ranked = sorted(
        (row for row in decisions if row.eligible),
        key=lambda row: (
            -row.expected_net_ms,
            -row.conservative_restore_probability,
            row.group,
        ),
    )
    if maximum is not None:
        ranked = ranked[:maximum]
    return tuple(sorted(row.group for row in ranked)), tuple(decisions)


def derive_frozen_plan(
    *,
    depth: int,
    candidate_groups: Iterable[int],
    memory: MemoryProfile,
    costs: CostProfile,
    deadline_profiles: Iterable[CandidateProfile],
    minimum_restore_probability: float,
) -> FrozenPlan:
    """Convert physical profiles and a hard memory cap into a frozen plan."""

    candidates = _ordered_groups(candidate_groups)
    if min(candidates) < 0 or max(candidates) >= depth:
        raise ValueError("candidate group lies outside model depth")

    gpu_groups, frontier = largest_feasible_gpu_suffix(candidates, memory)
    gpu_set = set(gpu_groups)
    profiles = {
        int(row.group): row
        for row in deadline_profiles
        if int(row.group) in candidates and int(row.group) not in gpu_set
    }
    cpu_pool = [
        profiles.get(group, CandidateProfile(group, 0.0))
        for group in candidates
        if group not in gpu_set
    ]
    cpu_groups, admission = positive_value_cpu_admission(
        cpu_pool,
        costs,
        minimum_restore_probability=minimum_restore_probability,
        maximum=len(candidates) - len(gpu_groups),
    )
    cpu_set = set(cpu_groups)
    checkpoint_groups = tuple(
        group for group in candidates if group not in gpu_set and group not in cpu_set
    )

    encoded = ["C"] * depth
    for group in (*gpu_groups, *cpu_groups):
        encoded[group] = "D"
    return FrozenPlan(
        depth=depth,
        gpu_groups=gpu_groups,
        cpu_groups=cpu_groups,
        checkpoint_groups=checkpoint_groups,
        encoded_plan="".join(encoded),
        memory_frontier=frontier,
        cpu_admission=admission,
    )
