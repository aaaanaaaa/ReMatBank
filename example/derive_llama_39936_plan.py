# Representative-workload note: the 32,768- and 41,984-token Llama runs and
# the 45,056-token Qwen run use the same planner. Only profile values change.
"""Derive the frozen Llama-3.1-8B 39,936-token ReMatBank plan."""

from __future__ import annotations

import json

from src.planner import (
    CandidateProfile,
    CostProfile,
    MemoryProfile,
    derive_frozen_plan,
)


def main() -> int:
    memory = MemoryProfile(
        logical_cap_gib=38.705,
        safety_gib=0.25,
        shadow_peak_allocated_gib=35.14823293685913,
        codec_workspace_gib=0.28564453125,
        compressed_bytes_per_object=163_577_856,
        bank_peak_owned_bytes=int(0.3046875 * 1024**3),
    )
    costs = CostProfile(
        encode_issue_ms=5.8491110127553885,
        d2h_issue_ms=3.952365193222508,
        h2d_on_hit_ms=27.03035604953766,
        decode_on_hit_ms=1.643605363589746,
        recompute_benefit_ms=80.0,
    )
    measured_probabilities = {
        3: 0.25,
        4: 1.0,
        5: 7.0 / 12.0,
        11: 0.25,
        12: 1.0,
    }
    candidates = [
        CandidateProfile(
            group=group,
            conservative_restore_probability=measured_probabilities.get(group, 0.0),
        )
        for group in range(30)
    ]
    plan = derive_frozen_plan(
        depth=32,
        candidate_groups=range(30),
        memory=memory,
        costs=costs,
        deadline_profiles=candidates,
        minimum_restore_probability=0.25,
    )

    assert plan.gpu_groups == tuple(range(13, 30))
    assert plan.cpu_groups == (3, 4, 5, 11, 12)
    assert plan.encoded_plan == "CCCDDDCCCCCDDDDDDDDDDDDDDDDDDDCC"
    print(json.dumps(plan.as_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
