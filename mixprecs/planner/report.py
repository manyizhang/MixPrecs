"""Report helpers for Stage 1 planner outputs."""

from __future__ import annotations

from mixprecs.planner.ir import PrecisionPlan


def summarize_plan(plan: PrecisionPlan) -> dict:
    quantized_groups = [group for group in plan.groups if not group.metadata.get("fixed")]
    total_params = sum(group.num_params or 0 for group in quantized_groups)
    weighted_bits = sum((group.num_params or 0) * (group.effective_bpw or 0.0) for group in quantized_groups)
    full_total_params = sum(group.num_params or 0 for group in plan.groups)
    full_weighted_bits = sum((group.num_params or 0) * (group.effective_bpw or 0.0) for group in plan.groups)
    avg_bpw = weighted_bits / total_params if total_params else None
    avg_bpw_including_fixed = full_weighted_bits / full_total_params if full_total_params else None
    return {
        "num_groups": len(plan.groups),
        "num_modules": sum(len(group.modules) for group in plan.groups),
        "total_params": total_params,
        "full_model_total_params": full_total_params,
        "avg_bpw": avg_bpw,
        "avg_bpw_including_fixed": avg_bpw_including_fixed,
        "support_levels": sorted({group.support_level for group in plan.groups}),
    }
