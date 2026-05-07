"""Simple Stage 1 search utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mixprecs.planner.ir import PrecisionOption, PrecisionPlan, PrecisionPlanGroup


@dataclass(frozen=True)
class CandidateCost:
    group: str
    option: str
    error: float
    effective_bpw: float
    kernel_cost: float = 0.0
    switch_cost: float = 0.0
    research_only_cost: float = 0.0

    def score(
        self,
        lambda_bpw: float,
        lambda_kernel: float = 0.05,
        lambda_switch: float = 0.05,
        lambda_research_only: float = 0.2,
    ) -> float:
        return (
            self.error
            + lambda_bpw * self.effective_bpw
            + lambda_kernel * self.kernel_cost
            + lambda_switch * self.switch_cost
            + lambda_research_only * self.research_only_cost
        )


def choose_by_lagrangian(
    candidates_by_group: dict[str, list[CandidateCost]],
    lambda_bpw: float,
) -> dict[str, CandidateCost]:
    selected = {}
    for group, candidates in candidates_by_group.items():
        if not candidates:
            raise ValueError(f"No candidates for group {group}")
        selected[group] = min(candidates, key=lambda item: item.score(lambda_bpw=lambda_bpw))
    return selected


def search_plan_from_cost_table(
    cost_table: dict[str, Any],
    precision_options: list[PrecisionOption],
    target_bpw: float,
    error_field: str = "group_output_error",
) -> PrecisionPlan:
    """Build a precision plan under a target average weight bit budget.

    The search starts from the lowest-bpw candidate for every searchable group
    and greedily spends remaining bit budget on upgrades with the best
    error-reduction-per-bit ratio. If ``error_field`` is missing, a deterministic
    heuristic proxy is used and recorded in plan metadata.
    """

    option_by_name = {option.name: option for option in precision_options}
    rows = cost_table["rows"]
    fixed_rows = [row for row in rows if row["fixed"]]
    searchable_by_group = _rows_by_group(row for row in rows if not row["fixed"] and row["supported"])

    selected: dict[str, dict[str, Any]] = {}
    groups_with_real_error = 0
    groups_with_fallback_error = 0
    for group, candidates in searchable_by_group.items():
        has_real_error = any(row.get(error_field) is not None for row in candidates)
        if has_real_error:
            groups_with_real_error += 1
        else:
            groups_with_fallback_error += 1
        ranked = sorted(
            candidates,
            key=lambda row: (
                row["effective_bpw"],
                _row_error(row, error_field),
                _tie_break_rank(row["option"], error_field),
            ),
        )
        selected[group] = ranked[0]

    fixed_selected = {row["group"]: row for row in fixed_rows}
    budget_rows = list(selected.values())
    budget_bits = _target_total_bits(budget_rows, target_bpw)
    current_bits = _total_bits(budget_rows)

    while True:
        best_upgrade = None
        best_ratio = -1.0
        for group, current in selected.items():
            current_error = _row_error(current, error_field)
            current_bits_for_group = _row_bits(current)
            for candidate in searchable_by_group[group]:
                candidate_bits = _row_bits(candidate)
                extra_bits = candidate_bits - current_bits_for_group
                if extra_bits <= 0:
                    continue
                if current_bits + extra_bits > budget_bits:
                    continue
                error_reduction = current_error - _row_error(candidate, error_field)
                if error_reduction <= 0:
                    continue
                ratio = error_reduction / extra_bits
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_upgrade = (group, candidate, extra_bits)

        if best_upgrade is None:
            break
        group, candidate, extra_bits = best_upgrade
        selected[group] = candidate
        current_bits += extra_bits

    final_rows = list(selected.values()) + list(fixed_selected.values())
    plan_groups = [_row_to_plan_group(row, option_by_name) for row in sorted(final_rows, key=_row_sort_key)]
    summary = _summarize_rows(final_rows)
    summary["target_bpw"] = target_bpw
    summary["error_source"] = _error_source_label(error_field, groups_with_real_error, groups_with_fallback_error)
    summary["num_groups_with_real_error"] = groups_with_real_error
    summary["num_groups_with_heuristic_fallback"] = groups_with_fallback_error
    summary["search_method"] = "greedy_bit_upgrade"
    return PrecisionPlan(
        model=cost_table.get("summary", {}).get("model_dir"),
        groups=plan_groups,
        target={"avg_bpw": target_bpw},
        summary=summary,
        metadata={"source": "cost_table", "error_field": error_field},
    )


def _rows_by_group(rows: Any) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(row["group"], []).append(row)
    return result


def _row_to_plan_group(row: dict[str, Any], option_by_name: dict[str, PrecisionOption]) -> PrecisionPlanGroup:
    option = option_by_name[row["option"]]
    return PrecisionPlanGroup(
        name=row["group"],
        modules=list(row["modules"]),
        precision=row["precision"],
        option=option,
        num_params=row.get("num_params"),
        effective_bpw=row.get("effective_bpw"),
        weight_memory_mb=row.get("weight_memory_mb"),
        group_output_error=row.get("group_output_error"),
        support_level=row.get("support_level", "unknown"),
        metadata={
            "kind": row.get("kind"),
            "layer": row.get("layer"),
            "fixed": row.get("fixed", False),
        },
    )


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    quantized_rows = [row for row in rows if not row.get("fixed")]
    total_params = sum(row.get("num_params") or 0 for row in quantized_rows)
    total_bits = _total_bits(quantized_rows)
    full_params = sum(row.get("num_params") or 0 for row in rows)
    full_bits = _total_bits(rows)
    total_memory = sum(row.get("weight_memory_mb") or 0.0 for row in rows)
    by_option: dict[str, int] = {}
    for row in rows:
        by_option[row["option"]] = by_option.get(row["option"], 0) + 1
    return {
        "num_groups": len(rows),
        "quantized_total_params": total_params,
        "full_model_total_params": full_params,
        "avg_bpw": total_bits / total_params if total_params else 0.0,
        "avg_bpw_including_fixed": full_bits / full_params if full_params else 0.0,
        "weight_memory_mb": total_memory,
        "options": by_option,
    }


def _target_total_bits(rows: list[dict[str, Any]], target_bpw: float) -> float:
    total_params = sum(row.get("num_params") or 0 for row in rows)
    return total_params * target_bpw


def _total_bits(rows: list[dict[str, Any]]) -> float:
    return sum(_row_bits(row) for row in rows)


def _row_bits(row: dict[str, Any]) -> float:
    return (row.get("num_params") or 0) * row["effective_bpw"]


def _row_error(row: dict[str, Any], error_field: str) -> float:
    value = row.get(error_field)
    if value is not None:
        return float(value)
    return _heuristic_error(row)


def _error_source_label(error_field: str, real_count: int, fallback_count: int) -> str:
    if real_count == 0:
        return "heuristic_proxy"
    if fallback_count == 0:
        return error_field
    return f"{error_field}_partial_with_heuristic_fallback"


def _heuristic_error(row: dict[str, Any]) -> float:
    option_loss = {
        "W16A16": 0.0,
        "W8A8_INT": 0.04,
        "W4A8_INT": 0.18,
        "W4A4_INT": 0.32,
    }.get(row["option"], 0.25)
    kind_multiplier = {
        "qkv": 1.25,
        "o": 1.15,
        "down": 1.10,
        "gate_up": 1.0,
        "embed_tokens": 1.4,
        "lm_head": 1.4,
    }.get(row.get("kind"), 1.0)
    layer = row.get("layer")
    edge_multiplier = 1.0
    if layer is not None and (layer < 2 or layer >= 34):
        edge_multiplier = 1.10
    return option_loss * kind_multiplier * edge_multiplier


def _option_rank(option: str) -> int:
    return {
        "W4A4_INT": 0,
        "W4A8_INT": 1,
        "W8A8_INT": 2,
        "W16A16": 3,
    }.get(option, 99)


def _tie_break_rank(option: str, error_field: str) -> int:
    if error_field == "weight_reconstruction_error":
        return {
            "W4A8_INT": 0,
            "W4A4_INT": 1,
            "W8A8_INT": 2,
            "W16A16": 3,
        }.get(option, 99)
    return _option_rank(option)


def _row_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    layer = row.get("layer")
    return (-1 if layer is None else layer, row["group"])
