"""Position-based control plans for proxy ablation."""

from __future__ import annotations

from typing import Any

from mixprecs.planner.ir import PrecisionOption, PrecisionPlan, PrecisionPlanGroup


KIND_ORDER = {
    "qkv": 0,
    "o": 1,
    "gate_up": 2,
    "down": 3,
}


def build_positional_control_plan(
    cost_table: dict[str, Any],
    precision_options: list[PrecisionOption],
    target_bpw: float,
    strategy: str,
    base_option: str = "W4A8_INT",
    rollback_option: str = "W8A8_INT",
) -> PrecisionPlan:
    """Build a proxy-free control plan by upgrading front/back groups.

    The plan starts from a uniform ``base_option`` over all searchable groups,
    then upgrades groups to ``rollback_option`` in layer-position order until
    no more upgrades fit under ``target_bpw``. This creates a location-only
    baseline with approximately the same average bit budget as a proxy plan.
    """

    if strategy not in {"front", "back"}:
        raise ValueError("strategy must be either 'front' or 'back'")

    option_by_name = {option.name: option for option in precision_options}
    if base_option not in option_by_name:
        raise KeyError(f"base option not found: {base_option}")
    if rollback_option not in option_by_name:
        raise KeyError(f"rollback option not found: {rollback_option}")

    rows = cost_table["rows"]
    by_group = _rows_by_group(row for row in rows if not row.get("fixed"))
    fixed_rows = [row for row in rows if row.get("fixed")]

    selected: dict[str, dict[str, Any]] = {}
    rollback_candidates: dict[str, dict[str, Any]] = {}
    for group, group_rows in by_group.items():
        base_row = _find_supported_row(group_rows, base_option)
        rollback_row = _find_supported_row(group_rows, rollback_option)
        selected[group] = base_row
        rollback_candidates[group] = rollback_row

    budget_rows = list(selected.values())
    budget_bits = _target_total_bits(budget_rows, target_bpw)
    current_bits = _total_bits(budget_rows)
    rolled_back_groups: list[str] = []
    skipped_too_large: list[str] = []

    for group in sorted(selected, key=lambda name: _position_key(selected[name], strategy)):
        current = selected[group]
        candidate = rollback_candidates[group]
        extra_bits = _row_bits(candidate) - _row_bits(current)
        if extra_bits <= 0:
            continue
        if current_bits + extra_bits > budget_bits:
            skipped_too_large.append(group)
            continue
        selected[group] = candidate
        current_bits += extra_bits
        rolled_back_groups.append(group)

    final_rows = list(selected.values()) + fixed_rows
    plan_groups = [_row_to_plan_group(row, option_by_name) for row in sorted(final_rows, key=_row_sort_key)]
    summary = _summarize_rows(final_rows)
    summary.update(
        {
            "base_option": base_option,
            "error_source": "position_control_no_proxy",
            "num_rolled_back_groups": len(rolled_back_groups),
            "num_skipped_too_large_groups": len(skipped_too_large),
            "rollback_option": rollback_option,
            "rollback_strategy": strategy,
            "rolled_back_groups": rolled_back_groups,
            "search_method": "position_control_greedy_fill",
            "target_bpw": target_bpw,
        }
    )
    return PrecisionPlan(
        model=cost_table.get("summary", {}).get("model_dir"),
        groups=plan_groups,
        target={"avg_bpw": target_bpw},
        summary=summary,
        metadata={
            "source": "cost_table",
            "control": "position_rollback",
            "strategy": strategy,
        },
    )


def _rows_by_group(rows: Any) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(row["group"], []).append(row)
    return result


def _find_supported_row(rows: list[dict[str, Any]], option: str) -> dict[str, Any]:
    for row in rows:
        if row["option"] == option and row.get("supported"):
            return row
    raise ValueError(f"No supported row for group={rows[0]['group'] if rows else '<empty>'}, option={option}")


def _position_key(row: dict[str, Any], strategy: str) -> tuple[int, int, str]:
    layer = row.get("layer")
    if layer is None:
        layer_value = -1
    else:
        layer_value = int(layer)
    if strategy == "back":
        layer_value = -layer_value
    return (layer_value, KIND_ORDER.get(row.get("kind"), 99), row["group"])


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
        "avg_bpw": total_bits / total_params if total_params else 0.0,
        "avg_bpw_including_fixed": full_bits / full_params if full_params else 0.0,
        "full_model_total_params": full_params,
        "num_groups": len(rows),
        "options": by_option,
        "quantized_total_params": total_params,
        "weight_memory_mb": total_memory,
    }


def _target_total_bits(rows: list[dict[str, Any]], target_bpw: float) -> float:
    total_params = sum(row.get("num_params") or 0 for row in rows)
    return total_params * target_bpw


def _total_bits(rows: list[dict[str, Any]]) -> float:
    return sum(_row_bits(row) for row in rows)


def _row_bits(row: dict[str, Any]) -> float:
    return (row.get("num_params") or 0) * row["effective_bpw"]


def _row_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    layer = row.get("layer")
    return (-1 if layer is None else int(layer), row["group"])
