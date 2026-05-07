"""Cost table construction for Stage 1 search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mixprecs.planner.capability import BackendCapability
from mixprecs.planner.ir import PrecisionOption

_DTYPE_BITS = {
    "bool": 1,
    "int4": 4,
    "uint4": 4,
    "mxfp4": 4,
    "mxint4": 4,
    "nvfp4": 4,
    "int8": 8,
    "uint8": 8,
    "mxfp8": 8,
    "fp8": 8,
    "float8": 8,
    "fp16": 16,
    "bf16": 16,
    "float16": 16,
    "fp32": 32,
    "float32": 32,
    "fp": 16,
    "float": 16,
}


@dataclass(frozen=True)
class CostTable:
    rows: list[dict[str, Any]]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"summary": self.summary, "rows": self.rows}


def build_cost_table(
    group_map: dict[str, Any],
    precision_options: list[PrecisionOption],
    capability: BackendCapability,
    include_fixed: bool = True,
) -> CostTable:
    rows: list[dict[str, Any]] = []

    for group in group_map.get("groups", []):
        rows.extend(_group_rows(group, precision_options, capability, fixed=False))

    if include_fixed:
        fixed_option = _find_option(precision_options, "W16A16")
        for group in group_map.get("fixed_groups", []):
            rows.extend(_group_rows(group, [fixed_option], capability, fixed=True))

    searchable_rows = [row for row in rows if not row["fixed"]]
    supported_rows = [row for row in rows if row["supported"]]
    summary = {
        "model_dir": group_map.get("model_dir"),
        "model_type": group_map.get("model_type"),
        "num_rows": len(rows),
        "num_searchable_rows": len(searchable_rows),
        "num_supported_rows": len(supported_rows),
        "num_groups": len(group_map.get("groups", [])),
        "num_fixed_groups": len(group_map.get("fixed_groups", [])) if include_fixed else 0,
        "options": [option.name for option in precision_options],
        "support_levels": sorted({row["support_level"] for row in rows}),
        "uniform_plan_estimates": _uniform_plan_estimates(rows, precision_options),
    }
    return CostTable(rows=rows, summary=summary)


def load_precision_options(payload: dict[str, Any]) -> list[PrecisionOption]:
    return [PrecisionOption.from_dict(item) for item in payload.get("precision_options", [])]


def _group_rows(
    group: dict[str, Any],
    precision_options: list[PrecisionOption],
    capability: BackendCapability,
    fixed: bool,
) -> list[dict[str, Any]]:
    rows = []
    num_params = group.get("num_params")
    for option in precision_options:
        effective_bpw = compute_effective_weight_bpw(option, group)
        rows.append(
            {
                "group": group["name"],
                "kind": group["kind"],
                "layer": group.get("layer"),
                "modules": [module["name"] for module in group.get("modules", [])],
                "option": option.name,
                "precision": option.display,
                "fixed": fixed,
                "num_params": num_params,
                "effective_bpw": effective_bpw,
                "activation_bits": option.activation.bits,
                "weight_memory_mb": _weight_memory_mb(num_params, effective_bpw),
                "group_output_error": None,
                "supported": _is_supported(option, capability),
                "support_level": _support_level(option, capability),
                "support_reason": _support_reason(option, capability),
            }
        )
    return rows


def compute_effective_weight_bpw(option: PrecisionOption, group: dict[str, Any]) -> float:
    weight_bits = option.weight.bits or _infer_bits(option.weight.dtype)
    if weight_bits >= 16:
        return float(weight_bits)

    overhead = 0.0
    scale_bits = _infer_bits(option.weight.scale_dtype) if option.weight.scale_dtype else 0
    zp_bits = weight_bits if option.weight.zero_point else 0

    if option.weight.group_size:
        overhead += (scale_bits + zp_bits) / option.weight.group_size
    elif option.weight.granularity == "per_channel":
        average_input_features = _average_input_features(group)
        if average_input_features:
            overhead += (scale_bits + zp_bits) / average_input_features

    metadata_bits = option.metadata.get("metadata_bits_per_param", 0)
    return float(weight_bits + overhead + metadata_bits)


def _average_input_features(group: dict[str, Any]) -> int | None:
    input_features = []
    for module in group.get("modules", []):
        shape = module.get("shape")
        if shape and len(shape) == 2:
            input_features.append(shape[1])
    if not input_features:
        return None
    return int(sum(input_features) / len(input_features))


def _weight_memory_mb(num_params: int | None, effective_bpw: float) -> float | None:
    if num_params is None:
        return None
    return num_params * effective_bpw / 8 / 1024 / 1024


def _is_supported(option: PrecisionOption, capability: BackendCapability) -> bool:
    rule = capability.supported_options.get(option.name)
    return bool(rule and rule.get("fake_quant"))


def _support_level(option: PrecisionOption, capability: BackendCapability) -> str:
    rule = capability.supported_options.get(option.name)
    if not rule:
        return "unsupported"
    if rule.get("runtime"):
        return "runtime_supported"
    if rule.get("export"):
        return "exportable"
    if rule.get("fake_quant"):
        return "fake_quant_only"
    return "unsupported"


def _support_reason(option: PrecisionOption, capability: BackendCapability) -> str | None:
    rule = capability.supported_options.get(option.name)
    if not rule:
        return "option is not declared in backend capability"
    return rule.get("reason")


def _uniform_plan_estimates(rows: list[dict[str, Any]], options: list[PrecisionOption]) -> dict[str, dict[str, float]]:
    fixed_rows = [row for row in rows if row["fixed"]]
    estimates = {}
    for option in options:
        quantized_rows = [row for row in rows if not row["fixed"] and row["option"] == option.name]
        all_rows = quantized_rows + fixed_rows
        quantized_params = sum(row.get("num_params") or 0 for row in quantized_rows)
        quantized_bits = sum((row.get("num_params") or 0) * row["effective_bpw"] for row in quantized_rows)
        full_params = sum(row.get("num_params") or 0 for row in all_rows)
        full_bits = sum((row.get("num_params") or 0) * row["effective_bpw"] for row in all_rows)
        quantized_memory = sum(row.get("weight_memory_mb") or 0.0 for row in quantized_rows)
        full_memory = sum(row.get("weight_memory_mb") or 0.0 for row in all_rows)
        estimates[option.name] = {
            "avg_bpw": quantized_bits / quantized_params if quantized_params else 0.0,
            "avg_bpw_including_fixed": full_bits / full_params if full_params else 0.0,
            "quantized_total_params": quantized_params,
            "full_model_total_params": full_params,
            "weight_memory_mb": quantized_memory,
            "weight_memory_mb_including_fixed": full_memory,
        }
    return estimates


def _find_option(options: list[PrecisionOption], name: str) -> PrecisionOption:
    for option in options:
        if option.name == name:
            return option
    raise KeyError(f"Precision option {name} not found")


def _infer_bits(dtype: str | None) -> int:
    if dtype is None:
        return 16
    normalized = dtype.lower()
    if normalized in _DTYPE_BITS:
        return _DTYPE_BITS[normalized]
    digits = "".join(ch for ch in normalized if ch.isdigit())
    if digits:
        return int(digits)
    raise ValueError(f"Cannot infer bit width from dtype={dtype!r}")
