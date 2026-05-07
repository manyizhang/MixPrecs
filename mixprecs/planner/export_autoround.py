"""Export MixPrecs plans to AutoRound-style layer_config payloads."""

from __future__ import annotations

from mixprecs.planner.ir import PrecisionOption, PrecisionPlan


def export_autoround_layer_config(plan: PrecisionPlan) -> dict:
    layer_config = {}
    for group in plan.groups:
        scheme = _option_to_autoround_scheme(group.option)
        for module in group.modules:
            layer_config[module] = scheme
    return {
        "target": "autoround",
        "model": plan.model,
        "layer_config": layer_config,
        "notes": [
            "This JSON payload is a framework-neutral preview.",
            "The Python adapter should convert each scheme dict into auto_round.schemes.QuantizationScheme.",
        ],
    }


def _option_to_autoround_scheme(option: PrecisionOption) -> dict:
    return {
        "bits": option.weight.bits,
        "group_size": option.weight.group_size,
        "data_type": _autoround_dtype(option.weight.dtype),
        "act_bits": option.activation.bits,
        "act_group_size": option.activation.group_size,
        "act_data_type": _autoround_dtype(option.activation.dtype),
        "act_dynamic": option.activation.dynamic,
        "sym": option.weight.zero_point is False,
        "act_sym": option.activation.zero_point is False,
    }


def _autoround_dtype(dtype: str) -> str:
    normalized = dtype.lower()
    if normalized.startswith("int"):
        return "int"
    if normalized.startswith("mxfp") or normalized.startswith("mx"):
        return "mx"
    if normalized in {"fp", "fp16", "bf16", "float"}:
        return "fp"
    return normalized
