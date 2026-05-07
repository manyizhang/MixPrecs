"""Export MixPrecs plans to a Neural Compressor adapter payload."""

from __future__ import annotations

from mixprecs.planner.ir import PrecisionOption, PrecisionPlan


def export_neural_compressor_config(plan: PrecisionPlan) -> dict:
    op_type_dict = {}
    op_name_dict = {}
    for group in plan.groups:
        recipe = _option_to_inc_recipe(group.option)
        for module in group.modules:
            op_name_dict[module] = recipe
    return {
        "target": "neural_compressor",
        "model": plan.model,
        "op_type_dict": op_type_dict,
        "op_name_dict": op_name_dict,
        "notes": [
            "This is an adapter payload.",
            "Confirm exact Neural Compressor algorithm config class before running quantization.",
        ],
    }


def _option_to_inc_recipe(option: PrecisionOption) -> dict:
    return {
        "weight": {
            "bits": option.weight.bits,
            "dtype": option.weight.dtype,
            "group_size": option.weight.group_size,
            "granularity": option.weight.granularity,
        },
        "activation": {
            "bits": option.activation.bits,
            "dtype": option.activation.dtype,
            "granularity": option.activation.granularity,
            "dynamic": option.activation.dynamic,
        },
    }
