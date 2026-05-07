"""Export MixPrecs plans to a msmodelslim adapter payload."""

from __future__ import annotations

from mixprecs.planner.ir import PrecisionPlan


def export_msmodelslim_config(plan: PrecisionPlan) -> dict:
    layer_quant_config = {}
    unsupported = []
    for group in plan.groups:
        quant_type = _to_msmodelslim_quant_type(group.precision)
        for module in group.modules:
            if quant_type is None:
                unsupported.append({"module": module, "precision": group.precision})
            else:
                layer_quant_config[module] = quant_type
    return {
        "target": "msmodelslim",
        "model": plan.model,
        "layer_quant_config": layer_quant_config,
        "unsupported": unsupported,
        "notes": [
            "This is an adapter payload, not a final msmodelslim PracticeConfig.",
            "Map these entries to the target msmodelslim quantization service version before execution.",
        ],
    }


def _to_msmodelslim_quant_type(precision: str) -> str | None:
    normalized = precision.upper()
    mapping = {
        "W16A16": "rollback",
        "W8A8": "w8a8",
        "W8A8_INT": "w8a8",
        "W4A8": "w4a8",
        "W4A8_INT": "w4a8",
    }
    return mapping.get(normalized)
