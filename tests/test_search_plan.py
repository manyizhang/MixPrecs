from mixprecs.planner.cost import load_precision_options
from mixprecs.planner.search import search_plan_from_cost_table


def test_search_plan_respects_target_bpw_with_fixed_group():
    options = load_precision_options(
        {
            "precision_options": [
                {
                    "name": "W4A8_INT",
                    "display": "W4A8",
                    "weight": {"dtype": "int4", "bits": 4},
                    "activation": {"dtype": "int8", "bits": 8},
                },
                {
                    "name": "W8A8_INT",
                    "display": "W8A8",
                    "weight": {"dtype": "int8", "bits": 8},
                    "activation": {"dtype": "int8", "bits": 8},
                },
                {
                    "name": "W16A16",
                    "display": "W16A16",
                    "weight": {"dtype": "bf16", "bits": 16},
                    "activation": {"dtype": "bf16", "bits": 16},
                },
            ]
        }
    )
    cost_table = {
        "summary": {"model_dir": "m"},
        "rows": [
            _row("g0", "W4A8_INT", 4.0, 100, 0.4),
            _row("g0", "W8A8_INT", 8.0, 100, 0.1),
            _row("g1", "W4A8_INT", 4.0, 100, 0.4),
            _row("g1", "W8A8_INT", 8.0, 100, 0.1),
            _row("lm_head", "W16A16", 16.0, 100, 0.0, fixed=True),
        ],
    }

    plan = search_plan_from_cost_table(cost_table, options, target_bpw=6.0)

    assert plan.summary["avg_bpw"] <= 6.0
    assert plan.summary["avg_bpw_including_fixed"] > plan.summary["avg_bpw"]
    assert plan.summary["options"]["W8A8_INT"] == 1
    assert plan.summary["options"]["W4A8_INT"] == 1
    assert plan.summary["options"]["W16A16"] == 1


def _row(group, option, bpw, params, error, fixed=False):
    return {
        "group": group,
        "kind": "o",
        "layer": None if fixed else 0,
        "modules": [group],
        "option": option,
        "precision": option,
        "fixed": fixed,
        "num_params": params,
        "effective_bpw": bpw,
        "weight_memory_mb": params * bpw / 8 / 1024 / 1024,
        "group_output_error": error,
        "supported": True,
        "support_level": "runtime_supported" if fixed else "fake_quant_only",
    }
