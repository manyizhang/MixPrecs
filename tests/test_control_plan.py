from mixprecs.planner.control import build_positional_control_plan
from mixprecs.planner.cost import load_precision_options


def test_position_control_plan_front_and_back():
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
            _row("g0", "W4A8_INT", 4.0, 100, 0.4, 0),
            _row("g0", "W8A8_INT", 8.0, 100, 0.1, 0),
            _row("g1", "W4A8_INT", 4.0, 100, 0.4, 1),
            _row("g1", "W8A8_INT", 8.0, 100, 0.1, 1),
            _row("lm_head", "W16A16", 16.0, 100, 0.0, None, fixed=True),
        ],
    }

    front = build_positional_control_plan(cost_table, options, target_bpw=6.0, strategy="front")
    back = build_positional_control_plan(cost_table, options, target_bpw=6.0, strategy="back")

    assert front.summary["avg_bpw"] <= 6.0
    assert back.summary["avg_bpw"] <= 6.0
    assert front.summary["num_rolled_back_groups"] == back.summary["num_rolled_back_groups"]
    assert front.summary["rolled_back_groups"] != back.summary["rolled_back_groups"]
    assert front.summary["options"]["W8A8_INT"] == 1
    assert back.summary["options"]["W8A8_INT"] == 1


def _row(group, option, bpw, params, error, layer, fixed=False):
    return {
        "group": group,
        "kind": "o",
        "layer": layer,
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
