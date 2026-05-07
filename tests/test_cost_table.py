from mixprecs.planner.capability import BackendCapability
from mixprecs.planner.cost import build_cost_table, load_precision_options


def test_build_cost_table_computes_effective_bits_and_memory():
    group_map = {
        "groups": [
            {
                "name": "model.layers.0.attn.o",
                "kind": "o",
                "layer": 0,
                "modules": [
                    {
                        "name": "model.layers.0.self_attn.o_proj",
                        "shape": [16, 16],
                        "num_params": 256,
                    }
                ],
                "num_params": 256,
            }
        ],
        "fixed_groups": [],
    }
    options = load_precision_options(
        {
            "precision_options": [
                {
                    "name": "W4A8_INT",
                    "display": "W4A8",
                    "weight": {
                        "dtype": "int4",
                        "bits": 4,
                        "granularity": "per_group",
                        "group_size": 128,
                        "scale_dtype": "fp16",
                        "zero_point": False,
                    },
                    "activation": {"dtype": "int8", "bits": 8},
                }
            ]
        }
    )
    capability = BackendCapability.from_dict(
        {"supported_options": {"W4A8_INT": {"fake_quant": True, "runtime": False}}}
    )

    table = build_cost_table(group_map, options, capability, include_fixed=False).to_dict()
    row = table["rows"][0]

    assert row["effective_bpw"] == 4.125
    assert row["weight_memory_mb"] == 256 * 4.125 / 8 / 1024 / 1024
    assert row["support_level"] == "fake_quant_only"
    assert table["summary"]["uniform_plan_estimates"]["W4A8_INT"]["avg_bpw"] == 4.125
    assert table["summary"]["uniform_plan_estimates"]["W4A8_INT"]["avg_bpw_including_fixed"] == 4.125
