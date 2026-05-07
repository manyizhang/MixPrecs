from mixprecs.planner.capability import BackendCapability
from mixprecs.planner.export_autoround import export_autoround_layer_config
from mixprecs.planner.export_msmodelslim import export_msmodelslim_config
from mixprecs.planner.export_neural_compressor import export_neural_compressor_config
from mixprecs.planner.ir import PrecisionPlan


def test_plan_validation_and_exports():
    plan = PrecisionPlan.from_dict(
        {
            "model": "m",
            "groups": [
                {
                    "name": "layer0.qkv",
                    "modules": ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"],
                    "precision": "W8A8_INT",
                    "option": {
                        "name": "W8A8_INT",
                        "display": "W8A8",
                        "weight": {"dtype": "int8", "bits": 8, "zero_point": False},
                        "activation": {"dtype": "int8", "bits": 8, "dynamic": True, "zero_point": False},
                    },
                }
            ],
        }
    )
    capability = BackendCapability.from_dict(
        {
            "backend": {"name": "test"},
            "supported_options": {"W8A8_INT": {"fake_quant": True, "runtime": False}},
        }
    )

    assert capability.validate_plan(plan).status == "success"
    assert export_autoround_layer_config(plan)["layer_config"]["model.layers.0.self_attn.q_proj"]["bits"] == 8
    assert export_msmodelslim_config(plan)["layer_quant_config"]["model.layers.0.self_attn.q_proj"] == "w8a8"
    assert export_neural_compressor_config(plan)["op_name_dict"]["model.layers.0.self_attn.q_proj"]["weight"]["bits"] == 8
