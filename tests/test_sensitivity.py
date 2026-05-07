import torch

from mixprecs.planner.ir import PrecisionOption
from mixprecs.planner.sensitivity import fake_quant_weight, normalized_mse


def test_fake_quant_weight_returns_zero_error_for_16bit_option():
    option = PrecisionOption.from_dict(
        {
            "name": "W16A16",
            "display": "W16A16",
            "weight": {"dtype": "bf16", "bits": 16},
            "activation": {"dtype": "bf16", "bits": 16},
        }
    )
    weight = torch.tensor([[1.0, -2.0]])

    quantized = fake_quant_weight(weight, option)

    assert torch.equal(weight, quantized)


def test_fake_quant_weight_has_finite_symmetric_group_error():
    option = PrecisionOption.from_dict(
        {
            "name": "W4A8_INT",
            "display": "W4A8",
            "weight": {
                "dtype": "int4",
                "bits": 4,
                "granularity": "per_group",
                "group_size": 2,
                "zero_point": False,
            },
            "activation": {"dtype": "int8", "bits": 8},
        }
    )
    weight = torch.tensor([[0.1, 0.2, 10.0, -10.0]])

    quantized = fake_quant_weight(weight, option)
    err = normalized_mse(
        float(torch.sum(weight * weight).item()),
        float(torch.sum((weight - quantized) ** 2).item()),
    )

    assert torch.isfinite(quantized).all()
    assert 0.0 <= err < 0.01
