from pathlib import Path

import torch
import torch.nn as nn

from mixprecs.eval.ppl import apply_fake_quant_plan, load_eval_texts
from mixprecs.planner.ir import PrecisionPlan


def test_load_eval_texts_supports_jsonl_inputs_pretokenized(tmp_path: Path):
    data = tmp_path / "wiki.jsonl"
    data.write_text('{"inputs_pretokenized": "hello world"}\n{"text": "second line"}\n', encoding="utf-8")

    texts = load_eval_texts(data)

    assert texts == ["hello world", "second line"]


def test_apply_fake_quant_plan_wraps_selected_linears():
    model = nn.Sequential(
        nn.Linear(4, 4),
        nn.ReLU(),
        nn.Sequential(nn.Linear(4, 4)),
    )
    plan = PrecisionPlan.from_dict(
        {
            "model": "dummy",
            "groups": [
                {
                    "name": "seq.0",
                    "modules": ["0"],
                    "precision": "W4A8",
                    "option": {
                        "name": "W4A8_INT",
                        "display": "W4A8",
                        "weight": {"dtype": "int4", "bits": 4, "granularity": "per_group", "group_size": 2},
                        "activation": {"dtype": "int8", "bits": 8, "granularity": "per_token", "dynamic": True},
                    },
                }
            ],
        }
    )

    summary = apply_fake_quant_plan(model, plan)

    assert summary["wrapped_linear_modules"] == 1
    assert isinstance(model[0], nn.Module)
    assert summary["precision_modules"]["W4A8"] == 1
    assert hasattr(model[0], "forward")
    assert torch.isfinite(model[0](torch.randn(1, 4))).all()
