"""Perplexity evaluation utilities.

The plan mode here is a Stage 1 fake-quant proxy: it replaces selected
``torch.nn.Linear`` modules with local fake-quant wrappers based on the
framework-neutral MixPrecs plan. It is useful for ranking/validation, but it is
not a backend kernel accuracy measurement.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from mixprecs.planner.ir import PrecisionPlan, PrecisionPlanGroup
from mixprecs.planner.sensitivity import fake_quant_activation, fake_quant_weight


TEXT_KEYS = ("text", "inputs", "inputs_pretokenized", "prompt")


def load_eval_texts(path: str | Path) -> list[str]:
    """Load evaluation texts from txt/json/jsonl files."""

    data_path = Path(path)
    suffix = data_path.suffix.lower()
    if suffix in {".txt", ".raw"}:
        return _non_empty_lines(data_path.read_text(encoding="utf-8"))
    if suffix == ".jsonl":
        texts: list[str] = []
        with data_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {data_path}:{line_number}") from exc
                texts.extend(_texts_from_payload(payload))
        return _clean_texts(texts)
    if suffix == ".json":
        with data_path.open("r", encoding="utf-8") as f:
            return _clean_texts(_texts_from_payload(json.load(f)))
    raise ValueError(f"Unsupported eval data format: {data_path}")


def evaluate_ppl(
    model_dir: str | Path,
    data_path: str | Path,
    plan_path: str | Path | None = None,
    device: str = "cuda:0",
    seqlen: int = 2048,
    max_samples: int | None = 128,
    dtype: str = "auto",
) -> dict[str, Any]:
    """Evaluate causal LM perplexity on a local text dataset."""

    if seqlen < 2:
        raise ValueError("seqlen must be at least 2")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive when provided")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for eval-ppl") from exc

    model_path = Path(model_dir)
    data_file = Path(data_path)
    texts = load_eval_texts(data_file)
    if not texts:
        raise ValueError(f"No evaluation texts found in {data_file}")

    torch_dtype = _resolve_dtype(dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device)

    plan_summary: dict[str, Any] | None = None
    if plan_path:
        plan = PrecisionPlan.from_dict(_load_json(Path(plan_path)))
        plan_summary = apply_fake_quant_plan(model, plan)

    input_ids = _encode_texts(tokenizer, texts)
    num_chunks_available = max((input_ids.numel() - 1) // seqlen, 0)
    if num_chunks_available == 0:
        raise ValueError(f"Not enough tokens for PPL evaluation: {input_ids.numel()} token(s)")
    num_chunks = min(num_chunks_available, max_samples) if max_samples else num_chunks_available

    total_nll = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for index in range(num_chunks):
                begin = index * seqlen
                end = begin + seqlen
                chunk = input_ids[begin:end].unsqueeze(0).to(device)
                if chunk.shape[1] < 2:
                    continue
                output = model(input_ids=chunk, labels=chunk)
                valid_tokens = chunk.shape[1] - 1
                total_nll += float(output.loss.item()) * valid_tokens
                total_tokens += valid_tokens
    finally:
        del model
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "model_dir": str(model_path),
        "data_path": str(data_file),
        "plan_path": str(plan_path) if plan_path else None,
        "mode": "plan_fake_quant_proxy" if plan_path else "baseline",
        "ppl": math.exp(mean_nll),
        "nll": mean_nll,
        "num_tokens": total_tokens,
        "num_chunks": num_chunks,
        "seqlen": seqlen,
        "device": device,
        "dtype": str(torch_dtype).replace("torch.", ""),
        "data_format": data_file.suffix.lower().lstrip("."),
        "num_texts_loaded": len(texts),
        "plan_summary": plan_summary,
        "note": (
            "Plan mode uses MixPrecs local fake-quant Linear wrappers; use backend export "
            "for final kernel/runtime accuracy."
        )
        if plan_path
        else None,
    }


def apply_fake_quant_plan(model: torch.nn.Module, plan: PrecisionPlan) -> dict[str, Any]:
    """Replace Linear modules covered by a plan with fake-quant wrappers."""

    wrapped = 0
    skipped = 0
    by_precision: dict[str, int] = {}
    for group in plan.groups:
        bits_w = group.option.weight.bits or 16
        bits_a = group.option.activation.bits or 16
        if bits_w >= 16 and bits_a >= 16:
            skipped += len(group.modules)
            continue
        for module_name in group.modules:
            parent, child_name = _get_parent_module(model, module_name)
            module = getattr(parent, child_name)
            if not isinstance(module, torch.nn.Linear):
                skipped += 1
                continue
            setattr(parent, child_name, FakeQuantLinear(module, group))
            wrapped += 1
            by_precision[group.precision] = by_precision.get(group.precision, 0) + 1
    return {
        "plan_model": plan.model,
        "wrapped_linear_modules": wrapped,
        "skipped_modules": skipped,
        "precision_modules": by_precision,
    }


class FakeQuantLinear(torch.nn.Module):
    """Linear wrapper that applies MixPrecs fake quantization during forward."""

    def __init__(self, module: torch.nn.Linear, group: PrecisionPlanGroup):
        super().__init__()
        self.module = module
        self.group_name = group.name
        self.option = group.option
        self.precision = group.precision

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qx = fake_quant_activation(x, self.option).to(dtype=x.dtype)
        qw = fake_quant_weight(self.module.weight, self.option).to(dtype=x.dtype)
        bias = self.module.bias
        if bias is not None:
            bias = bias.to(dtype=x.dtype)
        return F.linear(qx, qw, bias)


def _texts_from_payload(payload: Any) -> list[str]:
    if isinstance(payload, str):
        return [payload]
    if isinstance(payload, list):
        texts: list[str] = []
        for item in payload:
            texts.extend(_texts_from_payload(item))
        return texts
    if isinstance(payload, dict):
        for key in TEXT_KEYS:
            value = payload.get(key)
            if isinstance(value, str):
                return [value]
            if isinstance(value, list):
                return [item for item in value if isinstance(item, str)]
        for key in ("texts", "prompts"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, str)]
    return []


def _clean_texts(texts: Iterable[str]) -> list[str]:
    return [text.strip() for text in texts if isinstance(text, str) and text.strip()]


def _non_empty_lines(text: str) -> list[str]:
    return _clean_texts(text.splitlines())


def _encode_texts(tokenizer: Any, texts: list[str]) -> torch.Tensor:
    token_ids: list[int] = []
    separator_ids = tokenizer("\n\n", add_special_tokens=False).get("input_ids", [])
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = encoded.get("input_ids", [])
        if not ids:
            continue
        if token_ids and separator_ids:
            token_ids.extend(separator_ids)
        token_ids.extend(ids)
    return torch.tensor(token_ids, dtype=torch.long)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_dtype(dtype: str, device: str) -> torch.dtype:
    if dtype == "auto":
        return torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_available() else torch.float32
    if dtype in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if dtype in {"fp16", "float16"}:
        return torch.float16
    if dtype in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def _get_parent_module(model: torch.nn.Module, module_name: str) -> tuple[torch.nn.Module, str]:
    parts = module_name.split(".")
    if not parts:
        raise ValueError("module_name must not be empty")
    current: torch.nn.Module = model
    for part in parts[:-1]:
        if part.isdigit():
            current = current[int(part)]  # type: ignore[index]
        else:
            current = getattr(current, part)
    return current, parts[-1]
