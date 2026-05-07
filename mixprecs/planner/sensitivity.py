"""Sensitivity scoring utilities for Stage 1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from mixprecs.planner.ir import PrecisionOption


def normalized_mse(reference_norm_sq: float, error_norm_sq: float, eps: float = 1e-12) -> float:
    return error_norm_sq / max(reference_norm_sq, eps)


def add_weight_reconstruction_error(
    cost_table: dict[str, Any],
    group_map: dict[str, Any],
    precision_options: list[PrecisionOption],
    model_dir: str | Path | None = None,
    max_groups: int | None = None,
) -> dict[str, Any]:
    """Fill ``weight_reconstruction_error`` for cost table rows.

    This is the first real sensitivity signal. It only reads weights and does
    not run model forward passes, so it is much cheaper than group output error.
    """

    model_path = Path(model_dir or group_map.get("model_dir") or cost_table.get("summary", {}).get("model_dir", ""))
    if not model_path:
        raise ValueError("model_dir must be provided or present in group_map/cost_table summary")

    weight_map = _load_weight_map(model_path)
    group_by_name = _groups_by_name(group_map)
    option_by_name = {option.name: option for option in precision_options}
    rows = cost_table["rows"]
    searchable_group_names = [group["name"] for group in group_map.get("groups", [])]
    selected_group_names = set(searchable_group_names[:max_groups]) if max_groups else set(searchable_group_names)

    errors: dict[tuple[str, str], float] = {}
    for group_name in selected_group_names:
        group = group_by_name[group_name]
        options_for_group = {
            row["option"]
            for row in rows
            if row["group"] == group_name and not row.get("fixed") and row.get("supported", False)
        }
        for option_name in options_for_group:
            option = option_by_name[option_name]
            errors[(group_name, option_name)] = _group_weight_error(model_path, weight_map, group, option)

    updated_rows = []
    for row in rows:
        row = dict(row)
        key = (row["group"], row["option"])
        if key in errors:
            row["weight_reconstruction_error"] = errors[key]
        elif row.get("fixed"):
            row["weight_reconstruction_error"] = 0.0
        else:
            row.setdefault("weight_reconstruction_error", None)
        updated_rows.append(row)

    updated = dict(cost_table)
    updated["rows"] = updated_rows
    summary = dict(updated.get("summary", {}))
    summary["weight_reconstruction_error"] = {
        "status": "partial" if max_groups else "complete",
        "num_groups_scored": len(selected_group_names),
        "num_rows_scored": sum(row.get("weight_reconstruction_error") is not None for row in updated_rows),
        "model_dir": str(model_path),
    }
    updated["summary"] = summary
    return updated


def _group_weight_error(
    model_path: Path,
    weight_map: dict[str, str],
    group: dict[str, Any],
    option: PrecisionOption,
) -> float:
    if (option.weight.bits or 16) >= 16:
        return 0.0

    error_sum = 0.0
    ref_sum = 0.0
    for module in group.get("modules", []):
        weight_name = module["weight_name"]
        weight = _load_tensor(model_path, weight_map, weight_name)
        quantized = fake_quant_weight(weight, option)
        diff = weight - quantized
        error_sum += float(torch.sum(diff.float() * diff.float()).item())
        ref_sum += float(torch.sum(weight.float() * weight.float()).item())
        del weight, quantized, diff
    return normalized_mse(ref_sum, error_sum)


def fake_quant_weight(weight: torch.Tensor, option: PrecisionOption) -> torch.Tensor:
    bits = option.weight.bits or 16
    if bits >= 16:
        return weight
    if option.weight.zero_point:
        return _fake_quant_affine(weight, bits)
    if option.weight.granularity == "per_channel":
        return _fake_quant_symmetric_per_channel(weight, bits)
    if option.weight.group_size:
        return _fake_quant_symmetric_per_group(weight, bits, option.weight.group_size)
    return _fake_quant_symmetric_tensor(weight, bits)


def fake_quant_activation(activation: torch.Tensor, option: PrecisionOption) -> torch.Tensor:
    bits = option.activation.bits or 16
    if bits >= 16:
        return activation
    if option.activation.dynamic is False:
        return _fake_quant_symmetric_tensor(activation, bits)
    if option.activation.granularity == "per_token" and activation.ndim >= 2:
        return _fake_quant_activation_per_token(activation, bits)
    return _fake_quant_symmetric_tensor(activation, bits)


def add_group_output_error(
    cost_table: dict[str, Any],
    group_map: dict[str, Any],
    precision_options: list[PrecisionOption],
    model_dir: str | Path,
    prompts: list[str],
    max_groups: int,
    max_samples: int = 1,
    seqlen: int = 128,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Fill ``group_output_error`` for selected groups with forward hooks.

    This is a local Linear proxy: for each selected module, compare the original
    module output against fake-quant activation/weight output under calibration
    prompts. It does not replace the full model or measure final PPL.
    """

    if max_groups <= 0:
        raise ValueError("max_groups must be positive")
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for compute-group-output-error") from exc

    model_path = Path(model_dir)
    selected_groups = group_map.get("groups", [])[:max_groups]
    selected_modules = {
        module["name"]: group["name"]
        for group in selected_groups
        for module in group.get("modules", [])
    }
    option_by_name = {option.name: option for option in precision_options}
    options_by_group = _options_by_group(cost_table["rows"], set(selected_modules.values()))

    dtype = torch.bfloat16 if torch.cuda.is_available() and device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device)

    accumulators: dict[tuple[str, str], dict[str, float]] = {
        (group["name"], option_name): {"error": 0.0, "reference": 0.0}
        for group in selected_groups
        for option_name in options_by_group.get(group["name"], [])
    }

    hooks = []
    for module_name, group_name in selected_modules.items():
        module = _get_module(model, module_name)
        hooks.append(
            module.register_forward_hook(
                _make_group_output_hook(
                    group_name,
                    options_by_group.get(group_name, []),
                    option_by_name,
                    accumulators,
                )
            )
        )

    texts = prompts[:max_samples]
    try:
        with torch.no_grad():
            for text in texts:
                encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=seqlen)
                encoded = {key: value.to(device) for key, value in encoded.items()}
                model(**encoded)
    finally:
        for hook in hooks:
            hook.remove()
        del model
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    errors = {
        key: normalized_mse(value["reference"], value["error"])
        for key, value in accumulators.items()
    }
    return _write_group_output_errors(cost_table, errors, model_path, len(selected_groups), len(texts), seqlen, device)


def add_signroundv2_proxy(
    cost_table: dict[str, Any],
    group_map: dict[str, Any],
    precision_options: list[PrecisionOption],
    model_dir: str | Path,
    prompts: list[str],
    max_groups: int,
    max_samples: int = 1,
    seqlen: int = 128,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Fill ``signroundv2_proxy`` using a local AutoRound-style mix score."""

    if max_groups <= 0:
        raise ValueError("max_groups must be positive")
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for compute-signroundv2-proxy") from exc

    model_path = Path(model_dir)
    selected_groups = group_map.get("groups", [])[:max_groups]
    selected_modules = {
        module["name"]: group["name"]
        for group in selected_groups
        for module in group.get("modules", [])
    }
    option_by_name = {option.name: option for option in precision_options}
    options_by_group = _options_by_group(cost_table["rows"], set(selected_modules.values()))

    dtype = torch.bfloat16 if torch.cuda.is_available() and device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device)

    accumulators: dict[tuple[str, str], dict[str, float]] = {
        (group["name"], option_name): {"score": 0.0, "reference": 0.0}
        for group in selected_groups
        for option_name in options_by_group.get(group["name"], [])
    }

    hooks = []
    for module_name, group_name in selected_modules.items():
        module = _get_module(model, module_name)
        hooks.append(
            module.register_forward_hook(
                _make_signroundv2_hook(
                    group_name,
                    options_by_group.get(group_name, []),
                    option_by_name,
                    accumulators,
                )
            )
        )

    texts = prompts[:max_samples]
    try:
        with torch.no_grad():
            for text in texts:
                encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=seqlen)
                encoded = {key: value.to(device) for key, value in encoded.items()}
                model(**encoded)
    finally:
        for hook in hooks:
            hook.remove()
        del model
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    scores = {key: value["score"] for key, value in accumulators.items()}
    return _write_signroundv2_proxy(cost_table, scores, model_path, len(selected_groups), len(texts), seqlen, device)


def _fake_quant_symmetric_tensor(weight: torch.Tensor, bits: int) -> torch.Tensor:
    x = weight.float()
    qmax = 2 ** (bits - 1) - 1
    scale = torch.clamp(torch.max(torch.abs(x)) / qmax, min=1e-12)
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


def _fake_quant_symmetric_per_channel(weight: torch.Tensor, bits: int) -> torch.Tensor:
    x = weight.float()
    if x.ndim < 2:
        return _fake_quant_symmetric_tensor(weight, bits)
    qmax = 2 ** (bits - 1) - 1
    scale = torch.clamp(torch.amax(torch.abs(x), dim=1, keepdim=True) / qmax, min=1e-12)
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


def _fake_quant_activation_per_token(activation: torch.Tensor, bits: int) -> torch.Tensor:
    x = activation.float()
    qmax = 2 ** (bits - 1) - 1
    scale = torch.clamp(torch.amax(torch.abs(x), dim=-1, keepdim=True) / qmax, min=1e-12)
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


def _fake_quant_symmetric_per_group(weight: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    x = weight.float()
    if x.ndim != 2:
        return _fake_quant_symmetric_tensor(weight, bits)

    out_features, in_features = x.shape
    pad = (group_size - in_features % group_size) % group_size
    if pad:
        x_padded = torch.nn.functional.pad(x, (0, pad))
    else:
        x_padded = x
    grouped = x_padded.reshape(out_features, -1, group_size)
    qmax = 2 ** (bits - 1) - 1
    scale = torch.clamp(torch.amax(torch.abs(grouped), dim=2, keepdim=True) / qmax, min=1e-12)
    quantized = torch.clamp(torch.round(grouped / scale), -qmax, qmax) * scale
    quantized = quantized.reshape(out_features, -1)
    if pad:
        quantized = quantized[:, :in_features]
    return quantized


def _fake_quant_affine(weight: torch.Tensor, bits: int) -> torch.Tensor:
    x = weight.float()
    qmin = 0
    qmax = 2**bits - 1
    min_val = torch.min(x)
    max_val = torch.max(x)
    scale = torch.clamp((max_val - min_val) / max(qmax - qmin, 1), min=1e-12)
    zero_point = torch.clamp(torch.round(qmin - min_val / scale), qmin, qmax)
    return (torch.clamp(torch.round(x / scale + zero_point), qmin, qmax) - zero_point) * scale


def _make_group_output_hook(
    group_name: str,
    option_names: list[str],
    option_by_name: dict[str, PrecisionOption],
    accumulators: dict[tuple[str, str], dict[str, float]],
):
    def hook(module, inputs, output):
        if not inputs:
            return
        x = inputs[0].detach()
        y_ref = output[0] if isinstance(output, tuple) else output
        y_ref = y_ref.detach()
        ref = float(torch.sum(y_ref.float() * y_ref.float()).item())
        for option_name in option_names:
            option = option_by_name[option_name]
            if (option.weight.bits or 16) >= 16 and (option.activation.bits or 16) >= 16:
                err = 0.0
            else:
                qx = fake_quant_activation(x, option)
                qw = fake_quant_weight(module.weight.detach(), option)
                bias = module.bias.detach().float() if getattr(module, "bias", None) is not None else None
                y_quant = F.linear(qx.float(), qw.float(), bias)
                diff = y_ref.float() - y_quant
                err = float(torch.sum(diff * diff).item())
                del qx, qw, y_quant, diff
            acc = accumulators[(group_name, option_name)]
            acc["error"] += err
            acc["reference"] += ref

    return hook


def _make_signroundv2_hook(
    group_name: str,
    option_names: list[str],
    option_by_name: dict[str, PrecisionOption],
    accumulators: dict[tuple[str, str], dict[str, float]],
):
    def hook(module, inputs, output):
        if not inputs:
            return
        x = inputs[0].detach()
        y_ref = output[0] if isinstance(output, tuple) else output
        y_ref = y_ref.detach()
        for option_name in option_names:
            option = option_by_name[option_name]
            score = _local_signroundv2_score(module, x, y_ref, option)
            acc = accumulators[(group_name, option_name)]
            acc["score"] += score
            acc["reference"] += float(torch.sum(y_ref.float() * y_ref.float()).item())

    return hook


def _local_signroundv2_score(
    module: torch.nn.Module,
    activation: torch.Tensor,
    reference_output: torch.Tensor,
    option: PrecisionOption,
) -> float:
    with torch.enable_grad():
        x = activation.float().detach()
        w = module.weight.detach().float()
        qx = fake_quant_activation(x, option).float().detach().requires_grad_(True)
        qw = fake_quant_weight(w, option).float().detach().requires_grad_(True)
        bias = module.bias.detach().float() if getattr(module, "bias", None) is not None else None
        y_quant = F.linear(qx, qw, bias)
        loss = F.mse_loss(y_quant, reference_output.float(), reduction="mean")
        grad_qx, grad_qw = torch.autograd.grad(loss, [qx, qw], retain_graph=False)
        act_score = torch.sum(torch.abs(grad_qx * (x - qx.detach()))).item()
        weight_score = torch.sum(torch.abs(grad_qw * (w - qw.detach()))).item()
        return float(act_score + weight_score)


def _options_by_group(rows: list[dict[str, Any]], selected_groups: set[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for row in rows:
        if row.get("fixed") or not row.get("supported", False):
            continue
        if row["group"] not in selected_groups:
            continue
        result.setdefault(row["group"], []).append(row["option"])
    return result


def _write_group_output_errors(
    cost_table: dict[str, Any],
    errors: dict[tuple[str, str], float],
    model_path: Path,
    num_groups_scored: int,
    num_samples: int,
    seqlen: int,
    device: str,
) -> dict[str, Any]:
    updated_rows = []
    for row in cost_table["rows"]:
        row = dict(row)
        key = (row["group"], row["option"])
        if key in errors:
            row["group_output_error"] = errors[key]
        elif row.get("fixed"):
            row["group_output_error"] = 0.0
        else:
            row.setdefault("group_output_error", None)
        updated_rows.append(row)

    updated = dict(cost_table)
    updated["rows"] = updated_rows
    summary = dict(updated.get("summary", {}))
    summary["group_output_error"] = {
        "status": "partial",
        "num_groups_scored": num_groups_scored,
        "num_samples": num_samples,
        "num_rows_scored": sum(row.get("group_output_error") is not None for row in updated_rows),
        "model_dir": str(model_path),
        "method": "local_linear_hook_proxy",
        "seqlen": seqlen,
        "device": device,
    }
    updated["summary"] = summary
    return updated


def _write_signroundv2_proxy(
    cost_table: dict[str, Any],
    scores: dict[tuple[str, str], float],
    model_path: Path,
    num_groups_scored: int,
    num_samples: int,
    seqlen: int,
    device: str,
) -> dict[str, Any]:
    updated_rows = []
    for row in cost_table["rows"]:
        row = dict(row)
        key = (row["group"], row["option"])
        if key in scores:
            row["signroundv2_proxy"] = scores[key]
        elif row.get("fixed"):
            row["signroundv2_proxy"] = 0.0
        else:
            row.setdefault("signroundv2_proxy", None)
        updated_rows.append(row)

    updated = dict(cost_table)
    updated["rows"] = updated_rows
    summary = dict(updated.get("summary", {}))
    summary["signroundv2_proxy"] = {
        "status": "partial",
        "num_groups_scored": num_groups_scored,
        "num_samples": num_samples,
        "num_rows_scored": sum(row.get("signroundv2_proxy") is not None for row in updated_rows),
        "model_dir": str(model_path),
        "method": "local_autoround_signroundv2_mix_score",
        "seqlen": seqlen,
        "device": device,
    }
    updated["summary"] = summary
    return updated


def _get_module(model: torch.nn.Module, module_name: str) -> torch.nn.Module:
    current: torch.nn.Module = model
    for part in module_name.split("."):
        if part.isdigit():
            current = current[int(part)]  # type: ignore[index]
        else:
            current = getattr(current, part)
    return current


def _load_tensor(model_path: Path, weight_map: dict[str, str], tensor_name: str) -> torch.Tensor:
    filename = weight_map[tensor_name]
    with safe_open(str(model_path / filename), framework="pt", device="cpu") as handle:
        return handle.get_tensor(tensor_name)


def _groups_by_name(group_map: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {group["name"]: group for group in group_map.get("groups", []) + group_map.get("fixed_groups", [])}


def _load_weight_map(model_path: Path) -> dict[str, str]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            return dict(json.load(f).get("weight_map", {}))
    single_file = model_path / "model.safetensors"
    if single_file.exists():
        with safe_open(str(single_file), framework="pt", device="cpu") as handle:
            return {key: single_file.name for key in handle.keys()}
    raise FileNotFoundError(f"No safetensors index or model.safetensors found in {model_path}")
