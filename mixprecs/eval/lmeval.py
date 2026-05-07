"""lm-eval-harness integration for MixPrecs Stage 1.

This module evaluates either the original HF CausalLM or a MixPrecs
fake-quant plan using lm-eval. Plan mode is still a research proxy: it wraps
selected ``torch.nn.Linear`` modules with local fake quantization before
handing the model object to lm-eval's HFLM adapter.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from mixprecs.eval.ppl import apply_fake_quant_plan
from mixprecs.planner.ir import PrecisionPlan


def evaluate_lmeval(
    model_dir: str | Path,
    tasks: list[str],
    output_path: str | Path,
    plan_path: str | Path | None = None,
    device: str = "cuda:0",
    batch_size: str | int = 1,
    limit: int | float | None = None,
    dtype: str = "auto",
    num_fewshot: int | None = None,
    trust_remote_code: bool = True,
    log_samples: bool = False,
) -> dict[str, Any]:
    """Run lm-eval tasks on a local model, optionally with a MixPrecs plan."""

    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("lm-eval, transformers, and torch are required for eval-lmeval") from exc

    model_path = Path(model_dir)
    output_file = Path(output_path)
    torch_dtype = _resolve_dtype(dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device)

    plan_summary: dict[str, Any] | None = None
    if plan_path:
        plan = PrecisionPlan.from_dict(_load_json(Path(plan_path)))
        plan_summary = apply_fake_quant_plan(model, plan)

    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        device=device,
        dtype=torch_dtype,
        batch_size=batch_size,
        trust_remote_code=trust_remote_code,
    )

    try:
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=tasks,
            batch_size=batch_size,
            limit=limit,
            num_fewshot=num_fewshot,
            log_samples=log_samples,
            confirm_run_unsafe_code=True,
        )
        payload = {
            "model_dir": str(model_path),
            "plan_path": str(plan_path) if plan_path else None,
            "mode": "plan_fake_quant_proxy" if plan_path else "baseline",
            "tasks": tasks,
            "limit": limit,
            "num_fewshot": num_fewshot,
            "batch_size": batch_size,
            "device": device,
            "dtype": str(torch_dtype).replace("torch.", ""),
            "plan_summary": plan_summary,
            "results": _json_safe(results),
            "summary": summarize_lmeval_results(results),
            "note": (
                "Plan mode uses MixPrecs local fake-quant Linear wrappers; use backend export "
                "for final kernel/runtime accuracy."
            )
            if plan_path
            else None,
        }
    finally:
        del lm
        del model
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    return payload


def summarize_lmeval_results(results: dict[str, Any]) -> dict[str, Any]:
    """Extract common accuracy metrics from lm-eval's full result payload."""

    summary: dict[str, Any] = {}
    task_results = results.get("results", {})
    for task, metrics in task_results.items():
        task_summary: dict[str, Any] = {}
        for key, value in metrics.items():
            metric_name = key.split(",", 1)[0]
            if metric_name in {"acc_norm", "acc", "exact_match", "f1"} and _is_number(value):
                task_summary[metric_name] = float(value)
        if task_summary:
            preferred = (
                task_summary.get("acc_norm")
                if "acc_norm" in task_summary
                else task_summary.get("acc")
                if "acc" in task_summary
                else next(iter(task_summary.values()))
            )
            task_summary["primary"] = preferred
            summary[task] = task_summary
    if summary:
        primary_values = [item["primary"] for item in summary.values() if _is_number(item.get("primary"))]
        if primary_values:
            summary["_average_primary"] = sum(primary_values) / len(primary_values)
    return summary


def write_lmeval_csv(json_paths: list[str | Path], output_path: str | Path) -> None:
    """Create a compact task x model CSV from eval-lmeval JSON outputs."""

    rows: list[dict[str, Any]] = []
    tasks: set[str] = set()
    for path in json_paths:
        payload = _load_json(Path(path))
        label = _label_from_payload(payload, Path(path))
        summary = payload.get("summary", {})
        row: dict[str, Any] = {
            "label": label,
            "mode": payload.get("mode"),
            "plan_path": payload.get("plan_path"),
            "limit": payload.get("limit"),
            "average_primary": summary.get("_average_primary"),
        }
        for task, metrics in summary.items():
            if task.startswith("_"):
                continue
            tasks.add(task)
            row[f"{task}_primary"] = metrics.get("primary")
            row[f"{task}_acc"] = metrics.get("acc")
            row[f"{task}_acc_norm"] = metrics.get("acc_norm")
        rows.append(row)

    ordered_tasks = sorted(tasks)
    fieldnames = ["label", "mode", "plan_path", "limit", "average_primary"]
    for task in ordered_tasks:
        fieldnames.extend([f"{task}_primary", f"{task}_acc", f"{task}_acc_norm"])

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        f.write(",".join(fieldnames) + "\n")
        for row in rows:
            values = [_csv_cell(row.get(field)) for field in fieldnames]
            f.write(",".join(values) + "\n")


def _label_from_payload(payload: dict[str, Any], path: Path) -> str:
    plan_path = payload.get("plan_path")
    if not plan_path:
        return "baseline"
    return Path(plan_path).stem


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    text = f"{value:.8g}" if isinstance(value, float) else str(value)
    if any(char in text for char in [",", "\"", "\n"]):
        text = "\"" + text.replace("\"", "\"\"") + "\""
    return text


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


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


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
