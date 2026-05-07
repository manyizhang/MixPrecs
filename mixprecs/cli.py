"""Small CLI for Stage 1 planner plumbing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mixprecs.eval.lmeval import evaluate_lmeval, write_lmeval_csv
from mixprecs.eval.ppl import evaluate_ppl
from mixprecs.planner.capability import BackendCapability
from mixprecs.planner.control import build_positional_control_plan
from mixprecs.planner.cost import build_cost_table, load_precision_options
from mixprecs.planner.export_autoround import export_autoround_layer_config
from mixprecs.planner.export_msmodelslim import export_msmodelslim_config
from mixprecs.planner.export_neural_compressor import export_neural_compressor_config
from mixprecs.planner.graph import build_group_map_from_model_dir
from mixprecs.planner.ir import PrecisionPlan
from mixprecs.planner.search import search_plan_from_cost_table
from mixprecs.planner.sensitivity import add_group_output_error, add_signroundv2_proxy, add_weight_reconstruction_error


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def _load_prompts(path: Path) -> list[str]:
    payload = _load_json(path)
    prompts = payload.get("prompts", payload)
    if not isinstance(prompts, list) or not all(isinstance(item, str) for item in prompts):
        raise ValueError(f"Prompt file must be a JSON list or contain a string list under 'prompts': {path}")
    return prompts


def validate_plan(args: argparse.Namespace) -> None:
    capability = BackendCapability.from_dict(_load_json(args.capability))
    plan = PrecisionPlan.from_dict(_load_json(args.plan))
    report = capability.validate_plan(plan).to_dict()
    _write_json(args.output, report)


def export_plan(args: argparse.Namespace) -> None:
    plan = PrecisionPlan.from_dict(_load_json(args.plan))
    if args.target == "autoround":
        payload = export_autoround_layer_config(plan)
    elif args.target == "msmodelslim":
        payload = export_msmodelslim_config(plan)
    elif args.target == "neural_compressor":
        payload = export_neural_compressor_config(plan)
    else:
        raise ValueError(f"Unsupported target: {args.target}")
    _write_json(args.output, payload)


def group_model(args: argparse.Namespace) -> None:
    payload = build_group_map_from_model_dir(args.model)
    _write_json(args.output, payload)


def build_cost(args: argparse.Namespace) -> None:
    group_map = _load_json(args.group_map)
    precision_options = load_precision_options(_load_json(args.precision_options))
    capability = BackendCapability.from_dict(_load_json(args.capability))
    payload = build_cost_table(
        group_map,
        precision_options,
        capability,
        include_fixed=not args.exclude_fixed,
    ).to_dict()
    _write_json(args.output, payload)


def search_plan(args: argparse.Namespace) -> None:
    cost_table = _load_json(args.cost_table)
    precision_options = load_precision_options(_load_json(args.precision_options))
    plan = search_plan_from_cost_table(
        cost_table,
        precision_options,
        target_bpw=args.target_bpw,
        error_field=args.error_field,
    )
    _write_json(args.output, plan.to_dict())


def build_control_plan(args: argparse.Namespace) -> None:
    cost_table = _load_json(args.cost_table)
    precision_options = load_precision_options(_load_json(args.precision_options))
    plan = build_positional_control_plan(
        cost_table,
        precision_options,
        target_bpw=args.target_bpw,
        strategy=args.strategy,
        base_option=args.base_option,
        rollback_option=args.rollback_option,
    )
    _write_json(args.output, plan.to_dict())


def compute_weight_error(args: argparse.Namespace) -> None:
    cost_table = _load_json(args.cost_table)
    group_map = _load_json(args.group_map)
    precision_options = load_precision_options(_load_json(args.precision_options))
    payload = add_weight_reconstruction_error(
        cost_table,
        group_map,
        precision_options,
        model_dir=args.model,
        max_groups=args.max_groups,
    )
    _write_json(args.output, payload)


def compute_group_output_error(args: argparse.Namespace) -> None:
    cost_table = _load_json(args.cost_table)
    group_map = _load_json(args.group_map)
    precision_options = load_precision_options(_load_json(args.precision_options))
    prompts = _load_prompts(args.prompt_file) if args.prompt_file else args.prompt
    prompts = prompts or [
        "The quick brown fox jumps over the lazy dog.",
        "Qwen is a large language model for reasoning and coding.",
    ]
    payload = add_group_output_error(
        cost_table,
        group_map,
        precision_options,
        model_dir=args.model,
        prompts=prompts,
        max_groups=args.max_groups,
        max_samples=args.max_samples,
        seqlen=args.seqlen,
        device=args.device,
    )
    _write_json(args.output, payload)


def compute_signroundv2_proxy(args: argparse.Namespace) -> None:
    cost_table = _load_json(args.cost_table)
    group_map = _load_json(args.group_map)
    precision_options = load_precision_options(_load_json(args.precision_options))
    prompts = _load_prompts(args.prompt_file) if args.prompt_file else args.prompt
    prompts = prompts or [
        "The quick brown fox jumps over the lazy dog.",
        "Qwen is a large language model for reasoning and coding.",
    ]
    payload = add_signroundv2_proxy(
        cost_table,
        group_map,
        precision_options,
        model_dir=args.model,
        prompts=prompts,
        max_groups=args.max_groups,
        max_samples=args.max_samples,
        seqlen=args.seqlen,
        device=args.device,
    )
    _write_json(args.output, payload)


def eval_ppl(args: argparse.Namespace) -> None:
    payload = evaluate_ppl(
        model_dir=args.model,
        data_path=args.data,
        plan_path=args.plan,
        device=args.device,
        seqlen=args.seqlen,
        max_samples=args.max_samples,
        dtype=args.dtype,
    )
    _write_json(args.output, payload)


def eval_lmeval(args: argparse.Namespace) -> None:
    evaluate_lmeval(
        model_dir=args.model,
        tasks=args.tasks,
        output_path=args.output,
        plan_path=args.plan,
        device=args.device,
        batch_size=args.batch_size,
        limit=_parse_limit(args.limit),
        dtype=args.dtype,
        num_fewshot=args.num_fewshot,
        trust_remote_code=not args.no_trust_remote_code,
        log_samples=args.log_samples,
    )


def summarize_lmeval(args: argparse.Namespace) -> None:
    write_lmeval_csv(args.inputs, args.output)


def _parse_limit(value: str | None) -> int | float | None:
    if value is None:
        return None
    parsed = float(value)
    if parsed.is_integer() and "." not in value:
        return int(parsed)
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mixprecs", description="MixPrecs Stage 1 planner utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-plan", help="Validate a precision plan against backend capability")
    validate.add_argument("--plan", type=Path, required=True)
    validate.add_argument("--capability", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.set_defaults(func=validate_plan)

    export = subparsers.add_parser("export", help="Export a precision plan to a backend config")
    export.add_argument("--plan", type=Path, required=True)
    export.add_argument("--target", choices=["autoround", "msmodelslim", "neural_compressor"], required=True)
    export.add_argument("--output", type=Path, required=True)
    export.set_defaults(func=export_plan)

    group = subparsers.add_parser("group-model", help="Build dense LLM precision groups from a local model dir")
    group.add_argument("--model", type=Path, required=True)
    group.add_argument("--output", type=Path, required=True)
    group.set_defaults(func=group_model)

    cost = subparsers.add_parser("build-cost-table", help="Build group x precision cost table")
    cost.add_argument("--group-map", type=Path, required=True)
    cost.add_argument("--precision-options", type=Path, required=True)
    cost.add_argument("--capability", type=Path, required=True)
    cost.add_argument("--output", type=Path, required=True)
    cost.add_argument("--exclude-fixed", action="store_true")
    cost.set_defaults(func=build_cost)

    search = subparsers.add_parser("search-plan", help="Generate a precision plan from a cost table")
    search.add_argument("--cost-table", type=Path, required=True)
    search.add_argument("--precision-options", type=Path, required=True)
    search.add_argument("--target-bpw", type=float, required=True)
    search.add_argument("--output", type=Path, required=True)
    search.add_argument("--error-field", default="group_output_error")
    search.set_defaults(func=search_plan)

    control = subparsers.add_parser(
        "build-control-plan",
        help="Generate a proxy-free front/back positional rollback control plan",
    )
    control.add_argument("--cost-table", type=Path, required=True)
    control.add_argument("--precision-options", type=Path, required=True)
    control.add_argument("--target-bpw", type=float, required=True)
    control.add_argument("--strategy", choices=["front", "back"], required=True)
    control.add_argument("--output", type=Path, required=True)
    control.add_argument("--base-option", default="W4A8_INT")
    control.add_argument("--rollback-option", default="W8A8_INT")
    control.set_defaults(func=build_control_plan)

    weight_error = subparsers.add_parser(
        "compute-weight-error",
        help="Add weight reconstruction error to a cost table",
    )
    weight_error.add_argument("--cost-table", type=Path, required=True)
    weight_error.add_argument("--group-map", type=Path, required=True)
    weight_error.add_argument("--precision-options", type=Path, required=True)
    weight_error.add_argument("--output", type=Path, required=True)
    weight_error.add_argument("--model", type=Path, default=None)
    weight_error.add_argument("--max-groups", type=int, default=None)
    weight_error.set_defaults(func=compute_weight_error)

    group_error = subparsers.add_parser(
        "compute-group-output-error",
        help="Add local hook-based group output error to a cost table",
    )
    group_error.add_argument("--cost-table", type=Path, required=True)
    group_error.add_argument("--group-map", type=Path, required=True)
    group_error.add_argument("--precision-options", type=Path, required=True)
    group_error.add_argument("--model", type=Path, required=True)
    group_error.add_argument("--output", type=Path, required=True)
    group_error.add_argument("--max-groups", type=int, required=True)
    group_error.add_argument("--max-samples", type=int, default=1)
    group_error.add_argument("--seqlen", type=int, default=128)
    group_error.add_argument("--device", default="cuda:0")
    group_error.add_argument("--prompt", action="append", default=None)
    group_error.add_argument("--prompt-file", type=Path, default=None)
    group_error.set_defaults(func=compute_group_output_error)

    signround_proxy = subparsers.add_parser(
        "compute-signroundv2-proxy",
        help="Add AutoRound SignRound-v2 style proxy to a cost table",
    )
    signround_proxy.add_argument("--cost-table", type=Path, required=True)
    signround_proxy.add_argument("--group-map", type=Path, required=True)
    signround_proxy.add_argument("--precision-options", type=Path, required=True)
    signround_proxy.add_argument("--model", type=Path, required=True)
    signround_proxy.add_argument("--output", type=Path, required=True)
    signround_proxy.add_argument("--max-groups", type=int, required=True)
    signround_proxy.add_argument("--max-samples", type=int, default=1)
    signround_proxy.add_argument("--seqlen", type=int, default=128)
    signround_proxy.add_argument("--device", default="cuda:0")
    signround_proxy.add_argument("--prompt", action="append", default=None)
    signround_proxy.add_argument("--prompt-file", type=Path, default=None)
    signround_proxy.set_defaults(func=compute_signroundv2_proxy)

    ppl = subparsers.add_parser(
        "eval-ppl",
        help="Evaluate CausalLM perplexity on local txt/json/jsonl data",
    )
    ppl.add_argument("--model", type=Path, required=True)
    ppl.add_argument("--data", type=Path, required=True)
    ppl.add_argument("--output", type=Path, required=True)
    ppl.add_argument("--plan", type=Path, default=None)
    ppl.add_argument("--device", default="cuda:0")
    ppl.add_argument("--seqlen", type=int, default=2048)
    ppl.add_argument("--max-samples", type=int, default=128)
    ppl.add_argument("--dtype", choices=["auto", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"], default="auto")
    ppl.set_defaults(func=eval_ppl)

    lmeval = subparsers.add_parser(
        "eval-lmeval",
        help="Evaluate HF CausalLM or a MixPrecs fake-quant plan with lm-eval",
    )
    lmeval.add_argument("--model", type=Path, required=True)
    lmeval.add_argument("--tasks", nargs="+", required=True)
    lmeval.add_argument("--output", type=Path, required=True)
    lmeval.add_argument("--plan", type=Path, default=None)
    lmeval.add_argument("--device", default="cuda:0")
    lmeval.add_argument("--batch-size", default="1")
    lmeval.add_argument("--limit", default=None)
    lmeval.add_argument("--num-fewshot", type=int, default=None)
    lmeval.add_argument("--dtype", choices=["auto", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"], default="auto")
    lmeval.add_argument("--no-trust-remote-code", action="store_true")
    lmeval.add_argument("--log-samples", action="store_true")
    lmeval.set_defaults(func=eval_lmeval)

    lmeval_csv = subparsers.add_parser(
        "summarize-lmeval",
        help="Build a compact CSV from eval-lmeval JSON outputs",
    )
    lmeval_csv.add_argument("--inputs", nargs="+", type=Path, required=True)
    lmeval_csv.add_argument("--output", type=Path, required=True)
    lmeval_csv.set_defaults(func=summarize_lmeval)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
