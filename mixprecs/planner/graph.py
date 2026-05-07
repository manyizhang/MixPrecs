"""Dense LLM graph grouping utilities for Stage 1.

This module intentionally avoids loading model weights. It reads Hugging Face
config and safetensors index metadata, then groups known projection modules
into qkv / o / gate_up / down precision groups.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DENSE_LLM_GROUP_RULES = {
    "qkv": ("q_proj", "k_proj", "v_proj"),
    "o": ("o_proj",),
    "gate_up": ("gate_proj", "up_proj"),
    "down": ("down_proj",),
}

_LAYER_WEIGHT_RE = re.compile(r"^(?P<prefix>model\.layers\.(?P<layer>\d+)\.).*\.weight$")


@dataclass(frozen=True)
class ModuleInfo:
    name: str
    weight_name: str
    shape: list[int] | None = None
    num_params: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class PrecisionGroupInfo:
    name: str
    kind: str
    layer: int | None
    modules: list[ModuleInfo]
    num_params: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "name": self.name,
            "kind": self.kind,
            "layer": self.layer,
            "modules": [module.to_dict() for module in self.modules],
            "metadata": self.metadata,
        }
        if self.num_params is not None:
            payload["num_params"] = self.num_params
        return payload


def build_group_map_from_model_dir(model_dir: str | Path) -> dict[str, Any]:
    model_path = Path(model_dir)
    config = _load_json(model_path / "config.json")
    weight_map = _load_weight_map(model_path)
    shapes = _load_safetensors_shapes(model_path, weight_map)

    groups = _build_dense_groups(weight_map, shapes)
    fixed = _build_fixed_groups(weight_map, shapes)

    return {
        "model_dir": str(model_path),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "groups": [group.to_dict() for group in groups],
        "fixed_groups": [group.to_dict() for group in fixed],
        "summary": {
            "num_groups": len(groups),
            "num_fixed_groups": len(fixed),
            "num_layers_with_groups": len({group.layer for group in groups if group.layer is not None}),
            "group_kinds": sorted({group.kind for group in groups}),
            "total_group_params": sum(group.num_params or 0 for group in groups),
            "total_fixed_params": sum(group.num_params or 0 for group in fixed),
        },
    }


def _build_dense_groups(weight_map: dict[str, str], shapes: dict[str, list[int]]) -> list[PrecisionGroupInfo]:
    module_names = sorted(_module_name_from_weight(name) for name in weight_map if name.endswith(".weight"))
    module_set = set(module_names)
    layer_ids = sorted(_extract_layer_id(module) for module in module_names if _extract_layer_id(module) is not None)
    layer_ids = sorted(set(layer_ids))

    groups: list[PrecisionGroupInfo] = []
    for layer_id in layer_ids:
        prefix = f"model.layers.{layer_id}"
        specs = {
            "qkv": [f"{prefix}.self_attn.{suffix}" for suffix in DENSE_LLM_GROUP_RULES["qkv"]],
            "o": [f"{prefix}.self_attn.{suffix}" for suffix in DENSE_LLM_GROUP_RULES["o"]],
            "gate_up": [f"{prefix}.mlp.{suffix}" for suffix in DENSE_LLM_GROUP_RULES["gate_up"]],
            "down": [f"{prefix}.mlp.{suffix}" for suffix in DENSE_LLM_GROUP_RULES["down"]],
        }
        for kind, expected_modules in specs.items():
            present_modules = [module for module in expected_modules if module in module_set]
            if not present_modules:
                continue
            modules = [_module_info(module, shapes) for module in present_modules]
            groups.append(
                PrecisionGroupInfo(
                    name=f"{prefix}.{_group_name_suffix(kind)}",
                    kind=kind,
                    layer=layer_id,
                    modules=modules,
                    num_params=_sum_known_params(modules),
                    metadata={"complete": len(present_modules) == len(expected_modules)},
                )
            )
    return groups


def _build_fixed_groups(weight_map: dict[str, str], shapes: dict[str, list[int]]) -> list[PrecisionGroupInfo]:
    fixed = []
    for module_name, kind in (("model.embed_tokens", "embed_tokens"), ("lm_head", "lm_head")):
        if f"{module_name}.weight" not in weight_map:
            continue
        modules = [_module_info(module_name, shapes)]
        fixed.append(
            PrecisionGroupInfo(
                name=module_name,
                kind=kind,
                layer=None,
                modules=modules,
                num_params=_sum_known_params(modules),
                metadata={"fixed_precision": "W16A16"},
            )
        )
    return fixed


def _module_info(module_name: str, shapes: dict[str, list[int]]) -> ModuleInfo:
    weight_name = f"{module_name}.weight"
    shape = shapes.get(weight_name)
    return ModuleInfo(
        name=module_name,
        weight_name=weight_name,
        shape=shape,
        num_params=math.prod(shape) if shape else None,
    )


def _sum_known_params(modules: list[ModuleInfo]) -> int | None:
    if any(module.num_params is None for module in modules):
        return None
    return sum(module.num_params or 0 for module in modules)


def _group_name_suffix(kind: str) -> str:
    return {
        "qkv": "attn.qkv",
        "o": "attn.o",
        "gate_up": "mlp.gate_up",
        "down": "mlp.down",
    }[kind]


def _extract_layer_id(module_name: str) -> int | None:
    match = _LAYER_WEIGHT_RE.match(f"{module_name}.weight")
    if not match:
        return None
    return int(match.group("layer"))


def _module_name_from_weight(weight_name: str) -> str:
    return weight_name[: -len(".weight")]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_weight_map(model_path: Path) -> dict[str, str]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        payload = _load_json(index_path)
        return dict(payload.get("weight_map", {}))

    single_file = model_path / "model.safetensors"
    if single_file.exists():
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise RuntimeError("safetensors is required to inspect model.safetensors") from exc
        with safe_open(str(single_file), framework="pt", device="cpu") as handle:
            return {key: single_file.name for key in handle.keys()}

    raise FileNotFoundError(f"No safetensors index or single safetensors file found in {model_path}")


def _load_safetensors_shapes(model_path: Path, weight_map: dict[str, str]) -> dict[str, list[int]]:
    try:
        from safetensors import safe_open
    except ImportError:
        return {}

    by_file: dict[str, list[str]] = {}
    for tensor_name, filename in weight_map.items():
        by_file.setdefault(filename, []).append(tensor_name)

    shapes: dict[str, list[int]] = {}
    for filename, tensor_names in by_file.items():
        path = model_path / filename
        if not path.exists():
            continue
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for tensor_name in tensor_names:
                if tensor_name not in handle.keys():
                    continue
                try:
                    shape = list(handle.get_slice(tensor_name).get_shape())
                except AttributeError:
                    shape = list(handle.get_tensor(tensor_name).shape)
                shapes[tensor_name] = shape
    return shapes
