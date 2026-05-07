"""Framework-neutral intermediate representation for MixPrecs plans."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TensorQuantSpec:
    dtype: str
    bits: int | None = None
    granularity: str | None = None
    group_size: int | None = None
    scale_dtype: str | None = None
    zero_point: bool | None = None
    dynamic: bool | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TensorQuantSpec":
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class BackendStatus:
    fake_quant: str = "unknown"
    export: str = "unknown"
    runtime_kernel: str = "unknown"
    runtime_profile: str = "unknown"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "BackendStatus":
        return cls(**(payload or {}))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrecisionOption:
    name: str
    display: str
    weight: TensorQuantSpec
    activation: TensorQuantSpec
    backend_status: BackendStatus = field(default_factory=BackendStatus)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PrecisionOption":
        return cls(
            name=payload["name"],
            display=payload.get("display", payload["name"]),
            weight=TensorQuantSpec.from_dict(payload["weight"]),
            activation=TensorQuantSpec.from_dict(payload["activation"]),
            backend_status=BackendStatus.from_dict(payload.get("backend_status")),
            metadata=payload.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display": self.display,
            "weight": self.weight.to_dict(),
            "activation": self.activation.to_dict(),
            "backend_status": self.backend_status.to_dict(),
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class PrecisionPlanGroup:
    name: str
    modules: list[str]
    precision: str
    option: PrecisionOption
    num_params: int | None = None
    effective_bpw: float | None = None
    weight_memory_mb: float | None = None
    group_output_error: float | None = None
    support_level: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PrecisionPlanGroup":
        return cls(
            name=payload["name"],
            modules=list(payload["modules"]),
            precision=payload["precision"],
            option=PrecisionOption.from_dict(payload["option"]),
            num_params=payload.get("num_params"),
            effective_bpw=payload.get("effective_bpw"),
            weight_memory_mb=payload.get("weight_memory_mb"),
            group_output_error=payload.get("group_output_error"),
            support_level=payload.get("support_level", "unknown"),
            metadata=payload.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "name": self.name,
            "modules": self.modules,
            "precision": self.precision,
            "option": self.option.to_dict(),
            "support_level": self.support_level,
            "metadata": self.metadata,
        }
        for key in ("num_params", "effective_bpw", "weight_memory_mb", "group_output_error"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        return payload


@dataclass(frozen=True)
class PrecisionPlan:
    model: str | None
    groups: list[PrecisionPlanGroup]
    target: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PrecisionPlan":
        groups_payload = payload.get("groups", [])
        if isinstance(groups_payload, dict):
            groups_payload = [
                {"name": name, **group_payload}
                for name, group_payload in groups_payload.items()
            ]
        return cls(
            model=payload.get("model"),
            groups=[PrecisionPlanGroup.from_dict(group) for group in groups_payload],
            target=payload.get("target", {}),
            summary=payload.get("summary", {}),
            metadata=payload.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "target": self.target,
            "summary": self.summary,
            "metadata": self.metadata,
            "groups": [group.to_dict() for group in self.groups],
        }

    def module_to_group(self) -> dict[str, PrecisionPlanGroup]:
        mapping: dict[str, PrecisionPlanGroup] = {}
        for group in self.groups:
            for module in group.modules:
                mapping[module] = group
        return mapping
