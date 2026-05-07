"""Backend capability validation for framework-neutral plans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mixprecs.planner.ir import PrecisionPlan, PrecisionPlanGroup


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    group: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "group": self.group, "message": self.message}


@dataclass(frozen=True)
class ValidationReport:
    status: str
    issues: list[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "issues": [issue.to_dict() for issue in self.issues]}


@dataclass(frozen=True)
class BackendCapability:
    name: str
    target_runtime: str = "unknown"
    rules: dict[str, Any] = field(default_factory=dict)
    supported_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    shape_rules: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BackendCapability":
        backend = payload.get("backend", {})
        return cls(
            name=backend.get("name", payload.get("name", "unknown")),
            target_runtime=backend.get("target_runtime", payload.get("target_runtime", "unknown")),
            rules=payload.get("rules", {}),
            supported_options=payload.get("supported_options", {}),
            shape_rules=payload.get("shape_rules", {}),
        )

    def validate_group(self, group: PrecisionPlanGroup) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        option_rule = self.supported_options.get(group.option.name)
        if option_rule is None:
            issues.append(ValidationIssue("error", group.name, f"option {group.option.name} is not declared"))
            return issues

        if option_rule.get("runtime") is False and group.support_level == "runtime_supported":
            issues.append(
                ValidationIssue("error", group.name, f"option {group.option.name} is marked runtime unsupported")
            )

        if option_rule.get("fake_quant") is False:
            issues.append(
                ValidationIssue("error", group.name, f"option {group.option.name} is marked fake-quant unsupported")
            )

        required_group_size = self.shape_rules.get("default_group_size")
        actual_group_size = group.option.weight.group_size
        if required_group_size and actual_group_size and actual_group_size != required_group_size:
            issues.append(
                ValidationIssue(
                    "warning",
                    group.name,
                    f"weight group_size {actual_group_size} differs from capability default {required_group_size}",
                )
            )

        return issues

    def validate_plan(self, plan: PrecisionPlan) -> ValidationReport:
        issues: list[ValidationIssue] = []
        for group in plan.groups:
            issues.extend(self.validate_group(group))

        module_to_group = plan.module_to_group()
        if self.rules.get("qkv_same_precision"):
            issues.extend(_validate_same_precision(module_to_group, ("q_proj", "k_proj", "v_proj"), "qkv"))
        if self.rules.get("gate_up_same_precision"):
            issues.extend(_validate_same_precision(module_to_group, ("gate_proj", "up_proj"), "gate_up"))

        status = "failed" if any(issue.severity == "error" for issue in issues) else "success"
        return ValidationReport(status=status, issues=issues)


def _validate_same_precision(
    module_to_group: dict[str, PrecisionPlanGroup],
    module_suffixes: tuple[str, ...],
    group_label: str,
) -> list[ValidationIssue]:
    by_layer: dict[str, set[str]] = {}
    for module, group in module_to_group.items():
        for suffix in module_suffixes:
            if module.endswith(suffix):
                layer_prefix = module[: -len(suffix)]
                by_layer.setdefault(layer_prefix, set()).add(group.option.name)
    issues = []
    for layer_prefix, precisions in by_layer.items():
        if len(precisions) > 1:
            issues.append(
                ValidationIssue(
                    "error",
                    layer_prefix.rstrip("."),
                    f"{group_label} modules use different precision options: {sorted(precisions)}",
                )
            )
    return issues
