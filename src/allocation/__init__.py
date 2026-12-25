"""Public Phase 3B shared-resource allocation API (R1 and R2)."""

from .contracts import (
    AllocationConfig,
    AllocationRecord,
    AllocationResult,
    AllocationSummary,
    CapacityWaveProjection,
)
from .diagnostics import Allocator, ExecutablePolicy, allocate, make_executable_policy
from .marginal_value import SkuValueModel, evaluate_value_curve
from .capacity import ProjectedCapacityModel, project_receiving_waves

__all__ = [
    "AllocationConfig",
    "AllocationRecord",
    "AllocationResult",
    "AllocationSummary",
    "CapacityWaveProjection",
    "Allocator",
    "ExecutablePolicy",
    "ProjectedCapacityModel",
    "SkuValueModel",
    "allocate",
    "make_executable_policy",
    "evaluate_value_curve",
    "project_receiving_waves",
]
