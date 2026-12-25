"""Wagner-Whitin Dynamic Programming Verification Oracle (Phase 3C).

Offline mathematical oracle for uncapacitated single-SKU deterministic lot sizing.
Never imported by online execution or policy modules.
"""

from .wagner_whitin import (
    SpeculativeCostError,
    WagnerWhitinProblem,
    WagnerWhitinSolution,
    check_non_speculative,
    net_initial_inventory,
    solve_wagner_whitin,
)
from .enumeration import (
    EnumerationResult,
    enumerate_integer_actions,
    enumerate_regeneration_plans,
)
from .validation import (
    ORACLE_ABS_TOL,
    ORACLE_REL_TOL,
    ValidationReport,
    compare_objectives,
    recompute_plan_costs,
    validate_solution,
)

__all__ = [
    "ORACLE_ABS_TOL",
    "ORACLE_REL_TOL",
    "EnumerationResult",
    "SpeculativeCostError",
    "ValidationReport",
    "WagnerWhitinProblem",
    "WagnerWhitinSolution",
    "check_non_speculative",
    "compare_objectives",
    "enumerate_integer_actions",
    "enumerate_regeneration_plans",
    "net_initial_inventory",
    "recompute_plan_costs",
    "solve_wagner_whitin",
    "validate_solution",
]
