"""Phase 6 Lagrangian Relaxation & SKU-Level Decomposition Package.

Provides serial build-once / update-only SKU subproblem decomposition, Polyak subgradient
ascent with adaptive step decay, pure-heuristic anti-crowding-out Primal Feasibility
Recovery, and Phase 2 Engine-compatible rolling-horizon execution.
"""

from .contracts import (
    IterationRecord,
    LagrangianConfig,
    LagrangianDiagnostics,
    LagrangianSolution,
    Multipliers,
    PrimalRecoveryResult,
    SubproblemResult,
)
from .lagrangian import solve_lagrangian_decomposition
from .recovery import (
    evaluate_primal_solution,
    evaluate_sku_exact,
    precompute_beta_table,
    recover_feasible_solution,
)
from .rolling_policy import (
    LagrangianRollingPolicy,
    LagrangianRollingStep,
    make_lagrangian_policy,
)
from .subgradient import (
    SubgradientInfo,
    compute_subgradient,
    polyak_multiplier_update,
)
from .subproblem import (
    SKUSubproblemPool,
    SKUSubproblemSolver,
    compute_lagrangian_constant,
)
from .validation import (
    make_uncoupled_problem,
    verify_model_reuse_invariance,
    verify_subproblem_ww_degeneration,
    verify_weak_duality_against_monolithic,
    verify_zero_multiplier_separability,
)

__all__ = [
    "IterationRecord",
    "LagrangianConfig",
    "LagrangianDiagnostics",
    "LagrangianRollingPolicy",
    "LagrangianRollingStep",
    "LagrangianSolution",
    "Multipliers",
    "PrimalRecoveryResult",
    "SKUSubproblemPool",
    "SKUSubproblemSolver",
    "SubgradientInfo",
    "SubproblemResult",
    "compute_lagrangian_constant",
    "compute_subgradient",
    "evaluate_primal_solution",
    "evaluate_sku_exact",
    "make_lagrangian_policy",
    "make_uncoupled_problem",
    "polyak_multiplier_update",
    "precompute_beta_table",
    "recover_feasible_solution",
    "solve_lagrangian_decomposition",
    "verify_model_reuse_invariance",
    "verify_subproblem_ww_degeneration",
    "verify_weak_duality_against_monolithic",
    "verify_zero_multiplier_separability",
]
