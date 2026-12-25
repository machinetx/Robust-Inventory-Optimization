"""Phase 4 Optimization Package: Deterministic MILP (B4) and Bertsimas-Sim Robust MILP (B5).

Uses Gurobi (gurobipy) via silent local environments without printing license details.
Strictly consumes `DecisionContext` ([t-24, t-1] history) for online rolling decisions.
"""

from .contracts import (
    ForecastHorizon,
    MILPProblemInput,
    MILPSolution,
    OptimizationConfig,
    SolveDiagnostics,
    SolverConfig,
)
from .forecast_inputs import build_forecast_from_context, build_milp_input_from_context
from .deterministic_milp import (
    solve_deterministic_milp,
    solve_simplified_lot_sizing_milp,
)
from .robust_milp import (
    enumerate_budget_vertices,
    solve_robust_milp,
    solve_robust_milp_vertex_enumeration,
)
from .rolling_policy import MILPRollingPolicy, make_milp_policy
from .validation import (
    verify_gamma_monotonicity,
    verify_order_legality,
    verify_robust_duality_against_vertices,
    verify_ww_oracle_match,
)

__all__ = [
    "ForecastHorizon",
    "MILPProblemInput",
    "MILPRollingPolicy",
    "MILPSolution",
    "OptimizationConfig",
    "SolveDiagnostics",
    "SolverConfig",
    "build_forecast_from_context",
    "build_milp_input_from_context",
    "enumerate_budget_vertices",
    "make_milp_policy",
    "solve_deterministic_milp",
    "solve_robust_milp",
    "solve_robust_milp_vertex_enumeration",
    "solve_simplified_lot_sizing_milp",
    "verify_gamma_monotonicity",
    "verify_order_legality",
    "verify_robust_duality_against_vertices",
    "verify_ww_oracle_match",
]
