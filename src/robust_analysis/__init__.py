"""Phase 5 Robust Optimization Theory & Empirical Analysis Package.

Strictly isolated from frozen Phase 1-4 modules:
- `perfect_information`: Offline B6 Perfect Information Oracle strictly using `OracleContext`
  (never imports or touches online `DecisionContext`).
- `conservatism_gap`: Mathematical & exact empirical analysis of Conservatism Gap
  (sum_it max_z f_it(z) vs max_z sum_it f_it(z) vs sum_it f_it(0)).
- `diagnostics`: Crowding-out (high-Gamma tight-budget) & downside-demand FIFO deferral
  diagnostics on Phase 2 Engine trajectories.
"""

from .conservatism_gap import (
    ConservatismEvaluation,
    evaluate_conservatism_gap_cross_sku,
    evaluate_conservatism_gap_per_sku,
    simulate_trajectory_cost,
)
from .diagnostics import (
    compute_capacity_deferral_rows,
    compute_crowding_out_rows,
)
from .perfect_information import (
    B6OracleSolution,
    build_oracle_context,
    execute_b6_in_engine,
    load_validation_period_rows,
    solve_b6_perfect_information,
)

__all__ = [
    "B6OracleSolution",
    "ConservatismEvaluation",
    "build_oracle_context",
    "compute_capacity_deferral_rows",
    "compute_crowding_out_rows",
    "evaluate_conservatism_gap_cross_sku",
    "evaluate_conservatism_gap_per_sku",
    "execute_b6_in_engine",
    "load_validation_period_rows",
    "simulate_trajectory_cost",
    "solve_b6_perfect_information",
]
