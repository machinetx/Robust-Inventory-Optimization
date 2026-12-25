"""Phase 8 Economic Value & Managerial Decision Analysis Package (RQ3).

Independent sibling package preserving all frozen Phase 0-7 directories and `src/` modules.
Provides runtime counterfactual scenario builders, shared resource pricing (budget/capacity
finite differences vs. Lagrangian shadow prices), tight-budget SKU priority diagnostics,
supplier valuation (MOQ & lead-time sensitivity + exact breakeven price premium), and
Cost-Service trade-off frontier evaluation on the 26-week CA_1 Validation period (200-225).
"""

from .diagnostics import (
    DEFAULT_PHASE8_SOLVER,
    RolloutAuditSummary,
    run_instant_lead_time_zero_rollout,
    run_validated_26w_rollout,
    validation_demand_only,
)
from .resource_pricing import (
    BUDGET_MULTIPLIERS,
    CAPACITY_MULTIPLIERS,
    build_tight_budget_sku_priority_table,
    run_resource_pricing_sweep,
    run_shadow_vs_finite_diff_audit,
)
from .scenarios import (
    VALIDATION_PERIODS,
    adjust_lead_time_steady_state,
    adjust_lost_sales_penalty,
    adjust_moq_ratio,
    adjust_purchase_price_premium,
    scale_budget,
    scale_capacity,
    scenario_average_unit_cost,
)
from .service_frontier import (
    EXTRA_PENALTY_GRID,
    GAMMA_KNOB_GRID,
    run_cost_service_frontier_study,
)
from .supplier_valuation import (
    LEAD_TIMES,
    MOQ_RATIOS,
    run_lead_time_sensitivity_sweep,
    run_moq_sensitivity_sweep,
    run_supplier_breakeven_premium_study,
)

__all__ = [
    "BUDGET_MULTIPLIERS",
    "CAPACITY_MULTIPLIERS",
    "DEFAULT_PHASE8_SOLVER",
    "EXTRA_PENALTY_GRID",
    "GAMMA_KNOB_GRID",
    "LEAD_TIMES",
    "MOQ_RATIOS",
    "RolloutAuditSummary",
    "VALIDATION_PERIODS",
    "adjust_lead_time_steady_state",
    "adjust_lost_sales_penalty",
    "adjust_moq_ratio",
    "adjust_purchase_price_premium",
    "build_tight_budget_sku_priority_table",
    "run_cost_service_frontier_study",
    "run_instant_lead_time_zero_rollout",
    "run_lead_time_sensitivity_sweep",
    "run_moq_sensitivity_sweep",
    "run_resource_pricing_sweep",
    "run_shadow_vs_finite_diff_audit",
    "run_supplier_breakeven_premium_study",
    "run_validated_26w_rollout",
    "scale_budget",
    "scale_capacity",
    "scenario_average_unit_cost",
    "validation_demand_only",
]
