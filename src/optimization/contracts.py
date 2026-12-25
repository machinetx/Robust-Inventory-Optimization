"""Immutable contracts for Phase 4 MILP models (B4 Deterministic & B5 Robust)."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from src.simulation.accounting import Terminal
from src.simulation.state import BACK, LOST, Product, check, scalar


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Standardized Gurobi solver configuration (no license details exposed)."""

    mip_gap: float = 1e-4
    time_limit_seconds: float = 30.0
    threads: int = 1
    seed: int = 42
    output_flag: int = 0
    feasibility_tol: float = 1e-9
    int_feas_tol: float = 1e-9
    optimality_tol: float = 1e-9

    def __post_init__(self) -> None:
        scalar(self.mip_gap, "mip_gap")
        scalar(self.time_limit_seconds, "time_limit_seconds", positive=True)
        check(isinstance(self.threads, int) and self.threads >= 1, "threads >= 1 required")
        check(isinstance(self.seed, int) and self.seed >= 0, "seed >= 0 required")
        check(self.output_flag in (0, 1), "output_flag must be 0 or 1")


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    """High-level configuration for B4 (Deterministic) or B5 (Bertsimas-Sim Robust) MILP."""

    policy_id: str = "B4"
    horizon: int = 8
    fulfillment_mode: str = LOST
    gamma: float = 0.0
    deviation_scale: float = 1.0
    enforce_arrival_capacity: bool = True
    capacity_slack_penalty: float = 1e4
    terminal: Terminal = Terminal()
    solver: SolverConfig = SolverConfig()

    def __post_init__(self) -> None:
        check(self.policy_id in ("B4", "B5"), f"invalid policy_id: {self.policy_id}")
        check(isinstance(self.horizon, int) and self.horizon >= 1, "horizon >= 1 required")
        check(self.fulfillment_mode in (LOST, BACK), "fulfillment_mode must be lost_sales or backorder")
        scalar(self.gamma, "gamma")
        scalar(self.deviation_scale, "deviation_scale")
        check(isinstance(self.enforce_arrival_capacity, bool), "enforce_arrival_capacity must be bool")
        scalar(self.capacity_slack_penalty, "capacity_slack_penalty", positive=True)
        if self.policy_id == "B4":
            check(self.gamma == 0.0, "B4 deterministic MILP requires gamma == 0.0")
        check(self.gamma <= self.horizon + 1e-12, f"per-SKU gamma ({self.gamma}) > horizon ({self.horizon})")


@dataclass(frozen=True, slots=True)
class ForecastHorizon:
    """Horizon demand forecast strictly derived from DecisionContext [t-24, t-1]."""

    period: int
    horizon: int
    sku_ids: tuple[str, ...]
    nominal_demand: tuple[tuple[float, ...], ...]  # shape: (n_skus, horizon)
    deviation_half_width: tuple[tuple[float, ...], ...]  # shape: (n_skus, horizon)
    history_window_start: int
    history_window_end: int
    deviation_scale: float


@dataclass(frozen=True, slots=True)
class MILPProblemInput:
    """Complete self-contained mathematical input for B4 / B5 MILP builders."""

    sku_ids: tuple[str, ...]
    products: tuple[Product, ...]
    horizon: int
    nominal_demand: tuple[tuple[float, ...], ...]
    deviation_half_width: tuple[tuple[float, ...], ...]
    initial_on_hand: tuple[float, ...]
    initial_backorders: tuple[float, ...]
    scheduled_pipeline_arrivals: tuple[tuple[float, ...], ...]  # shape: (n_skus, horizon)
    existing_pipeline_beyond_horizon: tuple[float, ...]  # arrivals >= t + horizon
    purchasing_budget: tuple[float, ...]  # length horizon (inf if unconstrained)
    warehouse_capacity: tuple[float, ...]  # length horizon (inf if unconstrained)
    fulfillment_mode: str = LOST
    terminal: Terminal = Terminal()
    allow_shortage: bool = True
    enforce_terminal_zero: bool = False
    enforce_moq_and_pack: bool = True
    enforce_integrality: bool = True
    enforce_arrival_capacity: bool = True
    capacity_slack_penalty: float = 1e4
    include_purchase_in_objective: bool = False
    use_operating_loss_objective: bool = True

    def __post_init__(self) -> None:
        n_skus = len(self.sku_ids)
        t_len = self.horizon
        check(n_skus >= 1 and len(self.products) == n_skus, "sku_ids/products mismatch")
        check(t_len >= 1, "horizon >= 1 required")
        check(self.fulfillment_mode in (LOST, BACK), "unknown fulfillment_mode")
        check(len(self.nominal_demand) == n_skus, "nominal_demand SKU length mismatch")
        check(len(self.deviation_half_width) == n_skus, "deviation_half_width SKU length mismatch")
        check(len(self.scheduled_pipeline_arrivals) == n_skus, "pipeline SKU length mismatch")
        check(len(self.initial_on_hand) == n_skus, "initial_on_hand length mismatch")
        check(len(self.initial_backorders) == n_skus, "initial_backorders length mismatch")
        check(len(self.existing_pipeline_beyond_horizon) == n_skus, "beyond_horizon length mismatch")
        check(len(self.purchasing_budget) == t_len, "purchasing_budget length mismatch")
        check(len(self.warehouse_capacity) == t_len, "warehouse_capacity length mismatch")
        for i in range(n_skus):
            check(len(self.nominal_demand[i]) == t_len, f"nominal_demand[{i}] length mismatch")
            check(len(self.deviation_half_width[i]) == t_len, f"deviation_half_width[{i}] length mismatch")
            check(len(self.scheduled_pipeline_arrivals[i]) == t_len, f"pipeline[{i}] length mismatch")
            for val in self.nominal_demand[i]:
                scalar(val, "nominal_demand")
            for val in self.deviation_half_width[i]:
                scalar(val, "deviation_half_width")
            for val in self.scheduled_pipeline_arrivals[i]:
                scalar(val, "scheduled_pipeline_arrivals")
            scalar(self.initial_on_hand[i], "initial_on_hand")
            scalar(self.initial_backorders[i], "initial_backorders")
            scalar(self.existing_pipeline_beyond_horizon[i], "existing_pipeline_beyond_horizon")
        for b in self.purchasing_budget:
            check(b >= 0.0 and (isfinite(b) or b == float("inf")), "invalid purchasing_budget")
        for cap in self.warehouse_capacity:
            check(cap >= 0.0 and (isfinite(cap) or cap == float("inf")), "invalid warehouse_capacity")


@dataclass(frozen=True, slots=True)
class SolveDiagnostics:
    """Explicit Gurobi solver diagnostics for audit and reporting."""

    model_type: str
    status_code: int
    status_name: str
    objective_value: float
    objective_bound: float
    mip_gap: float
    runtime_seconds: float
    num_vars: int
    num_bin_vars: int
    num_int_vars: int
    num_constrs: int
    node_count: float
    gamma: float


@dataclass(frozen=True, slots=True)
class MILPSolution:
    """Complete solution of a single-step B4 or B5 MILP solve."""

    sku_ids: tuple[str, ...]
    horizon: int
    fulfillment_mode: str
    gamma: float
    diagnostics: SolveDiagnostics
    order_quantities: tuple[tuple[float, ...], ...]  # (n_skus, horizon)
    order_indicators: tuple[tuple[int, ...], ...]  # (n_skus, horizon)
    on_hand_trajectory: tuple[tuple[float, ...], ...]  # (n_skus, horizon)
    shortage_trajectory: tuple[tuple[float, ...], ...]  # nominal lost_sales or backorders
    robust_shortage_trajectory: tuple[tuple[float, ...], ...]  # equals shortage when gamma==0
    capacity_slack: tuple[float, ...]  # length horizon
    first_period_orders: dict[str, int | float]
    first_period_spending: float
    first_period_fixed_cost: float
    total_horizon_fixed_cost: float
    total_horizon_holding_cost: float
    total_horizon_shortage_cost: float
    total_horizon_purchase_cost: float
    terminal_adjustment_cost: float
    capacity_slack_cost: float
