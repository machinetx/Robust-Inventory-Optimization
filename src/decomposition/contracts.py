"""Immutable contracts for Phase 6 Lagrangian Relaxation & SKU-Level Decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from src.optimization.contracts import SolverConfig
from src.simulation.state import check, scalar


@dataclass(frozen=True, slots=True)
class LagrangianConfig:
    """Configuration for serial Lagrangian Relaxation + Polyak Subgradient + Primal Recovery.

    Optimization Direction Convention (strictly aligned with Phase 4 `milp_formulation.md`):
    - Primal problem MINIMIZES horizon operating loss J(x) (equivalently MAXIMIZES profit M - J).
    - Lagrangian dual function L(lambda) is a CONCAVE LOWER BOUND on optimal loss Z*:
          L(lambda) <= L_best <= Z* <= Z_best_primal.
    - Dual multipliers lambda >= 0 are updated by projected subgradient ASCENT to maximize L(lambda).
    """

    max_iterations: int = 60
    target_gap: float = 0.01  # relative optimality gap (UB - LB) / max(1, |UB|)
    initial_beta: float = 1.5  # Polyak step factor in (0, 2]
    beta_decay: float = 0.5  # adaptive halving factor
    no_improve_limit: int = 6  # consecutive non-improving iterations before halving beta
    min_beta: float = 1e-3
    min_step_size: float = 1e-9
    polyak_eps: float = 1e-8
    recovery_interval: int = 4  # run primal recovery every m iterations
    enable_local_polish: bool = True
    use_active_subgradient_norm: bool = True
    deflection_weight: float = 0.25  # Camerini-Fratta-Maffioli momentum in [0, 0.5]
    subproblem_solver: SolverConfig = SolverConfig(
        mip_gap=1e-4, time_limit_seconds=5.0, threads=1, seed=42
    )

    def __post_init__(self) -> None:
        check(isinstance(self.max_iterations, int) and self.max_iterations >= 1, "max_iterations >= 1")
        scalar(self.target_gap, "target_gap")
        scalar(self.initial_beta, "initial_beta", positive=True)
        check(self.initial_beta <= 2.0 + 1e-12, "initial_beta must be in (0, 2]")
        scalar(self.beta_decay, "beta_decay", positive=True)
        check(self.beta_decay < 1.0, "beta_decay must be < 1")
        check(isinstance(self.no_improve_limit, int) and self.no_improve_limit >= 1, "no_improve_limit >= 1")
        scalar(self.min_beta, "min_beta", positive=True)
        scalar(self.min_step_size, "min_step_size", positive=True)
        scalar(self.polyak_eps, "polyak_eps", positive=True)
        check(isinstance(self.recovery_interval, int) and self.recovery_interval >= 1, "recovery_interval >= 1")
        check(0.0 <= self.deflection_weight <= 0.8, "deflection_weight in [0, 0.8]")


@dataclass(frozen=True, slots=True)
class Multipliers:
    """Three families of non-negative Lagrangian multipliers across horizon H."""

    budget: tuple[float, ...]  # length H (tau = 0..H-1)
    cap_end: tuple[float, ...]  # length H (tau = 0..H-1)
    cap_peak: tuple[float, ...]  # length H (tau = 0 unused/0.0, tau = 1..H-1 active)

    @classmethod
    def zeros(cls, horizon: int) -> Multipliers:
        z = (0.0,) * horizon
        return cls(budget=z, cap_end=z, cap_peak=z)

    def __post_init__(self) -> None:
        h = len(self.budget)
        check(h >= 1 and len(self.cap_end) == h and len(self.cap_peak) == h, "multiplier length mismatch")
        for arr in (self.budget, self.cap_end, self.cap_peak):
            for v in arr:
                check(isfinite(v) and v >= -1e-12, f"negative/non-finite multiplier: {v}")


@dataclass(frozen=True, slots=True)
class SubproblemResult:
    """Solution of a single SKU i MILP subproblem at given multipliers."""

    sku_index: int
    sku_id: str
    status_code: int
    status_name: str
    objective_value: float
    objective_bound: float
    order_quantities: tuple[float, ...]  # length H
    order_indicators: tuple[int, ...]  # length H
    on_hand: tuple[float, ...]  # length H
    shortage: tuple[float, ...]  # length H
    robust_shortage: tuple[float, ...]  # length H
    solve_time_seconds: float


@dataclass(frozen=True, slots=True)
class PrimalRecoveryResult:
    """Strictly feasible primal order plan and exact cost breakdown."""

    order_quantities: tuple[tuple[float, ...], ...]  # (n_skus, H)
    order_indicators: tuple[tuple[int, ...], ...]  # (n_skus, H)
    on_hand_trajectory: tuple[tuple[float, ...], ...]  # (n_skus, H)
    shortage_trajectory: tuple[tuple[float, ...], ...]  # (n_skus, H)
    robust_shortage_trajectory: tuple[tuple[float, ...], ...]  # (n_skus, H)
    objective_value: float
    fixed_cost: float
    holding_cost: float
    shortage_cost: float
    purchase_cost: float
    terminal_cost: float
    max_budget_violation: float
    max_cap_end_violation: float
    max_cap_peak_violation: float
    is_feasible: bool
    repair_actions: int
    polish_improvements: int
    recovery_time_seconds: float


@dataclass(frozen=True, slots=True)
class IterationRecord:
    """Complete per-iteration trace for duality, convergence, and shadow-price analysis."""

    iteration: int
    dual_lb: float  # L(lambda^(k))
    best_dual_lb: float  # max_{j<=k} L(lambda^(j))
    primal_ub: float | None  # recovered feasible objective at iter k (if run)
    best_primal_ub: float  # min_{j<=k} Z_primal^(j)
    optimality_gap: float  # (best_ub - best_lb) / max(1.0, |best_ub|)
    max_budget_violation: float
    max_cap_end_violation: float
    max_cap_peak_violation: float
    max_coupling_violation: float
    subgradient_norm: float
    active_subgradient_norm: float
    beta: float
    step_size: float
    lambda_budget: tuple[float, ...]
    lambda_cap_end: tuple[float, ...]
    lambda_cap_peak: tuple[float, ...]
    iter_solve_seconds: float
    iter_recovery_seconds: float


@dataclass(frozen=True, slots=True)
class LagrangianDiagnostics:
    """Summary diagnostics and wall-clock timing breakdown (Phase 7 compatible)."""

    model_type: str
    gamma: float
    n_skus: int
    horizon: int
    iterations: int
    stop_reason: str
    best_dual_lb: float
    best_primal_ub: float
    absolute_gap: float
    relative_gap: float
    max_lambda_budget: float
    max_lambda_cap_end: float
    max_lambda_cap_peak: float
    model_build_seconds: float
    coeff_update_seconds: float
    subproblem_solve_seconds: float
    recovery_seconds: float
    total_wall_seconds: float
    reused_subproblem_models: bool


@dataclass(frozen=True, slots=True)
class LagrangianSolution:
    """Complete solution of Lagrangian Relaxation + SKU-level Decomposition."""

    sku_ids: tuple[str, ...]
    horizon: int
    fulfillment_mode: str
    gamma: float
    diagnostics: LagrangianDiagnostics
    best_multipliers: Multipliers
    final_multipliers: Multipliers
    primal: PrimalRecoveryResult
    first_period_orders: dict[str, int | float]
    first_period_spending: float
    first_period_fixed_cost: float
    history: tuple[IterationRecord, ...]
