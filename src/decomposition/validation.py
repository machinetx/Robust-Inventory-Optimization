"""Verification utilities for Task 1 (Zero-Multiplier Separability & WW), Task 2 (Weak Duality), and Model Reuse."""

from __future__ import annotations

from dataclasses import replace

from src.dp import ORACLE_ABS_TOL, ORACLE_REL_TOL, compare_objectives, solve_wagner_whitin
from src.optimization.contracts import MILPProblemInput, SolverConfig
from src.optimization.deterministic_milp import solve_deterministic_milp
from src.optimization.robust_milp import solve_robust_milp
from src.simulation.accounting import Terminal
from src.simulation.offline_contracts import SimplifiedLotSizing
from src.simulation.state import LOST, Product
from .contracts import LagrangianConfig, Multipliers
from .lagrangian import solve_lagrangian_decomposition
from .subproblem import SKUSubproblemPool


def make_uncoupled_problem(problem: MILPProblemInput) -> MILPProblemInput:
    """Return an identical problem with cross-SKU budget and warehouse capacity relaxed to infinity."""
    h = problem.horizon
    return replace(
        problem,
        purchasing_budget=(float("inf"),) * h,
        warehouse_capacity=(float("inf"),) * h,
        enforce_arrival_capacity=False,
    )


def verify_zero_multiplier_separability(
    problem: MILPProblemInput,
    gamma: float = 0.0,
    solver_cfg: SolverConfig | None = None,
    *,
    tol: float = 1e-8,
) -> dict:
    """Verify sum_i L_i(0) == Z_monolithic_uncoupled within `tol` (Task 1)."""
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
    )
    uncoupled = make_uncoupled_problem(problem)
    if gamma <= 1e-12:
        mono = solve_deterministic_milp(uncoupled, cfg)
    else:
        mono = solve_robust_milp(uncoupled, gamma, cfg)

    zeros = Multipliers.zeros(uncoupled.horizon)
    with SKUSubproblemPool(uncoupled, gamma, cfg) as pool:
        dual_lb, dual_val, sub_res, _, _ = pool.solve_all(zeros)

    abs_diff = abs(dual_val - mono.diagnostics.objective_value)
    rel_diff = abs_diff / max(1.0, abs(mono.diagnostics.objective_value))
    return dict(
        gamma=float(gamma),
        fulfillment_mode=problem.fulfillment_mode,
        n_skus=len(problem.sku_ids),
        horizon=problem.horizon,
        monolithic_uncoupled_obj=float(mono.diagnostics.objective_value),
        subproblem_sum_obj=float(dual_val),
        subproblem_sum_bound=float(dual_lb),
        abs_diff=abs_diff,
        rel_diff=rel_diff,
        all_subproblems_optimal=all(r.status_name == "OPTIMAL" for r in sub_res),
        status="PASS" if abs_diff <= tol else "FAIL",
    )


def verify_subproblem_ww_degeneration(
    spec: SimplifiedLotSizing,
    solver_cfg: SolverConfig | None = None,
) -> dict:
    """Verify single-SKU B4 subproblem degenerates identically to Phase 3C Wagner-Whitin DP."""
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=20.0, threads=1, seed=42)
    )
    ww = solve_wagner_whitin(spec)
    t_len = len(spec.demand)
    p_cost = spec.purchase_cost if spec.purchase_cost > 0.0 else 1.0
    prod = Product(
        sku_id="WW_SUB_SKU",
        purchase_cost=p_cost,
        selling_price_reference=p_cost + 1.0,
        holding_cost=spec.holding_cost,
        backorder_cost=0.0,
        lost_sales_penalty=0.0,
        fixed_order_cost=spec.fixed_order_cost,
        minimum_order_quantity=0.0,
        order_multiple=1.0,
        lead_time=1,
        unit_volume=1.0,
        is_divisible=True,
    )
    prob = MILPProblemInput(
        sku_ids=("WW_SUB_SKU",),
        products=(prod,),
        horizon=t_len,
        nominal_demand=(spec.demand,),
        deviation_half_width=((0.0,) * t_len,),
        initial_on_hand=(0.0,),
        initial_backorders=(0.0,),
        scheduled_pipeline_arrivals=((0.0,) * t_len,),
        existing_pipeline_beyond_horizon=(0.0,),
        purchasing_budget=(float("inf"),) * t_len,
        warehouse_capacity=(float("inf"),) * t_len,
        fulfillment_mode=LOST,
        terminal=Terminal(1.0, 1.0, None),
        allow_shortage=False,
        enforce_terminal_zero=True,
        enforce_moq_and_pack=False,
        enforce_integrality=False,
        enforce_arrival_capacity=False,
        include_purchase_in_objective=(spec.include_purchase and spec.purchase_cost > 0.0),
        use_operating_loss_objective=False,
    )
    with SKUSubproblemPool(prob, 0.0, cfg, lead_times_override=(0,)) as pool:
        _, sub_val, sub_res, _, _ = pool.solve_all(Multipliers.zeros(t_len))

    ok, abs_diff, rel_diff, _ = compare_objectives(
        ww.total_cost, sub_val, abs_tol=ORACLE_ABS_TOL, rel_tol=ORACLE_REL_TOL
    )
    return dict(
        j_ww_dp=float(ww.total_cost),
        j_subproblem=float(sub_val),
        abs_diff=float(abs_diff),
        rel_diff=float(rel_diff),
        subproblem_status=sub_res[0].status_name,
        status="PASS" if (ok and sub_res[0].status_name == "OPTIMAL") else "FAIL",
    )


def verify_model_reuse_invariance(
    problem: MILPProblemInput,
    gamma: float,
    multipliers_seq: list[Multipliers],
    solver_cfg: SolverConfig | None = None,
    *,
    tol: float = 1e-8,
) -> tuple[bool, float]:
    """Verify persistent model reuse (`.Obj` update only) matches fresh model rebuild at every lambda."""
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=10.0, threads=1, seed=42)
    )
    max_diff = 0.0
    with SKUSubproblemPool(problem, gamma, cfg) as persistent_pool:
        for lam in multipliers_seq:
            lb_reuse, val_reuse, _, _, _ = persistent_pool.solve_all(lam)
            with SKUSubproblemPool(problem, gamma, cfg) as fresh_pool:
                lb_fresh, val_fresh, _, _, _ = fresh_pool.solve_all(lam)
            max_diff = max(max_diff, abs(val_reuse - val_fresh), abs(lb_reuse - lb_fresh))
    return max_diff <= tol, max_diff


def verify_weak_duality_against_monolithic(
    problem: MILPProblemInput,
    gamma: float,
    lag_cfg: LagrangianConfig = LagrangianConfig(),
    mono_solver: SolverConfig | None = None,
    *,
    tol: float = 1e-6,
) -> dict:
    """Run Lagrangian decomposition & verify L(lambda^(k)) <= Z* <= Z_primal at every iteration."""
    m_cfg = (
        mono_solver
        if mono_solver is not None
        else SolverConfig(mip_gap=1e-4, time_limit_seconds=30.0, threads=4, seed=42)
    )
    mono = (
        solve_deterministic_milp(problem, m_cfg)
        if gamma <= 1e-12
        else solve_robust_milp(problem, gamma, m_cfg)
    )
    z_star_ub = float(mono.diagnostics.objective_value)
    z_star_lb = float(mono.diagnostics.objective_bound)

    lag = solve_lagrangian_decomposition(problem, gamma, lag_cfg)
    max_dual_over_zstar = max(rec.dual_lb - z_star_ub for rec in lag.history)
    max_dual_over_primal = max(rec.dual_lb - rec.best_primal_ub for rec in lag.history)
    primal_vs_zstar_lb = z_star_lb - lag.primal.objective_value

    weak_ok = (
        max_dual_over_zstar <= tol
        and max_dual_over_primal <= tol
        and primal_vs_zstar_lb <= tol
        and lag.primal.is_feasible
    )
    return dict(
        mono_obj=z_star_ub,
        mono_bound=z_star_lb,
        mono_status=mono.diagnostics.status_name,
        mono_time_s=mono.diagnostics.runtime_seconds,
        lag_dual_lb=lag.diagnostics.best_dual_lb,
        lag_primal_ub=lag.diagnostics.best_primal_ub,
        lag_rel_gap=lag.diagnostics.relative_gap,
        true_gap_vs_mono=max(0.0, lag.diagnostics.best_primal_ub - z_star_lb) / max(1.0, abs(z_star_ub)),
        dual_gap_vs_mono=max(0.0, z_star_ub - lag.diagnostics.best_dual_lb) / max(1.0, abs(z_star_ub)),
        max_dual_over_zstar=max_dual_over_zstar,
        max_dual_over_primal=max_dual_over_primal,
        primal_feasible=lag.primal.is_feasible,
        iterations=lag.diagnostics.iterations,
        stop_reason=lag.diagnostics.stop_reason,
        lag_wall_s=lag.diagnostics.total_wall_seconds,
        max_lambda_budget=lag.diagnostics.max_lambda_budget,
        max_lambda_cap_end=lag.diagnostics.max_lambda_cap_end,
        max_lambda_cap_peak=lag.diagnostics.max_lambda_cap_peak,
        weak_duality_ok=weak_ok,
        lag_solution=lag,
    )
