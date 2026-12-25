"""Task 1: Shared Resource Pricing — Budget vs. Capacity Marginal Value, Shadow Price Audit & Tight-Budget SKU Priority."""

from __future__ import annotations

from dataclasses import replace
from math import fsum
from typing import Any

import numpy as np
import pandas as pd

from src.decision_context import build_context
from src.decomposition.contracts import LagrangianConfig
from src.decomposition.lagrangian import solve_lagrangian_decomposition
from src.optimization.contracts import MILPProblemInput, OptimizationConfig, SolverConfig
from src.optimization.deterministic_milp import solve_deterministic_milp
from src.optimization.forecast_inputs import build_milp_input_from_context
from src.optimization.robust_milp import solve_robust_milp
from src.simulation.engine import Engine
from src.simulation.state import LOST, Scenario
from .diagnostics import RolloutAuditSummary, run_validated_26w_rollout
from .scenarios import scale_budget, scale_capacity

BUDGET_MULTIPLIERS: tuple[float, ...] = (0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.50)
CAPACITY_MULTIPLIERS: tuple[float, ...] = (0.60, 0.80, 1.00, 1.20, 1.50)


def run_resource_pricing_sweep(
    base_case: Scenario,
    history,
    *,
    models: tuple[tuple[str, str, float, float], ...] = (
        ("B4", "B4", 0.0, 1.0),
        ("B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ),
    budget_multipliers: tuple[float, ...] = BUDGET_MULTIPLIERS,
    capacity_multipliers: tuple[float, ...] = CAPACITY_MULTIPLIERS,
) -> tuple[pd.DataFrame, dict[tuple[str, str, float], RolloutAuditSummary]]:
    """Run 26-week budget and capacity scaling sweeps and compute finite-difference marginal values."""
    base_budget = float(base_case.resources[0].purchasing_budget)
    base_cap = float(base_case.resources[0].warehouse_capacity)

    cache: dict[tuple[str, str, float], RolloutAuditSummary] = {}
    rows: list[dict[str, Any]] = []

    for lbl, pid, gamma, kappa in models:
        # 1) Weekly purchasing budget sweep
        bud_summaries: list[tuple[float, float, RolloutAuditSummary]] = []
        for mult in budget_multipliers:
            sc = scale_budget(base_case, mult)
            summ = run_validated_26w_rollout(sc, history, pid, gamma, kappa)
            cache[(lbl, "budget", mult)] = summ
            if abs(mult - 1.0) <= 1e-12:
                cache[(lbl, "capacity", 1.0)] = summ
            bud_summaries.append((mult, base_budget * mult, summ))
            print(
                f"      [Budget {lbl:13s} x{mult:.2f}] profit=${summ.terminal_adjusted_economic_profit:,.2f} "
                f"fill={100*summ.micro_immediate_fill_rate:.2f}% def={100*summ.deferred_receipt_rate:.2f}% "
                f"bud_util={100*summ.budget_utilization:.1f}%",
                flush=True,
            )

        base_pi = cache[(lbl, "budget", 1.0)].terminal_adjusted_economic_profit
        for idx, (mult, res_val, summ) in enumerate(bud_summaries):
            # Stepwise backward finite difference dPi / dB (per $1/week budget over 26w, and annualized per-week)
            if idx > 0:
                prev_val, prev_summ = bud_summaries[idx - 1][1], bud_summaries[idx - 1][2]
                d_res = res_val - prev_val
                d_pi = summ.terminal_adjusted_economic_profit - prev_summ.terminal_adjusted_economic_profit
                marg_26w = d_pi / d_res
                marg_per_wk = marg_26w / summ.periods
            else:
                marg_26w = float("nan")
                marg_per_wk = float("nan")
            rows.append(
                dict(
                    resource_type="budget",
                    policy_label=lbl,
                    policy_id=pid,
                    gamma=gamma,
                    kappa=kappa,
                    multiplier=mult,
                    resource_level=res_val,
                    resource_unit="USD_per_week",
                    periods=summ.periods,
                    terminal_adjusted_economic_profit=summ.terminal_adjusted_economic_profit,
                    profit_vs_baseline_usd=summ.terminal_adjusted_economic_profit - base_pi,
                    step_marginal_value_26w=marg_26w,
                    step_marginal_value_per_week=marg_per_wk,
                    micro_immediate_fill_rate=summ.micro_immediate_fill_rate,
                    lost_sales_quantity=summ.lost_sales_quantity,
                    fixed_order_cost=summ.fixed_order_cost,
                    holding_cost=summ.holding_cost,
                    procurement_spending=summ.procurement_spending,
                    deferred_receipt_rate=summ.deferred_receipt_rate,
                    budget_utilization=summ.budget_utilization,
                    capacity_utilization=summ.capacity_utilization,
                    all_optimal=summ.all_optimal,
                    max_balance_error=summ.max_balance_error,
                    max_budget_violation=summ.max_budget_violation,
                    max_capacity_violation=summ.max_capacity_violation,
                    max_accounting_error=summ.max_accounting_error,
                    wall_seconds=summ.wall_seconds,
                )
            )

        # 2) Shared warehouse capacity sweep
        cap_summaries: list[tuple[float, float, RolloutAuditSummary]] = []
        for mult in capacity_multipliers:
            if abs(mult - 1.0) <= 1e-12 and (lbl, "capacity", 1.0) in cache:
                summ = cache[(lbl, "capacity", 1.0)]
            else:
                sc, _adj = scale_capacity(base_case, mult)
                summ = run_validated_26w_rollout(sc, history, pid, gamma, kappa)
                cache[(lbl, "capacity", mult)] = summ
            cap_summaries.append((mult, base_cap * mult, summ))
            print(
                f"      [Capac  {lbl:13s} x{mult:.2f}] profit=${summ.terminal_adjusted_economic_profit:,.2f} "
                f"fill={100*summ.micro_immediate_fill_rate:.2f}% def={100*summ.deferred_receipt_rate:.2f}% "
                f"cap_util={100*summ.capacity_utilization:.1f}%",
                flush=True,
            )

        for idx, (mult, res_val, summ) in enumerate(cap_summaries):
            if idx > 0:
                prev_val, prev_summ = cap_summaries[idx - 1][1], cap_summaries[idx - 1][2]
                d_res = res_val - prev_val
                d_pi = summ.terminal_adjusted_economic_profit - prev_summ.terminal_adjusted_economic_profit
                marg_26w = d_pi / d_res
                marg_per_wk = marg_26w / summ.periods
            else:
                marg_26w = float("nan")
                marg_per_wk = float("nan")
            rows.append(
                dict(
                    resource_type="capacity",
                    policy_label=lbl,
                    policy_id=pid,
                    gamma=gamma,
                    kappa=kappa,
                    multiplier=mult,
                    resource_level=res_val,
                    resource_unit="standard_slot",
                    periods=summ.periods,
                    terminal_adjusted_economic_profit=summ.terminal_adjusted_economic_profit,
                    profit_vs_baseline_usd=summ.terminal_adjusted_economic_profit - base_pi,
                    step_marginal_value_26w=marg_26w,
                    step_marginal_value_per_week=marg_per_wk,
                    micro_immediate_fill_rate=summ.micro_immediate_fill_rate,
                    lost_sales_quantity=summ.lost_sales_quantity,
                    fixed_order_cost=summ.fixed_order_cost,
                    holding_cost=summ.holding_cost,
                    procurement_spending=summ.procurement_spending,
                    deferred_receipt_rate=summ.deferred_receipt_rate,
                    budget_utilization=summ.budget_utilization,
                    capacity_utilization=summ.capacity_utilization,
                    all_optimal=summ.all_optimal,
                    max_balance_error=summ.max_balance_error,
                    max_budget_violation=summ.max_budget_violation,
                    max_capacity_violation=summ.max_capacity_violation,
                    max_accounting_error=summ.max_accounting_error,
                    wall_seconds=summ.wall_seconds,
                )
            )

    return pd.DataFrame(rows), cache


def _solve_exact_mono(prob: MILPProblemInput, gamma: float, solver_cfg: SolverConfig) -> tuple[float, float, str]:
    sol = (
        solve_deterministic_milp(prob, solver_cfg)
        if gamma <= 1e-12
        else solve_robust_milp(prob, gamma, solver_cfg)
    )
    return (
        float(sol.diagnostics.objective_value),
        float(sol.diagnostics.objective_bound),
        sol.diagnostics.status_name,
    )


def run_shadow_vs_finite_diff_audit(
    base_case: Scenario,
    history,
    *,
    models: tuple[tuple[str, str, float, float], ...] = (
        ("B4", "B4", 0.0, 1.0),
        ("B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ),
) -> pd.DataFrame:
    """Compare Phase 6 Lagrangian shadow prices vs. exact monolithic MILP finite differences.

    Evaluates three distinct resource regimes on Period 200 (H = 8 weeks, Lost Sales):
    1. Baseline (1.0x budget, 1.0x capacity): Week-0 budget, all-week budget, and all-week capacity.
    2. Tight Budget (0.80x budget, 1.0x capacity): Week-0 budget and all-week budget.
    3. Tight Capacity (1.0x budget, 0.60x capacity): All-week capacity and all-week budget.

    Theoretical correspondence in loss minimization min J(x):
    - Relaxing budget B_0 -> B_0 + dB_0 reduces J* by approximately lambda_bud[0] * dB_0.
    - Uniformly relaxing all B_tau -> B_tau + dB reduces J* by approximately sum(lambda_bud) * dB.
    - Uniformly relaxing all C_tau -> C_tau + dC reduces J* by approximately sum(lambda_end + lambda_peak) * dC.
    """
    exact_mono = SolverConfig(mip_gap=1e-4, time_limit_seconds=30.0, threads=4, seed=42, output_flag=0)
    lag_cfg = LagrangianConfig(max_iterations=80, recovery_interval=4)

    regimes = [
        ("P200_Baseline_1.0B_1.0C", 1.00, 1.00),
        ("P200_TightBudget_0.8B_1.0C", 0.80, 1.00),
        ("P200_TightCapacity_1.0B_0.6C", 1.00, 0.60),
    ]

    rows: list[dict[str, Any]] = []
    for reg_name, b_mult, c_mult in regimes:
        sc = scale_budget(base_case, b_mult)
        sc, _ = scale_capacity(sc, c_mult)
        eng = Engine(sc, mode=LOST)
        eng.begin_period(200)
        ctx = build_context(history, eng)

        for lbl, pid, gamma, kappa in models:
            opt_cfg = OptimizationConfig(
                policy_id=pid, horizon=8, fulfillment_mode=LOST, gamma=gamma, deviation_scale=kappa
            )
            prob = build_milp_input_from_context(ctx, opt_cfg)
            j0, lb0, st0 = _solve_exact_mono(prob, gamma, exact_mono)
            lag = solve_lagrangian_decomposition(prob, gamma, lag_cfg)
            lam = lag.best_multipliers

            # Perturbation 1: Week-0 budget + $150 (tests lambda_bud[0])
            d_b0 = 150.0
            prob_b0 = replace(
                prob, purchasing_budget=(prob.purchasing_budget[0] + d_b0, *prob.purchasing_budget[1:])
            )
            j_b0, _, st_b0 = _solve_exact_mono(prob_b0, gamma, exact_mono)
            fd_b0 = (j0 - j_b0) / d_b0
            sh_b0 = float(lam.budget[0])

            # Perturbation 2: Uniform all-8-week budget + $150/week (tests sum(lambda_bud))
            d_ball = 150.0
            prob_ball = replace(
                prob, purchasing_budget=tuple(b + d_ball for b in prob.purchasing_budget)
            )
            j_ball, _, st_ball = _solve_exact_mono(prob_ball, gamma, exact_mono)
            fd_ball = (j0 - j_ball) / d_ball
            sh_ball = float(fsum(lam.budget))

            # Perturbation 3: Uniform all-8-week warehouse capacity + 300 slots (tests sum(lambda_end + lambda_peak))
            d_call = 300.0
            prob_call = replace(
                prob, warehouse_capacity=tuple(c + d_call for c in prob.warehouse_capacity)
            )
            j_call, _, st_call = _solve_exact_mono(prob_call, gamma, exact_mono)
            fd_call = (j0 - j_call) / d_call
            sh_call = float(fsum(lam.cap_end) + fsum(lam.cap_peak))

            for pert_name, res_unit, delta_val, sh_val, fd_val, j_pert, st_p in (
                ("week0_budget", "USD_week0", d_b0, sh_b0, fd_b0, j_b0, st_b0),
                ("uniform_8w_budget", "USD_per_week_all_8w", d_ball, sh_ball, fd_ball, j_ball, st_ball),
                ("uniform_8w_capacity", "slot_all_8w", d_call, sh_call, fd_call, j_call, st_call),
            ):
                abs_err = abs(sh_val - fd_val)
                rel_err = (abs_err / max(1e-4, abs(fd_val))) * 100.0 if abs(fd_val) > 1e-4 else (0.0 if abs_err <= 1e-3 else float("nan"))
                # Monotonicity check: relaxing a resource in single-step exact MILP cannot worsen optimal loss
                mono_non_worse = (j_pert <= j0 + 1e-3)
                rows.append(
                    dict(
                        regime=reg_name,
                        budget_multiplier=b_mult,
                        capacity_multiplier=c_mult,
                        policy_label=lbl,
                        gamma=gamma,
                        perturbation=pert_name,
                        resource_unit=res_unit,
                        delta_resource=delta_val,
                        base_mono_loss=j0,
                        base_mono_lb=lb0,
                        base_mono_status=st0,
                        perturbed_mono_loss=j_pert,
                        perturbed_mono_status=st_p,
                        lr_dual_lb=lag.diagnostics.best_dual_lb,
                        lr_primal_ub=lag.diagnostics.best_primal_ub,
                        lr_rel_gap_pct=100.0 * lag.diagnostics.relative_gap,
                        lagrangian_shadow_price=sh_val,
                        finite_diff_marginal_value=fd_val,
                        signed_diff_shadow_minus_fd=sh_val - fd_val,
                        abs_diff=abs_err,
                        rel_diff_pct=rel_err,
                        single_step_monotone_ok=mono_non_worse,
                    )
                )
            print(
                f"      [Shadow {reg_name:28s} {lbl:13s}] "
                f"bud_all: lam={sh_ball:.4f} vs FD={fd_ball:.4f} | "
                f"cap_all: lam={sh_call:.4f} vs FD={fd_call:.4f}",
                flush=True,
            )

    return pd.DataFrame(rows)


def build_tight_budget_sku_priority_table(
    base_case: Scenario,
    history,
    sweep_cache: dict[tuple[str, str, float], RolloutAuditSummary],
    models: tuple[str, ...] = ("B4", "B5_G1.0_K1.0"),
) -> pd.DataFrame:
    """Compare 80% tight vs. 100% baseline vs. 120% loose budget allocation across all 12 SKUs."""
    # Extract Period 200 historical 24-week demand mean and CV strictly from training freeze
    eng = Engine(base_case, mode=LOST)
    eng.begin_period(200)
    ctx = build_context(history, eng)
    mu_map = dict(zip(ctx.sku_ids, ctx.historical_mean, strict=True))
    sd_map = dict(zip(ctx.sku_ids, ctx.historical_std, strict=True))
    cv_map = {sku: sd_map[sku] / max(1e-9, mu_map[sku]) for sku in ctx.sku_ids}

    # CV tiers matching Phase 5 convention (4 High, 4 Mid, 4 Low)
    sorted_by_cv = sorted(ctx.sku_ids, key=lambda s: cv_map[s], reverse=True)
    cv_tier = {}
    for rank, sku in enumerate(sorted_by_cv):
        if rank < 4:
            cv_tier[sku] = "High_CV"
        elif rank < 8:
            cv_tier[sku] = "Mid_CV"
        else:
            cv_tier[sku] = "Low_CV"

    rows: list[dict[str, Any]] = []
    for lbl in models:
        s80 = sweep_cache[(lbl, "budget", 0.80)]
        s100 = sweep_cache[(lbl, "budget", 1.00)]
        s120 = sweep_cache[(lbl, "budget", 1.20)]

        tot80 = max(1e-9, s80.procurement_spending)
        tot100 = max(1e-9, s100.procurement_spending)
        tot120 = max(1e-9, s120.procurement_spending)

        for p in base_case.products:
            sku = p.sku_id
            b80 = s80.sku_breakdown[sku]
            b100 = s100.sku_breakdown[sku]
            b120 = s120.sku_breakdown[sku]
            unit_margin = p.selling_price_reference - p.purchase_cost
            margin_per_dollar = unit_margin / p.purchase_cost

            share80 = 100.0 * b80["procurement_spend"] / tot80
            share100 = 100.0 * b100["procurement_spend"] / tot100
            share120 = 100.0 * b120["procurement_spend"] / tot120

            rows.append(
                dict(
                    policy_label=lbl,
                    sku_id=sku,
                    cv_tier=cv_tier[sku],
                    purchase_cost=p.purchase_cost,
                    selling_price=p.selling_price_reference,
                    unit_margin=unit_margin,
                    margin_per_dollar_cost=margin_per_dollar,
                    fixed_order_cost=p.fixed_order_cost,
                    fixed_cost_per_dollar_weekly_demand=p.fixed_order_cost / max(1e-9, p.purchase_cost * mu_map[sku]),
                    hist_weekly_mean=mu_map[sku],
                    hist_cv=cv_map[sku],
                    spend_80_usd=b80["procurement_spend"],
                    spend_100_usd=b100["procurement_spend"],
                    spend_120_usd=b120["procurement_spend"],
                    budget_share_80_pct=share80,
                    budget_share_100_pct=share100,
                    budget_share_120_pct=share120,
                    share_shift_80_vs_100_pp=share80 - share100,
                    spend_retention_80_vs_100_pct=100.0 * b80["procurement_spend"] / max(1e-9, b100["procurement_spend"]),
                    fill_rate_80_pct=100.0 * b80["fill_rate"],
                    fill_rate_100_pct=100.0 * b100["fill_rate"],
                    fill_rate_120_pct=100.0 * b120["fill_rate"],
                    fill_drop_80_vs_100_pp=100.0 * (b80["fill_rate"] - b100["fill_rate"]),
                    lost_sales_80=b80["lost_sales"],
                    lost_sales_100=b100["lost_sales"],
                    lost_sales_120=b120["lost_sales"],
                )
            )
    df = pd.DataFrame(rows)
    # Add correlation diagnostics summary columns? Keep tidy SKU table; summary stats go into report!
    _ = np
    return df
