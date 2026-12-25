"""Task 2: Supplier Negotiation Value — MOQ Reduction, Lead-Time Compression & Breakeven Price Premium."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.simulation.state import Scenario
from .diagnostics import (
    RolloutAuditSummary,
    run_instant_lead_time_zero_rollout,
    run_validated_26w_rollout,
)
from .scenarios import (
    adjust_lead_time_steady_state,
    adjust_moq_ratio,
    adjust_purchase_price_premium,
    scenario_average_unit_cost,
)

MOQ_RATIOS: tuple[float, ...] = (0.00, 0.10, 0.25, 0.50, 1.00)
LEAD_TIMES: tuple[int, ...] = (0, 1, 2, 3)


def run_moq_sensitivity_sweep(
    base_case: Scenario,
    history,
    ref_demand: dict[str, float],
    *,
    models: tuple[tuple[str, str, float, float], ...] = (
        ("B4", "B4", 0.0, 1.0),
        ("B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ),
    moq_ratios: tuple[float, ...] = MOQ_RATIOS,
    baseline_cache: dict[tuple[str, str, float], RolloutAuditSummary] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, float], RolloutAuditSummary]]:
    """Sweep MOQ ratio across 26-week Validation (0% no-MOQ to 100% weekly demand)."""
    rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, float], RolloutAuditSummary] = {}

    for lbl, pid, gamma, kappa in models:
        for ratio in moq_ratios:
            if abs(ratio - 0.25) <= 1e-12 and baseline_cache and (lbl, "budget", 1.0) in baseline_cache:
                summ = baseline_cache[(lbl, "budget", 1.0)]
            else:
                sc = adjust_moq_ratio(base_case, ratio, ref_demand)
                summ = run_validated_26w_rollout(sc, history, pid, gamma, kappa)
            cache[(lbl, ratio)] = summ
            print(
                f"      [MOQ   {lbl:13s} {int(round(100*ratio)):3d}%] "
                f"profit=${summ.terminal_adjusted_economic_profit:,.2f} "
                f"fix=${summ.fixed_order_cost:,.2f} hold=${summ.holding_cost:,.2f} "
                f"fill={100*summ.micro_immediate_fill_rate:.2f}%",
                flush=True,
            )

        base_pi = cache[(lbl, 0.25)].terminal_adjusted_economic_profit
        for ratio in moq_ratios:
            summ = cache[(lbl, ratio)]
            rows.append(
                dict(
                    policy_label=lbl,
                    policy_id=pid,
                    gamma=gamma,
                    kappa=kappa,
                    moq_ratio=ratio,
                    moq_pct=100.0 * ratio,
                    is_baseline=(abs(ratio - 0.25) <= 1e-12),
                    periods=summ.periods,
                    terminal_adjusted_economic_profit=summ.terminal_adjusted_economic_profit,
                    profit_vs_baseline_usd=summ.terminal_adjusted_economic_profit - base_pi,
                    fixed_order_cost=summ.fixed_order_cost,
                    holding_cost=summ.holding_cost,
                    procurement_spending=summ.procurement_spending,
                    total_ordered_quantity=summ.total_ordered_quantity,
                    micro_immediate_fill_rate=summ.micro_immediate_fill_rate,
                    lost_sales_quantity=summ.lost_sales_quantity,
                    order_frequency=summ.order_frequency,
                    deferred_receipt_rate=summ.deferred_receipt_rate,
                    all_optimal=summ.all_optimal,
                    max_balance_error=summ.max_balance_error,
                    max_budget_violation=summ.max_budget_violation,
                    max_capacity_violation=summ.max_capacity_violation,
                    max_accounting_error=summ.max_accounting_error,
                    wall_seconds=summ.wall_seconds,
                )
            )
    return pd.DataFrame(rows), cache


def run_lead_time_sensitivity_sweep(
    base_case: Scenario,
    history,
    *,
    models: tuple[tuple[str, str, float, float], ...] = (
        ("B4", "B4", 0.0, 1.0),
        ("B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ),
    lead_times: tuple[int, ...] = LEAD_TIMES,
    baseline_cache: dict[tuple[str, str, float], RolloutAuditSummary] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, int], RolloutAuditSummary]]:
    """Sweep steady-state lead time L in {0, 1(baseline), 2, 3} weeks on 26-week Validation."""
    rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, int], RolloutAuditSummary] = {}

    for lbl, pid, gamma, kappa in models:
        for lt in lead_times:
            if lt == 0:
                summ = run_instant_lead_time_zero_rollout(base_case, history, pid, gamma, kappa)
                init_note = "instant_arrival_same_week_zero_pipeline_matching_P200_decision_stock_5204"
            elif lt == 1 and baseline_cache and (lbl, "budget", 1.0) in baseline_cache:
                summ = baseline_cache[(lbl, "budget", 1.0)]
                init_note = "frozen_baseline_L1_warm_start_1w_pipeline"
            else:
                sc = adjust_lead_time_steady_state(base_case, lt)
                summ = run_validated_26w_rollout(sc, history, pid, gamma, kappa)
                init_note = f"steady_state_warm_start_{lt}w_pipeline_same_P200_decision_stock_5204"
            cache[(lbl, lt)] = summ
            print(
                f"      [LeadT {lbl:13s} L={lt}w] "
                f"profit=${summ.terminal_adjusted_economic_profit:,.2f} "
                f"fill={100*summ.micro_immediate_fill_rate:.2f}% "
                f"fix=${summ.fixed_order_cost:,.2f} hold=${summ.holding_cost:,.2f}",
                flush=True,
            )

        base_pi = cache[(lbl, 1)].terminal_adjusted_economic_profit
        for lt in lead_times:
            summ = cache[(lbl, lt)]
            init_note = (
                "instant_arrival_same_week_zero_pipeline_matching_P200_decision_stock_5204"
                if lt == 0
                else (
                    "frozen_baseline_L1_warm_start_1w_pipeline"
                    if lt == 1
                    else f"steady_state_warm_start_{lt}w_pipeline_same_P200_decision_stock_5204"
                )
            )
            rows.append(
                dict(
                    policy_label=lbl,
                    policy_id=pid,
                    gamma=gamma,
                    kappa=kappa,
                    lead_time_weeks=lt,
                    is_baseline=(lt == 1),
                    pipeline_init_protocol=init_note,
                    periods=summ.periods,
                    terminal_adjusted_economic_profit=summ.terminal_adjusted_economic_profit,
                    profit_vs_baseline_usd=summ.terminal_adjusted_economic_profit - base_pi,
                    fixed_order_cost=summ.fixed_order_cost,
                    holding_cost=summ.holding_cost,
                    procurement_spending=summ.procurement_spending,
                    total_ordered_quantity=summ.total_ordered_quantity,
                    micro_immediate_fill_rate=summ.micro_immediate_fill_rate,
                    lost_sales_quantity=summ.lost_sales_quantity,
                    deferred_receipt_rate=summ.deferred_receipt_rate,
                    average_on_hand_inventory=summ.average_on_hand_inventory,
                    all_optimal=summ.all_optimal,
                    max_balance_error=summ.max_balance_error,
                    max_budget_violation=summ.max_budget_violation,
                    max_capacity_violation=summ.max_capacity_violation,
                    max_accounting_error=summ.max_accounting_error,
                    wall_seconds=summ.wall_seconds,
                )
            )
    return pd.DataFrame(rows), cache


def _build_supplier_scenario(
    base_case: Scenario,
    ref_demand: dict[str, float],
    moq_ratio: float,
    lead_time: int,
    premium_pct: float,
) -> Scenario:
    sc = base_case
    if abs(moq_ratio - 0.25) > 1e-12:
        sc = adjust_moq_ratio(sc, moq_ratio, ref_demand)
    if lead_time >= 2:
        sc = adjust_lead_time_steady_state(sc, lead_time)
    if abs(premium_pct) > 1e-12:
        sc = adjust_purchase_price_premium(sc, premium_pct, scale_holding_with_cost=True)
    return sc


def _eval_supplier(
    base_case: Scenario,
    history,
    ref_demand: dict[str, float],
    pid: str,
    gamma: float,
    kappa: float,
    moq_ratio: float,
    lead_time: int,
    premium_pct: float,
) -> RolloutAuditSummary:
    if lead_time == 0:
        sc = base_case
        if abs(moq_ratio - 0.25) > 1e-12:
            sc = adjust_moq_ratio(sc, moq_ratio, ref_demand)
        if abs(premium_pct) > 1e-12:
            sc = adjust_purchase_price_premium(sc, premium_pct, scale_holding_with_cost=True)
        return run_instant_lead_time_zero_rollout(sc, history, pid, gamma, kappa)
    sc = _build_supplier_scenario(base_case, ref_demand, moq_ratio, lead_time, premium_pct)
    return run_validated_26w_rollout(sc, history, pid, gamma, kappa)


def run_supplier_breakeven_premium_study(
    base_case: Scenario,
    history,
    ref_demand: dict[str, float],
    moq_cache: dict[tuple[str, float], RolloutAuditSummary],
    lt_cache: dict[tuple[str, int], RolloutAuditSummary],
    *,
    models: tuple[tuple[str, str, float, float], ...] = (
        ("B4", "B4", 0.0, 1.0),
        ("B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ),
    bisection_steps: int = 6,
) -> pd.DataFrame:
    """Compute exact breakeven unit price premium via (1) profit dilution and (2) 26w bisection backtest.

    Evaluates 5 realistic supplier negotiation offers (Supplier A baseline terms -> Supplier B agile terms):
    1. MOQ_25_to_0:        MOQ 25% -> 0% (No-MOQ flexible vendor, L=1)
    2. MOQ_50_to_10:       MOQ 50% -> 10% (Rigid bulk vendor vs. flexible vendor, L=1)
    3. LeadTime_2w_to_1w:  L=2w -> L=1w (1-week faster local vendor, MOQ=25%)
    4. LeadTime_1w_to_0w:  L=1w -> L=0w (VMI / same-week instant replenishment, MOQ=25%)
    5. Combined_L2M50_to_L1M10: L=2w + MOQ=50% -> L=1w + MOQ=10% (Full agile supplier upgrade)
    """
    avg_unit_cost = scenario_average_unit_cost(base_case, ref_demand)

    offers = [
        ("MOQ_25_to_0", "MOQ 25% -> 0% (L=1)", 0.25, 1, 0.00, 1),
        ("MOQ_50_to_10", "MOQ 50% -> 10% (L=1)", 0.50, 1, 0.10, 1),
        ("LeadTime_2w_to_1w", "Lead Time 2w -> 1w (MOQ=25%)", 0.25, 2, 0.25, 1),
        ("LeadTime_1w_to_0w", "Lead Time 1w -> 0w (MOQ=25%)", 0.25, 1, 0.25, 0),
        ("Combined_L2M50_to_L1M10", "L=2w & MOQ=50% -> L=1w & MOQ=10%", 0.50, 2, 0.10, 1),
    ]

    rows: list[dict[str, Any]] = []
    for offer_id, desc, moq_a, lt_a, moq_b, lt_b in offers:
        for lbl, pid, gamma, kappa in models:
            # Supplier A (baseline price, stricter terms)
            if lt_a == 1 and (lbl, moq_a) in moq_cache:
                sum_a = moq_cache[(lbl, moq_a)]
            elif abs(moq_a - 0.25) <= 1e-12 and (lbl, lt_a) in lt_cache:
                sum_a = lt_cache[(lbl, lt_a)]
            else:
                sum_a = _eval_supplier(base_case, history, ref_demand, pid, gamma, kappa, moq_a, lt_a, 0.0)

            # Supplier B at 0% price premium (improved terms)
            if lt_b == 1 and (lbl, moq_b) in moq_cache:
                sum_b0 = moq_cache[(lbl, moq_b)]
            elif abs(moq_b - 0.25) <= 1e-12 and (lbl, lt_b) in lt_cache:
                sum_b0 = lt_cache[(lbl, lt_b)]
            else:
                sum_b0 = _eval_supplier(base_case, history, ref_demand, pid, gamma, kappa, moq_b, lt_b, 0.0)

            pi_a = sum_a.terminal_adjusted_economic_profit
            pi_b0 = sum_b0.terminal_adjusted_economic_profit
            delta_pi = pi_b0 - pi_a
            q_purch = max(1.0, sum_b0.total_ordered_quantity)
            spend_b0 = max(1.0, sum_b0.procurement_spending)

            # Method 1: Profit-dilution analytical approximation (Delta Pi / Q_purchased)
            dil_usd_per_unit = delta_pi / q_purch
            dil_pct = 100.0 * (delta_pi / spend_b0)

            # Method 2: Direct 26-week rolling bisection on purchase price premium alpha
            # Note: In our 25% gross margin baseline, cost = 0.75*p, so alpha < 0.30 keeps cost < price.
            if delta_pi <= 1e-6:
                be_alpha = 0.0
                be_pi_b = pi_b0
                be_diff = pi_b0 - pi_a
                evals = 0
                bracket_found = False
            else:
                lo = 0.0
                # Start upper bracket near 2.2x dilution estimate, capped safely at 0.20 (20% cost premium)
                hi = min(0.20, max(0.005, 2.2 * (delta_pi / spend_b0)))
                sum_hi = _eval_supplier(base_case, history, ref_demand, pid, gamma, kappa, moq_b, lt_b, hi)
                evals = 1
                while sum_hi.terminal_adjusted_economic_profit > pi_a and hi < 0.25:
                    lo = hi
                    hi = min(0.25, hi * 2.0)
                    sum_hi = _eval_supplier(base_case, history, ref_demand, pid, gamma, kappa, moq_b, lt_b, hi)
                    evals += 1

                bracket_found = sum_hi.terminal_adjusted_economic_profit <= pi_a
                best_alpha = lo
                best_sum = sum_b0
                best_abs = abs(pi_b0 - pi_a)
                if abs(sum_hi.terminal_adjusted_economic_profit - pi_a) < best_abs:
                    best_alpha = hi
                    best_sum = sum_hi
                    best_abs = abs(sum_hi.terminal_adjusted_economic_profit - pi_a)

                for _ in range(bisection_steps):
                    mid = 0.5 * (lo + hi)
                    sum_mid = _eval_supplier(base_case, history, ref_demand, pid, gamma, kappa, moq_b, lt_b, mid)
                    evals += 1
                    diff_m = sum_mid.terminal_adjusted_economic_profit - pi_a
                    if abs(diff_m) < best_abs:
                        best_alpha = mid
                        best_sum = sum_mid
                        best_abs = abs(diff_m)
                    if diff_m > 0.0:
                        lo = mid
                    else:
                        hi = mid

                be_alpha = best_alpha
                be_pi_b = best_sum.terminal_adjusted_economic_profit
                be_diff = be_pi_b - pi_a

            be_pct = 100.0 * be_alpha
            be_usd_per_unit = be_alpha * avg_unit_cost
            rows.append(
                dict(
                    offer_id=offer_id,
                    description=desc,
                    policy_label=lbl,
                    policy_id=pid,
                    gamma=gamma,
                    supplier_a_moq_ratio=moq_a,
                    supplier_a_lead_time=lt_a,
                    supplier_b_moq_ratio=moq_b,
                    supplier_b_lead_time=lt_b,
                    supplier_a_profit_usd=pi_a,
                    supplier_b_zero_premium_profit_usd=pi_b0,
                    profit_gain_zero_premium_usd=delta_pi,
                    supplier_b_purchased_qty=q_purch,
                    supplier_b_procurement_spend_usd=spend_b0,
                    avg_baseline_unit_cost_usd=avg_unit_cost,
                    dilution_premium_usd_per_unit=dil_usd_per_unit,
                    dilution_premium_pct=dil_pct,
                    bisection_breakeven_premium_pct=be_pct,
                    bisection_breakeven_usd_per_unit=be_usd_per_unit,
                    breakeven_backtest_profit_usd=be_pi_b,
                    breakeven_residual_profit_diff_usd=be_diff,
                    bisection_evals=evals,
                    bracket_found=bracket_found,
                )
            )
            print(
                f"      [Prem  {offer_id:24s} {lbl:13s}] dPi=${delta_pi:+7.2f} | "
                f"dil={dil_pct:+.3f}% (${dil_usd_per_unit:+.4f}/u) | "
                f"exact={be_pct:+.3f}% (${be_usd_per_unit:+.4f}/u, res=${be_diff:+.2f})",
                flush=True,
            )

    return pd.DataFrame(rows)
