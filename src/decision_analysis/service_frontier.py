"""Task 3: Cost-Service Trade-Off Frontier (B4 vs. B5 vs. Phase 5 Classical Baselines)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.simulation.state import LOST, Scenario
from .diagnostics import RolloutAuditSummary, run_validated_26w_rollout
from .scenarios import adjust_lost_sales_penalty

EXTRA_PENALTY_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
GAMMA_KNOB_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0)


def _mark_pareto_frontier(df_sub: pd.DataFrame, cost_col: str) -> list[bool]:
    """Identify non-dominated points (higher fill rate at strictly lower/equal cost)."""
    fills = df_sub["micro_immediate_fill_rate"].to_numpy(dtype=float)
    costs = df_sub[cost_col].to_numpy(dtype=float)
    n = len(df_sub)
    is_nd = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if fills[j] >= fills[i] - 1e-12 and costs[j] <= costs[i] + 1e-9:
                if fills[j] > fills[i] + 1e-12 or costs[j] < costs[i] - 1e-9:
                    is_nd[i] = False
                    break
    return is_nd


def _compute_marginal_cost_per_pp(df_sub: pd.DataFrame, cost_col: str) -> list[float]:
    """Along Pareto points sorted by fill rate, compute d(Cost) / d(FillRate in percentage points)."""
    n = len(df_sub)
    vals = [float("nan")] * n
    pareto_idx = [i for i, flag in enumerate(df_sub["is_pareto_cash"].tolist()) if flag]
    pareto_idx.sort(key=lambda i: float(df_sub.iloc[i]["micro_immediate_fill_rate"]))
    for pos in range(1, len(pareto_idx)):
        prev_i = pareto_idx[pos - 1]
        cur_i = pareto_idx[pos]
        d_pp = 100.0 * (
            float(df_sub.iloc[cur_i]["micro_immediate_fill_rate"])
            - float(df_sub.iloc[prev_i]["micro_immediate_fill_rate"])
        )
        d_cost = float(df_sub.iloc[cur_i][cost_col]) - float(df_sub.iloc[prev_i][cost_col])
        if d_pp > 1e-6:
            vals[cur_i] = d_cost / d_pp
    return vals


def run_cost_service_frontier_study(
    base_case: Scenario,
    history,
    root: Path,
    *,
    penalty_grid: tuple[float, ...] = EXTRA_PENALTY_GRID,
    gamma_knob_grid: tuple[float, ...] = GAMMA_KNOB_GRID,
    baseline_cache: dict[tuple[str, str, float], RolloutAuditSummary] | None = None,
) -> pd.DataFrame:
    """Sweep x_extra and Gamma on 26-week Validation to trace B4 & B5 Cost-Service frontiers."""
    rows: list[dict[str, Any]] = []

    def add_row(
        series_group: str,
        knob_name: str,
        knob_value: float,
        policy_label: str,
        pid: str,
        gamma: float,
        kappa: float,
        x_extra: float,
        summ: RolloutAuditSummary,
    ) -> None:
        rows.append(
            dict(
                series_group=series_group,
                knob_name=knob_name,
                knob_value=float(knob_value),
                policy_label=policy_label,
                policy_id=pid,
                gamma=float(gamma),
                kappa=float(kappa),
                extra_lost_sales_penalty=float(x_extra),
                micro_immediate_fill_rate=summ.micro_immediate_fill_rate,
                fill_rate_pct=100.0 * summ.micro_immediate_fill_rate,
                lost_sales_quantity=summ.lost_sales_quantity,
                procurement_spending=summ.procurement_spending,
                fixed_order_cost=summ.fixed_order_cost,
                holding_cost=summ.holding_cost,
                total_operating_cost_cash=summ.total_operating_cost_cash,
                non_cogs_operating_cost=summ.non_cogs_operating_cost,
                cogs_plus_opex=summ.cost_of_goods_sold + summ.non_cogs_operating_cost,
                economic_profit_base_x0=summ.economic_profit_ex_extra_penalty,
                economic_profit_with_penalty=summ.terminal_adjusted_economic_profit,
                deferred_receipt_rate=summ.deferred_receipt_rate,
                budget_utilization=summ.budget_utilization,
                all_optimal=summ.all_optimal,
                max_balance_error=summ.max_balance_error,
                max_budget_violation=summ.max_budget_violation,
                max_capacity_violation=summ.max_capacity_violation,
                max_accounting_error=summ.max_accounting_error,
                wall_seconds=summ.wall_seconds,
            )
        )

    # 1. B4 (Gamma=0) x_extra sweep
    for x_pen in penalty_grid:
        if abs(x_pen) <= 1e-12 and baseline_cache and ("B4", "budget", 1.0) in baseline_cache:
            summ = baseline_cache[("B4", "budget", 1.0)]
        else:
            sc = adjust_lost_sales_penalty(base_case, x_pen)
            summ = run_validated_26w_rollout(sc, history, "B4", 0.0, 1.0)
        add_row("B4_penalty_sweep", "x_extra", x_pen, f"B4_x{x_pen:g}", "B4", 0.0, 1.0, x_pen, summ)
        print(
            f"      [Front B4 x={x_pen:5.2f}] fill={100*summ.micro_immediate_fill_rate:6.3f}% "
            f"cash_cost=${summ.total_operating_cost_cash:9,.2f} "
            f"fix+hold=${summ.non_cogs_operating_cost:7,.2f} base_pi=${summ.economic_profit_ex_extra_penalty:9,.2f}",
            flush=True,
        )

    # 2. B5 (Gamma=1.0, kappa=1.0) x_extra sweep
    for x_pen in penalty_grid:
        if abs(x_pen) <= 1e-12 and baseline_cache and ("B5_G1.0_K1.0", "budget", 1.0) in baseline_cache:
            summ = baseline_cache[("B5_G1.0_K1.0", "budget", 1.0)]
        else:
            sc = adjust_lost_sales_penalty(base_case, x_pen)
            summ = run_validated_26w_rollout(sc, history, "B5", 1.0, 1.0)
        add_row("B5_penalty_sweep", "x_extra", x_pen, f"B5_G1.0_x{x_pen:g}", "B5", 1.0, 1.0, x_pen, summ)
        print(
            f"      [Front B5 x={x_pen:5.2f}] fill={100*summ.micro_immediate_fill_rate:6.3f}% "
            f"cash_cost=${summ.total_operating_cost_cash:9,.2f} "
            f"fix+hold=${summ.non_cogs_operating_cost:7,.2f} base_pi=${summ.economic_profit_ex_extra_penalty:9,.2f}",
            flush=True,
        )

    # 3. B5 Gamma-knob sweep at x_extra = 0.0 (kappa = 1.0)
    for g in gamma_knob_grid:
        if abs(g - 1.0) <= 1e-12 and baseline_cache and ("B5_G1.0_K1.0", "budget", 1.0) in baseline_cache:
            summ = baseline_cache[("B5_G1.0_K1.0", "budget", 1.0)]
        else:
            summ = run_validated_26w_rollout(base_case, history, "B5", g, 1.0)
        add_row("B5_gamma_sweep", "gamma", g, f"B5_G{g:g}_x0", "B5", g, 1.0, 0.0, summ)
        print(
            f"      [Front B5 G={g:4.2f}] fill={100*summ.micro_immediate_fill_rate:6.3f}% "
            f"cash_cost=${summ.total_operating_cost_cash:9,.2f} "
            f"fix+hold=${summ.non_cogs_operating_cost:7,.2f} base_pi=${summ.economic_profit_ex_extra_penalty:9,.2f}",
            flush=True,
        )

    # 4. Append frozen Phase 5 classical baselines (B0-B3 + B6 Oracle) read-only for overlay
    p5 = pd.read_csv(root / "phase5/validation_26w_summary.csv", float_precision="round_trip")
    p5_ls = p5[p5.fulfillment_mode == LOST]
    keep_classical = (
        "B0+R1",
        "B1-Strict+R1",
        "B1-Flexible+R1",
        "B2+R1",
        "B2+R2",
        "B3+R1",
        "B6_Oracle",
    )
    for r in p5_ls[p5_ls.policy_label.isin(keep_classical)].itertuples():
        proc = float(r.procurement_spending)
        fix = float(r.fixed_order_cost)
        hold = float(r.holding_cost)
        cogs = float(r.cost_of_goods_sold)
        rows.append(
            dict(
                series_group="phase5_reference_oracle" if r.policy_label == "B6_Oracle" else "phase5_classical_baseline",
                knob_name="reference",
                knob_value=0.0,
                policy_label=str(r.policy_label),
                policy_id=str(r.policy_id),
                gamma=float("nan"),
                kappa=float("nan"),
                extra_lost_sales_penalty=0.0,
                micro_immediate_fill_rate=float(r.micro_immediate_fill_rate),
                fill_rate_pct=100.0 * float(r.micro_immediate_fill_rate),
                lost_sales_quantity=int(r.lost_sales_quantity),
                procurement_spending=proc,
                fixed_order_cost=fix,
                holding_cost=hold,
                total_operating_cost_cash=proc + fix + hold,
                non_cogs_operating_cost=fix + hold,
                cogs_plus_opex=cogs + fix + hold,
                economic_profit_base_x0=float(r.terminal_adjusted_economic_profit),
                economic_profit_with_penalty=float(r.terminal_adjusted_economic_profit),
                deferred_receipt_rate=float(r.deferred_receipt_rate),
                budget_utilization=float(r.budget_utilization),
                all_optimal=bool(r.all_optimal),
                max_balance_error=float(r.max_balance_error),
                max_budget_violation=float(r.max_budget_violation),
                max_capacity_violation=float(r.max_capacity_violation),
                max_accounting_error=float(r.max_accounting_error),
                wall_seconds=float(r.wall_time_seconds),
            )
        )

    df = pd.DataFrame(rows)
    df["is_pareto_cash"] = False
    df["is_pareto_non_cogs"] = False
    df["marginal_cash_cost_per_pp"] = float("nan")
    df["marginal_non_cogs_cost_per_pp"] = float("nan")

    # Mark Pareto frontiers separately for B4 family and combined B5 family (x_extra + Gamma)
    for mask in (
        df.policy_id == "B4",
        df.policy_id == "B5",
    ):
        idx = df.index[mask].tolist()
        sub = df.loc[idx].copy()
        nd_cash = _mark_pareto_frontier(sub, "total_operating_cost_cash")
        nd_opex = _mark_pareto_frontier(sub, "non_cogs_operating_cost")
        sub["is_pareto_cash"] = nd_cash
        sub["is_pareto_non_cogs"] = nd_opex
        mc_cash = _compute_marginal_cost_per_pp(sub, "total_operating_cost_cash")
        # Compute marginal non-COGS cost along non-COGS Pareto front
        sub_tmp = sub.copy()
        sub_tmp["is_pareto_cash"] = nd_opex
        mc_opex = _compute_marginal_cost_per_pp(sub_tmp, "non_cogs_operating_cost")

        df.loc[idx, "is_pareto_cash"] = nd_cash
        df.loc[idx, "is_pareto_non_cogs"] = nd_opex
        df.loc[idx, "marginal_cash_cost_per_pp"] = mc_cash
        df.loc[idx, "marginal_non_cogs_cost_per_pp"] = mc_opex

    return df
