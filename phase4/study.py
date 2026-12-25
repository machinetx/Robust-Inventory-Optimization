"""Task 5: Frozen real-data Period 200 cross-section and 8-week rolling integration (Period 200-207).

STRICT BOUNDARY:
- Calls ONLY Phase 2 `src.simulation.engine.Engine` and `src.evaluation.run_period`.
- Uses ONLY frozen Validation observations Period 200-207 via `src.freeze.load_frozen`.
- NEVER accesses sealed Testing periods (Period 226-277) or modifies any frozen parameters.
"""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import numpy as np
import pandas as pd

from src.decision_context import build_context
from src.evaluation import run_period
from src.freeze import load_frozen
from src.io import save
from src.optimization import (
    OptimizationConfig,
    SolverConfig,
    make_milp_policy,
)
from src.simulation.engine import Engine
from src.simulation.state import BACK, LOST, MONEY_EPS, Scenario, check

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent

HORIZON = 8
ROLLING_PERIODS = range(200, 208)

# Primary Lost-Sales gamma sweep (0 = B4 deterministic, up to H - L = 7 full controllable box)
PERIOD200_CONFIGS: tuple[tuple[str, str, float], ...] = (
    ("B4", "B4", 0.0),
    ("B5_G0.0", "B5", 0.0),
    ("B5_G0.5", "B5", 0.5),
    ("B5_G1.0", "B5", 1.0),
    ("B5_G2.0", "B5", 2.0),
    ("B5_G3.0", "B5", 3.0),
    ("B5_G5.0", "B5", 5.0),
    ("B5_G7.0", "B5", 7.0),
)

LOST_SALES_CONFIGS: tuple[tuple[str, str, float], ...] = (
    ("B4", "B4", 0.0),
    ("B5_G0.5", "B5", 0.5),
    ("B5_G1.0", "B5", 1.0),
    ("B5_G2.0", "B5", 2.0),
    ("B5_G3.0", "B5", 3.0),
    ("B5_G5.0", "B5", 5.0),
    ("B5_G7.0", "B5", 7.0),
)

# Supplementary Backorder configs
BACKORDER_CONFIGS: tuple[tuple[str, str, float], ...] = (
    ("B4", "B4", 0.0),
    ("B5_G1.0", "B5", 1.0),
    ("B5_G2.0", "B5", 2.0),
    ("B5_G3.0", "B5", 3.0),
)


def _state_token(obj) -> str:
    return sha256(
        json.dumps(asdict(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _validation_demand(history, t: int) -> dict[str, int]:
    check(t in ROLLING_PERIODS, f"period {t} outside Phase 4 8-week validation scope (200-207)")
    one = history.get_sales_history(t + 1, 1)
    check(
        one.period_id.eq(t).all() and one.split.eq("validation").all(),
        "must only use closed validation observations",
    )
    return dict(zip(one.sku_id, one.observed_sales, strict=True))


def run_period200_comparison(
    case: Scenario,
    history,
    solver: SolverConfig,
) -> pd.DataFrame:
    """Compare B4 and B5 (multiple Gamma levels) against Phase 3B baselines at Period 200."""
    eng = Engine(case, mode=LOST)
    eng.begin_period(200)
    ctx = build_context(history, eng)
    budget = float(ctx.resource_constraints.purchasing_budget)

    rows = []

    # 1. Include frozen Phase 3B Period 200 reference baselines (budget_only, lost_sales)
    p3b_sum = pd.read_csv(ROOT / "phase3b/allocation_summary.csv", float_precision="round_trip")
    p3b_200 = p3b_sum[
        (p3b_sum.period == 200)
        & (p3b_sum.allocation_mode == "budget_only")
        & (p3b_sum.fulfillment_mode == LOST)
    ]
    for r in p3b_200.itertuples():
        rows.append(
            dict(
                source="phase3b_baseline",
                policy_label=f"{r.policy_label}+{r.allocation_rule}",
                policy_id=r.policy_id,
                gamma=np.nan,
                horizon=1,
                fulfillment_mode=LOST,
                period=200,
                active_order_skus=int(r.fully_satisfied_skus + r.partially_satisfied_skus),
                total_order_quantity=float(r.allocated_quantity),
                procurement_spending=float(r.allocated_spending),
                purchasing_budget=budget,
                budget_utilization=float(r.budget_utilization),
                fixed_order_cost=float(r.fixed_order_cost_total),
                internal_objective=np.nan,
                mip_gap=np.nan,
                solver_status="HEURISTIC",
                solve_time_seconds=float(r.runtime_seconds),
                num_vars=0,
                num_bin_vars=0,
                num_constrs=0,
            )
        )

    # 2. Solve B4 and B5 (all Gamma levels) on identical Period 200 DecisionContext
    for label, pid, gamma in PERIOD200_CONFIGS:
        cfg = OptimizationConfig(
            policy_id=pid,
            horizon=HORIZON,
            fulfillment_mode=LOST,
            gamma=gamma,
            solver=solver,
        )
        pol = make_milp_policy(cfg)
        plan = pol(ctx)
        sol = pol.history[0].solution
        diag = sol.diagnostics

        qty_total = float(fsum(plan.values()))
        rows.append(
            dict(
                source="phase4_milp",
                policy_label=label,
                policy_id=pid,
                gamma=gamma,
                horizon=HORIZON,
                fulfillment_mode=LOST,
                period=200,
                active_order_skus=sum(1 for v in plan.values() if v > 0),
                total_order_quantity=qty_total,
                procurement_spending=sol.first_period_spending,
                purchasing_budget=budget,
                budget_utilization=sol.first_period_spending / budget,
                fixed_order_cost=sol.first_period_fixed_cost,
                internal_objective=diag.objective_value,
                mip_gap=diag.mip_gap,
                solver_status=diag.status_name,
                solve_time_seconds=diag.runtime_seconds,
                num_vars=diag.num_vars,
                num_bin_vars=diag.num_bin_vars,
                num_constrs=diag.num_constrs,
            )
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "period200_milp_comparison.csv")
    return df


def run_rolling_integration(
    case: Scenario,
    history,
    solver: SolverConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 8-week rolling integration (Period 200-207) strictly via Phase 2 Engine."""
    summary_rows = []
    step_rows = []

    run_plan: list[tuple[str, str, str, float]] = [
        (LOST, label, pid, gamma) for label, pid, gamma in LOST_SALES_CONFIGS
    ] + [
        (BACK, label, pid, gamma) for label, pid, gamma in BACKORDER_CONFIGS
    ]

    for mode, label, pid, gamma in run_plan:
        eng = Engine(case, mode=mode)
        opening_sha = _state_token(eng.get_state())
        cfg = OptimizationConfig(
            policy_id=pid,
            horizon=HORIZON,
            fulfillment_mode=mode,
            gamma=gamma,
            solver=solver,
        )
        pol = make_milp_policy(cfg)

        max_bal_err = 0.0
        max_acc_err = 0.0
        max_bud_viol = 0.0
        max_cap_viol = 0.0
        total_deferred = 0.0
        total_received = 0.0
        total_scheduled = 0.0
        solve_times = []
        mip_gaps = []
        statuses = []
        num_vars_list = []
        num_bin_list = []
        num_constrs_list = []
        max_cap_slack = 0.0

        for t in ROLLING_PERIODS:
            def reveal(period, _eng=eng):
                check(_eng.phase == "committed", "early demand reveal")
                return _validation_demand(history, period)

            p_res = run_period(eng, t, history, pol, reveal)
            rec = pol.history[-1]
            diag = rec.solution.diagnostics

            max_bal_err = max(max_bal_err, float(p_res.audit.balance_error))
            max_acc_err = max(max_acc_err, float(p_res.audit.accounting_error))
            max_bud_viol = max(max_bud_viol, float(p_res.audit.budget_violation))
            max_cap_viol = max(max_cap_viol, float(p_res.audit.capacity_violation))
            total_deferred += fsum(f.deferred_quantity for f in p_res.flows)
            total_received += fsum(f.received_quantity for f in p_res.flows)
            total_scheduled += fsum(f.scheduled_arrivals for f in p_res.flows)

            solve_times.append(diag.runtime_seconds)
            mip_gaps.append(diag.mip_gap)
            statuses.append(diag.status_name)
            num_vars_list.append(diag.num_vars)
            num_bin_list.append(diag.num_bin_vars)
            num_constrs_list.append(diag.num_constrs)
            max_cap_slack = max(max_cap_slack, max(rec.solution.capacity_slack))

            step_rows.append(
                dict(
                    policy_label=label,
                    policy_id=pid,
                    gamma=gamma,
                    fulfillment_mode=mode,
                    period=t,
                    active_order_skus=len(rec.submitted_plan),
                    ordered_quantity=float(fsum(rec.submitted_plan.values())),
                    procurement_spending=float(p_res.money.variable_procurement_cost),
                    fixed_order_cost=float(p_res.money.fixed_order_cost),
                    holding_cost=float(p_res.money.holding_cost),
                    economic_profit=float(p_res.money.economic_profit),
                    internal_objective=diag.objective_value,
                    mip_gap=diag.mip_gap,
                    solver_status=diag.status_name,
                    solve_time_seconds=diag.runtime_seconds,
                    num_vars=diag.num_vars,
                    num_bin_vars=diag.num_bin_vars,
                    num_constrs=diag.num_constrs,
                    node_count=diag.node_count,
                    exogenous_sha256=rec.exogenous_sha256,
                )
            )

        kpis = eng.finalize()
        audit_ok = (
            max_bal_err == 0.0
            and max_bud_viol == 0.0
            and max_cap_viol == 0.0
            and max_acc_err <= MONEY_EPS
        )
        check(audit_ok, f"Phase 2 audit failure on {label} ({mode})")

        row = dict(
            policy_label=label,
            policy_id=pid,
            gamma=gamma,
            horizon=HORIZON,
            fulfillment_mode=mode,
            periods=len(eng.get_ledger()),
            opening_sha256=opening_sha,
            total_scheduled_arrivals=total_scheduled,
            total_received_quantity=total_received,
            total_deferred_quantity=total_deferred,
            max_balance_error=max_bal_err,
            max_accounting_error=max_acc_err,
            max_budget_violation=max_bud_viol,
            max_capacity_violation=max_cap_viol,
            max_internal_cap_slack=max_cap_slack,
            all_optimal=all(s == "OPTIMAL" for s in statuses),
            statuses=",".join(sorted(set(statuses))),
            mean_solve_time_seconds=float(np.mean(solve_times)),
            max_solve_time_seconds=float(np.max(solve_times)),
            total_solve_time_seconds=float(fsum(solve_times)),
            mean_mip_gap=float(np.mean(mip_gaps)),
            max_mip_gap=float(np.max(mip_gaps)),
            num_vars=int(num_vars_list[0]),
            num_bin_vars=int(num_bin_list[0]),
            num_constrs=int(num_constrs_list[0]),
            status="PASS" if audit_ok else "FAIL",
        )
        # Merge all Phase 2 KPI dictionary metrics
        for k, v in kpis.items():
            if k not in row:
                row[k] = v
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_steps = pd.DataFrame(step_rows)
    save(df_summary, OUT / "rolling_integration.csv")
    save(df_steps, OUT / "rolling_weekly_diagnostics.csv")
    return df_summary, df_steps


def run_all() -> None:
    snap, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snap)
    solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)

    df_p200 = run_period200_comparison(case, history, solver)
    df_roll, df_steps = run_rolling_integration(case, history, solver)

    print(f"Period 200 comparison rows: {len(df_p200)}")
    print(f"8-week rolling integration trajectories: {len(df_roll)} (weekly steps: {len(df_steps)})")
    ls = df_roll[df_roll.fulfillment_mode == LOST]
    print("\n--- Lost-Sales 8-Week Rolling Summary (Period 200-207) ---")
    for r in ls.itertuples():
        print(
            f"  {r.policy_label:8s} (G={r.gamma:.1f}): profit=${r.terminal_adjusted_economic_profit:8.2f}, "
            f"fixed=${r.fixed_order_cost:7.2f}, hold=${r.holding_cost:6.2f}, "
            f"fill={100*r.micro_immediate_fill_rate:5.2f}%, lost={int(r.lost_sales_quantity):4d}, "
            f"defer={r.total_deferred_quantity:5.0f}, mean_t={1000*r.mean_solve_time_seconds:5.1f}ms, "
            f"max_gap={r.max_mip_gap:.2e}, opt={r.all_optimal}"
        )
    bo = df_roll[df_roll.fulfillment_mode == BACK]
    print("\n--- Backorder 8-Week Rolling Summary (Period 200-207) ---")
    for r in bo.itertuples():
        print(
            f"  {r.policy_label:8s} (G={r.gamma:.1f}): adj_profit=${r.terminal_adjusted_economic_profit:8.2f}, "
            f"fixed=${r.fixed_order_cost:7.2f}, hold=${r.holding_cost:6.2f}, "
            f"fill={100*r.micro_immediate_fill_rate:5.2f}%, end_bo={int(r.ending_backorders):4d}, "
            f"mean_t={1000*r.mean_solve_time_seconds:5.1f}ms, max_gap={r.max_mip_gap:.2e}, opt={r.all_optimal}"
        )


if __name__ == "__main__":
    run_all()
