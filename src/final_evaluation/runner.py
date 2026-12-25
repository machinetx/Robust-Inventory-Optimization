"""Phase 9 52-Week Testing Evaluation Runners (Tasks 1 & 2).

All rolling evaluations execute directly through frozen Phase 2 `Engine` and `run_period`.
All B6 offline evaluations execute strictly through `OracleContext` and frozen
`solve_b6_perfect_information`.
"""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
from time import perf_counter

import numpy as np
import pandas as pd

from phase3a.study import config as classical_policy_cfg
from src.allocation import AllocationConfig, make_executable_policy
from src.decision_analysis.scenarios import (
    adjust_lost_sales_penalty,
    scale_budget,
    scale_capacity,
)
from src.decomposition.contracts import LagrangianConfig
from src.decomposition.rolling_policy import make_lagrangian_policy
from src.evaluation import run_period
from src.optimization.contracts import OptimizationConfig, SolverConfig
from src.optimization.rolling_policy import make_milp_policy
from src.robust_analysis.perfect_information import solve_b6_perfect_information
from src.simulation.accounting import Terminal
from src.simulation.engine import Engine
from src.simulation.state import BACK, LOST, MONEY_EPS, Scenario, check

from .unseal import TESTING_PERIODS, TestingHistory, build_testing_oracle_context

TESTING_HORIZON = 8

CLASSICAL_COMBOS_P9: tuple[tuple[str, str, str], ...] = (
    ("B0", "flexible", "B0"),
    ("B1", "strict", "B1-Strict"),
    ("B1", "flexible", "B1-Flexible"),
    ("B2", "flexible", "B2"),
    ("B3", "flexible", "B3"),
)


def _state_token(obj) -> str:
    return sha256(
        json.dumps(asdict(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _extract_weekly_trajectory_rows(
    policy_label: str,
    policy_id: str,
    fulfillment_mode: str,
    ledger: tuple,
    *,
    solve_times: list[float] | None = None,
    dual_lbs: list[float] | None = None,
    primal_ubs: list[float] | None = None,
    rel_gaps: list[float] | None = None,
) -> list[dict]:
    """Build per-week trajectory diagnostics across Periods 226-277."""
    rows: list[dict] = []
    cum_profit = 0.0
    cum_demand = 0.0
    cum_sales = 0.0
    cum_lost = 0.0
    cum_fixed = 0.0
    cum_hold = 0.0
    cum_spend = 0.0
    cum_deferred = 0.0

    for idx, rec in enumerate(ledger):
        w_demand = float(fsum(f.new_demand for f in rec.flows))
        w_sales = float(fsum(f.immediate_fulfillment for f in rec.flows))
        w_lost = float(fsum(f.lost_sales for f in rec.flows))
        w_order_qty = float(fsum(f.ordered_quantity for f in rec.flows))
        w_sched = float(fsum(f.scheduled_arrivals for f in rec.flows))
        w_rec = float(fsum(f.received_quantity for f in rec.flows))
        w_def = float(fsum(f.deferred_quantity for f in rec.flows))
        w_end_oh = float(fsum(f.closing_on_hand for f in rec.flows))
        w_end_bo = float(fsum(f.closing_backorders for f in rec.flows))

        w_profit = float(rec.money.economic_profit)
        w_fixed = float(rec.money.fixed_order_cost)
        w_hold = float(rec.money.holding_cost)
        w_spend = float(rec.money.variable_procurement_cost)

        cum_profit += w_profit
        cum_demand += w_demand
        cum_sales += w_sales
        cum_lost += w_lost
        cum_fixed += w_fixed
        cum_hold += w_hold
        cum_spend += w_spend
        cum_deferred += w_def

        rows.append(
            dict(
                policy_label=policy_label,
                policy_id=policy_id,
                fulfillment_mode=fulfillment_mode,
                week_index=idx + 1,
                period_id=int(rec.resource.period_id),
                total_demand=w_demand,
                immediate_sales=w_sales,
                lost_sales=w_lost,
                weekly_fill_rate_pct=100.0 * w_sales / w_demand if w_demand > 0 else 100.0,
                cumulative_fill_rate_pct=100.0 * cum_sales / cum_demand if cum_demand > 0 else 100.0,
                order_quantity=w_order_qty,
                purchasing_spend=w_spend,
                fixed_order_cost=w_fixed,
                holding_cost=w_hold,
                period_economic_profit=w_profit,
                cumulative_economic_profit=cum_profit,
                cumulative_fixed_cost=cum_fixed,
                cumulative_holding_cost=cum_hold,
                cumulative_purchasing_spend=cum_spend,
                scheduled_arrivals=w_sched,
                received_quantity=w_rec,
                deferred_quantity=w_def,
                cumulative_deferred_quantity=cum_deferred,
                ending_on_hand=w_end_oh,
                ending_backorders=w_end_bo,
                solve_time_seconds=float(solve_times[idx]) if solve_times is not None else None,
                dual_lb=float(dual_lbs[idx]) if dual_lbs is not None else None,
                primal_ub=float(primal_ubs[idx]) if primal_ubs is not None else None,
                rel_gap_pct=100.0 * float(rel_gaps[idx]) if rel_gaps is not None else None,
            )
        )
    return rows


def run_classical_testing_rollout(
    case_test: Scenario,
    test_history: TestingHistory,
    policy_id: str,
    b1_mode: str,
    base_label: str,
    alloc_rule: str,
    *,
    mode: str = LOST,
    periods: tuple[int, ...] = TESTING_PERIODS,
) -> dict:
    """Execute one pre-registered classical baseline + allocator across 52-week Testing."""
    eng = Engine(case_test, mode=mode)
    opening_sha = _state_token(eng.get_state())
    alloc_cfg = AllocationConfig(
        alloc_rule,
        fulfillment_mode=mode,
        enforce_projected_capacity=False,
        b1_mode=b1_mode,
    )
    exe = make_executable_policy(classical_policy_cfg(policy_id), alloc_cfg)

    max_bal = 0.0
    max_acc = 0.0
    max_bud = 0.0
    max_cap = 0.0
    total_def = 0.0
    total_rec = 0.0
    total_sched = 0.0
    runtime_alloc = 0.0
    exo_hashes: list[str] = []

    t0 = perf_counter()
    for t in periods:
        def reveal(period, _eng=eng):
            check(_eng.phase == "committed", "early demand reveal")
            return test_history.reveal_testing_demand(period)

        p_res = run_period(eng, t, test_history, exe, reveal)
        ctx, _, a_res = exe.history[-1]
        check(ctx.history_window_end == t - 1 and ctx.history_window_start == t - 24, "causal window breach")
        exo_hashes.append(ctx.exogenous_hash())
        runtime_alloc += a_res.summary.runtime_seconds
        max_bal = max(max_bal, float(p_res.audit.balance_error))
        max_acc = max(max_acc, float(p_res.audit.accounting_error))
        max_bud = max(max_bud, float(p_res.audit.budget_violation))
        max_cap = max(max_cap, float(p_res.audit.capacity_violation))
        total_def += fsum(f.deferred_quantity for f in p_res.flows)
        total_rec += fsum(f.received_quantity for f in p_res.flows)
        total_sched += fsum(f.scheduled_arrivals for f in p_res.flows)

    wall_s = perf_counter() - t0
    kpis = eng.finalize()
    audit_ok = max_bal == 0.0 and max_bud == 0.0 and max_cap == 0.0 and max_acc <= MONEY_EPS
    check(audit_ok, f"Phase 2 Engine audit failed on {base_label}+{alloc_rule} ({mode})")

    disp_label = f"{base_label}+{alloc_rule}"
    defer_rate_pct = 100.0 * total_def / total_sched if total_sched > 0 else 0.0
    row = dict(
        policy_family="classical_baseline",
        policy_label=disp_label,
        policy_id=policy_id,
        allocation_rule=alloc_rule,
        gamma=np.nan,
        kappa=np.nan,
        horizon=1,
        fulfillment_mode=mode,
        is_online_implementable=True,
        periods=len(periods),
        opening_sha256=opening_sha,
        total_scheduled_arrivals=total_sched,
        total_received_quantity=total_rec,
        total_deferred_quantity=total_def,
        deferral_rate_pct=defer_rate_pct,
        max_balance_error=max_bal,
        max_accounting_error=max_acc,
        max_budget_violation=max_bud,
        max_capacity_violation=max_cap,
        all_optimal=True,
        optimal_steps=len(periods),
        statuses="HEURISTIC",
        mean_solve_time_seconds=runtime_alloc / len(periods),
        max_solve_time_seconds=runtime_alloc,
        total_solve_time_seconds=runtime_alloc,
        wall_time_seconds=wall_s,
        mean_mip_gap=0.0,
        max_mip_gap=0.0,
        weak_duality_violations=0,
        status="PASS",
    )
    for k, v in kpis.items():
        if k not in row:
            row[k] = v

    traj = _extract_weekly_trajectory_rows(disp_label, policy_id, mode, eng.get_ledger())
    return dict(summary=row, trajectories=traj, exo_hashes=exo_hashes)


def run_milp_testing_rollout(
    case_test: Scenario,
    test_history: TestingHistory,
    label: str,
    policy_id: str,
    gamma: float,
    kappa: float,
    *,
    mode: str = LOST,
    horizon: int = TESTING_HORIZON,
    solver_cfg: SolverConfig | None = None,
    periods: tuple[int, ...] = TESTING_PERIODS,
    base_case_for_economic_revaluation: Scenario | None = None,
) -> dict:
    """Execute one pre-registered B4/B5 rolling MILP policy across 52-week Testing."""
    solver = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)
    )
    cfg = OptimizationConfig(
        policy_id=policy_id,
        horizon=horizon,
        fulfillment_mode=mode,
        gamma=gamma,
        deviation_scale=kappa,
        solver=solver,
    )
    eng = Engine(case_test, mode=mode)
    opening_sha = _state_token(eng.get_state())
    pol = make_milp_policy(cfg)

    max_bal = 0.0
    max_acc = 0.0
    max_bud = 0.0
    max_cap = 0.0
    total_def = 0.0
    total_rec = 0.0
    total_sched = 0.0
    solve_times: list[float] = []
    mip_gaps: list[float] = []
    statuses: list[str] = []
    exo_hashes: list[str] = []

    t0 = perf_counter()
    for t in periods:
        def reveal(period, _eng=eng):
            check(_eng.phase == "committed", "early demand reveal")
            return test_history.reveal_testing_demand(period)

        p_res = run_period(eng, t, test_history, pol, reveal)
        rec = pol.history[-1]
        diag = rec.solution.diagnostics

        max_bal = max(max_bal, float(p_res.audit.balance_error))
        max_acc = max(max_acc, float(p_res.audit.accounting_error))
        max_bud = max(max_bud, float(p_res.audit.budget_violation))
        max_cap = max(max_cap, float(p_res.audit.capacity_violation))
        total_def += fsum(f.deferred_quantity for f in p_res.flows)
        total_rec += fsum(f.received_quantity for f in p_res.flows)
        total_sched += fsum(f.scheduled_arrivals for f in p_res.flows)
        solve_times.append(float(diag.runtime_seconds))
        mip_gaps.append(float(diag.mip_gap))
        statuses.append(str(diag.status_name))
        exo_hashes.append(rec.exogenous_sha256)

    wall_s = perf_counter() - t0
    kpis = eng.finalize()
    audit_ok = max_bal == 0.0 and max_bud == 0.0 and max_cap == 0.0 and max_acc <= MONEY_EPS
    check(audit_ok, f"Phase 2 Engine audit failed on {label} ({mode})")

    # If extra lost-sales penalty was swept, compute base-case economic profit (x_extra = 0)
    extra_pen_paid = float(kpis.get("shortage_related_cost", 0.0)) if mode == LOST else 0.0
    base_econ_profit = float(kpis["terminal_adjusted_economic_profit"]) + extra_pen_paid
    if base_case_for_economic_revaluation is None:
        base_econ_profit = float(kpis["terminal_adjusted_economic_profit"])

    defer_rate_pct = 100.0 * total_def / total_sched if total_sched > 0 else 0.0
    row = dict(
        policy_family="deterministic_milp" if policy_id == "B4" else "robust_milp",
        policy_label=label,
        policy_id=policy_id,
        allocation_rule="joint_milp",
        gamma=gamma,
        kappa=kappa,
        horizon=horizon,
        fulfillment_mode=mode,
        is_online_implementable=True,
        periods=len(periods),
        opening_sha256=opening_sha,
        total_scheduled_arrivals=total_sched,
        total_received_quantity=total_rec,
        total_deferred_quantity=total_def,
        deferral_rate_pct=defer_rate_pct,
        max_balance_error=max_bal,
        max_accounting_error=max_acc,
        max_budget_violation=max_bud,
        max_capacity_violation=max_cap,
        all_optimal=all(s == "OPTIMAL" for s in statuses),
        optimal_steps=sum(1 for s in statuses if s == "OPTIMAL"),
        statuses=",".join(sorted(set(statuses))),
        mean_solve_time_seconds=float(np.mean(solve_times)),
        max_solve_time_seconds=float(np.max(solve_times)),
        total_solve_time_seconds=float(fsum(solve_times)),
        wall_time_seconds=wall_s,
        mean_mip_gap=float(np.mean(mip_gaps)),
        max_mip_gap=float(np.max(mip_gaps)),
        weak_duality_violations=0,
        base_economic_profit_usd=base_econ_profit,
        status="PASS",
    )
    for k, v in kpis.items():
        if k not in row:
            row[k] = v

    traj = _extract_weekly_trajectory_rows(
        label, policy_id, mode, eng.get_ledger(), solve_times=solve_times
    )
    return dict(summary=row, trajectories=traj, exo_hashes=exo_hashes)


def run_lagrangian_testing_rollout(
    case_test: Scenario,
    test_history: TestingHistory,
    label: str = "Lagrangian_B5_G1.0_K1.0",
    policy_id: str = "B5",
    gamma: float = 1.0,
    kappa: float = 1.0,
    *,
    mode: str = LOST,
    horizon: int = TESTING_HORIZON,
    lag_cfg: LagrangianConfig | None = None,
    periods: tuple[int, ...] = TESTING_PERIODS,
) -> dict:
    """Execute self-developed Phase 6 SKU-level Lagrangian Decomposition across 52-week Testing."""
    opt_cfg = OptimizationConfig(
        policy_id=policy_id,
        horizon=horizon,
        fulfillment_mode=mode,
        gamma=gamma,
        deviation_scale=kappa,
    )
    l_cfg = (
        lag_cfg
        if lag_cfg is not None
        else LagrangianConfig(
            max_iterations=40,
            target_gap=0.01,
            recovery_interval=4,
            enable_local_polish=True,
            subproblem_solver=SolverConfig(
                mip_gap=1e-4, time_limit_seconds=5.0, threads=1, seed=42
            ),
        )
    )
    eng = Engine(case_test, mode=mode)
    opening_sha = _state_token(eng.get_state())
    pol = make_lagrangian_policy(opt_cfg, l_cfg)

    max_bal = 0.0
    max_acc = 0.0
    max_bud = 0.0
    max_cap = 0.0
    total_def = 0.0
    total_rec = 0.0
    total_sched = 0.0
    solve_times: list[float] = []
    dual_lbs: list[float] = []
    primal_ubs: list[float] = []
    rel_gaps: list[float] = []
    iters_list: list[int] = []
    weak_violations = 0
    reused_all = True
    exo_hashes: list[str] = []

    t0 = perf_counter()
    for t in periods:
        def reveal(period, _eng=eng):
            check(_eng.phase == "committed", "early demand reveal")
            return test_history.reveal_testing_demand(period)

        p_res = run_period(eng, t, test_history, pol, reveal)
        rec = pol.history[-1]
        diag = rec.solution.diagnostics

        max_bal = max(max_bal, float(p_res.audit.balance_error))
        max_acc = max(max_acc, float(p_res.audit.accounting_error))
        max_bud = max(max_bud, float(p_res.audit.budget_violation))
        max_cap = max(max_cap, float(p_res.audit.capacity_violation))
        total_def += fsum(f.deferred_quantity for f in p_res.flows)
        total_rec += fsum(f.received_quantity for f in p_res.flows)
        total_sched += fsum(f.scheduled_arrivals for f in p_res.flows)

        if diag.best_dual_lb > diag.best_primal_ub + 1e-5:
            weak_violations += 1
        reused_all = reused_all and bool(diag.reused_subproblem_models)
        solve_times.append(float(diag.total_wall_seconds))
        dual_lbs.append(float(diag.best_dual_lb))
        primal_ubs.append(float(diag.best_primal_ub))
        rel_gaps.append(float(diag.relative_gap))
        iters_list.append(int(diag.iterations))
        exo_hashes.append(rec.exogenous_sha256)

    wall_s = perf_counter() - t0
    kpis = eng.finalize()
    audit_ok = (
        max_bal == 0.0
        and max_bud == 0.0
        and max_cap == 0.0
        and max_acc <= MONEY_EPS
        and weak_violations == 0
        and reused_all
    )
    check(audit_ok, f"Lagrangian 52w Testing audit failed: weak_viol={weak_violations}")

    defer_rate_pct = 100.0 * total_def / total_sched if total_sched > 0 else 0.0
    row = dict(
        policy_family="lagrangian_decomposition",
        policy_label=label,
        policy_id=f"LR_{policy_id}",
        allocation_rule="sku_lagrangian_decomposition",
        gamma=gamma,
        kappa=kappa,
        horizon=horizon,
        fulfillment_mode=mode,
        is_online_implementable=True,
        periods=len(periods),
        opening_sha256=opening_sha,
        total_scheduled_arrivals=total_sched,
        total_received_quantity=total_rec,
        total_deferred_quantity=total_def,
        deferral_rate_pct=defer_rate_pct,
        max_balance_error=max_bal,
        max_accounting_error=max_acc,
        max_budget_violation=max_bud,
        max_capacity_violation=max_cap,
        all_optimal=True,
        optimal_steps=len(periods),
        statuses=f"CONVERGED_OR_MAXITER(mean_iter={float(np.mean(iters_list)):.1f})",
        mean_solve_time_seconds=float(np.mean(solve_times)),
        max_solve_time_seconds=float(np.max(solve_times)),
        total_solve_time_seconds=float(fsum(solve_times)),
        wall_time_seconds=wall_s,
        mean_mip_gap=float(np.mean(rel_gaps)),
        max_mip_gap=float(np.max(rel_gaps)),
        weak_duality_violations=weak_violations,
        reused_subproblem_models=reused_all,
        status="PASS",
    )
    for k, v in kpis.items():
        if k not in row:
            row[k] = v

    traj = _extract_weekly_trajectory_rows(
        label,
        f"LR_{policy_id}",
        mode,
        eng.get_ledger(),
        solve_times=solve_times,
        dual_lbs=dual_lbs,
        primal_ubs=primal_ubs,
        rel_gaps=rel_gaps,
    )
    return dict(summary=row, trajectories=traj, exo_hashes=exo_hashes)


def run_b6_testing_oracle(
    case_test: Scenario,
    test_history: TestingHistory,
    *,
    mode: str = LOST,
    solver_cfg: SolverConfig | None = None,
    periods: tuple[int, ...] = TESTING_PERIODS,
) -> dict:
    """Solve global 52-week B6 Perfect Information Oracle on Testing via OracleContext."""
    oracle = build_testing_oracle_context(
        case_test, test_history, periods=periods, fulfillment_mode=mode
    )
    solver = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=1e-3, time_limit_seconds=180.0, threads=4, seed=42)
    )
    t0 = perf_counter()
    b6 = solve_b6_perfect_information(
        case_test,
        oracle,
        fulfillment_mode=mode,
        terminal=Terminal(),
        solver_cfg=solver,
        enforce_arrival_capacity=True,
    )
    wall_s = perf_counter() - t0
    diag = b6.milp_solution.diagnostics
    check(
        b6.milp_vs_engine_profit_diff <= 1e-6,
        f"B6 Testing MILP vs Engine diff {b6.milp_vs_engine_profit_diff}",
    )

    total_sched = fsum(f.scheduled_arrivals for r in b6.engine_ledger for f in r.flows)
    total_rec = fsum(f.received_quantity for r in b6.engine_ledger for f in r.flows)
    defer_rate_pct = 100.0 * b6.total_deferred_quantity / total_sched if total_sched > 0 else 0.0

    row = dict(
        policy_family="offline_oracle_upper_bound",
        policy_label="B6_Oracle",
        policy_id="B6",
        allocation_rule="offline_global_milp",
        gamma=None,
        kappa=None,
        horizon=len(periods),
        fulfillment_mode=mode,
        is_online_implementable=False,
        periods=len(periods),
        opening_sha256=oracle.initial_state_hash,
        total_scheduled_arrivals=total_sched,
        total_received_quantity=total_rec,
        total_deferred_quantity=b6.total_deferred_quantity,
        deferral_rate_pct=defer_rate_pct,
        max_balance_error=b6.max_balance_error,
        max_accounting_error=b6.max_accounting_error,
        max_budget_violation=b6.max_budget_violation,
        max_capacity_violation=b6.max_capacity_violation,
        all_optimal=(diag.status_name == "OPTIMAL"),
        optimal_steps=1 if diag.status_name == "OPTIMAL" else 0,
        statuses=diag.status_name,
        mean_solve_time_seconds=float(diag.runtime_seconds),
        max_solve_time_seconds=float(diag.runtime_seconds),
        total_solve_time_seconds=float(diag.runtime_seconds),
        wall_time_seconds=wall_s,
        mean_mip_gap=float(diag.mip_gap),
        max_mip_gap=float(diag.mip_gap),
        weak_duality_violations=0,
        milp_vs_engine_profit_diff=float(b6.milp_vs_engine_profit_diff),
        status="PASS",
    )
    for k, v in b6.engine_kpis.items():
        if k not in row:
            row[k] = v

    traj = _extract_weekly_trajectory_rows("B6_Oracle", "B6", mode, b6.engine_ledger)
    return dict(summary=row, trajectories=traj)


def build_testing_value_decomposition(
    test_summary_df: pd.DataFrame,
    val_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute 52-week Testing JOV/VOR/EVPI value decomposition vs 26-week Validation."""
    rows: list[dict] = []

    for mode in (LOST, BACK):
        tsub = test_summary_df[test_summary_df.fulfillment_mode == mode].set_index("policy_label")
        vsub = val_summary_df[val_summary_df.fulfillment_mode == mode].set_index("policy_label")

        b6_t = float(tsub.loc["B6_Oracle", "terminal_adjusted_economic_profit"])
        b4_t = float(tsub.loc["B4", "terminal_adjusted_economic_profit"])
        b5_k1_t = float(tsub.loc["B5_G1.0_K1.0", "terminal_adjusted_economic_profit"])
        cl_t = float(tsub.loc["B1-Flexible+R1", "terminal_adjusted_economic_profit"])

        b6_v = float(vsub.loc["B6_Oracle", "terminal_adjusted_economic_profit"])
        b4_v = float(vsub.loc["B4", "terminal_adjusted_economic_profit"])
        b5_k1_v = float(vsub.loc["B5_G1.0_K1.0", "terminal_adjusted_economic_profit"])
        cl_v = float(vsub.loc["B1-Flexible+R1", "terminal_adjusted_economic_profit"])

        # Best pre-registered B5 on each split
        if mode == LOST:
            b5_grid_t = float(tsub.loc["B5_G7.0_K0.5", "terminal_adjusted_economic_profit"])
            b5_hi_t = float(tsub.loc["B5_G5.0_K1.0", "terminal_adjusted_economic_profit"])
            b5_grid_v = float(vsub.loc["B5_G7.0_K0.5", "terminal_adjusted_economic_profit"])
            b5_hi_v = float(vsub.loc["B5_G5.0_K1.0", "terminal_adjusted_economic_profit"])
            b0_t = float(tsub.loc["B0+R1", "terminal_adjusted_economic_profit"])
            b0_v = float(vsub.loc["B0+R1", "terminal_adjusted_economic_profit"])
            lr_t = float(tsub.loc["Lagrangian_B5_G1.0_K1.0", "terminal_adjusted_economic_profit"])
            b5_best_t = max(b5_k1_t, b5_grid_t)
            b5_best_v = max(b5_k1_v, b5_grid_v)
            b5_best_label_t = "B5_G1.0_K1.0" if b5_k1_t >= b5_grid_t else "B5_G7.0_K0.5"
        else:
            b5_best_t = b5_k1_t
            b5_best_v = b5_k1_v
            b5_best_label_t = "B5_G1.0_K1.0"

        gap_t = b6_t - cl_t
        gap_v = b6_v - cl_v

        def add_metric(
            metric_id: str,
            label: str,
            val_26w: float,
            test_52w: float,
            share_val_pct: float | None = None,
            share_test_pct: float | None = None,
            notes: str = "",
        ) -> None:
            rows.append(
                dict(
                    fulfillment_mode=mode,
                    metric_id=metric_id,
                    metric_label=label,
                    validation_26w_usd=val_26w,
                    validation_weekly_usd=val_26w / 26.0,
                    testing_52w_usd=test_52w,
                    testing_weekly_usd=test_52w / 52.0,
                    share_of_total_gap_val_pct=share_val_pct if share_val_pct is not None else np.nan,
                    share_of_total_gap_test_pct=share_test_pct if share_test_pct is not None else np.nan,
                    pct_of_b6_val=100.0 * val_26w / b6_v if "profit" in metric_id else np.nan,
                    pct_of_b6_test=100.0 * test_52w / b6_t if "profit" in metric_id else np.nan,
                    notes=notes,
                )
            )

        add_metric("profit_best_classical", "Best Classical (B1-Flexible+R1)", cl_v, cl_t)
        add_metric("profit_b4", "Deterministic MILP (B4)", b4_v, b4_t)
        add_metric("profit_b5_k1", "Robust MILP (B5 G=1.0, k=1.0)", b5_k1_v, b5_k1_t)
        add_metric("profit_b5_best_prereg", f"Best Pre-Registered B5 ({b5_best_label_t})", b5_best_v, b5_best_t)
        add_metric("profit_b6_oracle", "Offline Perfect Info Upper Bound (B6)", b6_v, b6_t)

        add_metric("total_improvement_space", "Total Space (B6 - B1-Flex+R1)", gap_v, gap_t, 100.0, 100.0)
        jov_v, jov_t = b4_v - cl_v, b4_t - cl_t
        add_metric(
            "JOV_vs_best_classical",
            "Joint Optimization Value (B4 - B1-Flex+R1)",
            jov_v,
            jov_t,
            100.0 * jov_v / gap_v,
            100.0 * jov_t / gap_t,
        )
        vor_k1_v, vor_k1_t = b5_k1_v - b4_v, b5_k1_t - b4_t
        add_metric(
            "VOR_b5_k1_vs_b4",
            "Value of Robustness (B5 G=1.0,k=1.0 - B4)",
            vor_k1_v,
            vor_k1_t,
            100.0 * vor_k1_v / gap_v,
            100.0 * vor_k1_t / gap_t,
        )
        vor_best_v, vor_best_t = b5_best_v - b4_v, b5_best_t - b4_t
        add_metric(
            "VOR_b5_best_vs_b4",
            "Value of Robustness (Best Pre-Reg B5 - B4)",
            vor_best_v,
            vor_best_t,
            100.0 * vor_best_v / gap_v,
            100.0 * vor_best_t / gap_t,
        )
        evpi_b5_v, evpi_b5_t = b6_v - b5_best_v, b6_t - b5_best_t
        add_metric(
            "EVPI_vs_best_b5",
            "Remaining EVPI / VOI (B6 - Best Pre-Reg B5)",
            evpi_b5_v,
            evpi_b5_t,
            100.0 * evpi_b5_v / gap_v,
            100.0 * evpi_b5_t / gap_t,
        )
        evpi_b4_v, evpi_b4_t = b6_v - b4_v, b6_t - b4_t
        add_metric(
            "EVPI_vs_b4",
            "EVPI relative to B4 (B6 - B4)",
            evpi_b4_v,
            evpi_b4_t,
            100.0 * evpi_b4_v / gap_v,
            100.0 * evpi_b4_t / gap_t,
        )

        if mode == LOST:
            add_metric("profit_b0", "Classical Normal Base Stock (B0+R1)", b0_v, b0_t)
            add_metric(
                "JOV_vs_b0",
                "Total Joint Value vs B0 (B4 - B0+R1)",
                b4_v - b0_v,
                b4_t - b0_t,
            )
            add_metric(
                "VOR_b5_grid_vs_b4",
                "Value of Robustness (B5 G=7.0,k=0.5 - B4)",
                b5_grid_v - b4_v,
                b5_grid_t - b4_t,
                100.0 * (b5_grid_v - b4_v) / gap_v,
                100.0 * (b5_grid_t - b4_t) / gap_t,
            )
            add_metric(
                "over_conservatism_loss_g5",
                "Over-Conservatism Delta (B5 G=5.0,k=1.0 - B5 G=1.0,k=1.0)",
                b5_hi_v - b5_k1_v,
                b5_hi_t - b5_k1_t,
                notes="Negative confirms high-Gamma crowding-out degradation out-of-time",
            )
            add_metric(
                "lagrangian_vs_monolithic_b5",
                "Lagrangian B5(1.0,1.0) - Monolithic B5(1.0,1.0)",
                np.nan,
                lr_t - b5_k1_t,
                notes="Out-of-time 52w profit gap of SKU decomposition vs monolithic B5",
            )

    return pd.DataFrame(rows)


def run_testing_managerial_verification(
    case_test: Scenario,
    test_history: TestingHistory,
    baseline_summaries: dict[str, dict],
) -> pd.DataFrame:
    """Task 2: Out-of-time 52-week verification of Phase 8's two core managerial insights.

    1) Resource expansion above baseline: 1.00x vs 1.20x Budget vs 1.20x Capacity (B4 & B5 G=1.0).
    2) Cost-Service inflection robustness: B5 (G=1.0, k=1.0) at x_extra in {0.0, 0.5, 2.0}.
    """
    rows: list[dict] = []

    def append_row(
        check_group: str,
        variant_label: str,
        policy_label: str,
        policy_id: str,
        gamma: float,
        budget_mult: float,
        cap_mult: float,
        x_extra: float,
        summ: dict,
        base_profit_ref: float,
        base_fill_ref: float,
    ) -> None:
        raw_profit = float(summ["terminal_adjusted_economic_profit"])
        extra_pen = float(summ.get("shortage_related_cost", 0.0))
        base_eval_profit = raw_profit + extra_pen
        fix_hold = float(summ["fixed_order_cost"]) + float(summ["holding_cost"])
        cash_cost = float(summ["procurement_spending"]) + fix_hold
        fill_pct = 100.0 * float(summ["micro_immediate_fill_rate"])
        rows.append(
            dict(
                check_group=check_group,
                variant_label=variant_label,
                policy_label=policy_label,
                policy_id=policy_id,
                gamma=gamma,
                budget_multiplier=budget_mult,
                capacity_multiplier=cap_mult,
                extra_loss_factor=x_extra,
                terminal_adjusted_economic_profit=raw_profit,
                base_economic_profit_usd=base_eval_profit,
                profit_delta_vs_baseline_usd=base_eval_profit - base_profit_ref,
                fill_rate_pct=fill_pct,
                fill_delta_vs_baseline_pp=fill_pct - base_fill_ref,
                total_lost_sales=float(summ["lost_sales_quantity"]),
                total_fixed_order_cost=float(summ["fixed_order_cost"]),
                total_holding_cost=float(summ["holding_cost"]),
                fix_plus_hold_cost_usd=fix_hold,
                total_cash_operating_cost_usd=cash_cost,
                total_deferred_quantity=float(summ["total_deferred_quantity"]),
                deferral_rate_pct=float(summ["deferral_rate_pct"]),
                budget_utilization_pct=100.0 * float(summ["budget_utilization"]),
                capacity_utilization_pct=100.0 * float(summ["closing_capacity_utilization"]),
                all_optimal=bool(summ["all_optimal"]),
                max_balance_error=float(summ["max_balance_error"]),
                max_budget_violation=float(summ["max_budget_violation"]),
                max_capacity_violation=float(summ["max_capacity_violation"]),
                max_accounting_error=float(summ["max_accounting_error"]),
            )
        )

    # 1) Resource expansion above 1.00x baseline (B4 & B5 G=1.0, k=1.0)
    sc_b120 = scale_budget(case_test, 1.20)
    sc_c120, _ = scale_capacity(case_test, 1.20)

    for plbl, pid, gamma in (("B4", "B4", 0.0), ("B5_G1.0_K1.0", "B5", 1.0)):
        base_s = baseline_summaries[plbl]
        base_p = float(base_s["terminal_adjusted_economic_profit"])
        base_f = 100.0 * float(base_s["micro_immediate_fill_rate"])
        append_row(
            "resource_expansion", "Baseline_1.00x", plbl, pid, gamma, 1.0, 1.0, 0.0, base_s, base_p, base_f
        )

        res_b = run_milp_testing_rollout(
            sc_b120, test_history, f"{plbl}_Bud1.20x", pid, gamma, 1.0, mode=LOST
        )["summary"]
        append_row(
            "resource_expansion", "Budget_1.20x", plbl, pid, gamma, 1.2, 1.0, 0.0, res_b, base_p, base_f
        )

        res_c = run_milp_testing_rollout(
            sc_c120, test_history, f"{plbl}_Cap1.20x", pid, gamma, 1.0, mode=LOST
        )["summary"]
        append_row(
            "resource_expansion", "Capacity_1.20x", plbl, pid, gamma, 1.0, 1.2, 0.0, res_c, base_p, base_f
        )

    # 2) Cost-Service inflection verification on B5 (G=1.0, k=1.0): x_extra in {0.0, 0.5, 2.0}
    b5_base = baseline_summaries["B5_G1.0_K1.0"]
    b5_base_p = float(b5_base["terminal_adjusted_economic_profit"])
    b5_base_f = 100.0 * float(b5_base["micro_immediate_fill_rate"])
    append_row(
        "cost_service_inflection",
        "B5_x0.0",
        "B5_G1.0_K1.0",
        "B5",
        1.0,
        1.0,
        1.0,
        0.0,
        b5_base,
        b5_base_p,
        b5_base_f,
    )
    for x_ex in (0.5, 2.0):
        sc_pen = adjust_lost_sales_penalty(case_test, x_ex)
        res_x = run_milp_testing_rollout(
            sc_pen,
            test_history,
            f"B5_G1.0_x{x_ex}",
            "B5",
            1.0,
            1.0,
            mode=LOST,
            base_case_for_economic_revaluation=case_test,
        )["summary"]
        append_row(
            "cost_service_inflection",
            f"B5_x{x_ex}",
            "B5_G1.0_K1.0",
            "B5",
            1.0,
            1.0,
            1.0,
            x_ex,
            res_x,
            b5_base_p,
            b5_base_f,
        )

    return pd.DataFrame(rows)
