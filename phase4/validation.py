"""Tasks 2, 3, and 4: WW Oracle degeneration, B5 strong duality/monotonicity, and future-leakage parity."""

from __future__ import annotations

from copy import copy
import json
from pathlib import Path

import pandas as pd

from src.decision_context import build_context
from src.freeze import load_frozen
from src.io import save
from src.optimization import (
    MILPProblemInput,
    OptimizationConfig,
    SolverConfig,
    make_milp_policy,
    verify_gamma_monotonicity,
    verify_robust_duality_against_vertices,
    verify_ww_oracle_match,
)
from src.simulation.accounting import Terminal
from src.simulation.engine import Engine
from src.simulation.offline_contracts import SimplifiedLotSizing
from src.simulation.state import BACK, LOST, Product, Scenario

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def run_ww_oracle_validation() -> pd.DataFrame:
    """Task 2: Cross-check degraded B4 MILP against Phase 3C Wagner-Whitin DP Oracle.

    Covers 12 synthetic degraded cases + all 12 CA_1 M5 SKUs (Period 200-223).
    Every instance must satisfy |J_DP - J_MILP| <= 1e-8 + 1e-10 * max(|J_DP|, |J_MILP|).
    """
    tight = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
    synthetic_cases = [
        ("SYN_01_textbook_4p_incl", SimplifiedLotSizing((20.0, 50.0, 10.0, 50.0), 2.0, 100.0, 1.0, True)),
        ("SYN_02_textbook_4p_excl", SimplifiedLotSizing((20.0, 50.0, 10.0, 50.0), 2.0, 100.0, 1.0, False)),
        ("SYN_03_textbook_6p_seasonal", SimplifiedLotSizing((10.0, 15.0, 25.0, 30.0, 20.0, 12.0), 5.0, 60.0, 1.5, True)),
        ("SYN_04_all_zero_demand", SimplifiedLotSizing((0.0, 0.0, 0.0, 0.0, 0.0), 3.0, 50.0, 0.5, True)),
        ("SYN_05_intermittent_zeros", SimplifiedLotSizing((0.0, 20.0, 0.0, 0.0, 15.0, 0.0), 1.0, 40.0, 1.0, True)),
        ("SYN_06_zero_fixed_cost", SimplifiedLotSizing((12.0, 0.0, 25.0, 8.0, 15.0), 2.0, 0.0, 0.4, True)),
        ("SYN_07_zero_holding_cost", SimplifiedLotSizing((0.0, 10.0, 20.0, 0.0, 30.0), 1.5, 25.0, 0.0, True)),
        ("SYN_08_large_K_consolidate", SimplifiedLotSizing((10.0, 10.0, 10.0, 10.0), 1.0, 500.0, 1.0, True)),
        ("SYN_09_small_K_l4l", SimplifiedLotSizing((20.0, 20.0, 20.0, 20.0), 1.0, 5.0, 2.0, True)),
        ("SYN_10_single_period", SimplifiedLotSizing((37.0,), 1.25, 15.0, 0.05, True)),
        ("SYN_11_tied_optima", SimplifiedLotSizing((10.0, 10.0), 2.0, 10.0, 1.0, True)),
        ("SYN_12_long_12p_mixed", SimplifiedLotSizing((45.0, 0.0, 80.0, 60.0, 0.0, 0.0, 120.0, 95.0, 30.0, 0.0, 75.0, 55.0), 1.35, 42.0, 0.08, True)),
    ]

    rows = []
    for name, spec in synthetic_cases:
        res = verify_ww_oracle_match(spec, solver_cfg=tight)
        rows.append(
            dict(
                case_group="synthetic_degraded",
                case_id=name,
                horizon=res["horizon"],
                include_purchase=res["include_purchase"],
                j_dp=res["j_dp"],
                j_milp=res["j_milp"],
                milp_bound=res["milp_bound"],
                milp_gap=res["milp_gap"],
                milp_status=res["milp_status"],
                abs_diff=res["abs_diff"],
                rel_diff=res["rel_diff"],
                allowed_tol=res["allowed_tol"],
                primal_feasible=res["primal_feasible"],
                terminal_inventory=res["terminal_inventory"],
                recompute_err=res["recompute_err"],
                milp_runtime_s=res["milp_runtime_s"],
                status="PASS" if res["passed"] else "FAIL",
            )
        )

    # All 12 CA_1 M5 SKUs from Phase 3C frozen benchmark (Period 200-223)
    m5_bench = pd.read_csv(
        ROOT / "phase3c/m5_simplified_oracle_benchmarks.csv",
        float_precision="round_trip",
    )
    for row in m5_bench.itertuples():
        demand = tuple(float(x) for x in json.loads(row.demand_series))
        spec = SimplifiedLotSizing(
            demand=demand,
            purchase_cost=float(row.purchase_cost_unit),
            fixed_order_cost=float(row.fixed_order_cost_unit),
            holding_cost=float(row.holding_cost_unit),
            include_purchase=True,
        )
        res = verify_ww_oracle_match(spec, solver_cfg=tight)
        # Also confirm against frozen Phase 3C CSV optimal_total_cost directly
        csv_diff = abs(res["j_milp"] - float(row.optimal_total_cost))
        passed = res["passed"] and (csv_diff <= res["allowed_tol"])
        rows.append(
            dict(
                case_group="m5_12sku_period200_223",
                case_id=row.sku_id,
                horizon=res["horizon"],
                include_purchase=True,
                j_dp=res["j_dp"],
                j_milp=res["j_milp"],
                milp_bound=res["milp_bound"],
                milp_gap=res["milp_gap"],
                milp_status=res["milp_status"],
                abs_diff=max(res["abs_diff"], csv_diff),
                rel_diff=res["rel_diff"],
                allowed_tol=res["allowed_tol"],
                primal_feasible=res["primal_feasible"],
                terminal_inventory=res["terminal_inventory"],
                recompute_err=res["recompute_err"],
                milp_runtime_s=res["milp_runtime_s"],
                status="PASS" if passed else "FAIL",
            )
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "ww_oracle_validation.csv")
    if not df.status.eq("PASS").all():
        raise AssertionError("WW oracle validation failed")
    return df


def _build_small_robust_instances() -> list[tuple[str, MILPProblemInput]]:
    """Construct diverse 2-3 SKU, T in [3, 5] test instances covering both LOST and BACK modes."""
    p2 = (
        Product("S1", 2.0, 3.2, holding_cost=0.05, backorder_cost=0.35, fixed_order_cost=12.0, minimum_order_quantity=4, order_multiple=1, lead_time=1, unit_volume=1.0, is_divisible=False),
        Product("S2", 1.5, 2.5, holding_cost=0.04, backorder_cost=0.30, fixed_order_cost=10.0, minimum_order_quantity=4, order_multiple=2, lead_time=1, unit_volume=1.2, is_divisible=False),
    )
    p3 = (
        Product("S1", 2.4, 3.4, holding_cost=0.06, backorder_cost=0.40, fixed_order_cost=15.0, minimum_order_quantity=5, order_multiple=1, lead_time=1, unit_volume=1.0, is_divisible=False),
        Product("S2", 1.2, 1.9, holding_cost=0.03, backorder_cost=0.25, fixed_order_cost=8.0, minimum_order_quantity=6, order_multiple=1, lead_time=1, unit_volume=1.0, is_divisible=False),
        Product("S3", 1.8, 2.7, holding_cost=0.04, backorder_cost=0.30, fixed_order_cost=11.0, minimum_order_quantity=4, order_multiple=1, lead_time=2, unit_volume=1.0, is_divisible=False),
    )

    instances = [
        (
            "INST_2SKU_T3_LS",
            MILPProblemInput(
                sku_ids=("S1", "S2"),
                products=p2,
                horizon=3,
                nominal_demand=((12.0, 15.0, 10.0), (8.0, 11.0, 9.0)),
                deviation_half_width=((5.0, 3.0, 6.0), (2.0, 4.0, 3.0)),
                initial_on_hand=(10.0, 8.0),
                initial_backorders=(0.0, 0.0),
                scheduled_pipeline_arrivals=((0.0, 2.0, 0.0), (0.0, 0.0, 0.0)),
                existing_pipeline_beyond_horizon=(0.0, 0.0),
                purchasing_budget=(60.0, 60.0, 60.0),
                warehouse_capacity=(100.0, 100.0, 100.0),
                fulfillment_mode=LOST,
                terminal=Terminal(),
            ),
        ),
        (
            "INST_2SKU_T3_BO",
            MILPProblemInput(
                sku_ids=("S1", "S2"),
                products=p2,
                horizon=3,
                nominal_demand=((12.0, 15.0, 10.0), (8.0, 11.0, 9.0)),
                deviation_half_width=((5.0, 3.0, 6.0), (2.0, 4.0, 3.0)),
                initial_on_hand=(10.0, 8.0),
                initial_backorders=(0.0, 1.0),
                scheduled_pipeline_arrivals=((0.0, 2.0, 0.0), (0.0, 0.0, 0.0)),
                existing_pipeline_beyond_horizon=(0.0, 0.0),
                purchasing_budget=(60.0, 60.0, 60.0),
                warehouse_capacity=(100.0, 100.0, 100.0),
                fulfillment_mode=BACK,
                terminal=Terminal(),
            ),
        ),
        (
            "INST_2SKU_T4_LS_TIGHT_BUDGET",
            MILPProblemInput(
                sku_ids=("S1", "S2"),
                products=p2,
                horizon=4,
                nominal_demand=((14.0, 16.0, 12.0, 15.0), (10.0, 12.0, 14.0, 11.0)),
                deviation_half_width=((4.0, 7.0, 3.0, 5.0), (3.0, 2.0, 6.0, 4.0)),
                initial_on_hand=(14.0, 10.0),
                initial_backorders=(0.0, 0.0),
                scheduled_pipeline_arrivals=((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
                existing_pipeline_beyond_horizon=(0.0, 0.0),
                purchasing_budget=(52.0, 52.0, 52.0, 52.0),
                warehouse_capacity=(110.0, 110.0, 110.0, 110.0),
                fulfillment_mode=LOST,
                terminal=Terminal(),
            ),
        ),
        (
            "INST_3SKU_T5_LS_MIXED_L",
            MILPProblemInput(
                sku_ids=("S1", "S2", "S3"),
                products=p3,
                horizon=5,
                nominal_demand=(
                    (10.0, 12.0, 14.0, 11.0, 13.0),
                    (15.0, 18.0, 12.0, 16.0, 14.0),
                    (9.0, 11.0, 10.0, 12.0, 8.0),
                ),
                deviation_half_width=(
                    (3.0, 5.0, 2.0, 4.0, 6.0),
                    (6.0, 4.0, 5.0, 3.0, 7.0),
                    (2.0, 4.0, 3.0, 5.0, 2.0),
                ),
                initial_on_hand=(12.0, 18.0, 18.0),
                initial_backorders=(0.0, 0.0, 0.0),
                scheduled_pipeline_arrivals=((0.0,) * 5, (0.0,) * 5, (0.0, 8.0, 0.0, 0.0, 0.0)),
                existing_pipeline_beyond_horizon=(0.0, 0.0, 0.0),
                purchasing_budget=(95.0,) * 5,
                warehouse_capacity=(180.0,) * 5,
                fulfillment_mode=LOST,
                terminal=Terminal(),
            ),
        ),
        (
            "INST_3SKU_T5_BO_MIXED_L",
            MILPProblemInput(
                sku_ids=("S1", "S2", "S3"),
                products=p3,
                horizon=5,
                nominal_demand=(
                    (10.0, 12.0, 14.0, 11.0, 13.0),
                    (15.0, 18.0, 12.0, 16.0, 14.0),
                    (9.0, 11.0, 10.0, 12.0, 8.0),
                ),
                deviation_half_width=(
                    (3.0, 5.0, 2.0, 4.0, 6.0),
                    (6.0, 4.0, 5.0, 3.0, 7.0),
                    (2.0, 4.0, 3.0, 5.0, 2.0),
                ),
                initial_on_hand=(12.0, 18.0, 18.0),
                initial_backorders=(0.0, 0.0, 0.0),
                scheduled_pipeline_arrivals=((0.0,) * 5, (0.0,) * 5, (0.0, 8.0, 0.0, 0.0, 0.0)),
                existing_pipeline_beyond_horizon=(0.0, 0.0, 0.0),
                purchasing_budget=(95.0,) * 5,
                warehouse_capacity=(180.0,) * 5,
                fulfillment_mode=BACK,
                terminal=Terminal(),
            ),
        ),
    ]
    return instances


def run_robust_math_validation() -> pd.DataFrame:
    """Task 3: Verify Gamma=0 degeneration, LP strong duality vs extreme-vertex enumeration, and monotonicity."""
    tight = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
    rows = []

    for inst_name, prob in _build_small_robust_instances():
        h = prob.horizon
        # Build a dense gamma grid including integer and fractional values from 0 to H
        gammas = tuple(
            sorted({0.0, 0.5, 1.0, 1.5, 2.0, min(float(h), 2.5), float(h)})
        )
        mono_rows = verify_gamma_monotonicity(prob, gammas, solver_cfg=tight)
        for mrow in mono_rows:
            g = mrow["gamma"]
            vtx = verify_robust_duality_against_vertices(prob, g, solver_cfg=tight)
            passed = mrow["passed"] and vtx["passed"]
            rows.append(
                dict(
                    instance_id=inst_name,
                    n_skus=len(prob.sku_ids),
                    horizon=h,
                    fulfillment_mode=prob.fulfillment_mode,
                    gamma=g,
                    j_b4=mrow["j_b4"],
                    j_b5_dual=vtx["j_dual"],
                    j_b5_vertex=vtx["j_vertex"],
                    b4_equiv_diff=mrow["b4_abs_diff"],
                    dual_vs_vertex_abs_diff=vtx["abs_diff"],
                    dual_vs_vertex_rel_diff=vtx["rel_diff"],
                    allowed_tol=vtx["allowed_tol"],
                    vertex_constraints=vtx["vertex_constraints"],
                    delta_from_prev_gamma=mrow["delta_from_prev"],
                    monotone_ok=mrow["monotone_ok"],
                    b4_equiv_ok=mrow["b4_equiv_ok"],
                    dual_status=vtx["dual_status"],
                    vertex_status=vtx["vertex_status"],
                    dual_runtime_s=vtx["dual_runtime_s"],
                    vertex_runtime_s=vtx["vertex_runtime_s"],
                    status="PASS" if passed else "FAIL",
                )
            )

    df = pd.DataFrame(rows)
    save(df, OUT / "robust_math_validation.csv")
    if not df.status.eq("PASS").all():
        raise AssertionError("Robust math validation failed")
    return df


def run_information_parity_validation() -> pd.DataFrame:
    """Task 4: Verify zero future leakage for B4 and B5 under future sales & price perturbations."""
    snap, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snap)
    solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)

    check_periods = (200, 203, 207)
    policies = (
        ("B4", 0.0, LOST),
        ("B5_G1.0", 1.0, LOST),
        ("B5_G2.0", 2.0, LOST),
        ("B4_BO", 0.0, BACK),
        ("B5_G2.0_BO", 2.0, BACK),
    )

    rows = []
    for t in check_periods:
        # Advance cleanly to period t decision state using zero orders (state only depends on past)
        for field in ("observed_sales", "selling_price"):
            perturbed_df = history._data.copy()
            mask = perturbed_df.period_id >= t
            if field == "observed_sales":
                perturbed_df.loc[mask, "observed_sales"] = perturbed_df.loc[mask, "observed_sales"] * 4 + 777
            else:
                perturbed_df.loc[mask, "selling_price"] = perturbed_df.loc[mask, "selling_price"] * 2.5 + 1.0
            hist_pert = copy(history)
            hist_pert._data = perturbed_df

            for label, gamma, mode in policies:
                # Build identical opening decision state at period t via Engine
                eng_a = Engine(case, mode=mode)
                eng_b = Engine(case, mode=mode)
                for step in range(200, t):
                    one = history.get_sales_history(step + 1, 1)
                    dem = dict(zip(one.sku_id, one.observed_sales, strict=True))
                    eng_a.begin_period(step)
                    eng_a.submit_orders({})
                    eng_a.settle_period(dem)
                    eng_b.begin_period(step)
                    eng_b.submit_orders({})
                    eng_b.settle_period(dem)
                eng_a.begin_period(t)
                eng_b.begin_period(t)

                ctx_a = build_context(history, eng_a)
                ctx_b = build_context(hist_pert, eng_b)

                pid = "B4" if gamma == 0.0 else "B5"
                cfg = OptimizationConfig(policy_id=pid, horizon=8, fulfillment_mode=mode, gamma=gamma, solver=solver)
                pol_a = make_milp_policy(cfg)
                pol_b = make_milp_policy(cfg)
                plan_a = pol_a(ctx_a)
                plan_b = pol_b(ctx_b)

                sol_a = pol_a.history[0].solution
                sol_b = pol_b.history[0].solution

                max_qty_diff = max(
                    (abs(plan_a.get(k, 0) - plan_b.get(k, 0)) for k in ctx_a.sku_ids),
                    default=0.0,
                )
                obj_diff = abs(sol_a.diagnostics.objective_value - sol_b.diagnostics.objective_value)
                hash_match = ctx_a.exogenous_hash() == ctx_b.exogenous_hash()
                status_match = sol_a.diagnostics.status_name == sol_b.diagnostics.status_name
                passed = hash_match and status_match and (max_qty_diff == 0.0) and (obj_diff == 0.0)

                rows.append(
                    dict(
                        period=t,
                        perturbed_field=field,
                        policy_label=label,
                        policy_id=pid,
                        gamma=gamma,
                        fulfillment_mode=mode,
                        window_start=ctx_a.history_window_start,
                        window_end=ctx_a.history_window_end,
                        exogenous_hash_match=hash_match,
                        max_order_qty_diff=max_qty_diff,
                        objective_diff=obj_diff,
                        base_obj=sol_a.diagnostics.objective_value,
                        perturbed_obj=sol_b.diagnostics.objective_value,
                        base_status=sol_a.diagnostics.status_name,
                        status="PASS" if passed else "FAIL",
                    )
                )

    df = pd.DataFrame(rows)
    save(df, OUT / "information_parity.csv")
    if not df.status.eq("PASS").all():
        raise AssertionError("Information parity validation failed")
    return df


def run_all() -> None:
    df_ww = run_ww_oracle_validation()
    df_rob = run_robust_math_validation()
    df_par = run_information_parity_validation()

    m5_ww = df_ww[df_ww.case_group == "m5_12sku_period200_223"]
    print(
        f"Task 2 WW Oracle validation: {len(df_ww)}/{len(df_ww)} PASS "
        f"(all max abs diff={df_ww.abs_diff.max():.3e}, M5 12-SKU max abs diff={m5_ww.abs_diff.max():.3e})"
    )
    print(
        f"Task 3 Robust math validation: {len(df_rob)}/{len(df_rob)} PASS "
        f"(max Gamma=0 vs B4 diff={df_rob.b4_equiv_diff.dropna().max():.3e}, "
        f"max Dual vs Vertex diff={df_rob.dual_vs_vertex_abs_diff.max():.3e})"
    )
    print(
        f"Task 4 Information parity validation: {len(df_par)}/{len(df_par)} PASS "
        f"(max qty diff={df_par.max_order_qty_diff.max():.3e}, max obj diff={df_par.objective_diff.max():.3e})"
    )


if __name__ == "__main__":
    run_all()
