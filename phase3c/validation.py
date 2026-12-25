"""Tasks 2, 3, and 4: Hand-calculation, independent enumeration, randomized, and complexity validations."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from src.dp import (
    ORACLE_ABS_TOL,
    ORACLE_REL_TOL,
    WagnerWhitinProblem,
    compare_objectives,
    enumerate_integer_actions,
    enumerate_regeneration_plans,
    solve_wagner_whitin,
    validate_solution,
)
from src.io import save
from src.simulation.offline_contracts import SimplifiedLotSizing

OUT = Path(__file__).resolve().parent


def run_hand_calculation_cases() -> pd.DataFrame:
    """Task 2: 13 manually verified classic and boundary Wagner-Whitin cases."""
    cases = [
        dict(
            case_id=1,
            case_name="textbook_4_period_standard",
            category="textbook",
            problem=SimplifiedLotSizing((20.0, 50.0, 10.0, 50.0), 2.0, 100.0, 1.0, True),
            expected_total=530.0,
            expected_purchase=260.0,
            expected_fixed=200.0,
            expected_holding=70.0,
            expected_orders=(80.0, 0.0, 0.0, 50.0),
            expected_regen=(1, 4),
            note="Classic 4-period Wagner-Whitin instance (unique optimum)",
        ),
        dict(
            case_id=2,
            case_name="textbook_6_period_seasonal",
            category="textbook",
            problem=SimplifiedLotSizing((10.0, 15.0, 25.0, 30.0, 20.0, 12.0), 5.0, 60.0, 1.5, True),
            expected_total=825.5,
            expected_purchase=560.0,
            expected_fixed=180.0,
            expected_holding=85.5,
            expected_orders=(25.0, 0.0, 55.0, 0.0, 32.0, 0.0),
            expected_regen=(1, 3, 5),
            note="6-period seasonal textbook instance (3 order cycles)",
        ),
        dict(
            case_id=3,
            case_name="all_zero_demand",
            category="boundary",
            problem=SimplifiedLotSizing((0.0, 0.0, 0.0, 0.0, 0.0), 3.0, 50.0, 0.5, True),
            expected_total=0.0,
            expected_purchase=0.0,
            expected_fixed=0.0,
            expected_holding=0.0,
            expected_orders=(0.0, 0.0, 0.0, 0.0, 0.0),
            expected_regen=(),
            note="Zero demand across all periods; zero orders and zero cost",
        ),
        dict(
            case_id=4,
            case_name="intermittent_zero_demand",
            category="boundary",
            problem=SimplifiedLotSizing((0.0, 20.0, 0.0, 0.0, 15.0, 0.0), 1.0, 40.0, 1.0, True),
            expected_total=115.0,
            expected_purchase=35.0,
            expected_fixed=80.0,
            expected_holding=0.0,
            expected_orders=(0.0, 20.0, 0.0, 0.0, 15.0, 0.0),
            expected_regen=(2, 5),
            note="Leading/interior/trailing zero demands; no order on d_t=0",
        ),
        dict(
            case_id=5,
            case_name="zero_fixed_cost_lot_for_lot",
            category="degenerate",
            problem=SimplifiedLotSizing((12.0, 0.0, 25.0, 8.0, 15.0), 2.0, 0.0, 0.4, True),
            expected_total=120.0,
            expected_purchase=120.0,
            expected_fixed=0.0,
            expected_holding=0.0,
            expected_orders=(12.0, 0.0, 25.0, 8.0, 15.0),
            expected_regen=(1, 3, 4, 5),
            note="K=0 degenerates to exact lot-for-lot with zero holding inventory",
        ),
        dict(
            case_id=6,
            case_name="zero_holding_cost_single_order",
            category="degenerate",
            problem=SimplifiedLotSizing((0.0, 10.0, 20.0, 0.0, 30.0), 1.5, 25.0, 0.0, True),
            expected_total=115.0,
            expected_purchase=90.0,
            expected_fixed=25.0,
            expected_holding=0.0,
            expected_orders=(0.0, 60.0, 0.0, 0.0, 0.0),
            expected_regen=(2,),
            note="h=0 consolidates all demand at first positive-demand period (not t=1)",
        ),
        dict(
            case_id=7,
            case_name="large_K_full_consolidation",
            category="cost_regime",
            problem=SimplifiedLotSizing((10.0, 10.0, 10.0, 10.0), 1.0, 500.0, 1.0, True),
            expected_total=600.0,
            expected_purchase=40.0,
            expected_fixed=500.0,
            expected_holding=60.0,
            expected_orders=(40.0, 0.0, 0.0, 0.0),
            expected_regen=(1,),
            note="High K/h forces single upfront order covering entire horizon",
        ),
        dict(
            case_id=8,
            case_name="small_K_period_by_period",
            category="cost_regime",
            problem=SimplifiedLotSizing((20.0, 20.0, 20.0, 20.0), 1.0, 5.0, 2.0, True),
            expected_total=100.0,
            expected_purchase=80.0,
            expected_fixed=20.0,
            expected_holding=0.0,
            expected_orders=(20.0, 20.0, 20.0, 20.0),
            expected_regen=(1, 2, 3, 4),
            note="Low K/h makes 1-period holding (40) exceed K (5); order every period",
        ),
        dict(
            case_id=9,
            case_name="nonzero_initial_inventory_partial_netting",
            category="initial_inventory",
            problem=WagnerWhitinProblem.create((5.0, 5.0, 10.0, 10.0), 2.0, 25.0, 1.0, initial_inventory=7.0),
            expected_total=103.0,
            expected_purchase=46.0,
            expected_fixed=25.0,
            expected_holding=32.0,
            expected_orders=(0.0, 23.0, 0.0, 0.0),
            expected_regen=(2,),
            note="I_0=7 covers d_1=5 with 2 carryover (init hold=2) and nets d_2 to 3",
        ),
        dict(
            case_id=10,
            case_name="single_period_T1",
            category="boundary",
            problem=SimplifiedLotSizing((37.0,), 1.25, 15.0, 0.05, True),
            expected_total=61.25,
            expected_purchase=46.25,
            expected_fixed=15.0,
            expected_holding=0.0,
            expected_orders=(37.0,),
            expected_regen=(1,),
            note="Minimum horizon T=1",
        ),
        dict(
            case_id=11,
            case_name="tied_multiple_optima",
            category="tie_breaking",
            problem=SimplifiedLotSizing((10.0, 10.0), 2.0, 10.0, 1.0, True),
            expected_total=60.0,
            expected_purchase=40.0,
            expected_fixed=20.0,
            expected_holding=0.0,
            expected_orders=(10.0, 10.0),
            expected_regen=(1, 2),
            note="Two equivalent optima q=(20,0) and q=(10,10) both cost 60.0; deterministic tie-break",
        ),
        dict(
            case_id=12,
            case_name="time_varying_non_speculative_costs",
            category="non_stationary",
            problem=WagnerWhitinProblem.create(
                (10.0, 10.0, 10.0), (5.0, 4.8, 3.0), (20.0, 20.0, 20.0), (0.5, 0.5, 0.5)
            ),
            expected_total=175.0,
            expected_purchase=130.0,
            expected_fixed=40.0,
            expected_holding=5.0,
            expected_orders=(20.0, 0.0, 10.0),
            expected_regen=(1, 3),
            note="Non-stationary c_t satisfying c_t+h_t >= c_{t+1} (5.5>=4.8, 5.3>=3.0)",
        ),
        dict(
            case_id=13,
            case_name="exclude_purchase_cost_convention",
            category="contract_convention",
            problem=SimplifiedLotSizing((20.0, 50.0, 10.0, 50.0), 2.0, 100.0, 1.0, False),
            expected_total=270.0,
            expected_purchase=0.0,
            expected_fixed=200.0,
            expected_holding=70.0,
            expected_orders=(80.0, 0.0, 0.0, 50.0),
            expected_regen=(1, 4),
            note="Same as Case 1 with include_purchase=False; J_incl - J_excl = c*sum(d) = 260",
        ),
    ]

    rows = []
    for cfg in cases:
        prob = cfg["problem"]
        sol = solve_wagner_whitin(prob)
        rep = validate_solution(prob, sol)
        enum_reg = enumerate_regeneration_plans(prob)

        total_err = abs(sol.total_cost - cfg["expected_total"])
        purch_err = abs(sol.purchase_cost - cfg["expected_purchase"])
        fixed_err = abs(sol.fixed_order_cost - cfg["expected_fixed"])
        hold_err = abs(sol.holding_cost - cfg["expected_holding"])
        enum_ok, enum_diff, _, _ = compare_objectives(sol.total_cost, enum_reg.total_cost)

        orders_match = all(
            abs(a - b) <= 1e-10 for a, b in zip(sol.order_plan, cfg["expected_orders"])
        )
        regen_match = sol.regeneration_points == cfg["expected_regen"]
        passed = (
            rep.passed
            and enum_ok
            and total_err <= 1e-10
            and purch_err <= 1e-10
            and fixed_err <= 1e-10
            and hold_err <= 1e-10
            and orders_match
            and regen_match
        )

        i0 = prob.initial_inventory if isinstance(prob, WagnerWhitinProblem) else 0.0
        rows.append(
            dict(
                case_id=cfg["case_id"],
                case_name=cfg["case_name"],
                category=cfg["category"],
                horizon=sol.horizon,
                initial_inventory=i0,
                include_purchase=sol.include_purchase,
                expected_total_cost=cfg["expected_total"],
                dp_total_cost=sol.total_cost,
                abs_error=total_err,
                enum_total_cost=enum_reg.total_cost,
                enum_abs_diff=enum_diff,
                dp_purchase_cost=sol.purchase_cost,
                dp_fixed_cost=sol.fixed_order_cost,
                dp_holding_cost=sol.holding_cost,
                expected_orders=json.dumps(list(cfg["expected_orders"])),
                dp_orders=json.dumps(list(sol.order_plan)),
                dp_inventory=json.dumps(list(sol.inventory_trajectory)),
                regeneration_points=",".join(map(str, sol.regeneration_points)),
                optimal_plan_count=enum_reg.optimal_plan_count,
                max_zio_product=rep.max_zio_product,
                validation_passed=rep.passed,
                status="PASS" if passed else "FAIL",
                note=cfg["note"],
            )
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "hand_calculation_cases.csv")
    if not df.status.eq("PASS").all():
        raise AssertionError("Hand-calculation validation failed")
    return df


def run_enumeration_validation() -> pd.DataFrame:
    """Task 3: 60 small-scale instances (T in [3, 10]) cross-checked against independent enumerators.

    - 45 instances across T in [3, 10] covering stationary, seasonal, intermittent-zero,
      high/low K/h ratios, and I_0 > 0 validated against 2^T regeneration-point enumeration.
    - 15 tiny discrete instances (T in [3, 5]) validated against BOTH regeneration-point
      enumeration AND full integer action-space enumeration (which does not assume ZIO).
    """
    rng = np.random.default_rng(20260301)
    regimes = [
        "stationary",
        "seasonal",
        "intermittent_zero",
        "high_K_over_h",
        "low_K_over_h",
        "nonzero_I0",
    ]
    rows = []
    instance_id = 0

    # Part A: 15 full integer action-space + regeneration enumeration instances (T in [3, 5])
    for idx in range(15):
        instance_id += 1
        horizon = int([3, 4, 5][idx % 3])
        regime = regimes[idx % len(regimes)]
        if regime == "intermittent_zero":
            raw = [0 if rng.random() < 0.45 else int(rng.integers(1, 4)) for _ in range(horizon)]
            if sum(raw) == 0:
                raw[-1] = 2
        elif regime == "seasonal":
            raw = [int(max(1, round(2.5 + 1.5 * np.sin(2 * np.pi * t / horizon)))) for t in range(horizon)]
        else:
            raw = [int(rng.integers(1, 4)) for _ in range(horizon)]
        # Keep total demand modest so full integer action space stays well under 100k states
        while sum(raw) > 10:
            j_max = int(np.argmax(raw))
            raw[j_max] -= 1
        demand = tuple(float(x) for x in raw)
        c = float(np.round(rng.uniform(0.5, 4.0), 2))
        if regime == "high_K_over_h":
            k_val = float(np.round(rng.uniform(15.0, 40.0), 2))
            h_val = float(np.round(rng.uniform(0.05, 0.5), 3))
        elif regime == "low_K_over_h":
            k_val = float(np.round(rng.uniform(0.5, 4.0), 2))
            h_val = float(np.round(rng.uniform(1.5, 5.0), 2))
        else:
            k_val = float(np.round(rng.uniform(2.0, 20.0), 2))
            h_val = float(np.round(rng.uniform(0.2, 2.5), 2))
        i0 = float(int(rng.integers(1, max(2, int(sum(raw) // 2) + 1)))) if regime == "nonzero_I0" else 0.0
        incl = bool(idx % 4 != 0)
        prob = WagnerWhitinProblem.create(demand, c, k_val, h_val, initial_inventory=i0, include_purchase=incl)

        t0 = perf_counter()
        sol = solve_wagner_whitin(prob)
        dp_ms = (perf_counter() - t0) * 1000.0
        rep = validate_solution(prob, sol)

        t1 = perf_counter()
        enum_reg = enumerate_regeneration_plans(prob)
        reg_ms = (perf_counter() - t1) * 1000.0

        t2 = perf_counter()
        enum_int = enumerate_integer_actions(prob)
        int_ms = (perf_counter() - t2) * 1000.0

        ok_reg, diff_reg, rel_reg, allowed_reg = compare_objectives(sol.total_cost, enum_reg.total_cost)
        ok_int, diff_int, rel_int, allowed_int = compare_objectives(sol.total_cost, enum_int.total_cost)
        passed = rep.passed and ok_reg and ok_int

        rows.append(
            dict(
                instance_id=instance_id,
                regime=regime,
                enum_mode="regeneration_and_full_integer",
                horizon=horizon,
                total_demand=fsum_safe(demand),
                zero_demand_periods=sum(1 for x in demand if x == 0.0),
                initial_inventory=i0,
                include_purchase=incl,
                purchase_cost=c,
                fixed_order_cost=k_val,
                holding_cost=h_val,
                j_dp=sol.total_cost,
                j_enum_regen=enum_reg.total_cost,
                j_enum_full_int=enum_int.total_cost,
                abs_diff_regen=diff_reg,
                rel_diff_regen=rel_reg,
                abs_diff_full_int=diff_int,
                rel_diff_full_int=rel_int,
                allowed_tol=max(allowed_reg, allowed_int),
                regen_plans_evaluated=enum_reg.plans_evaluated,
                full_int_plans_evaluated=enum_int.plans_evaluated,
                dp_order_count=len(sol.regeneration_points),
                dp_time_ms=dp_ms,
                enum_time_ms=reg_ms + int_ms,
                max_zio_product=rep.max_zio_product,
                validation_passed=rep.passed,
                status="PASS" if passed else "FAIL",
            )
        )

    # Part B: 45 regeneration-point enumeration instances across T in [3, 10]
    horizons_b = [3, 4, 5, 6, 7, 8, 9, 10]
    for idx in range(45):
        instance_id += 1
        horizon = int(horizons_b[idx % len(horizons_b)])
        regime = regimes[idx % len(regimes)]
        if regime == "stationary":
            raw = rng.integers(10, 60, size=horizon)
        elif regime == "seasonal":
            base = 30.0 + 25.0 * np.sin(2.0 * np.pi * np.arange(horizon) / max(3, horizon))
            raw = np.maximum(0, np.round(base + rng.normal(0, 4, size=horizon))).astype(int)
        elif regime == "intermittent_zero":
            raw = np.array([0 if rng.random() < 0.45 else int(rng.integers(5, 80)) for _ in range(horizon)])
        else:
            raw = rng.integers(5, 100, size=horizon)

        demand = tuple(float(x) for x in raw)
        c = float(np.round(rng.uniform(0.5, 5.0), 3))
        if regime == "high_K_over_h":
            k_val = float(np.round(rng.uniform(80.0, 300.0), 2))
            h_val = float(np.round(rng.uniform(0.005, 0.08), 4))
        elif regime == "low_K_over_h":
            k_val = float(np.round(rng.uniform(1.0, 10.0), 2))
            h_val = float(np.round(rng.uniform(0.5, 3.0), 3))
        else:
            k_val = float(np.round(rng.uniform(10.0, 120.0), 2))
            h_val = float(np.round(rng.uniform(0.02, 1.5), 4))

        tot_d = fsum_safe(demand)
        if regime == "nonzero_I0" and tot_d > 0.0:
            i0 = float(np.round(rng.uniform(0.1 * tot_d, 0.65 * tot_d), 2))
        else:
            i0 = 0.0
        incl = bool(idx % 5 != 0)
        prob = WagnerWhitinProblem.create(demand, c, k_val, h_val, initial_inventory=i0, include_purchase=incl)

        t0 = perf_counter()
        sol = solve_wagner_whitin(prob)
        dp_ms = (perf_counter() - t0) * 1000.0
        rep = validate_solution(prob, sol)

        t1 = perf_counter()
        enum_reg = enumerate_regeneration_plans(prob)
        reg_ms = (perf_counter() - t1) * 1000.0

        ok_reg, diff_reg, rel_reg, allowed_reg = compare_objectives(
            sol.total_cost, enum_reg.total_cost, abs_tol=ORACLE_ABS_TOL, rel_tol=ORACLE_REL_TOL
        )
        passed = rep.passed and ok_reg

        rows.append(
            dict(
                instance_id=instance_id,
                regime=regime,
                enum_mode="regeneration_only",
                horizon=horizon,
                total_demand=tot_d,
                zero_demand_periods=sum(1 for x in demand if x == 0.0),
                initial_inventory=i0,
                include_purchase=incl,
                purchase_cost=c,
                fixed_order_cost=k_val,
                holding_cost=h_val,
                j_dp=sol.total_cost,
                j_enum_regen=enum_reg.total_cost,
                j_enum_full_int=np.nan,
                abs_diff_regen=diff_reg,
                rel_diff_regen=rel_reg,
                abs_diff_full_int=np.nan,
                rel_diff_full_int=np.nan,
                allowed_tol=allowed_reg,
                regen_plans_evaluated=enum_reg.plans_evaluated,
                full_int_plans_evaluated=0,
                dp_order_count=len(sol.regeneration_points),
                dp_time_ms=dp_ms,
                enum_time_ms=reg_ms,
                max_zio_product=rep.max_zio_product,
                validation_passed=rep.passed,
                status="PASS" if passed else "FAIL",
            )
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "enumeration_validation.csv")
    if not df.status.eq("PASS").all():
        raise AssertionError("Enumeration validation failed")
    return df


def fsum_safe(vals: tuple[float, ...]) -> float:
    from math import fsum

    return fsum(vals)


def run_randomized_and_complexity_validation() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 4: 500 fixed-seed randomized instances (T in [1, 104]) + O(T^2) timing scaling."""
    rng = np.random.default_rng(20260302)
    rows = []

    # Include guaranteed coverage of T = 1, 12, 24, 52, 104 plus random T in [1, 104]
    pinned_horizons = [1] * 10 + [12] * 40 + [24] * 40 + [52] * 40 + [104] * 40
    remaining = [int(x) for x in rng.integers(1, 105, size=500 - len(pinned_horizons))]
    horizons = pinned_horizons + remaining
    rng.shuffle(horizons)

    for idx, horizon in enumerate(horizons, start=1):
        zero_prob = float(rng.choice([0.0, 0.15, 0.45, 0.75]))
        raw_d = [
            0.0 if rng.random() < zero_prob else float(rng.integers(1, 400))
            for _ in range(horizon)
        ]
        # Occasionally force all-zero demand
        if idx % 50 == 0:
            raw_d = [0.0] * horizon
        demand = tuple(raw_d)
        tot_d = fsum_safe(demand)

        c = float(np.round(rng.uniform(0.5, 5.0), 4))
        kh_mode = idx % 5
        if kh_mode == 0:
            k_val = 0.0
            h_val = float(np.round(rng.uniform(0.005, 1.0), 5))
        elif kh_mode == 1:
            k_val = float(np.round(rng.uniform(5.0, 100.0), 4))
            h_val = 0.0
        elif kh_mode == 2:
            k_val = float(np.round(rng.uniform(100.0, 1000.0), 4))
            h_val = float(np.round(rng.uniform(0.002, 0.02), 5))
        elif kh_mode == 3:
            k_val = float(np.round(rng.uniform(0.5, 10.0), 4))
            h_val = float(np.round(rng.uniform(0.2, 2.5), 5))
        else:
            k_val = float(np.round(rng.uniform(5.0, 120.0), 4))
            h_val = float(np.round(rng.uniform(0.003, 0.15), 5))

        if tot_d > 0.0 and rng.random() < 0.35:
            i0 = float(np.round(rng.uniform(0.0, 0.8 * tot_d), 3))
        else:
            i0 = 0.0
        incl = bool(idx % 6 != 0)

        prob = WagnerWhitinProblem.create(
            demand=demand,
            purchase_cost=c,
            fixed_order_cost=k_val,
            holding_cost=h_val,
            initial_inventory=i0,
            include_purchase=incl,
            terminal_inventory_zero=True,
        )

        t0 = perf_counter()
        sol1 = solve_wagner_whitin(prob, record_table=False)
        solve_ms = (perf_counter() - t0) * 1000.0
        sol2 = solve_wagner_whitin(prob, record_table=False)
        deterministic_ok = (
            sol1.total_cost == sol2.total_cost
            and sol1.order_plan == sol2.order_plan
            and sol1.inventory_trajectory == sol2.inventory_trajectory
        )
        rep = validate_solution(prob, sol1)
        passed = rep.passed and deterministic_ok

        rows.append(
            dict(
                instance_id=idx,
                horizon=horizon,
                total_demand=tot_d,
                zero_demand_periods=sum(1 for x in demand if x == 0.0),
                zero_fraction=sum(1 for x in demand if x == 0.0) / horizon,
                initial_inventory=i0,
                include_purchase=incl,
                purchase_cost=c,
                fixed_order_cost=k_val,
                holding_cost=h_val,
                k_over_h=k_val / h_val if h_val > 0.0 else np.inf,
                total_cost=sol1.total_cost,
                order_count=len(sol1.regeneration_points),
                max_balance_error=rep.max_balance_error,
                min_inventory=rep.min_inventory,
                terminal_inventory=rep.terminal_inventory,
                terminal_ok=rep.terminal_ok,
                max_zio_product=rep.max_zio_product,
                zio_ok=rep.zio_ok,
                zero_demand_order_count=rep.zero_demand_order_count,
                cost_recompute_error=rep.cost_recompute_error,
                dp_table_error=rep.dp_table_error,
                deterministic_ok=deterministic_ok,
                solve_time_ms=solve_ms,
                status="PASS" if passed else "FAIL",
            )
        )

    df_rnd = pd.DataFrame(rows)
    save(df_rnd, OUT / "randomized_validation.csv")
    if not df_rnd.status.eq("PASS").all():
        raise AssertionError("Randomized validation failed")

    # Dedicated clean O(T^2) runtime scaling benchmark across T in {12, 24, 36, 52, 78, 104}
    scale_rng = np.random.default_rng(20260303)
    scale_rows = []
    horizons_scale = [12, 24, 36, 52, 78, 104]
    repeats = 40
    for h_len in horizons_scale:
        # Warm up + time 40 independent instances per horizon
        times_ms = []
        for _ in range(repeats):
            dem = tuple(float(x) for x in scale_rng.integers(50, 350, size=h_len))
            spec = SimplifiedLotSizing(dem, 1.25, 35.0, 0.006, True)
            t0 = perf_counter()
            solve_wagner_whitin(spec, record_table=False)
            times_ms.append((perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms, dtype=float)
        scale_rows.append(
            dict(
                horizon=h_len,
                t_squared=h_len * h_len,
                runs=repeats,
                mean_ms=float(arr.mean()),
                median_ms=float(np.median(arr)),
                p95_ms=float(np.percentile(arr, 95)),
                min_ms=float(arr.min()),
                max_ms=float(arr.max()),
                us_per_t2=float(arr.mean() * 1000.0 / (h_len * h_len)),
            )
        )
    df_scale = pd.DataFrame(scale_rows)
    save(df_scale, OUT / "complexity_benchmark.csv")
    return df_rnd, df_scale


def run_all() -> None:
    df_hand = run_hand_calculation_cases()
    df_enum = run_enumeration_validation()
    df_rnd, df_scale = run_randomized_and_complexity_validation()
    print(f"Hand calculation cases: {len(df_hand)} PASS, max err={df_hand.abs_error.max():.3e}")
    print(
        f"Enumeration validation: {len(df_enum)} PASS "
        f"(regen max diff={df_enum.abs_diff_regen.max():.3e}, "
        f"full-int max diff={df_enum.abs_diff_full_int.dropna().max():.3e})"
    )
    print(
        f"Randomized validation: {len(df_rnd)} PASS "
        f"(max balance err={df_rnd.max_balance_error.max():.3e}, "
        f"max cost err={df_rnd.cost_recompute_error.max():.3e}, "
        f"max ZIO={df_rnd.max_zio_product.max():.3e})"
    )
    for row in df_scale.itertuples():
        if row.horizon in (12, 24, 52, 104):
            print(
                f"  T={row.horizon:3d}: mean={row.mean_ms:.4f} ms, "
                f"median={row.median_ms:.4f} ms, us/T^2={row.us_per_t2:.4f}"
            )


if __name__ == "__main__":
    run_all()
