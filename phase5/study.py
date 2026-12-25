"""Phase 5 Master Study Script (Tasks 1, 2, 3, and 4).

STRICT BOUNDARY:
- Operates ONLY on frozen Validation periods (Periods 200-225).
- NEVER accesses or reads sealed Testing periods (Periods 226-277).
- NEVER modifies frozen Phase 0-4 directories, frozen `src/` modules, or parameters.
- All rolling backtests call Phase 2 `src.simulation.engine.Engine` and `src.evaluation.run_period`.
- B6 Perfect Information Oracle strictly uses `OracleContext` (offline hindsight upper bound only).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from phase3a.study import config as policy_cfg
from src.allocation import AllocationConfig, make_executable_policy
from src.decision_context import build_context
from src.evaluation import run_period
from src.freeze import load_frozen
from src.io import save
from src.optimization import (
    MILPProblemInput,
    OptimizationConfig,
    SolverConfig,
    build_milp_input_from_context,
    make_milp_policy,
    solve_deterministic_milp,
    solve_robust_milp,
)
from src.robust_analysis.conservatism_gap import (
    evaluate_conservatism_gap_cross_sku,
    evaluate_conservatism_gap_per_sku,
    simulate_trajectory_cost,
)
from src.robust_analysis.diagnostics import (
    compute_capacity_deferral_rows,
    compute_crowding_out_rows,
    compute_sku_cv_profile,
)
from src.robust_analysis.perfect_information import (
    build_oracle_context,
    load_validation_period_rows,
    solve_b6_perfect_information,
)
from src.simulation.accounting import Terminal
from src.simulation.engine import Engine
from src.simulation.state import BACK, LOST, MONEY_EPS, Product, Scenario, check

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent

VALIDATION_PERIODS = tuple(range(200, 226))  # Full 26-week Validation (strictly < 226)
ROLLING_HORIZON = 8

CLASSICAL_COMBOS: tuple[tuple[str, str, str], ...] = (
    ("B0", "flexible", "B0"),
    ("B1", "strict", "B1-Strict"),
    ("B1", "flexible", "B1-Flexible"),
    ("B2", "flexible", "B2"),
    ("B3", "flexible", "B3"),
)
ALLOCATION_RULES: tuple[str, ...] = ("R1", "R2")

# Explicitly recorded (Gamma, kappa) grid for 26-week Validation
B5_GAMMA_GRID: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0)
B5_KAPPA_GRID: tuple[float, ...] = (0.5, 1.0, 1.5)


def _state_token(obj) -> str:
    return sha256(
        json.dumps(asdict(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _validation_demand(history, t: int) -> dict[str, int]:
    check(t in VALIDATION_PERIODS, f"period {t} outside 26-week validation scope (200-225)")
    one = load_validation_period_rows(history, t)
    return dict(zip(one.sku_id, one.observed_sales, strict=True))


# =============================================================================
# TASK 2: CONSERVATISM GAP (SMALL-SCALE EXACT + 12-SKU M5 PERIOD 200)
# =============================================================================


def _build_small_scale_instances() -> list[tuple[str, str, MILPProblemInput, tuple[float, ...], tuple[float, ...], bool]]:
    """Construct controlled 2-4 SKU, T in [3, 6] instances for exact Conservatism Gap quantification."""
    p_a = Product("SKU_A", 3.0, 4.0, 0.015, 0.25, 0.0, 12.0, 4, 1, 1, 1.0, False)
    p_b = Product("SKU_B", 5.0, 6.8, 0.025, 0.25, 0.0, 18.0, 3, 1, 1, 1.0, False)
    p_c = Product("SKU_C", 2.0, 2.8, 0.010, 0.25, 0.0, 10.0, 5, 1, 1, 1.0, False)
    p_d = Product("SKU_D", 4.0, 5.4, 0.020, 0.25, 0.0, 15.0, 4, 2, 1, 1.0, False)

    instances = []

    # S1: 2 SKU, T=4, Lost Sales, tight budget, heterogeneous volatility
    s1 = MILPProblemInput(
        sku_ids=("SKU_A", "SKU_B"),
        products=(p_a, p_b),
        horizon=4,
        nominal_demand=((14.0, 16.0, 15.0, 14.0), (8.0, 10.0, 9.0, 8.0)),
        deviation_half_width=((5.0, 7.0, 6.0, 5.0), (4.0, 6.0, 5.0, 4.0)),
        initial_on_hand=(16.0, 10.0),
        initial_backorders=(0.0, 0.0),
        scheduled_pipeline_arrivals=((0.0,) * 4, (0.0,) * 4),
        existing_pipeline_beyond_horizon=(0.0, 0.0),
        purchasing_budget=(115.0,) * 4,
        warehouse_capacity=(120.0,) * 4,
        fulfillment_mode=LOST,
    )
    instances.append(("S1_2sku_T4_LS", "small_scale", s1, (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0), (0.5, 1.0, 1.5), True))

    # S2: 3 SKU, T=5, Lost Sales, non-stationary volatility (amplifies temporal & cross-SKU conflict)
    s2 = MILPProblemInput(
        sku_ids=("SKU_A", "SKU_B", "SKU_C"),
        products=(p_a, p_b, p_c),
        horizon=5,
        nominal_demand=(
            (12.0, 15.0, 18.0, 14.0, 16.0),
            (7.0, 9.0, 11.0, 8.0, 10.0),
            (20.0, 18.0, 22.0, 20.0, 19.0),
        ),
        deviation_half_width=(
            (3.0, 6.0, 9.0, 4.0, 8.0),
            (2.0, 5.0, 7.0, 3.0, 6.0),
            (4.0, 5.0, 8.0, 6.0, 7.0),
        ),
        initial_on_hand=(14.0, 9.0, 22.0),
        initial_backorders=(0.0, 0.0, 0.0),
        scheduled_pipeline_arrivals=((0.0,) * 5,) * 3,
        existing_pipeline_beyond_horizon=(0.0, 0.0, 0.0),
        purchasing_budget=(175.0,) * 5,
        warehouse_capacity=(200.0,) * 5,
        fulfillment_mode=LOST,
    )
    instances.append(("S2_3sku_T5_LS", "small_scale", s2, (0.0, 0.5, 1.0, 2.0, 3.0, 5.0), (0.5, 1.0, 1.5), True))

    # S3: 4 SKU, T=4, Lost Sales, tight budget & pack multiple
    s3 = MILPProblemInput(
        sku_ids=("SKU_A", "SKU_B", "SKU_C", "SKU_D"),
        products=(p_a, p_b, p_c, p_d),
        horizon=4,
        nominal_demand=(
            (12.0, 14.0, 13.0, 12.0),
            (8.0, 9.0, 8.0, 9.0),
            (16.0, 18.0, 17.0, 16.0),
            (10.0, 12.0, 11.0, 10.0),
        ),
        deviation_half_width=(
            (4.0, 6.0, 5.0, 4.0),
            (4.0, 5.0, 4.0, 5.0),
            (3.0, 4.0, 3.0, 4.0),
            (5.0, 7.0, 6.0, 5.0),
        ),
        initial_on_hand=(14.0, 10.0, 18.0, 12.0),
        initial_backorders=(0.0,) * 4,
        scheduled_pipeline_arrivals=((0.0,) * 4,) * 4,
        existing_pipeline_beyond_horizon=(0.0,) * 4,
        purchasing_budget=(190.0,) * 4,
        warehouse_capacity=(220.0,) * 4,
        fulfillment_mode=LOST,
    )
    instances.append(("S3_4sku_T4_LS", "small_scale", s3, (0.0, 0.5, 1.0, 2.0, 3.0, 4.0), (1.0,), True))

    # S4: 3 SKU, T=5, Backorder mode with non-monotonic volatility
    s4 = MILPProblemInput(
        sku_ids=("SKU_A", "SKU_B", "SKU_C"),
        products=(p_a, p_b, p_c),
        horizon=5,
        nominal_demand=(
            (12.0, 15.0, 18.0, 14.0, 16.0),
            (7.0, 9.0, 11.0, 8.0, 10.0),
            (20.0, 18.0, 22.0, 20.0, 19.0),
        ),
        deviation_half_width=(
            (3.0, 6.0, 9.0, 4.0, 8.0),
            (2.0, 5.0, 7.0, 3.0, 6.0),
            (4.0, 5.0, 8.0, 6.0, 7.0),
        ),
        initial_on_hand=(14.0, 9.0, 22.0),
        initial_backorders=(0.0, 0.0, 0.0),
        scheduled_pipeline_arrivals=((0.0,) * 5,) * 3,
        existing_pipeline_beyond_horizon=(0.0, 0.0, 0.0),
        purchasing_budget=(175.0,) * 5,
        warehouse_capacity=(200.0,) * 5,
        fulfillment_mode=BACK,
    )
    instances.append(("S4_3sku_T5_BO", "small_scale", s4, (0.0, 0.5, 1.0, 2.0, 3.0, 5.0), (1.0,), True))

    # S5: 2 SKU, T=6, Lost Sales (upper boundary of T in [3, 6])
    s5 = MILPProblemInput(
        sku_ids=("SKU_A", "SKU_B"),
        products=(p_a, p_b),
        horizon=6,
        nominal_demand=(
            (14.0, 15.0, 16.0, 15.0, 14.0, 15.0),
            (8.0, 9.0, 10.0, 9.0, 8.0, 9.0),
        ),
        deviation_half_width=(
            (4.0, 6.0, 7.0, 5.0, 6.0, 5.0),
            (3.0, 5.0, 6.0, 4.0, 5.0, 4.0),
        ),
        initial_on_hand=(16.0, 10.0),
        initial_backorders=(0.0, 0.0),
        scheduled_pipeline_arrivals=((0.0,) * 6,) * 2,
        existing_pipeline_beyond_horizon=(0.0, 0.0),
        purchasing_budget=(115.0,) * 6,
        warehouse_capacity=(140.0,) * 6,
        fulfillment_mode=LOST,
    )
    instances.append(("S5_2sku_T6_LS", "small_scale", s5, (0.0, 1.0, 2.0, 3.0, 4.0, 6.0), (0.5, 1.0, 1.5), False))

    return instances


def _scale_problem_deviation(prob: MILPProblemInput, kappa: float) -> MILPProblemInput:
    scaled = tuple(tuple(kappa * x for x in row) for row in prob.deviation_half_width)
    return MILPProblemInput(
        sku_ids=prob.sku_ids,
        products=prob.products,
        horizon=prob.horizon,
        nominal_demand=prob.nominal_demand,
        deviation_half_width=scaled,
        initial_on_hand=prob.initial_on_hand,
        initial_backorders=prob.initial_backorders,
        scheduled_pipeline_arrivals=prob.scheduled_pipeline_arrivals,
        existing_pipeline_beyond_horizon=prob.existing_pipeline_beyond_horizon,
        purchasing_budget=prob.purchasing_budget,
        warehouse_capacity=prob.warehouse_capacity,
        fulfillment_mode=prob.fulfillment_mode,
        terminal=prob.terminal,
        allow_shortage=prob.allow_shortage,
        enforce_terminal_zero=prob.enforce_terminal_zero,
        enforce_moq_and_pack=prob.enforce_moq_and_pack,
        enforce_integrality=prob.enforce_integrality,
        enforce_arrival_capacity=prob.enforce_arrival_capacity,
        capacity_slack_penalty=prob.capacity_slack_penalty,
        include_purchase_in_objective=prob.include_purchase_in_objective,
        use_operating_loss_objective=prob.use_operating_loss_objective,
    )


def run_conservatism_gap_study(case: Scenario, history) -> pd.DataFrame:
    """Run Task 2: small-scale exact quantification + 12-SKU M5 Period 200 cross-section stress test."""
    rows: list[dict] = []
    exact_solver = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=4, seed=42)
    m5_solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)
    adv_solver = SolverConfig(mip_gap=0.0, time_limit_seconds=20.0, threads=2, seed=42)

    # -------------------------------------------------------------------------
    # Part A: Controlled small-scale instances (2-4 SKUs, T in [3, 6])
    # -------------------------------------------------------------------------
    for inst_id, group, base_prob, gammas, kappas, run_cross in _build_small_scale_instances():
        for kappa in kappas:
            prob = _scale_problem_deviation(base_prob, kappa)
            # B4 nominal baseline for Price of Robustness comparison
            sol_b4 = solve_deterministic_milp(prob, exact_solver)
            ev_b4_nom = evaluate_conservatism_gap_per_sku(
                prob, sol_b4, 0.0, symmetric=True, solver_cfg=adv_solver
            )
            b4_nom_cost = ev_b4_nom.nominal_total_cost

            for gamma in gammas:
                sol = (
                    sol_b4
                    if gamma == 0.0
                    else solve_robust_milp(prob, gamma, exact_solver)
                )
                # 1. Per-SKU temporal uncertainty set (exact B5 uncertainty structure)
                ev = evaluate_conservatism_gap_per_sku(
                    prob, sol, gamma, symmetric=True, solver_cfg=adv_solver
                )
                # Evaluate B4 under the SAME gamma to measure worst-case protection gain
                ev_b4_at_g = (
                    ev
                    if gamma == 0.0
                    else evaluate_conservatism_gap_per_sku(
                        prob, sol_b4, gamma, symmetric=True, solver_cfg=adv_solver
                    )
                )
                check(ev.inequality_holds, f"Conservatism inequality violated on {inst_id} G={gamma}")
                rows.append(
                    dict(
                        instance_id=inst_id,
                        study_group=group,
                        uncertainty_scope=ev.uncertainty_scope,
                        uncertainty_sign=ev.uncertainty_sign,
                        n_skus=len(prob.sku_ids),
                        horizon=prob.horizon,
                        fulfillment_mode=prob.fulfillment_mode,
                        kappa=kappa,
                        gamma=gamma,
                        fixed_order_cost=ev.fixed_order_cost,
                        nominal_total_cost=ev.nominal_total_cost,
                        joint_worst_total_cost=ev.joint_worst_total_cost,
                        independent_worst_total_cost=ev.independent_worst_total_cost,
                        b5_dual_objective=ev.b5_dual_objective,
                        realized_cost=np.nan,
                        conservatism_gap=ev.conservatism_gap,
                        conservatism_gap_pct=100.0 * ev.conservatism_gap_ratio_vs_joint,
                        b5_vs_joint_gap=ev.b5_vs_joint_gap,
                        extra_conservatism_vs_nominal=ev.extra_conservatism_vs_nominal,
                        price_of_robustness_nominal=ev.nominal_total_cost - b4_nom_cost,
                        b4_joint_worst_cost=ev_b4_at_g.joint_worst_total_cost,
                        worst_case_protection_gain=ev_b4_at_g.joint_worst_total_cost - ev.joint_worst_total_cost,
                        inequality_holds=ev.inequality_holds,
                    )
                )

                # 2. Cross-SKU global budget comparison (same scalar Gamma shared across all SKUs!)
                if run_cross and kappa == 1.0:
                    ev_c = evaluate_conservatism_gap_cross_sku(
                        prob, sol, gamma, symmetric=True, solver_cfg=adv_solver
                    )
                    ev_b4_c = (
                        ev_c
                        if gamma == 0.0
                        else evaluate_conservatism_gap_cross_sku(
                            prob, sol_b4, gamma, symmetric=True, solver_cfg=adv_solver
                        )
                    )
                    check(ev_c.inequality_holds, f"Cross-SKU inequality violated on {inst_id} G={gamma}")
                    rows.append(
                        dict(
                            instance_id=inst_id,
                            study_group=f"{group}_cross_sku",
                            uncertainty_scope=ev_c.uncertainty_scope,
                            uncertainty_sign=ev_c.uncertainty_sign,
                            n_skus=len(prob.sku_ids),
                            horizon=prob.horizon,
                            fulfillment_mode=prob.fulfillment_mode,
                            kappa=kappa,
                            gamma=gamma,
                            fixed_order_cost=ev_c.fixed_order_cost,
                            nominal_total_cost=ev_c.nominal_total_cost,
                            joint_worst_total_cost=ev_c.joint_worst_total_cost,
                            independent_worst_total_cost=ev_c.independent_worst_total_cost,
                            b5_dual_objective=ev_c.b5_dual_objective,
                            realized_cost=np.nan,
                            conservatism_gap=ev_c.conservatism_gap,
                            conservatism_gap_pct=100.0 * ev_c.conservatism_gap_ratio_vs_joint,
                            b5_vs_joint_gap=ev_c.b5_vs_joint_gap,
                            extra_conservatism_vs_nominal=ev_c.extra_conservatism_vs_nominal,
                            price_of_robustness_nominal=ev_c.nominal_total_cost - b4_nom_cost,
                            b4_joint_worst_cost=ev_b4_c.joint_worst_total_cost,
                            worst_case_protection_gain=ev_b4_c.joint_worst_total_cost - ev_c.joint_worst_total_cost,
                            inequality_holds=ev_c.inequality_holds,
                        )
                    )

    # -------------------------------------------------------------------------
    # Part B: 12-SKU M5 Period 200 Cross-Section Diagnostic (H=8, Periods 200-207)
    # -------------------------------------------------------------------------
    eng = Engine(case, mode=LOST)
    eng.begin_period(200)
    ctx = build_context(history, eng)

    # Realized 8-week M5 validation demands (Periods 200-207) for ex-post stress check
    realized_8w = []
    for t in range(200, 208):
        dem = _validation_demand(history, t)
        realized_8w.append([float(dem[k]) for k in case.keys])
    realized_8w_mat = tuple(tuple(realized_8w[tau][i] for tau in range(8)) for i in range(len(case.keys)))

    m5_gammas = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0)
    for kappa in (0.5, 1.0, 1.5):
        cfg_b4 = OptimizationConfig(
            policy_id="B4",
            horizon=ROLLING_HORIZON,
            fulfillment_mode=LOST,
            gamma=0.0,
            deviation_scale=kappa,
            solver=m5_solver,
        )
        prob_m5 = build_milp_input_from_context(ctx, cfg_b4)
        sol_b4_m5 = solve_deterministic_milp(prob_m5, m5_solver)
        _, b4_nom_var, _ = simulate_trajectory_cost(prob_m5, sol_b4_m5.order_quantities, prob_m5.nominal_demand)
        b4_nom_total = sol_b4_m5.total_horizon_fixed_cost + b4_nom_var

        for gamma in m5_gammas:
            sol = (
                sol_b4_m5
                if gamma == 0.0
                else solve_robust_milp(prob_m5, gamma, m5_solver)
            )
            ev = evaluate_conservatism_gap_per_sku(
                prob_m5, sol, gamma, symmetric=True, solver_cfg=adv_solver
            )
            ev_b4_at_g = (
                ev
                if gamma == 0.0
                else evaluate_conservatism_gap_per_sku(
                    prob_m5, sol_b4_m5, gamma, symmetric=True, solver_cfg=adv_solver
                )
            )
            k_real, var_real, _ = simulate_trajectory_cost(
                prob_m5, sol.order_quantities, realized_8w_mat
            )
            realized_total = k_real + var_real
            check(ev.inequality_holds, f"M5 Period 200 conservatism inequality violated at G={gamma}, k={kappa}")

            rows.append(
                dict(
                    instance_id="M5_CA1_12sku_P200_H8_LS",
                    study_group="m5_period200_cross_section",
                    uncertainty_scope=ev.uncertainty_scope,
                    uncertainty_sign=ev.uncertainty_sign,
                    n_skus=len(prob_m5.sku_ids),
                    horizon=prob_m5.horizon,
                    fulfillment_mode=LOST,
                    kappa=kappa,
                    gamma=gamma,
                    fixed_order_cost=ev.fixed_order_cost,
                    nominal_total_cost=ev.nominal_total_cost,
                    joint_worst_total_cost=ev.joint_worst_total_cost,
                    independent_worst_total_cost=ev.independent_worst_total_cost,
                    b5_dual_objective=ev.b5_dual_objective,
                    realized_cost=realized_total,
                    conservatism_gap=ev.conservatism_gap,
                    conservatism_gap_pct=100.0 * ev.conservatism_gap_ratio_vs_joint,
                    b5_vs_joint_gap=ev.b5_vs_joint_gap,
                    extra_conservatism_vs_nominal=ev.extra_conservatism_vs_nominal,
                    price_of_robustness_nominal=ev.nominal_total_cost - b4_nom_total,
                    b4_joint_worst_cost=ev_b4_at_g.joint_worst_total_cost,
                    worst_case_protection_gain=ev_b4_at_g.joint_worst_total_cost - ev.joint_worst_total_cost,
                    inequality_holds=ev.inequality_holds,
                )
            )

    # Also add Cross-SKU global budget stress test on M5 Period 200 (kappa=1.0, using B5(G=1.0) & B4)
    cfg_m5_k1 = OptimizationConfig(
        policy_id="B5", horizon=ROLLING_HORIZON, fulfillment_mode=LOST, gamma=1.0, deviation_scale=1.0, solver=m5_solver
    )
    prob_m5_k1 = build_milp_input_from_context(ctx, cfg_m5_k1)
    sol_b4_k1 = solve_deterministic_milp(prob_m5_k1, m5_solver)
    sol_b5_g1 = solve_robust_milp(prob_m5_k1, 1.0, m5_solver)
    k_real_g1, var_real_g1, _ = simulate_trajectory_cost(prob_m5_k1, sol_b5_g1.order_quantities, realized_8w_mat)
    _, b4_nom_var_k1, _ = simulate_trajectory_cost(prob_m5_k1, sol_b4_k1.order_quantities, prob_m5_k1.nominal_demand)
    b4_nom_k1 = sol_b4_k1.total_horizon_fixed_cost + b4_nom_var_k1
    cross_adv_solver = SolverConfig(mip_gap=1e-4, time_limit_seconds=30.0, threads=4, seed=42)
    for g_glob in (0.0, 2.0, 4.0, 6.0, 8.0, 12.0):
        ev_cg = evaluate_conservatism_gap_cross_sku(
            prob_m5_k1, sol_b5_g1, g_glob, symmetric=True, solver_cfg=cross_adv_solver
        )
        ev_b4_cg = evaluate_conservatism_gap_cross_sku(
            prob_m5_k1, sol_b4_k1, g_glob, symmetric=True, solver_cfg=cross_adv_solver
        )
        check(ev_cg.inequality_holds, f"M5 cross-SKU inequality violated at G_glob={g_glob}")
        rows.append(
            dict(
                instance_id="M5_CA1_12sku_P200_H8_LS_CrossSKU",
                study_group="m5_period200_cross_sku_global",
                uncertainty_scope=ev_cg.uncertainty_scope,
                uncertainty_sign=ev_cg.uncertainty_sign,
                n_skus=len(prob_m5_k1.sku_ids),
                horizon=prob_m5_k1.horizon,
                fulfillment_mode=LOST,
                kappa=1.0,
                gamma=g_glob,
                fixed_order_cost=ev_cg.fixed_order_cost,
                nominal_total_cost=ev_cg.nominal_total_cost,
                joint_worst_total_cost=ev_cg.joint_worst_total_cost,
                independent_worst_total_cost=ev_cg.independent_worst_total_cost,
                b5_dual_objective=ev_cg.b5_dual_objective,
                realized_cost=k_real_g1 + var_real_g1,
                conservatism_gap=ev_cg.conservatism_gap,
                conservatism_gap_pct=100.0 * ev_cg.conservatism_gap_ratio_vs_joint,
                b5_vs_joint_gap=ev_cg.b5_vs_joint_gap,
                extra_conservatism_vs_nominal=ev_cg.extra_conservatism_vs_nominal,
                price_of_robustness_nominal=ev_cg.nominal_total_cost - b4_nom_k1,
                b4_joint_worst_cost=ev_b4_cg.joint_worst_total_cost,
                worst_case_protection_gain=ev_b4_cg.joint_worst_total_cost - ev_cg.joint_worst_total_cost,
                inequality_holds=ev_cg.inequality_holds,
            )
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "conservatism_gap.csv")
    return df


# =============================================================================
# TASK 1, 3, 4: 26-WEEK VALIDATION (B0-B6) + DIAGNOSTICS
# =============================================================================


def _run_milp_trajectory_worker(task: tuple[str, str, str, float, float]) -> dict:
    """Worker process executing one 26-week MILP trajectory (B4/B5) through Phase 2 Engine."""
    mode, label, pid, gamma, kappa = task
    snap, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snap)
    solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)
    cfg = OptimizationConfig(
        policy_id=pid,
        horizon=ROLLING_HORIZON,
        fulfillment_mode=mode,
        gamma=gamma,
        deviation_scale=kappa,
        solver=solver,
    )
    eng = Engine(case, mode=mode)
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
    max_cap_slack = 0.0

    t_wall0 = perf_counter()
    for t in VALIDATION_PERIODS:
        def reveal(period, _eng=eng):
            check(_eng.phase == "committed", "early demand reveal")
            return _validation_demand(history, period)

        p_res = run_period(eng, t, history, pol, reveal)
        rec = pol.history[-1]
        diag = rec.solution.diagnostics

        max_bal = max(max_bal, float(p_res.audit.balance_error))
        max_acc = max(max_acc, float(p_res.audit.accounting_error))
        max_bud = max(max_bud, float(p_res.audit.budget_violation))
        max_cap = max(max_cap, float(p_res.audit.capacity_violation))
        total_def += fsum(f.deferred_quantity for f in p_res.flows)
        total_rec += fsum(f.received_quantity for f in p_res.flows)
        total_sched += fsum(f.scheduled_arrivals for f in p_res.flows)

        solve_times.append(diag.runtime_seconds)
        mip_gaps.append(diag.mip_gap)
        statuses.append(diag.status_name)
        exo_hashes.append(rec.exogenous_sha256)
        max_cap_slack = max(max_cap_slack, max(rec.solution.capacity_slack))

    wall_s = perf_counter() - t_wall0
    kpis = eng.finalize()
    audit_ok = (
        max_bal == 0.0
        and max_bud == 0.0
        and max_cap == 0.0
        and max_acc <= MONEY_EPS
    )
    check(audit_ok, f"Phase 2 audit failure on {label} ({mode})")

    # Compute diagnostics if selected
    cv_profile = compute_sku_cv_profile(case, history, reference_period=200, window=24)
    ledger = eng.get_ledger()
    crowd_rows = []
    if mode == LOST and (
        (pid == "B4")
        or (pid == "B5" and kappa == 1.0)
        or (pid == "B5" and kappa == 1.5 and gamma in (5.0, 7.0))
    ):
        crowd_rows = compute_crowding_out_rows(
            case, ledger, cv_profile, policy_label=label, policy_id=pid, gamma=gamma, kappa=kappa
        )

    defer_rows = []
    if mode == LOST and (
        (pid == "B4")
        or (pid == "B5" and kappa == 1.0 and gamma in (1.0, 2.0, 3.0, 5.0, 7.0))
    ):
        defer_rows = compute_capacity_deferral_rows(
            case, history, ledger, policy_label=label, policy_id=pid, gamma=gamma, kappa=kappa
        )

    summary_row = dict(
        policy_family="deterministic_milp" if pid == "B4" else "robust_milp",
        policy_label=label,
        policy_id=pid,
        allocation_rule="joint_milp",
        gamma=gamma,
        kappa=kappa,
        horizon=ROLLING_HORIZON,
        fulfillment_mode=mode,
        is_online_implementable=True,
        periods=len(ledger),
        opening_sha256=opening_sha,
        total_scheduled_arrivals=total_sched,
        total_received_quantity=total_rec,
        total_deferred_quantity=total_def,
        max_balance_error=max_bal,
        max_accounting_error=max_acc,
        max_budget_violation=max_bud,
        max_capacity_violation=max_cap,
        max_internal_cap_slack=max_cap_slack,
        all_optimal=all(s == "OPTIMAL" for s in statuses),
        optimal_steps=sum(1 for s in statuses if s == "OPTIMAL"),
        statuses=",".join(sorted(set(statuses))),
        mean_solve_time_seconds=float(np.mean(solve_times)),
        max_solve_time_seconds=float(np.max(solve_times)),
        total_solve_time_seconds=float(fsum(solve_times)),
        wall_time_seconds=wall_s,
        mean_mip_gap=float(np.mean(mip_gaps)),
        max_mip_gap=float(np.max(mip_gaps)),
        status="PASS" if audit_ok else "FAIL",
    )
    for k, v in kpis.items():
        if k not in summary_row:
            summary_row[k] = v

    return dict(
        summary=summary_row,
        crowd_rows=crowd_rows,
        defer_rows=defer_rows,
        exo_hashes=exo_hashes,
    )


def _run_b6_worker(mode: str) -> dict:
    """Worker process solving the 26-week B6 Perfect Information Oracle & verifying in Engine."""
    snap, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snap)
    oracle = build_oracle_context(case, history, VALIDATION_PERIODS, fulfillment_mode=mode)
    solver = SolverConfig(mip_gap=1e-3, time_limit_seconds=90.0, threads=4, seed=42)
    t0 = perf_counter()
    b6 = solve_b6_perfect_information(
        case,
        oracle,
        fulfillment_mode=mode,
        terminal=Terminal(),
        solver_cfg=solver,
        enforce_arrival_capacity=True,
    )
    wall_s = perf_counter() - t0
    diag = b6.milp_solution.diagnostics
    check(b6.milp_vs_engine_profit_diff <= 1e-6, f"B6 MILP vs Engine diff {b6.milp_vs_engine_profit_diff}")

    total_sched = fsum(f.scheduled_arrivals for r in b6.engine_ledger for f in r.flows)
    total_rec = fsum(f.received_quantity for r in b6.engine_ledger for f in r.flows)

    defer_rows = []
    if mode == LOST:
        defer_rows = compute_capacity_deferral_rows(
            case,
            history,
            b6.engine_ledger,
            policy_label="B6_Oracle",
            policy_id="B6",
            gamma=None,
            kappa=None,
        )

    summary_row = dict(
        policy_family="offline_oracle_upper_bound",
        policy_label="B6_Oracle",
        policy_id="B6",
        allocation_rule="offline_global_milp",
        gamma=np.nan,
        kappa=np.nan,
        horizon=len(VALIDATION_PERIODS),
        fulfillment_mode=mode,
        is_online_implementable=False,
        periods=len(VALIDATION_PERIODS),
        opening_sha256=oracle.initial_state_hash,
        total_scheduled_arrivals=total_sched,
        total_received_quantity=total_rec,
        total_deferred_quantity=b6.total_deferred_quantity,
        max_balance_error=b6.max_balance_error,
        max_accounting_error=b6.max_accounting_error,
        max_budget_violation=b6.max_budget_violation,
        max_capacity_violation=b6.max_capacity_violation,
        max_internal_cap_slack=max(b6.milp_solution.capacity_slack),
        all_optimal=(diag.status_name == "OPTIMAL"),
        optimal_steps=1 if diag.status_name == "OPTIMAL" else 0,
        statuses=diag.status_name,
        mean_solve_time_seconds=diag.runtime_seconds,
        max_solve_time_seconds=diag.runtime_seconds,
        total_solve_time_seconds=diag.runtime_seconds,
        wall_time_seconds=wall_s,
        mean_mip_gap=diag.mip_gap,
        max_mip_gap=diag.mip_gap,
        milp_vs_engine_profit_diff=b6.milp_vs_engine_profit_diff,
        oracle_scenario_hash=oracle.scenario_hash,
        oracle_objective_hash=oracle.objective_hash,
        status="PASS",
    )
    for k, v in b6.engine_kpis.items():
        if k not in summary_row:
            summary_row[k] = v

    return dict(summary=summary_row, defer_rows=defer_rows)


def run_classical_26w(case: Scenario, history) -> tuple[list[dict], list[dict], list[str]]:
    """Run all 10 classical baseline combos across 26 weeks in both Lost Sales & Backorder modes."""
    summary_rows: list[dict] = []
    defer_rows: list[dict] = []
    ref_exo_hashes: list[str] = []

    defer_picks = {
        ("B0", "R1"),
        ("B1-Strict", "R1"),
        ("B1-Flexible", "R1"),
        ("B2", "R1"),
        ("B2", "R2"),
        ("B3", "R1"),
    }

    for mode in (LOST, BACK):
        for pol, b1m, label in CLASSICAL_COMBOS:
            for rule in ALLOCATION_RULES:
                eng = Engine(case, mode=mode)
                opening_sha = _state_token(eng.get_state())
                alloc_cfg = AllocationConfig(
                    rule,
                    fulfillment_mode=mode,
                    enforce_projected_capacity=False,
                    b1_mode=b1m,
                )
                exe = make_executable_policy(policy_cfg(pol), alloc_cfg)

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
                for t in VALIDATION_PERIODS:
                    def reveal(period, _eng=eng):
                        check(_eng.phase == "committed", "early demand reveal")
                        return _validation_demand(history, period)

                    p_res = run_period(eng, t, history, exe, reveal)
                    ctx, _, a_res = exe.history[-1]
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
                audit_ok = (
                    max_bal == 0.0
                    and max_bud == 0.0
                    and max_cap == 0.0
                    and max_acc <= MONEY_EPS
                )
                check(audit_ok, f"Classical audit failure on {label}+{rule} ({mode})")

                if not ref_exo_hashes:
                    ref_exo_hashes = exo_hashes
                else:
                    check(exo_hashes == ref_exo_hashes, f"Exogenous hash mismatch on {label}+{rule}")

                disp_label = f"{label}+{rule}"
                if mode == LOST and (label, rule) in defer_picks:
                    defer_rows.extend(
                        compute_capacity_deferral_rows(
                            case,
                            history,
                            eng.get_ledger(),
                            policy_label=disp_label,
                            policy_id=pol,
                            gamma=None,
                            kappa=None,
                        )
                    )

                row = dict(
                    policy_family="classical_baseline",
                    policy_label=disp_label,
                    policy_id=pol,
                    allocation_rule=rule,
                    gamma=np.nan,
                    kappa=np.nan,
                    horizon=1,
                    fulfillment_mode=mode,
                    is_online_implementable=True,
                    periods=len(VALIDATION_PERIODS),
                    opening_sha256=opening_sha,
                    total_scheduled_arrivals=total_sched,
                    total_received_quantity=total_rec,
                    total_deferred_quantity=total_def,
                    max_balance_error=max_bal,
                    max_accounting_error=max_acc,
                    max_budget_violation=max_bud,
                    max_capacity_violation=max_cap,
                    max_internal_cap_slack=0.0,
                    all_optimal=True,
                    optimal_steps=len(VALIDATION_PERIODS),
                    statuses="HEURISTIC",
                    mean_solve_time_seconds=runtime_alloc / len(VALIDATION_PERIODS),
                    max_solve_time_seconds=runtime_alloc / len(VALIDATION_PERIODS),
                    total_solve_time_seconds=runtime_alloc,
                    wall_time_seconds=wall_s,
                    mean_mip_gap=0.0,
                    max_mip_gap=0.0,
                    status="PASS",
                )
                for k, v in kpis.items():
                    if k not in row:
                        row[k] = v
                summary_rows.append(row)

    return summary_rows, defer_rows, ref_exo_hashes


def build_value_decomposition(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compute RQ1 three-pillar value decomposition: JOV, Value of Robustness, and VOI / EVPI."""
    rows: list[dict] = []

    for mode in (LOST, BACK):
        sub = summary_df[summary_df.fulfillment_mode == mode].copy()
        classical = sub[sub.policy_family == "classical_baseline"]
        best_cls = classical.loc[classical.terminal_adjusted_economic_profit.idxmax()]
        b0_row = sub[sub.policy_label == "B0+R1"].iloc[0]
        b2r2_row = sub[sub.policy_label == "B2+R2"].iloc[0]
        b4_row = sub[sub.policy_id == "B4"].iloc[0]
        b5_all = sub[sub.policy_id == "B5"]
        b5_best = b5_all.loc[b5_all.terminal_adjusted_economic_profit.idxmax()]
        b5_k1 = b5_all[np.isclose(b5_all.kappa, 1.0)]
        b5_best_k1 = b5_k1.loc[b5_k1.terminal_adjusted_economic_profit.idxmax()]
        b5_g7_k1 = b5_k1[np.isclose(b5_k1.gamma, 7.0)].iloc[0]
        b6_row = sub[sub.policy_id == "B6"].iloc[0]

        p_cls = float(best_cls.terminal_adjusted_economic_profit)
        p_b4 = float(b4_row.terminal_adjusted_economic_profit)
        p_b5 = float(b5_best.terminal_adjusted_economic_profit)
        p_b5_k1 = float(b5_best_k1.terminal_adjusted_economic_profit)
        p_b5_g7 = float(b5_g7_k1.terminal_adjusted_economic_profit)
        p_b6 = float(b6_row.terminal_adjusted_economic_profit)

        total_gap = p_b6 - p_cls

        def add_metric(
            component: str,
            metric_id: str,
            target_policy: str,
            reference_policy: str,
            profit_delta: float,
            fixed_cost_delta: float,
            holding_cost_delta: float,
            fill_rate_delta_pp: float,
            lost_sales_delta: float,
            ending_bo_delta: float,
            target_pct_of_b6: float,
            share_of_total_gap_pct: float,
            note: str,
        ) -> None:
            rows.append(
                dict(
                    fulfillment_mode=mode,
                    component=component,
                    metric_id=metric_id,
                    target_policy=target_policy,
                    reference_policy=reference_policy,
                    profit_delta_usd=profit_delta,
                    profit_delta_pct=(100.0 * profit_delta / abs(p_cls)) if abs(p_cls) > 1e-9 else np.nan,
                    fixed_cost_delta_usd=fixed_cost_delta,
                    holding_cost_delta_usd=holding_cost_delta,
                    fill_rate_delta_pp=fill_rate_delta_pp,
                    lost_sales_qty_delta=lost_sales_delta,
                    ending_backorders_delta=ending_bo_delta,
                    target_efficiency_vs_b6_pct=target_pct_of_b6,
                    share_of_b6_minus_best_classical_pct=share_of_total_gap_pct,
                    note=note,
                )
            )

        # 1. Joint Optimization Value (JOV)
        add_metric(
            "JOV",
            "JOV_vs_best_classical",
            b4_row.policy_label,
            best_cls.policy_label,
            p_b4 - p_cls,
            float(b4_row.fixed_order_cost - best_cls.fixed_order_cost),
            float(b4_row.holding_cost - best_cls.holding_cost),
            100.0 * float(b4_row.micro_immediate_fill_rate - best_cls.micro_immediate_fill_rate),
            float(b4_row.lost_sales_quantity - best_cls.lost_sales_quantity),
            float(b4_row.ending_backorders - best_cls.ending_backorders),
            100.0 * p_b4 / p_b6,
            100.0 * (p_b4 - p_cls) / total_gap if abs(total_gap) > 1e-9 else np.nan,
            "Deterministic multi-period MILP (B4) vs best executable classical baseline",
        )
        add_metric(
            "JOV",
            "JOV_vs_B0",
            b4_row.policy_label,
            b0_row.policy_label,
            p_b4 - float(b0_row.terminal_adjusted_economic_profit),
            float(b4_row.fixed_order_cost - b0_row.fixed_order_cost),
            float(b4_row.holding_cost - b0_row.holding_cost),
            100.0 * float(b4_row.micro_immediate_fill_rate - b0_row.micro_immediate_fill_rate),
            float(b4_row.lost_sales_quantity - b0_row.lost_sales_quantity),
            float(b4_row.ending_backorders - b0_row.ending_backorders),
            100.0 * p_b4 / p_b6,
            np.nan,
            "Deterministic MILP (B4) vs base-stock B0+R1",
        )
        add_metric(
            "JOV",
            "JOV_vs_B2_R2",
            b4_row.policy_label,
            b2r2_row.policy_label,
            p_b4 - float(b2r2_row.terminal_adjusted_economic_profit),
            float(b4_row.fixed_order_cost - b2r2_row.fixed_order_cost),
            float(b4_row.holding_cost - b2r2_row.holding_cost),
            100.0 * float(b4_row.micro_immediate_fill_rate - b2r2_row.micro_immediate_fill_rate),
            float(b4_row.lost_sales_quantity - b2r2_row.lost_sales_quantity),
            float(b4_row.ending_backorders - b2r2_row.ending_backorders),
            100.0 * p_b4 / p_b6,
            np.nan,
            "Deterministic MILP (B4) vs marginal-value myopic allocator B2+R2",
        )

        # 2. Value of Robustness (VOR) & Over-Conservatism Loss
        add_metric(
            "VOR",
            "VOR_best_grid_vs_B4",
            b5_best.policy_label,
            b4_row.policy_label,
            p_b5 - p_b4,
            float(b5_best.fixed_order_cost - b4_row.fixed_order_cost),
            float(b5_best.holding_cost - b4_row.holding_cost),
            100.0 * float(b5_best.micro_immediate_fill_rate - b4_row.micro_immediate_fill_rate),
            float(b5_best.lost_sales_quantity - b4_row.lost_sales_quantity),
            float(b5_best.ending_backorders - b4_row.ending_backorders),
            100.0 * p_b5 / p_b6,
            100.0 * (p_b5 - p_b4) / total_gap if abs(total_gap) > 1e-9 else np.nan,
            "Best B5 across full (Gamma, kappa) grid vs deterministic B4",
        )
        add_metric(
            "VOR",
            "VOR_best_k1_vs_B4",
            b5_best_k1.policy_label,
            b4_row.policy_label,
            p_b5_k1 - p_b4,
            float(b5_best_k1.fixed_order_cost - b4_row.fixed_order_cost),
            float(b5_best_k1.holding_cost - b4_row.holding_cost),
            100.0 * float(b5_best_k1.micro_immediate_fill_rate - b4_row.micro_immediate_fill_rate),
            float(b5_best_k1.lost_sales_quantity - b4_row.lost_sales_quantity),
            float(b5_best_k1.ending_backorders - b4_row.ending_backorders),
            100.0 * p_b5_k1 / p_b6,
            100.0 * (p_b5_k1 - p_b4) / total_gap if abs(total_gap) > 1e-9 else np.nan,
            "Best B5 at baseline kappa=1.0 vs deterministic B4",
        )
        add_metric(
            "Over_Conservatism",
            "OverConservatism_G7_k1_vs_best_B5",
            b5_g7_k1.policy_label,
            b5_best.policy_label,
            p_b5_g7 - p_b5,
            float(b5_g7_k1.fixed_order_cost - b5_best.fixed_order_cost),
            float(b5_g7_k1.holding_cost - b5_best.holding_cost),
            100.0 * float(b5_g7_k1.micro_immediate_fill_rate - b5_best.micro_immediate_fill_rate),
            float(b5_g7_k1.lost_sales_quantity - b5_best.lost_sales_quantity),
            float(b5_g7_k1.ending_backorders - b5_best.ending_backorders),
            100.0 * p_b5_g7 / p_b6,
            np.nan,
            "Profit loss from excessive Gamma=7.0 (kappa=1.0) vs optimal B5",
        )
        if mode == LOST:
            b5_g7_k15 = b5_all[np.isclose(b5_all.gamma, 7.0) & np.isclose(b5_all.kappa, 1.5)].iloc[0]
            add_metric(
                "Over_Conservatism",
                "OverConservatism_G7_k1.5_vs_best_B5",
                b5_g7_k15.policy_label,
                b5_best.policy_label,
                float(b5_g7_k15.terminal_adjusted_economic_profit) - p_b5,
                float(b5_g7_k15.fixed_order_cost - b5_best.fixed_order_cost),
                float(b5_g7_k15.holding_cost - b5_best.holding_cost),
                100.0 * float(b5_g7_k15.micro_immediate_fill_rate - b5_best.micro_immediate_fill_rate),
                float(b5_g7_k15.lost_sales_quantity - b5_best.lost_sales_quantity),
                float(b5_g7_k15.ending_backorders - b5_best.ending_backorders),
                100.0 * float(b5_g7_k15.terminal_adjusted_economic_profit) / p_b6,
                np.nan,
                "Profit loss from extreme Gamma=7.0, kappa=1.5 vs optimal B5",
            )

        # 3. Value of Perfect Information (VOI / EVPI)
        add_metric(
            "VOI_EVPI",
            "EVPI_B6_minus_best_B5",
            b6_row.policy_label,
            b5_best.policy_label,
            p_b6 - p_b5,
            float(b6_row.fixed_order_cost - b5_best.fixed_order_cost),
            float(b6_row.holding_cost - b5_best.holding_cost),
            100.0 * float(b6_row.micro_immediate_fill_rate - b5_best.micro_immediate_fill_rate),
            float(b6_row.lost_sales_quantity - b5_best.lost_sales_quantity),
            float(b6_row.ending_backorders - b5_best.ending_backorders),
            100.0 * p_b5 / p_b6,
            100.0 * (p_b6 - p_b5) / total_gap if abs(total_gap) > 1e-9 else np.nan,
            "Remaining irreducible information gap: B6 hindsight upper bound minus best online B5",
        )
        add_metric(
            "VOI_EVPI",
            "EVPI_B6_minus_B4",
            b6_row.policy_label,
            b4_row.policy_label,
            p_b6 - p_b4,
            float(b6_row.fixed_order_cost - b4_row.fixed_order_cost),
            float(b6_row.holding_cost - b4_row.holding_cost),
            100.0 * float(b6_row.micro_immediate_fill_rate - b4_row.micro_immediate_fill_rate),
            float(b6_row.lost_sales_quantity - b4_row.lost_sales_quantity),
            float(b6_row.ending_backorders - b4_row.ending_backorders),
            100.0 * p_b4 / p_b6,
            100.0 * (p_b6 - p_b4) / total_gap if abs(total_gap) > 1e-9 else np.nan,
            "Information gap of deterministic B4 relative to B6 hindsight upper bound",
        )
        add_metric(
            "VOI_EVPI",
            "EVPI_B6_minus_best_classical",
            b6_row.policy_label,
            best_cls.policy_label,
            p_b6 - p_cls,
            float(b6_row.fixed_order_cost - best_cls.fixed_order_cost),
            float(b6_row.holding_cost - best_cls.holding_cost),
            100.0 * float(b6_row.micro_immediate_fill_rate - best_cls.micro_immediate_fill_rate),
            float(b6_row.lost_sales_quantity - best_cls.lost_sales_quantity),
            float(b6_row.ending_backorders - best_cls.ending_backorders),
            100.0 * p_cls / p_b6,
            100.0,
            "Total gap from best classical baseline to B6 hindsight upper bound (100% baseline)",
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "value_decomposition.csv")
    return df


def run_all() -> None:
    t_start = perf_counter()
    snap, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snap)

    # 1. Task 2: Conservatism Gap study
    print("[1/4] Running Task 2: Conservatism Gap (small-scale + M5 Period 200)...", flush=True)
    df_gap = run_conservatism_gap_study(case, history)
    print(
        f"      Conservatism Gap done: {len(df_gap)} rows, all_ineq_ok={bool(df_gap.inequality_holds.all())}",
        flush=True,
    )

    # 2. Task 3a: Classical Baselines (26w Lost Sales & Backorder)
    print("[2/4] Running Classical Baselines (26w Lost Sales + Backorder)...", flush=True)
    cls_rows, cls_defer, ref_exo_hashes = run_classical_26w(case, history)
    print(f"      Classical baselines done: {len(cls_rows)} trajectories", flush=True)

    # 3. Task 1 & 3b: Parallel B6 Oracle + B4/B5 MILP Grid (26w Lost Sales + Backorder)
    milp_tasks: list[tuple[str, str, str, float, float]] = [
        (LOST, "B4", "B4", 0.0, 1.0),
        (BACK, "B4", "B4", 0.0, 1.0),
    ]
    for kappa in B5_KAPPA_GRID:
        for gamma in B5_GAMMA_GRID:
            lbl = f"B5_G{gamma:.1f}_K{kappa:.1f}"
            milp_tasks.append((LOST, lbl, "B5", gamma, kappa))
    for gamma in B5_GAMMA_GRID:
        lbl = f"B5_G{gamma:.1f}_K1.0"
        milp_tasks.append((BACK, lbl, "B5", gamma, 1.0))

    print(
        f"[3/4] Running 2 B6 Oracles + {len(milp_tasks)} 26-week MILP trajectories in parallel (5 workers x 4 threads)...",
        flush=True,
    )
    milp_rows: list[dict] = []
    b6_rows: list[dict] = []
    crowd_rows: list[dict] = []
    defer_rows: list[dict] = list(cls_defer)

    with ProcessPoolExecutor(max_workers=5) as pool:
        b6_futs = {pool.submit(_run_b6_worker, m): m for m in (LOST, BACK)}
        milp_futs = {pool.submit(_run_milp_trajectory_worker, t): t for t in milp_tasks}

        for fut in as_completed(b6_futs):
            mode = b6_futs[fut]
            res = fut.result()
            b6_rows.append(res["summary"])
            defer_rows.extend(res["defer_rows"])
            r = res["summary"]
            print(
                f"      [B6 {mode:10s}] profit=${r['terminal_adjusted_economic_profit']:,.2f}, "
                f"fill={100*r['micro_immediate_fill_rate']:.2f}%, gap={r['max_mip_gap']:.2e}, "
                f"t={r['wall_time_seconds']:.1f}s",
                flush=True,
            )

        done_cnt = 0
        for fut in as_completed(milp_futs):
            task = milp_futs[fut]
            res = fut.result()
            check(res["exo_hashes"] == ref_exo_hashes, f"Exogenous parity mismatch on {task}")
            milp_rows.append(res["summary"])
            crowd_rows.extend(res["crowd_rows"])
            defer_rows.extend(res["defer_rows"])
            done_cnt += 1
            r = res["summary"]
            if done_cnt % 5 == 0 or done_cnt == len(milp_tasks):
                print(
                    f"      [MILP {done_cnt:2d}/{len(milp_tasks)}] last={r['policy_label']} ({r['fulfillment_mode']}): "
                    f"profit=${r['terminal_adjusted_economic_profit']:,.2f}, "
                    f"fill={100*r['micro_immediate_fill_rate']:.2f}%, opt={r['optimal_steps']}/26",
                    flush=True,
                )

    # Assemble deterministic sorted summary DataFrame
    all_rows = cls_rows + milp_rows + b6_rows
    df_sum = pd.DataFrame(all_rows)
    family_order = {
        "classical_baseline": 0,
        "deterministic_milp": 1,
        "robust_milp": 2,
        "offline_oracle_upper_bound": 3,
    }
    mode_order = {LOST: 0, BACK: 1}
    df_sum["_m"] = df_sum.fulfillment_mode.map(mode_order)
    df_sum["_f"] = df_sum.policy_family.map(family_order)
    df_sum = (
        df_sum.sort_values(["_m", "_f", "kappa", "gamma", "policy_label"], na_position="first")
        .drop(columns=["_m", "_f"])
        .reset_index(drop=True)
    )

    # Compute efficiency_vs_b6_pct and gap_to_b6_usd per fulfillment mode
    b6_profit_map = {
        r.fulfillment_mode: float(r.terminal_adjusted_economic_profit)
        for r in df_sum[df_sum.policy_id == "B6"].itertuples()
    }
    df_sum["b6_upper_bound_profit"] = df_sum.fulfillment_mode.map(b6_profit_map)
    df_sum["efficiency_vs_b6_pct"] = (
        100.0 * df_sum["terminal_adjusted_economic_profit"] / df_sum["b6_upper_bound_profit"]
    )
    df_sum["gap_to_b6_usd"] = (
        df_sum["b6_upper_bound_profit"] - df_sum["terminal_adjusted_economic_profit"]
    )

    # Verify B6 >= all online policies in both modes
    for mode in (LOST, BACK):
        b6_p = b6_profit_map[mode]
        online_max = float(
            df_sum[(df_sum.fulfillment_mode == mode) & (df_sum.is_online_implementable)].terminal_adjusted_economic_profit.max()
        )
        check(
            b6_p + 1e-6 >= online_max,
            f"B6 ({b6_p:.2f}) < best online ({online_max:.2f}) in {mode}",
        )

    save(df_sum, OUT / "validation_26w_summary.csv")

    # 4. Value Decomposition & Diagnostics CSVs
    print("[4/4] Computing Value Decomposition and Task 4 Diagnostics...", flush=True)
    df_vd = build_value_decomposition(df_sum)

    df_crowd = (
        pd.DataFrame(crowd_rows)
        .sort_values(["kappa", "gamma", "cv_rank", "sku_id"])
        .reset_index(drop=True)
    )
    save(df_crowd, OUT / "crowding_out_diagnostics.csv")

    df_defer = (
        pd.DataFrame(defer_rows)
        .sort_values(["policy_label", "period"])
        .reset_index(drop=True)
    )
    save(df_defer, OUT / "capacity_deferral_diagnostics.csv")

    elapsed = perf_counter() - t_start
    print(f"\nPhase 5 study completed in {elapsed:.1f}s!", flush=True)
    print(f"  validation_26w_summary.csv: {len(df_sum)} trajectories")
    print(f"  value_decomposition.csv:    {len(df_vd)} metrics")
    print(f"  conservatism_gap.csv:       {len(df_gap)} rows")
    print(f"  crowding_out_diagnostics:   {len(df_crowd)} rows")
    print(f"  capacity_deferral_diag:     {len(df_defer)} rows")

    print("\n=== LOST SALES 26-WEEK SUMMARY (Period 200-225) ===")
    ls = df_sum[df_sum.fulfillment_mode == LOST]
    for r in ls.itertuples():
        print(
            f"  {r.policy_label:16s} | profit=${r.terminal_adjusted_economic_profit:9,.2f} "
            f"({r.efficiency_vs_b6_pct:6.2f}% B6) | fixed=${r.fixed_order_cost:7,.2f} "
            f"| hold=${r.holding_cost:6,.2f} | fill={100*r.micro_immediate_fill_rate:5.2f}% "
            f"| lost={int(r.lost_sales_quantity):5d} | defer={r.total_deferred_quantity:6.0f} "
            f"| opt={int(r.optimal_steps):2d}"
        )

    print("\n=== BACKORDER 26-WEEK SUMMARY (Period 200-225) ===")
    bo = df_sum[df_sum.fulfillment_mode == BACK]
    for r in bo.itertuples():
        print(
            f"  {r.policy_label:16s} | adj_profit=${r.terminal_adjusted_economic_profit:9,.2f} "
            f"({r.efficiency_vs_b6_pct:6.2f}% B6) | fixed=${r.fixed_order_cost:7,.2f} "
            f"| hold=${r.holding_cost:6,.2f} | fill={100*r.micro_immediate_fill_rate:5.2f}% "
            f"| end_bo={int(r.ending_backorders):4d} | opt={int(r.optimal_steps):2d}"
        )


if __name__ == "__main__":
    run_all()
