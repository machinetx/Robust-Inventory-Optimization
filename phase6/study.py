"""Phase 6 Master Study Script (Tasks 1, 2, 3, and 4).

STRICT BOUNDARY:
- Serial Lagrangian decomposition on 12-SKU M5 Validation (Periods 200-207) and small
  synthetic instances ONLY (no Phase 7 50-1,000 SKU scaling or multiprocessing benchmarks).
- NEVER accesses sealed Testing data (Periods 226-277) or modifies frozen Phase 0-5 artifacts.
- All rolling backtests execute directly through Phase 2 `src.simulation.engine.Engine`.
"""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.decision_context import build_context
from src.decomposition import (
    LagrangianConfig,
    Multipliers,
    make_lagrangian_policy,
    solve_lagrangian_decomposition,
    verify_model_reuse_invariance,
    verify_subproblem_ww_degeneration,
    verify_weak_duality_against_monolithic,
    verify_zero_multiplier_separability,
)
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
from src.simulation.engine import Engine
from src.simulation.offline_contracts import SimplifiedLotSizing
from src.simulation.state import BACK, LOST, MONEY_EPS, Product, Scenario, check

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent

HORIZON = 8
ROLLING_PERIODS = tuple(range(200, 208))

# Phase 5 recommended benchmark configurations
CORE_CONFIGS: tuple[tuple[str, str, float, float], ...] = (
    ("B4", "B4", 0.0, 1.0),
    ("B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ("B5_G1.5_K0.5", "B5", 1.5, 0.5),
)


def _state_token(obj) -> str:
    return sha256(
        json.dumps(asdict(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _validation_demand(history, t: int) -> dict[str, int]:
    check(t in ROLLING_PERIODS, f"period {t} outside Phase 6 8-week validation scope (200-207)")
    one = history.get_sales_history(t + 1, 1)
    check(
        one.period_id.eq(t).all() and one.split.eq("validation").all(),
        "must only use closed validation observations",
    )
    return dict(zip(one.sku_id, one.observed_sales, strict=True))


def _build_synthetic_test_problems() -> list[tuple[str, str, MILPProblemInput, float]]:
    """Controlled 2-3 SKU instances spanning loose/tight budget & loose/tight capacity."""
    p_a = Product("SYN_A", 3.0, 4.5, 0.02, 0.25, 0.0, 12.0, 4, 1, 1, 1.0, False)
    p_b = Product("SYN_B", 5.0, 7.2, 0.03, 0.25, 0.0, 18.0, 3, 1, 1, 1.0, False)
    p_c = Product("SYN_C", 2.0, 3.0, 0.015, 0.25, 0.0, 10.0, 5, 1, 1, 1.0, False)

    base_d = ((16.0, 18.0, 17.0, 16.0, 15.0), (10.0, 12.0, 11.0, 10.0, 11.0), (20.0, 22.0, 20.0, 18.0, 20.0))
    base_h = ((4.0, 6.0, 5.0, 4.0, 5.0), (3.0, 5.0, 4.0, 3.0, 4.0), (5.0, 6.0, 5.0, 4.0, 5.0))

    def mk(bud: float, cap: float, mode: str = LOST) -> MILPProblemInput:
        return MILPProblemInput(
            sku_ids=("SYN_A", "SYN_B", "SYN_C"),
            products=(p_a, p_b, p_c),
            horizon=5,
            nominal_demand=base_d,
            deviation_half_width=base_h,
            initial_on_hand=(18.0, 12.0, 22.0),
            initial_backorders=(0.0, 0.0, 0.0),
            scheduled_pipeline_arrivals=((0.0,) * 5,) * 3,
            existing_pipeline_beyond_horizon=(0.0, 0.0, 0.0),
            purchasing_budget=(bud,) * 5,
            warehouse_capacity=(cap,) * 5,
            fulfillment_mode=mode,
        )

    return [
        ("SYN_LooseBudget_LS_B4", "loose_resources", mk(800.0, 600.0, LOST), 0.0),
        ("SYN_TightBudget_LS_B4", "tight_budget", mk(165.0, 600.0, LOST), 0.0),
        ("SYN_TightBudget_LS_B5", "tight_budget", mk(165.0, 600.0, LOST), 1.5),
        ("SYN_TightCapacity_LS_B4", "tight_capacity", mk(800.0, 70.0, LOST), 0.0),
        ("SYN_TightCapacity_LS_B5", "tight_capacity", mk(800.0, 70.0, LOST), 1.0),
        ("SYN_TightBoth_BO_B5", "tight_budget_and_cap", mk(175.0, 75.0, BACK), 1.0),
    ]


# =============================================================================
# TASK 1: ZERO-MULTIPLIER SEPARABILITY, WW ORACLE DEGENERATION & MODEL REUSE
# =============================================================================


def run_task1_separability(case: Scenario, history) -> pd.DataFrame:
    """Verify lambda=0 exact separability, WW DP degeneration, and model-reuse invariance."""
    rows: list[dict] = []
    exact_cfg = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)

    # 1A. 12-SKU M5 Period 200 zero-multiplier separability (B4 & B5, LS & BO)
    for mode in (LOST, BACK):
        eng = Engine(case, mode=mode)
        eng.begin_period(200)
        ctx = build_context(history, eng)
        for lbl, pid, g, k in CORE_CONFIGS:
            opt_cfg = OptimizationConfig(
                policy_id=pid, horizon=HORIZON, fulfillment_mode=mode, gamma=g, deviation_scale=k
            )
            prob = build_milp_input_from_context(ctx, opt_cfg)
            res = verify_zero_multiplier_separability(prob, g, exact_cfg, tol=1e-8)
            check(res["status"] == "PASS", f"Separability failed on M5 {lbl} ({mode})")
            # Verify persistent model reuse vs fresh rebuild across 3 distinct multiplier vectors
            lam_seq = [
                Multipliers.zeros(HORIZON),
                Multipliers((0.05,) * HORIZON, (0.002,) * HORIZON, (0.0, 0.003, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0)),
                Multipliers((0.12, 0.08, 0.04, 0.02, 0.0, 0.0, 0.0, 0.0), (0.0,) * HORIZON, (0.0,) * HORIZON),
            ]
            reuse_ok, reuse_diff = verify_model_reuse_invariance(prob, g, lam_seq, exact_cfg, tol=1e-8)
            check(reuse_ok, f"Model reuse mismatch on M5 {lbl} ({mode}): {reuse_diff}")
            rows.append(
                dict(
                    check_type="zero_multiplier_separability",
                    case_id=f"M5_P200_{lbl}_{mode}",
                    n_skus=res["n_skus"],
                    horizon=res["horizon"],
                    fulfillment_mode=mode,
                    gamma=g,
                    reference_obj=res["monolithic_uncoupled_obj"],
                    subproblem_obj=res["subproblem_sum_obj"],
                    abs_diff=res["abs_diff"],
                    rel_diff=res["rel_diff"],
                    model_reuse_max_diff=reuse_diff,
                    status="PASS" if (res["status"] == "PASS" and reuse_ok) else "FAIL",
                )
            )

    # 1B. Small synthetic zero-multiplier separability
    for cid, _grp, prob, g in _build_synthetic_test_problems()[:4]:
        res = verify_zero_multiplier_separability(prob, g, exact_cfg, tol=1e-8)
        check(res["status"] == "PASS", f"Separability failed on {cid}")
        rows.append(
            dict(
                check_type="zero_multiplier_separability",
                case_id=cid,
                n_skus=res["n_skus"],
                horizon=res["horizon"],
                fulfillment_mode=prob.fulfillment_mode,
                gamma=g,
                reference_obj=res["monolithic_uncoupled_obj"],
                subproblem_obj=res["subproblem_sum_obj"],
                abs_diff=res["abs_diff"],
                rel_diff=res["rel_diff"],
                model_reuse_max_diff=0.0,
                status=res["status"],
            )
        )

    # 1C. Single-SKU B4 subproblem vs Phase 3C Wagner-Whitin Oracle (all 12 M5 SKUs + 4 synthetic)
    ww_specs: list[tuple[str, SimplifiedLotSizing]] = [
        ("WW_SYN_1_T6", SimplifiedLotSizing((10.0, 25.0, 5.0, 30.0, 12.0, 20.0), 4.0, 35.0, 0.15, True)),
        ("WW_SYN_2_T8_NoPurch", SimplifiedLotSizing((15.0, 0.0, 22.0, 18.0, 0.0, 30.0, 14.0, 25.0), 3.0, 40.0, 0.2, False)),
        ("WW_SYN_3_T10_ZeroH", SimplifiedLotSizing((8.0, 12.0, 15.0, 9.0, 20.0, 14.0, 11.0, 18.0, 10.0, 16.0), 2.5, 25.0, 0.0, True)),
        ("WW_SYN_4_T12_Lumpy", SimplifiedLotSizing((0.0, 40.0, 0.0, 0.0, 55.0, 10.0, 0.0, 35.0, 20.0, 0.0, 45.0, 15.0), 5.0, 60.0, 0.25, True)),
    ]
    # All 12 M5 CA_1 SKUs on Period 200-223 (exact same 24-week validation window as Phase 3C/4)
    val_df = history.get_sales_history(224, 24)
    for p in case.products:
        sub = val_df[val_df.sku_id == p.sku_id].sort_values("period_id")
        dem_t = tuple(float(x) for x in sub.observed_sales.to_numpy())
        ww_specs.append(
            (
                f"WW_M5_{p.sku_id}_200_223",
                SimplifiedLotSizing(dem_t, p.purchase_cost, p.fixed_order_cost, p.holding_cost, False),
            )
        )

    for cid, spec in ww_specs:
        res = verify_subproblem_ww_degeneration(spec, exact_cfg)
        check(res["status"] == "PASS", f"WW degeneration failed on {cid}")
        rows.append(
            dict(
                check_type="wagner_whitin_degeneration",
                case_id=cid,
                n_skus=1,
                horizon=len(spec.demand),
                fulfillment_mode=LOST,
                gamma=0.0,
                reference_obj=res["j_ww_dp"],
                subproblem_obj=res["j_subproblem"],
                abs_diff=res["abs_diff"],
                rel_diff=res["rel_diff"],
                model_reuse_max_diff=0.0,
                status=res["status"],
            )
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "separability_verification.csv")
    return df


# =============================================================================
# TASK 2 & 3: WEAK DUALITY, CONVERGENCE, SHADOW PRICES & PERIOD 200 BENCHMARK
# =============================================================================


def run_task2_and_task3(
    case: Scenario,
    history,
    lag_cfg: LagrangianConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Task 2 (duality & convergence across synthetic + M5) & Task 3 (Period 200 benchmark)."""
    duality_rows: list[dict] = []
    bench_rows: list[dict] = []
    trace_rows: list[dict] = []
    shadow_rows: list[dict] = []

    mono_exact_syn = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=4, seed=42)
    mono_1pct = SolverConfig(mip_gap=1e-2, time_limit_seconds=30.0, threads=4, seed=42)
    mono_001pct = SolverConfig(mip_gap=1e-4, time_limit_seconds=30.0, threads=4, seed=42)

    # -------------------------------------------------------------------------
    # Task 2A: Controlled synthetic instances (loose vs tight budget & capacity)
    # -------------------------------------------------------------------------
    for cid, regime, prob, g in _build_synthetic_test_problems():
        res = verify_weak_duality_against_monolithic(prob, g, lag_cfg, mono_exact_syn, tol=1e-6)
        check(res["weak_duality_ok"], f"Weak duality violated on {cid}")
        lag = res["lag_solution"]
        # Shadow price economic consistency check
        if regime == "loose_resources":
            shadow_consistent = (
                res["max_lambda_budget"] <= 1e-6
                and res["max_lambda_cap_end"] <= 1e-6
                and res["max_lambda_cap_peak"] <= 1e-6
            )
        elif regime == "tight_budget":
            shadow_consistent = res["max_lambda_budget"] > 1e-4
        elif regime == "tight_capacity":
            shadow_consistent = (
                res["max_lambda_cap_end"] > 1e-4 or res["max_lambda_cap_peak"] > 1e-4
            )
        else:
            shadow_consistent = (
                res["max_lambda_budget"] > 1e-4
                or res["max_lambda_cap_end"] > 1e-4
                or res["max_lambda_cap_peak"] > 1e-4
            )
        check(shadow_consistent, f"Shadow price economic consistency failed on {cid}")

        duality_rows.append(
            dict(
                instance_id=cid,
                regime=regime,
                n_skus=len(prob.sku_ids),
                horizon=prob.horizon,
                fulfillment_mode=prob.fulfillment_mode,
                gamma=g,
                mono_obj=res["mono_obj"],
                mono_bound=res["mono_bound"],
                lag_dual_lb=res["lag_dual_lb"],
                lag_primal_ub=res["lag_primal_ub"],
                lag_rel_gap_pct=100.0 * res["lag_rel_gap"],
                true_gap_vs_mono_pct=100.0 * res["true_gap_vs_mono"],
                dual_gap_vs_mono_pct=100.0 * res["dual_gap_vs_mono"],
                max_dual_over_zstar=res["max_dual_over_zstar"],
                max_dual_over_primal=res["max_dual_over_primal"],
                iterations=res["iterations"],
                stop_reason=res["stop_reason"],
                max_lambda_budget=res["max_lambda_budget"],
                max_lambda_cap_end=res["max_lambda_cap_end"],
                max_lambda_cap_peak=res["max_lambda_cap_peak"],
                shadow_price_consistent=shadow_consistent,
                weak_duality_ok=res["weak_duality_ok"],
                primal_feasible=res["primal_feasible"],
                reused_models=lag.diagnostics.reused_subproblem_models,
                wall_seconds=res["lag_wall_s"],
                status="PASS" if (res["weak_duality_ok"] and shadow_consistent) else "FAIL",
            )
        )

    # -------------------------------------------------------------------------
    # Task 2B & Task 3: 12-SKU M5 Period 200 Benchmark (3 core configs x LS & BO)
    # -------------------------------------------------------------------------
    for mode in (LOST, BACK):
        eng = Engine(case, mode=mode)
        eng.begin_period(200)
        ctx = build_context(history, eng)

        for lbl, pid, g, k in CORE_CONFIGS:
            opt_cfg = OptimizationConfig(
                policy_id=pid,
                horizon=HORIZON,
                fulfillment_mode=mode,
                gamma=g,
                deviation_scale=k,
            )
            prob = build_milp_input_from_context(ctx, opt_cfg)

            # 1. Monolithic Gurobi @ 1% MIPGap
            m1 = (
                solve_deterministic_milp(prob, mono_1pct)
                if g <= 1e-12
                else solve_robust_milp(prob, g, mono_1pct)
            )
            # 2. Monolithic Gurobi @ 0.01% MIPGap (30s cap)
            m001 = (
                solve_deterministic_milp(prob, mono_001pct)
                if g <= 1e-12
                else solve_robust_milp(prob, g, mono_001pct)
            )
            # Tightest known monolithic upper & lower bounds on Z*
            z_star_ub = min(m1.diagnostics.objective_value, m001.diagnostics.objective_value)
            z_star_lb = max(m1.diagnostics.objective_bound, m001.diagnostics.objective_bound)

            # 3. Serial Lagrangian Decomposition
            lag = solve_lagrangian_decomposition(prob, g, lag_cfg)
            d = lag.diagnostics

            max_d_over_z = max(rec.dual_lb - z_star_ub for rec in lag.history)
            max_d_over_p = max(rec.dual_lb - rec.best_primal_ub for rec in lag.history)
            weak_ok = (
                max_d_over_z <= 1e-6
                and max_d_over_p <= 1e-6
                and (z_star_lb - lag.primal.objective_value) <= 1e-6
                and lag.primal.is_feasible
            )
            check(weak_ok, f"Weak duality failed on M5 Period 200 {lbl} ({mode})")

            true_gap = max(0.0, d.best_primal_ub - z_star_lb) / max(1.0, abs(z_star_ub))
            dual_gap = max(0.0, z_star_ub - d.best_dual_lb) / max(1.0, abs(z_star_ub))

            # Record in Task 2 duality_and_convergence.csv
            duality_rows.append(
                dict(
                    instance_id=f"M5_P200_{lbl}_{mode}",
                    regime="m5_tight_budget",
                    n_skus=len(prob.sku_ids),
                    horizon=prob.horizon,
                    fulfillment_mode=mode,
                    gamma=g,
                    mono_obj=z_star_ub,
                    mono_bound=z_star_lb,
                    lag_dual_lb=d.best_dual_lb,
                    lag_primal_ub=d.best_primal_ub,
                    lag_rel_gap_pct=100.0 * d.relative_gap,
                    true_gap_vs_mono_pct=100.0 * true_gap,
                    dual_gap_vs_mono_pct=100.0 * dual_gap,
                    max_dual_over_zstar=max_d_over_z,
                    max_dual_over_primal=max_d_over_p,
                    iterations=d.iterations,
                    stop_reason=d.stop_reason,
                    max_lambda_budget=d.max_lambda_budget,
                    max_lambda_cap_end=d.max_lambda_cap_end,
                    max_lambda_cap_peak=d.max_lambda_cap_peak,
                    shadow_price_consistent=(d.max_lambda_budget > 1e-3),
                    weak_duality_ok=weak_ok,
                    primal_feasible=lag.primal.is_feasible,
                    reused_models=d.reused_subproblem_models,
                    wall_seconds=d.total_wall_seconds,
                    status="PASS" if weak_ok else "FAIL",
                )
            )

            # Record in Task 3 period200_decomposition_benchmark.csv (3 rows per scenario: mono 1%, mono 0.01%, LR)
            for method_name, obj_v, bnd_v, gap_v, st_name, rt_s, iters, m_b, m_u, m_s, m_r, l_b, l_e, l_p in (
                (
                    "Monolithic_Gurobi_1pct",
                    m1.diagnostics.objective_value,
                    m1.diagnostics.objective_bound,
                    m1.diagnostics.mip_gap,
                    m1.diagnostics.status_name,
                    m1.diagnostics.runtime_seconds,
                    0,
                    np.nan,
                    np.nan,
                    m1.diagnostics.runtime_seconds,
                    0.0,
                    np.nan,
                    np.nan,
                    np.nan,
                ),
                (
                    "Monolithic_Gurobi_0.01pct",
                    m001.diagnostics.objective_value,
                    m001.diagnostics.objective_bound,
                    m001.diagnostics.mip_gap,
                    m001.diagnostics.status_name,
                    m001.diagnostics.runtime_seconds,
                    0,
                    np.nan,
                    np.nan,
                    m001.diagnostics.runtime_seconds,
                    0.0,
                    np.nan,
                    np.nan,
                    np.nan,
                ),
                (
                    "Lagrangian_Serial",
                    d.best_primal_ub,
                    d.best_dual_lb,
                    d.relative_gap,
                    d.stop_reason,
                    d.total_wall_seconds,
                    d.iterations,
                    d.model_build_seconds,
                    d.coeff_update_seconds,
                    d.subproblem_solve_seconds,
                    d.recovery_seconds,
                    d.max_lambda_budget,
                    d.max_lambda_cap_end,
                    d.max_lambda_cap_peak,
                ),
            ):
                bench_rows.append(
                    dict(
                        policy_label=lbl,
                        policy_id=pid,
                        gamma=g,
                        kappa=k,
                        fulfillment_mode=mode,
                        method=method_name,
                        primal_ub=float(obj_v),
                        dual_lb=float(bnd_v),
                        method_gap_pct=100.0 * float(gap_v),
                        true_gap_vs_best_mono_pct=100.0 * max(0.0, float(obj_v) - z_star_lb) / max(1.0, abs(z_star_ub)),
                        dual_gap_vs_best_mono_pct=100.0 * max(0.0, z_star_ub - float(bnd_v)) / max(1.0, abs(z_star_ub)),
                        status=st_name,
                        wall_seconds=float(rt_s),
                        iterations=int(iters),
                        model_build_seconds=m_b,
                        coeff_update_seconds=m_u,
                        subproblem_solve_seconds=m_s,
                        recovery_seconds=m_r,
                        max_lambda_budget=l_b,
                        max_lambda_cap_end=l_e,
                        max_lambda_cap_peak=l_p,
                        weak_duality_ok=weak_ok if method_name == "Lagrangian_Serial" else True,
                    )
                )

            # Save iteration convergence trace & shadow price trajectory for figures (Lost Sales + Backorder)
            for rec in lag.history:
                trace_rows.append(
                    dict(
                        policy_label=lbl,
                        fulfillment_mode=mode,
                        gamma=g,
                        kappa=k,
                        iteration=rec.iteration,
                        dual_lb=rec.dual_lb,
                        best_dual_lb=rec.best_dual_lb,
                        primal_ub=rec.primal_ub,
                        best_primal_ub=rec.best_primal_ub,
                        mono_z_star=z_star_ub,
                        optimality_gap_pct=100.0 * rec.optimality_gap,
                        max_coupling_violation=rec.max_coupling_violation,
                        beta=rec.beta,
                        step_size=rec.step_size,
                    )
                )
            for tau in range(HORIZON):
                shadow_rows.append(
                    dict(
                        policy_label=lbl,
                        fulfillment_mode=mode,
                        gamma=g,
                        kappa=k,
                        horizon_step=tau,
                        calendar_period=200 + tau,
                        lambda_budget=lag.best_multipliers.budget[tau],
                        lambda_cap_end=lag.best_multipliers.cap_end[tau],
                        lambda_cap_peak=lag.best_multipliers.cap_peak[tau],
                    )
                )

    df_dual = pd.DataFrame(duality_rows)
    df_bench = pd.DataFrame(bench_rows)
    df_trace = pd.DataFrame(trace_rows)
    df_shadow = pd.DataFrame(shadow_rows)
    save(df_dual, OUT / "duality_and_convergence.csv")
    save(df_bench, OUT / "period200_decomposition_benchmark.csv")
    (OUT / "figures").mkdir(exist_ok=True)
    save(df_trace, OUT / "figures/01_convergence_traces.csv")
    save(df_shadow, OUT / "figures/02_shadow_price_trajectories.csv")
    return df_dual, df_bench, df_trace, df_shadow


# =============================================================================
# TASK 4: 8-WEEK ROLLING INTEGRATION (PERIOD 200-207, ENGINE DIRECT COMPARISON)
# =============================================================================


def run_task4_rolling_8w(
    case: Scenario,
    history,
    lag_cfg: LagrangianConfig,
) -> pd.DataFrame:
    """Compare Monolithic Gurobi vs Serial Lagrangian Decomposition on 8-week Engine rollout."""
    rows: list[dict] = []
    mono_solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)

    rolling_plan = [
        (LOST, "B4", "B4", 0.0, 1.0),
        (LOST, "B5_G1.0_K1.0", "B5", 1.0, 1.0),
        (LOST, "B5_G1.5_K0.5", "B5", 1.5, 0.5),
        (BACK, "B4", "B4", 0.0, 1.0),
        (BACK, "B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ]

    for mode, lbl, pid, g, k in rolling_plan:
        opt_cfg = OptimizationConfig(
            policy_id=pid,
            horizon=HORIZON,
            fulfillment_mode=mode,
            gamma=g,
            deviation_scale=k,
            solver=mono_solver,
        )

        # 1. Monolithic Gurobi rollout
        eng_m = Engine(case, mode=mode)
        open_m = _state_token(eng_m.get_state())
        pol_m = make_milp_policy(opt_cfg)
        m_times, m_gaps, m_exo = [], [], []
        m_bal = m_acc = m_bud = m_cap = m_def = m_sched = 0.0
        t0 = perf_counter()
        for t in ROLLING_PERIODS:
            def reveal_m(period, _e=eng_m):
                check(_e.phase == "committed", "early demand reveal")
                return _validation_demand(history, period)

            res = run_period(eng_m, t, history, pol_m, reveal_m)
            rec = pol_m.history[-1]
            m_exo.append(rec.exogenous_sha256)
            m_times.append(rec.solution.diagnostics.runtime_seconds)
            m_gaps.append(rec.solution.diagnostics.mip_gap)
            m_bal = max(m_bal, float(res.audit.balance_error))
            m_acc = max(m_acc, float(res.audit.accounting_error))
            m_bud = max(m_bud, float(res.audit.budget_violation))
            m_cap = max(m_cap, float(res.audit.capacity_violation))
            m_def += fsum(f.deferred_quantity for f in res.flows)
            m_sched += fsum(f.scheduled_arrivals for f in res.flows)
        m_wall = perf_counter() - t0
        kpi_m = eng_m.finalize()

        # 2. Serial Lagrangian Decomposition rollout
        eng_l = Engine(case, mode=mode)
        open_l = _state_token(eng_l.get_state())
        check(open_m == open_l, "opening state mismatch")
        pol_l = make_lagrangian_policy(opt_cfg, lag_cfg)
        l_times, l_gaps, l_iters, l_exo = [], [], [], []
        l_bal = l_acc = l_bud = l_cap = l_def = l_sched = 0.0
        l_max_bud_lam = 0.0
        t0 = perf_counter()
        for t in ROLLING_PERIODS:
            def reveal_l(period, _e=eng_l):
                check(_e.phase == "committed", "early demand reveal")
                return _validation_demand(history, period)

            res = run_period(eng_l, t, history, pol_l, reveal_l)
            rec = pol_l.history[-1]
            d = rec.solution.diagnostics
            l_exo.append(rec.exogenous_sha256)
            l_times.append(d.total_wall_seconds)
            l_gaps.append(d.relative_gap)
            l_iters.append(d.iterations)
            l_max_bud_lam = max(l_max_bud_lam, d.max_lambda_budget)
            l_bal = max(l_bal, float(res.audit.balance_error))
            l_acc = max(l_acc, float(res.audit.accounting_error))
            l_bud = max(l_bud, float(res.audit.budget_violation))
            l_cap = max(l_cap, float(res.audit.capacity_violation))
            l_def += fsum(f.deferred_quantity for f in res.flows)
            l_sched += fsum(f.scheduled_arrivals for f in res.flows)
        l_wall = perf_counter() - t0
        kpi_l = eng_l.finalize()

        check(m_exo == l_exo, f"exogenous parity mismatch on {lbl} ({mode})")
        for tag, bal, acc, bud, cap in (
            ("mono", m_bal, m_acc, m_bud, m_cap),
            ("lag", l_bal, l_acc, l_bud, l_cap),
        ):
            check(
                bal == 0.0 and bud == 0.0 and cap == 0.0 and acc <= MONEY_EPS,
                f"Phase 2 audit failure on {tag} {lbl} ({mode})",
            )

        p_mono = float(kpi_m["terminal_adjusted_economic_profit"])
        p_lag = float(kpi_l["terminal_adjusted_economic_profit"])

        for solver_tag, kpi, wall_s, times, gaps, iters_list, def_q, sched_q, bal, acc, bud, cap, max_lam in (
            ("Monolithic_Gurobi_1pct", kpi_m, m_wall, m_times, m_gaps, [0] * 8, m_def, m_sched, m_bal, m_acc, m_bud, m_cap, np.nan),
            ("Lagrangian_Serial", kpi_l, l_wall, l_times, l_gaps, l_iters, l_def, l_sched, l_bal, l_acc, l_bud, l_cap, l_max_bud_lam),
        ):
            prof = float(kpi["terminal_adjusted_economic_profit"])
            rows.append(
                dict(
                    policy_label=lbl,
                    policy_id=pid,
                    gamma=g,
                    kappa=k,
                    fulfillment_mode=mode,
                    solver=solver_tag,
                    periods=len(ROLLING_PERIODS),
                    terminal_adjusted_economic_profit=prof,
                    profit_diff_vs_mono_usd=prof - p_mono,
                    profit_ratio_vs_mono_pct=100.0 * prof / p_mono if abs(p_mono) > 1e-9 else np.nan,
                    fixed_order_cost=float(kpi["fixed_order_cost"]),
                    holding_cost=float(kpi["holding_cost"]),
                    micro_immediate_fill_rate=float(kpi["micro_immediate_fill_rate"]),
                    lost_sales_quantity=int(kpi["lost_sales_quantity"]),
                    ending_backorders=int(kpi["ending_backorders"]),
                    total_deferred_quantity=def_q,
                    deferred_receipt_rate=(def_q / sched_q) if sched_q > 0 else 0.0,
                    total_wall_seconds=wall_s,
                    mean_step_seconds=float(np.mean(times)),
                    max_step_seconds=float(np.max(times)),
                    mean_gap_pct=100.0 * float(np.mean(gaps)),
                    mean_iterations=float(np.mean(iters_list)),
                    max_lambda_budget=max_lam,
                    max_balance_error=bal,
                    max_accounting_error=acc,
                    max_budget_violation=bud,
                    max_capacity_violation=cap,
                    exogenous_parity_ok=True,
                    status="PASS",
                )
            )
        print(
            f"      [8w {mode:10s} {lbl:13s}] Mono=${p_mono:,.2f} ({m_wall:5.1f}s) | "
            f"LR=${p_lag:,.2f} ({l_wall:5.1f}s, diff={p_lag-p_mono:+6.2f}, "
            f"fill={100*kpi_l['micro_immediate_fill_rate']:.2f}% vs {100*kpi_m['micro_immediate_fill_rate']:.2f}%)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "rolling_8w_comparison.csv")
    return df


def run_all() -> None:
    t_all = perf_counter()
    snap, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snap)
    lag_cfg = LagrangianConfig()

    print("[1/3] Running Task 1: Zero-Multiplier Separability, WW Oracle & Model Reuse...", flush=True)
    df_sep = run_task1_separability(case, history)
    print(
        f"      Task 1 done: {len(df_sep)} rows, all_pass={bool(df_sep.status.eq('PASS').all())}, "
        f"max_abs_diff={df_sep.abs_diff.max():.2e}, max_reuse_diff={df_sep.model_reuse_max_diff.max():.2e}",
        flush=True,
    )

    print("[2/3] Running Tasks 2 & 3: Weak Duality, Shadow Prices & Period 200 Benchmark...", flush=True)
    df_dual, df_bench, _, _ = run_task2_and_task3(case, history, lag_cfg)
    print(
        f"      Tasks 2 & 3 done: duality={len(df_dual)} rows (all_pass={bool(df_dual.status.eq('PASS').all())}), "
        f"benchmark={len(df_bench)} rows",
        flush=True,
    )
    print("\n--- Period 200 Benchmark Summary ---")
    for r in df_bench.itertuples():
        print(
            f"  {r.fulfillment_mode:10s} {r.policy_label:12s} {r.method:25s} | "
            f"UB={r.primal_ub:7.2f} LB={r.dual_lb:7.2f} gap={r.method_gap_pct:5.2f}% "
            f"true_gap={r.true_gap_vs_best_mono_pct:5.2f}% t={r.wall_seconds:5.2f}s ({r.status})"
        )

    print("\n[3/3] Running Task 4: 8-Week Rolling Integration (Period 200-207)...", flush=True)
    df_roll = run_task4_rolling_8w(case, history, lag_cfg)
    print(f"\nPhase 6 study completed in {perf_counter() - t_all:.1f}s! (rolling rows={len(df_roll)})", flush=True)


if __name__ == "__main__":
    run_all()
