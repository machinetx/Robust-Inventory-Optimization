"""Phase 7 Master Study Script (Tasks 2, 3, and 4).

STRICT BOUNDARIES:
- Task 2: Exact serial-vs-parallel equivalence (<= 1e-10) on Period 200 frozen 12-SKU
  CA_1 Validation instance (B4 and B5 G=1.0, k=1.0, Lost Sales) for W = 2, 4.
- Task 3: Seed-controlled synthetic scalability benchmarks (12, 50, 100, 250, 500, 1,000 SKUs,
  H = 8 weeks, Lost Sales) calibrated from CA_1 training-freeze parameters — explicitly labeled
  as synthetic benchmarks, NEVER claimed as real Walmart store data.
- Task 4: Fair equal-thread-budget comparison (Monolithic Gurobi Threads=4 vs Serial LR
  Threads=1 vs Parallel LR W=4 x Threads=1, MIPGap=1%, TimeLimit=60s) + Strong-scaling
  study (W = 1, 2, 4 on N = 100 and N = 500 SKUs for B4 & B5).
- NEVER accesses sealed Testing data (Periods 226-277) or modifies frozen Phase 0-6 files.
"""

from __future__ import annotations

from math import isnan
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from src.decision_context import build_context
from src.decomposition.contracts import LagrangianConfig
from src.freeze import load_frozen
from src.io import save
from src.optimization.contracts import OptimizationConfig
from src.optimization.forecast_inputs import build_milp_input_from_context
from src.parallel_decomposition import (
    SCALE_GRID,
    BenchmarkCellSpec,
    SyntheticScaleConfig,
    generate_scaled_instance,
    load_ca1_empirical_parent_pool,
    run_benchmark_cell_isolated,
    verify_instance_tightness,
    verify_serial_vs_parallel_equivalence,
)
from src.simulation.engine import Engine
from src.simulation.state import LOST, Scenario, check

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent

HORIZON = 8
SCALE_SEED = 202607
MAIN_TIME_LIMIT = 60.0
MAIN_MIP_GAP = 0.01
MAIN_MAX_ITERS = 40
MAIN_WORKERS = 4

STRONG_SCALING_SCALES = (100, 500)
STRONG_SCALING_WORKERS = (1, 2, 4)
STRONG_SCALING_ITERS = 20
STRONG_SCALING_TIME_LIMIT = 240.0


def _adaptive_recovery_interval(n_skus: int) -> int:
    return 4 if n_skus < 200 else 8


def _recovery_mode(n_skus: int) -> str:
    return "phase6_exact" if n_skus <= 25 else "scalable"


# =============================================================================
# TASK 2: SERIAL VS PARALLEL EXACT NUMERICAL EQUIVALENCE (PERIOD 200, 12 SKUs)
# =============================================================================


def run_task2_equivalence() -> pd.DataFrame:
    """Verify exact numerical equivalence (<= 1e-10) on Period 200 real 12-SKU B4 & B5."""
    snap, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snap)
    eng = Engine(case, mode=LOST)
    eng.begin_period(200)
    ctx = build_context(history, eng)

    lag_cfg = LagrangianConfig()  # exact Phase 6 default (max_iterations=60)
    all_rows: list[dict[str, Any]] = []
    for lbl, pid, g in (("B4", "B4", 0.0), ("B5_G1.0_K1.0", "B5", 1.0)):
        opt_cfg = OptimizationConfig(
            policy_id=pid,
            horizon=HORIZON,
            fulfillment_mode=LOST,
            gamma=g,
            deviation_scale=1.0,
        )
        prob = build_milp_input_from_context(ctx, opt_cfg)
        rows = verify_serial_vs_parallel_equivalence(
            prob, g, lbl, worker_counts=(2, 4), lag_cfg=lag_cfg, tol=1e-10
        )
        for r in rows:
            check(
                r["status"] == "PASS" and r["max_overall_abs_error"] <= 1e-10,
                f"Equivalence failed on {lbl} W={r['n_workers']}: err={r['max_overall_abs_error']}",
            )
            print(
                f"      [Equiv] {lbl:13s} W={r['n_workers']} | status={r['status']} "
                f"max_err={r['max_overall_abs_error']:.2e} iters={r['serial_iterations']}/{r['parallel_iterations']} "
                f"ser={r['serial_wall_seconds']:.2f}s par={r['parallel_wall_seconds']:.2f}s",
                flush=True,
            )
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    save(df, OUT / "serial_vs_parallel_equivalence.csv")
    return df


# =============================================================================
# TASK 3 & TASK 4: SYNTHETIC SCALING BENCHMARK (12 -> 1,000 SKUs) & STRONG SCALING
# =============================================================================


def _audit_instance_catalog() -> dict[int, dict[str, Any]]:
    """Verify synthetic generator tightness & calibration across all 6 scales."""
    parent_pool = load_ca1_empirical_parent_pool(ROOT)
    catalog: dict[int, dict[str, Any]] = {}
    for n in SCALE_GRID:
        scfg = SyntheticScaleConfig(n_skus=n, horizon=HORIZON, seed=SCALE_SEED)
        inst = generate_scaled_instance(scfg, parent_pool=parent_pool, root=ROOT)
        tight = verify_instance_tightness(inst, gamma=0.0)
        check(bool(tight["tight_coupling_verified"]), f"Synthetic tightness failed for N={n}")
        catalog[n] = dict(
            instance_id=inst.instance_id,
            weekly_budget=inst.weekly_budget,
            warehouse_capacity=inst.warehouse_capacity,
            nominal_weekly_spend=inst.nominal_weekly_spend,
            nominal_weekly_volume=inst.nominal_weekly_volume,
            opening_capacity_utilization=inst.opening_capacity_utilization,
            active_binary_vars=inst.active_binary_vars,
            mean_cv=inst.mean_cv,
            nonzero_pack_multiple_skus=inst.nonzero_pack_multiple_skus,
            uncoupled_max_budget_ratio=float(tight["uncoupled_max_budget_ratio"]),
            uncoupled_budget_viol_weeks=int(tight["uncoupled_budget_viol_weeks"]),
            uncoupled_max_peak_cap_ratio=float(tight["uncoupled_max_peak_cap_ratio"]),
            uncoupled_cap_viol_weeks=int(tight["uncoupled_cap_viol_weeks"]),
        )
        print(
            f"      [Gen N={n:4d}] bud=${inst.weekly_budget:10,.1f} "
            f"(uncoupled={tight['uncoupled_max_budget_ratio']:.2f}x, {tight['uncoupled_budget_viol_weeks']}w) "
            f"cap={inst.warehouse_capacity:10,.1f} "
            f"(uncoupled={tight['uncoupled_max_peak_cap_ratio']:.2f}x) "
            f"open={100*inst.opening_capacity_utilization:.1f}% bin_vars={inst.active_binary_vars}",
            flush=True,
        )
    return catalog


def _enrich_scaling_group(
    raw_rows: list[dict[str, Any]],
    catalog: dict[int, dict[str, Any]],
) -> pd.DataFrame:
    """Compute cross-method weak duality, reference gaps, speedup & efficiency per scale N."""
    by_n: dict[int, dict[str, dict[str, Any]]] = {}
    for r in raw_rows:
        by_n.setdefault(int(r["n_skus"]), {})[r["method"]] = r

    out_rows: list[dict[str, Any]] = []
    for n in SCALE_GRID:
        grp = by_n[n]
        mono = grp["Monolithic_Gurobi"]
        ser = grp["Lagrangian_Serial"]
        par = grp["Lagrangian_Parallel"]
        cat = catalog[n]

        # Best known global bounds across all 3 methods (for honest weak-duality & gap auditing)
        best_global_lb = max(mono["dual_lb"], ser["dual_lb"], par["dual_lb"])
        best_global_ub = min(mono["primal_ub"], ser["primal_ub"], par["primal_ub"])
        mono_lb = mono["dual_lb"]
        mono_ub = mono["primal_ub"]

        for method in ("Monolithic_Gurobi", "Lagrangian_Serial", "Lagrangian_Parallel"):
            r = dict(grp[method])
            # Weak duality check: own dual_lb <= every valid primal UB, and own primal_ub >= every valid dual LB
            weak_ok = (
                bool(r["weak_duality_self_ok"])
                and (r["dual_lb"] <= best_global_ub + 1e-4)
                and (best_global_lb <= r["primal_ub"] + 1e-4)
                and bool(r["primal_feasible"])
            )
            check(
                weak_ok,
                f"Weak duality / feasibility failed on {r['model_label']} N={n} {method}: "
                f"lb={r['dual_lb']} ub={r['primal_ub']} best_lb={best_global_lb} best_ub={best_global_ub} feas={r['primal_feasible']}",
            )
            r["weak_duality_ok"] = weak_ok
            r["mono_ref_lb"] = mono_lb
            r["mono_ref_ub"] = mono_ub
            r["best_global_lb"] = best_global_lb
            r["best_global_ub"] = best_global_ub
            r["true_gap_vs_best_lb_pct"] = (
                100.0 * max(0.0, r["primal_ub"] - best_global_lb) / max(1.0, abs(r["primal_ub"]))
            )
            r["dual_gap_vs_best_ub_pct"] = (
                100.0 * max(0.0, best_global_ub - r["dual_lb"]) / max(1.0, abs(best_global_ub))
            )

            # Speedup metrics
            r["wall_speedup_vs_serial"] = (
                ser["total_wall_seconds"] / max(1e-9, r["total_wall_seconds"])
                if method == "Lagrangian_Parallel"
                else (1.0 if method == "Lagrangian_Serial" else float("nan"))
            )
            ser_it_t = ser["total_wall_seconds"] / max(1, ser["iterations"])
            par_it_t = par["total_wall_seconds"] / max(1, par["iterations"])
            r["per_iter_speedup_vs_serial"] = (
                ser_it_t / max(1e-9, par_it_t)
                if method == "Lagrangian_Parallel"
                else (1.0 if method == "Lagrangian_Serial" else float("nan"))
            )
            r["parallel_efficiency_per_iter_pct"] = (
                100.0 * r["per_iter_speedup_vs_serial"] / max(1, r["n_workers_or_threads"])
                if method == "Lagrangian_Parallel"
                else float("nan")
            )
            r["speedup_vs_monolithic"] = mono["total_wall_seconds"] / max(1e-9, r["total_wall_seconds"])
            r["weekly_budget"] = cat["weekly_budget"]
            r["warehouse_capacity"] = cat["warehouse_capacity"]
            r["uncoupled_max_budget_ratio"] = cat["uncoupled_max_budget_ratio"]
            r["active_binary_vars"] = cat["active_binary_vars"]
            out_rows.append(r)
    return pd.DataFrame(out_rows)


def _timing_row(
    r: dict[str, Any],
    *,
    experiment_group: str,
    speedup_vs_w1: float = float("nan"),
    steady_speedup_vs_w1: float = float("nan"),
    efficiency_pct: float = float("nan"),
    steady_efficiency_pct: float = float("nan"),
) -> dict[str, Any]:
    tot = max(1e-9, float(r["total_wall_seconds"]))
    return dict(
        experiment_group=experiment_group,
        model_label=r["model_label"],
        gamma=float(r["gamma"]),
        n_skus=int(r["n_skus"]),
        method=r["method"],
        n_workers_or_threads=int(r["n_workers_or_threads"]),
        iterations=int(r["iterations"]),
        hit_time_limit=bool(r["hit_time_limit"]),
        total_wall_seconds=float(r["total_wall_seconds"]),
        process_startup_seconds=float(r["process_startup_seconds"]),
        model_build_seconds=float(r["model_build_seconds"]),
        coeff_update_seconds=float(r["coeff_update_seconds"]),
        subproblem_solve_seconds=float(r["subproblem_solve_seconds"]),
        ipc_sync_seconds=float(r["ipc_sync_seconds"]),
        recovery_seconds=float(r["recovery_seconds"]),
        coordinator_overhead_seconds=float(r["coordinator_overhead_seconds"]),
        worker_cpu_solve_seconds=float(r["worker_cpu_solve_seconds"]),
        startup_pct=100.0 * float(r["process_startup_seconds"]) / tot,
        build_pct=100.0 * float(r["model_build_seconds"]) / tot,
        coeff_pct=100.0 * float(r["coeff_update_seconds"]) / tot,
        solve_pct=100.0 * float(r["subproblem_solve_seconds"]) / tot,
        ipc_pct=100.0 * float(r["ipc_sync_seconds"]) / tot,
        recovery_pct=100.0 * float(r["recovery_seconds"]) / tot,
        coord_pct=100.0 * float(r["coordinator_overhead_seconds"]) / tot,
        speedup_vs_w1=speedup_vs_w1,
        steady_speedup_vs_w1=steady_speedup_vs_w1,
        parallel_efficiency_pct=efficiency_pct,
        steady_parallel_efficiency_pct=steady_efficiency_pct,
        ipc_bytes_per_iter_out=int(r["ipc_bytes_per_iter_out"]),
        ipc_bytes_per_iter_in=int(r["ipc_bytes_per_iter_in"]),
    )


def run_task4_benchmarks() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 12-1,000 SKU B4 & B5 fair benchmarks + strong-scaling sweep (W = 1, 2, 4)."""
    catalog = _audit_instance_catalog()
    raw_by_model: dict[str, list[dict[str, Any]]] = {"B4": [], "B5": []}

    for ml, g in (("B4", 0.0), ("B5", 1.0)):
        print(f"\n   --- Main Scaling Sweep: {ml} (Gamma={g}) ---", flush=True)
        for n in SCALE_GRID:
            scfg = SyntheticScaleConfig(n_skus=n, horizon=HORIZON, seed=SCALE_SEED)
            rec_int = _adaptive_recovery_interval(n)
            rec_mode = _recovery_mode(n)
            for method, workers in (
                ("Monolithic_Gurobi", MAIN_WORKERS),
                ("Lagrangian_Serial", 1),
                ("Lagrangian_Parallel", MAIN_WORKERS),
            ):
                spec = BenchmarkCellSpec(
                    model_label=ml,
                    gamma=g,
                    method=method,
                    scale_cfg=scfg,
                    n_workers=workers,
                    time_limit_seconds=MAIN_TIME_LIMIT,
                    mip_gap=MAIN_MIP_GAP,
                    max_iterations=MAIN_MAX_ITERS,
                    recovery_interval=rec_int,
                    recovery_mode=rec_mode,
                    root=str(ROOT),
                )
                r = run_benchmark_cell_isolated(spec)
                raw_by_model[ml].append(r)
                print(
                    f"      {ml} N={n:4d} {method:20s} (W={r['n_workers_or_threads']}) | "
                    f"t={r['total_wall_seconds']:6.2f}s st={r['status']:15s} it={r['iterations']:2d} "
                    f"LB={r['dual_lb']:10.1f} UB={r['primal_ub']:10.1f} gap={r['method_gap_pct']:5.2f}% "
                    f"RSS={r['peak_total_rss_mb']:6.1f}MB feas={r['primal_feasible']}",
                    flush=True,
                )

    df_b4 = _enrich_scaling_group(raw_by_model["B4"], catalog)
    df_b5 = _enrich_scaling_group(raw_by_model["B5"], catalog)

    # Strong-scaling study: W = 1, 2, 4 on N = 100 and N = 500 (fixed iterations, no time truncation)
    print("\n   --- Strong-Scaling Sweep (W = 1, 2, 4 on N = 100 & 500) ---", flush=True)
    timing_rows: list[dict[str, Any]] = []
    for df_m in (df_b4, df_b5):
        for r in df_m.to_dict(orient="records"):
            eff = float(r["parallel_efficiency_per_iter_pct"])
            sp = float(r["per_iter_speedup_vs_serial"])
            timing_rows.append(
                _timing_row(
                    r,
                    experiment_group="main_scaling",
                    speedup_vs_w1=sp if not isnan(sp) else float("nan"),
                    steady_speedup_vs_w1=float("nan"),
                    efficiency_pct=eff if not isnan(eff) else float("nan"),
                    steady_efficiency_pct=float("nan"),
                )
            )

    for ml, g in (("B4", 0.0), ("B5", 1.0)):
        for n in STRONG_SCALING_SCALES:
            scfg = SyntheticScaleConfig(n_skus=n, horizon=HORIZON, seed=SCALE_SEED)
            rec_int = _adaptive_recovery_interval(n)
            ss_res: dict[int, dict[str, Any]] = {}
            for w in STRONG_SCALING_WORKERS:
                method = "Lagrangian_Serial" if w == 1 else "Lagrangian_Parallel"
                spec = BenchmarkCellSpec(
                    model_label=ml,
                    gamma=g,
                    method=method,
                    scale_cfg=scfg,
                    n_workers=w,
                    time_limit_seconds=STRONG_SCALING_TIME_LIMIT,
                    mip_gap=0.0,  # force exact STRONG_SCALING_ITERS for pure strong-scaling parity
                    max_iterations=STRONG_SCALING_ITERS,
                    recovery_interval=rec_int,
                    recovery_mode="scalable",
                    root=str(ROOT),
                )
                r = run_benchmark_cell_isolated(spec)
                check(
                    r["iterations"] == STRONG_SCALING_ITERS and not r["hit_time_limit"],
                    f"Strong scaling truncated on {ml} N={n} W={w}",
                )
                ss_res[w] = r

            t1_wall = ss_res[1]["total_wall_seconds"]
            t1_steady = t1_wall - ss_res[1]["process_startup_seconds"]
            for w in STRONG_SCALING_WORKERS:
                r = ss_res[w]
                tw_wall = r["total_wall_seconds"]
                tw_steady = max(1e-9, tw_wall - r["process_startup_seconds"])
                sp_wall = t1_wall / tw_wall
                sp_steady = t1_steady / tw_steady
                eff_wall = 100.0 * sp_wall / w
                eff_steady = 100.0 * sp_steady / w
                timing_rows.append(
                    _timing_row(
                        r,
                        experiment_group="strong_scaling",
                        speedup_vs_w1=sp_wall,
                        steady_speedup_vs_w1=sp_steady,
                        efficiency_pct=eff_wall,
                        steady_efficiency_pct=eff_steady,
                    )
                )
                print(
                    f"      [Strong {ml} N={n:3d} W={w}] wall={tw_wall:6.2f}s "
                    f"(S={sp_wall:.2f}x, E={eff_wall:5.1f}%) | "
                    f"steady={tw_steady:6.2f}s (S={sp_steady:.2f}x, E={eff_steady:5.1f}%) "
                    f"start={r['process_startup_seconds']:.2f}s slv={r['subproblem_solve_seconds']:.2f}s "
                    f"ipc={r['ipc_sync_seconds']:.2f}s rec={r['recovery_seconds']:.2f}s",
                    flush=True,
                )

    df_timing = pd.DataFrame(timing_rows)

    # Assemble dedicated memory_profile.csv (36 main scaling rows)
    mem_rows: list[dict[str, Any]] = []
    for df_m in (df_b4, df_b5):
        for r in df_m.to_dict(orient="records"):
            mem_rows.append(
                dict(
                    instance_id=r["instance_id"],
                    model_label=r["model_label"],
                    gamma=float(r["gamma"]),
                    n_skus=int(r["n_skus"]),
                    method=r["method"],
                    n_workers_or_threads=int(r["n_workers_or_threads"]),
                    hit_time_limit=bool(r["hit_time_limit"]),
                    num_bin_vars=int(r["active_binary_vars"]),
                    baseline_rss_mb=float(r["baseline_rss_mb"]),
                    peak_total_rss_mb=float(r["peak_total_rss_mb"]),
                    peak_master_rss_mb=float(r["peak_master_rss_mb"]),
                    peak_children_rss_mb=float(r["peak_children_rss_mb"]),
                    delta_rss_mb=float(r["delta_rss_mb"]),
                    rss_per_sku_kb=1024.0 * float(r["peak_total_rss_mb"]) / max(1, int(r["n_skus"])),
                    delta_rss_per_sku_kb=1024.0 * float(r["delta_rss_mb"]) / max(1, int(r["n_skus"])),
                )
            )
    df_mem = pd.DataFrame(mem_rows)

    save(df_b4, OUT / "scaling_benchmark_b4.csv")
    save(df_b5, OUT / "scaling_benchmark_b5.csv")
    save(df_timing, OUT / "timing_breakdown.csv")
    save(df_mem, OUT / "memory_profile.csv")
    return df_b4, df_b5, df_timing, df_mem


def run_all() -> None:
    t0 = perf_counter()
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    print("[1/2] Running Task 2: Serial vs Parallel Numerical Equivalence (Period 200, 12 SKUs)...", flush=True)
    df_eq = run_task2_equivalence()
    print(
        f"      Task 2 complete: {len(df_eq)} checks, all_pass={bool(df_eq.status.eq('PASS').all())}, "
        f"max_abs_err={df_eq.max_overall_abs_error.max():.2e}",
        flush=True,
    )

    print("\n[2/2] Running Tasks 3 & 4: Synthetic 12-1,000 SKU Scaling & Strong-Scaling Benchmarks...", flush=True)
    df_b4, df_b5, df_timing, df_mem = run_task4_benchmarks()
    print(
        f"\nPhase 7 study complete in {(perf_counter() - t0) / 60.0:.2f} min! "
        f"(B4={len(df_b4)}, B5={len(df_b5)}, timing={len(df_timing)}, memory={len(df_mem)})",
        flush=True,
    )


if __name__ == "__main__":
    run_all()
