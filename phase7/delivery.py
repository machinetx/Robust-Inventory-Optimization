"""Reconcile Phase 7 artifacts independently and write versioned handoff for Phase 8."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

from phase2.delivery import verify_delivery as verify_phase2
from phase3a.delivery import verify_package as verify_phase3a
from phase3b.delivery import verify_package as verify_phase3b
from phase3c.delivery import verify_package as verify_phase3c
from phase4.delivery import verify_package as verify_phase4
from phase5.delivery import verify_package as verify_phase5
from phase6.delivery import verify_package as verify_phase6
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import check
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase8_input_manifest.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def reconcile() -> None:
    eq = read("serial_vs_parallel_equivalence")
    b4 = read("scaling_benchmark_b4")
    b5 = read("scaling_benchmark_b5")
    timing = read("timing_breakdown")
    mem = read("memory_profile")
    units = read("unit_results")

    # Task 2: Exact serial vs parallel equivalence (B4 & B5 x W=2,4 = 4 rows, max error <= 1e-10)
    check(len(eq) == 4 and eq.status.eq("PASS").all(), "4 serial vs parallel equivalence checks PASS")
    check(eq.max_overall_abs_error.max() <= 1e-10, "serial vs parallel max error <= 1e-10")
    check(eq.iterations_match.all() and eq.first_period_orders_exact.all(), "exact iter & order match")
    check(eq.reused_subproblem_models.all(), "persistent subproblem model reuse")

    # Task 4: Main scaling benchmarks (6 scales x 3 methods = 18 rows each for B4 & B5)
    expected_scales = {12, 50, 100, 250, 500, 1000}
    for label, df in (("B4", b4), ("B5", b5)):
        check(len(df) == 18, f"{label} expected 18 rows")
        check(set(df.n_skus) == expected_scales, f"{label} scale grid mismatch")
        check(df.weak_duality_ok.all(), f"{label} weak duality violation detected")
        check(df.primal_feasible.all(), f"{label} primal infeasibility detected")
        check(df.max_budget_violation.max() <= 1e-7, f"{label} budget violation")
        check(df.max_cap_end_violation.max() <= 1e-7, f"{label} closing capacity violation")
        check(df.max_cap_peak_violation.max() <= 1e-7, f"{label} peak capacity violation")
        lr_rows = df[df.method != "Monolithic_Gurobi"]
        check(lr_rows.reused_subproblem_models.all(), f"{label} LR model reuse failed")
        check(
            df.provenance.str.contains("synthetic_scalability_benchmark").all(),
            f"{label} provenance must explicitly declare synthetic benchmark",
        )

    # Timing breakdown (36 main scaling + 12 strong scaling = 48 rows) & Memory profile (36 rows)
    check(len(timing) == 48, "48 timing breakdown rows (36 main + 12 strong scaling)")
    check((timing.experiment_group == "main_scaling").sum() == 36, "36 main scaling timing rows")
    check((timing.experiment_group == "strong_scaling").sum() == 12, "12 strong scaling timing rows")
    pct_sums = (
        timing.startup_pct
        + timing.build_pct
        + timing.coeff_pct
        + timing.solve_pct
        + timing.ipc_pct
        + timing.recovery_pct
        + timing.coord_pct
    )
    check((pct_sums - 100.0).abs().max() <= 1e-4, "additive timing breakdown sums to 100%")
    check(len(mem) == 36 and (mem.peak_total_rss_mb > 0.0).all(), "36 valid memory profile rows")

    # Unit tests: Phase 1 (19+1 BLOCKED) + 2(17) + 3A(14) + 3B(15) + 3C(15) + 4(10) + 5(8) + 6(8) + 7(8) = 114 PASS + 1 BLOCKED
    check(
        units.status.eq("PASS").sum() == 114
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 115,
        "unit test counts (114 PASS + 1 BLOCKED)",
    )

    # Task 5: 3 static research figures (PNG + SVG + CSVs)
    for stem in (
        "01_scalability_wall_time",
        "02_solution_quality_and_memory",
        "03_timing_breakdown_and_speedup",
    ):
        for ext in ("png", "svg"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing figure {stem}.{ext}")
    for csv_name in (
        "01_scalability_wall_time.csv",
        "02_solution_quality_summary.csv",
        "02_memory_scaling_summary.csv",
        "03_parallel_timing_breakdown.csv",
        "03_strong_scaling_speedup.csv",
    ):
        check((OUT / "figures" / csv_name).stat().st_size > 50, f"missing figure csv {csv_name}")

    for doc in ("phase7_report.md", "scalability_protocol.md", "test_results.md"):
        check((OUT / doc).stat().st_size > 200, f"missing doc {doc}")

    print("Phase 7 independent reconciliation PASS")


def files() -> list[Path]:
    paths = [ROOT / "tests/test_phase7.py"]
    for parent in (ROOT / "src/parallel_decomposition", OUT):
        paths.extend(
            p
            for p in parent.rglob("*")
            if p.is_file() and p != MANIFEST and "__pycache__" not in p.parts
        )
    return sorted(paths)


def verify_package() -> None:
    verify_phase2()
    verify_phase3a()
    verify_phase3b()
    verify_phase3c()
    verify_phase4()
    verify_phase5()
    verify_phase6()
    check(not verify(ROOT, MANIFEST), "Phase 7 artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 7 file set mismatch",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"handoff hash mismatch: {path}")
    print(f"{len(files())} Phase 7 artifacts and {len(meta['input_sha256'])} handoff inputs PASS")


def deliver() -> None:
    integrity()
    reconcile()
    upstream = "phase6/phase7_input_manifest.json"
    meta = read_json(ROOT / upstream)

    added_paths = [
        upstream,
        "phase6/artifact_manifest.csv",
        *(
            p.relative_to(ROOT).as_posix()
            for p in sorted((ROOT / "src/parallel_decomposition").glob("*.py"))
        ),
        "phase7/phase7_report.md",
        "phase7/scalability_protocol.md",
        "phase7/serial_vs_parallel_equivalence.csv",
        "phase7/scaling_benchmark_b4.csv",
        "phase7/scaling_benchmark_b5.csv",
        "phase7/timing_breakdown.csv",
        "phase7/memory_profile.csv",
        "phase7/test_results.md",
    ]

    eq = read("serial_vs_parallel_equivalence")
    b5 = read("scaling_benchmark_b5")
    timing = read("timing_breakdown")
    ss500 = timing[
        (timing.experiment_group == "strong_scaling")
        & (timing.n_skus == 500)
        & (timing.n_workers_or_threads == 4)
    ].set_index("model_label")
    b5_500 = b5[b5.n_skus == 500].set_index("method")

    payload = dict(
        project=meta["project"],
        version="7.1.0",
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        milp_apis=meta["milp_apis"],
        robust_analysis_apis=meta["robust_analysis_apis"],
        decomposition_apis=meta["decomposition_apis"],
        parallel_decomposition_apis=dict(
            config="src.parallel_decomposition.ParallelLagrangianConfig",
            worker_pool="src.parallel_decomposition.PersistentWorkerPool",
            parallel_solver="src.parallel_decomposition.solve_lagrangian_parallel",
            scalable_recovery="src.parallel_decomposition.recover_feasible_solution_scalable",
            scale_generator="src.parallel_decomposition.generate_scaled_instance",
            tightness_verifier="src.parallel_decomposition.verify_instance_tightness",
            equivalence_verifier="src.parallel_decomposition.verify_serial_vs_parallel_equivalence",
            rss_monitor="src.parallel_decomposition.RSSMemoryMonitor",
        ),
        phase7_scalability_summary=dict(
            provenance="synthetic_scalability_benchmark_calibrated_from_CA1_training_freeze",
            scale_grid=[12, 50, 100, 250, 500, 1000],
            equal_thread_budget=4,
            time_limit_seconds=60.0,
            mip_gap=0.01,
            serial_vs_parallel_max_abs_error=float(eq.max_overall_abs_error.max()),
            b5_speed_crossover_sku_range=[12, 50],
            b5_n500_parallel_dual_lb_usd=float(b5_500.loc["Lagrangian_Parallel", "dual_lb"]),
            b5_n500_monolithic_dual_lb_usd=float(b5_500.loc["Monolithic_Gurobi", "dual_lb"]),
            b5_n500_parallel_gap_pct=float(b5_500.loc["Lagrangian_Parallel", "method_gap_pct"]),
            b5_n500_monolithic_gap_pct=float(b5_500.loc["Monolithic_Gurobi", "method_gap_pct"]),
            strong_scaling_w4_n500_b4_speedup=float(ss500.loc["B4", "speedup_vs_w1"]),
            strong_scaling_w4_n500_b5_speedup=float(ss500.loc["B5", "speedup_vs_w1"]),
            ipc_share_pct_range=[
                float(
                    timing[
                        (timing.experiment_group == "main_scaling")
                        & (timing.method == "Lagrangian_Parallel")
                    ].ipc_pct.min()
                ),
                float(
                    timing[
                        (timing.experiment_group == "main_scaling")
                        & (timing.method == "Lagrangian_Parallel")
                    ].ipc_pct.max()
                ),
            ],
        ),
        phase8_economic_study_notes=dict(
            research_question="RQ3_Economic_Value_Resource_Pricing_MOQ_LeadTime_Premium_CostService",
            validation_periods=[200, 225],
            compare_lagrangian_shadow_prices_vs_finite_difference=True,
            forbid_testing_access=True,
        ),
        stages_done=meta["stages_done"] + ["large_scale_parallel_phase7"],
        not_executed=[
            "economic_pricing_phase8",
            "testing",
            "final_policy_ranking",
            "parameter_selection",
        ],
        phase1_blocked=["test_legacy"],
        input_sha256=meta["input_sha256"] | {p: digest(ROOT / p) for p in added_paths},
    )
    write_json(HANDOFF, payload)
    save(
        pd.DataFrame(
            [
                dict(
                    path=p.relative_to(ROOT).as_posix(),
                    bytes=p.stat().st_size,
                    sha256=digest(p),
                )
                for p in files()
            ]
        ),
        MANIFEST,
    )
    verify_package()


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify_package()
    else:
        deliver()
