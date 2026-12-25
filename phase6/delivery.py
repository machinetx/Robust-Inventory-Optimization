"""Reconcile Phase 6 artifacts independently and write versioned handoff for Phase 7."""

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
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import MONEY_EPS, check
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase7_input_manifest.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def reconcile() -> None:
    sep = read("separability_verification")
    dual = read("duality_and_convergence")
    bench = read("period200_decomposition_benchmark")
    roll = read("rolling_8w_comparison")
    units = read("unit_results")

    # Task 1: Zero-multiplier separability & WW degeneration
    check(len(sep) == 26 and sep.status.eq("PASS").all(), "26 separability/WW checks PASS")
    check(sep.abs_diff.max() <= 1e-8, "separability abs_diff <= 1e-8")
    check(sep.model_reuse_max_diff.max() <= 1e-8, "model reuse diff <= 1e-8")

    # Task 2: Weak duality & shadow price economic consistency
    check(len(dual) == 12 and dual.status.eq("PASS").all(), "12 duality & convergence instances PASS")
    check(dual.weak_duality_ok.all() and dual.primal_feasible.all(), "weak duality & feasibility")
    check(dual.shadow_price_consistent.all() and dual.reused_models.all(), "shadow prices & model reuse")
    check(dual.max_dual_over_zstar.max() <= 1e-6, "zero weak duality violation vs Z*")

    # Task 3: Period 200 single-step benchmark (6 scenarios x 3 methods = 18 rows)
    check(len(bench) == 18, "18 Period 200 benchmark rows")
    check(bench.weak_duality_ok.all(), "Period 200 weak duality")

    # Task 4: 8-week rolling integration (5 configs x 2 solvers = 10 rows)
    check(len(roll) == 10 and roll.status.eq("PASS").all(), "10 8-week rolling rows PASS")
    check(roll.max_balance_error.max() == 0.0, "rolling zero balance error")
    check(roll.max_budget_violation.max() == 0.0, "rolling zero budget violation")
    check(roll.max_capacity_violation.max() == 0.0, "rolling zero capacity violation")
    check(roll.max_accounting_error.max() <= MONEY_EPS, "rolling accounting error <= MONEY_EPS")
    check(roll.exogenous_parity_ok.all(), "rolling exogenous parity")

    # Unit tests: Phase 1 (19+1 BLOCKED) + 2 (17) + 3A (14) + 3B (15) + 3C (15) + 4 (10) + 5 (8) + 6 (8) = 106 PASS + 1 BLOCKED
    check(
        units.status.eq("PASS").sum() == 106
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 107,
        "unit test counts (106 PASS + 1 BLOCKED)",
    )

    # Task 6: 3 static figures (PNG + SVG + CSVs)
    for stem in (
        "01_subgradient_convergence",
        "02_shadow_price_trajectories",
        "03_monolithic_vs_lagrangian_benchmark",
    ):
        for ext in ("png", "svg"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing figure {stem}.{ext}")
    for csv_name in (
        "01_convergence_traces.csv",
        "02_shadow_price_trajectories.csv",
        "02_shadow_price_regime_comparison.csv",
        "03_period200_benchmark_chart.csv",
        "03_rolling_8w_chart.csv",
    ):
        check((OUT / "figures" / csv_name).stat().st_size > 50, f"missing figure csv {csv_name}")

    for doc in ("phase6_report.md", "lagrangian_formulation.md", "test_results.md"):
        check((OUT / doc).stat().st_size > 200, f"missing doc {doc}")

    print("Phase 6 independent reconciliation PASS")


def files() -> list[Path]:
    paths = [ROOT / "tests/test_phase6.py"]
    for parent in (ROOT / "src/decomposition", OUT):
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
    check(not verify(ROOT, MANIFEST), "Phase 6 artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 6 file set mismatch",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"handoff hash mismatch: {path}")
    print(f"{len(files())} Phase 6 artifacts and {len(meta['input_sha256'])} handoff inputs PASS")


def deliver() -> None:
    integrity()
    reconcile()
    upstream = "phase5/phase6_input_manifest.json"
    meta = read_json(ROOT / upstream)

    added_paths = [
        upstream,
        "phase5/artifact_manifest.csv",
        *(
            p.relative_to(ROOT).as_posix()
            for p in sorted((ROOT / "src/decomposition").glob("*.py"))
        ),
        "phase6/phase6_report.md",
        "phase6/lagrangian_formulation.md",
        "phase6/separability_verification.csv",
        "phase6/duality_and_convergence.csv",
        "phase6/period200_decomposition_benchmark.csv",
        "phase6/rolling_8w_comparison.csv",
        "phase6/test_results.md",
    ]

    bench = read("period200_decomposition_benchmark")
    lr_ls = bench[(bench.method == "Lagrangian_Serial") & (bench.fulfillment_mode == "lost_sales")]

    payload = dict(
        project=meta["project"],
        version="6.1.0",
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        milp_apis=meta["milp_apis"],
        robust_analysis_apis=meta["robust_analysis_apis"],
        decomposition_apis=dict(
            config="src.decomposition.LagrangianConfig",
            multipliers="src.decomposition.Multipliers",
            sku_subproblem="src.decomposition.SKUSubproblemSolver",
            serial_pool="src.decomposition.SKUSubproblemPool",
            subgradient="src.decomposition.compute_subgradient",
            polyak_update="src.decomposition.polyak_multiplier_update",
            primal_recovery="src.decomposition.recover_feasible_solution",
            solver="src.decomposition.solve_lagrangian_decomposition",
            rolling_policy="src.decomposition.make_lagrangian_policy",
        ),
        phase6_serial_baseline=dict(
            optimization_direction="minimize_operating_loss",
            dual_bound_sense="lower_bound_maximized_over_nonnegative_lambda",
            coupling_constraints=[
                "weekly_variable_purchasing_budget",
                "closing_warehouse_capacity",
                "arrival_peak_warehouse_capacity",
            ],
            subproblem_model_reuse="build_once_update_linear_obj_only",
            primal_recovery_mode="pure_heuristic_zero_monolithic_milp",
            period200_lost_sales_lr_gap_pct_range=[
                float(lr_ls.method_gap_pct.min()),
                float(lr_ls.method_gap_pct.max()),
            ],
            period200_lost_sales_true_gap_pct_range=[
                float(lr_ls.true_gap_vs_best_mono_pct.min()),
                float(lr_ls.true_gap_vs_best_mono_pct.max()),
            ],
            subproblem_solve_time_share_pct=80.0,
        ),
        phase7_parallel_interface_notes=dict(
            persistent_worker_pattern="one_gurobi_env_and_sharded_SKUSubproblemSolver_per_worker",
            ipc_payload_per_iteration="3*H_floats_multipliers_out_and_scalar_bounds_plus_q_H_back",
            forbid_pickling_gurobi_models=True,
            target_scale_grid=[12, 50, 100, 250, 500, 1000],
        ),
        stages_done=meta["stages_done"] + ["lagrangian_decomposition"],
        not_executed=[
            "large_scale_parallel_phase7",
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
