"""Reconcile Phase 4 artifacts independently and write versioned handoff for Phase 5."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

from src.dp import ORACLE_ABS_TOL, ORACLE_REL_TOL, compare_objectives
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import BACK, LOST, MONEY_EPS, check
from phase2.delivery import verify_delivery as verify_phase2
from phase3a.delivery import verify_package as verify_phase3a
from phase3b.delivery import verify_package as verify_phase3b
from phase3c.delivery import verify_package as verify_phase3c
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase5_input_manifest.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def reconcile() -> None:
    ww = read("ww_oracle_validation")
    rob = read("robust_math_validation")
    par = read("information_parity")
    p200 = read("period200_milp_comparison")
    roll = read("rolling_integration")
    steps = read("rolling_weekly_diagnostics")
    units = read("unit_results")

    # Task 2: WW Oracle degeneration (12 synthetic + 12 M5 CA_1 SKUs)
    check(ww.status.eq("PASS").all() and len(ww) >= 22, "WW oracle validation >= 22 PASS")
    check(
        (ww.case_group == "m5_12sku_period200_223").sum() == 12,
        "all 12 M5 CA_1 SKUs verified against WW oracle",
    )
    for r in ww.itertuples():
        ok, _, _, _ = compare_objectives(r.j_dp, r.j_milp, abs_tol=ORACLE_ABS_TOL, rel_tol=ORACLE_REL_TOL)
        check(ok and r.milp_status == "OPTIMAL" and r.primal_feasible, f"WW mismatch on {r.case_id}")

    # Task 3: B5 robust math validation (Gamma=0, vertex enumeration duality, monotonicity)
    check(rob.status.eq("PASS").all() and len(rob) >= 25, "robust math validation PASS")
    check(rob.monotone_ok.all() and rob.b4_equiv_ok.all(), "monotonicity and Gamma=0 equiv")
    check(rob.dual_vs_vertex_abs_diff.max() <= 1e-8, "strong duality vs vertex enum")

    # Task 4: Information parity / zero future leakage
    check(par.status.eq("PASS").all() and len(par) >= 20, "information parity PASS")
    check(par.exogenous_hash_match.all(), "exogenous hash parity")
    check(par.max_order_qty_diff.max() == 0.0 and par.objective_diff.max() == 0.0, "zero future leakage")

    # Task 5: Period 200 & 8-week rolling integration
    milp200 = p200[p200.source == "phase4_milp"]
    check(len(milp200) >= 4, "Period 200 MILP rows")
    check((milp200.procurement_spending <= milp200.purchasing_budget + 1e-8).all(), "P200 budget")
    check(milp200.solver_status.eq("OPTIMAL").all(), "P200 all OPTIMAL")

    check(roll.status.eq("PASS").all() and len(roll) == 11, "11 rolling trajectories PASS")
    check(len(steps) == 88, "88 rolling weekly diagnostics")
    check((roll.fulfillment_mode == LOST).sum() == 7, "7 Lost-Sales rolling trajectories")
    check((roll.fulfillment_mode == BACK).sum() == 4, "4 Backorder rolling trajectories")
    check(roll.max_balance_error.max() == 0.0, "rolling zero balance error")
    check(roll.max_budget_violation.max() == 0.0, "rolling zero budget violation")
    check(roll.max_capacity_violation.max() == 0.0, "rolling zero capacity violation")
    check(roll.max_accounting_error.max() <= MONEY_EPS, "rolling accounting tolerance")
    check(roll.all_optimal.all(), "all 88 rolling MILP steps OPTIMAL")

    # Unit tests: Phase 1 (19+1 BLOCKED) + 2 (17) + 3A (14) + 3B (15) + 3C (15) + 4 (10) = 90 PASS + 1 BLOCKED
    check(
        units.status.eq("PASS").sum() == 90
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 91,
        "unit test counts (90 PASS + 1 BLOCKED)",
    )

    # Task 6: 3 static figures (PNG + SVG + CSVs)
    for stem in (
        "01_rolling_profit_fixed_fill_comparison",
        "02_gamma_sensitivity_tradeoff",
        "03_milp_runtime_and_scale",
    ):
        for ext in ("png", "svg", "csv"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing figure {stem}.{ext}")
    check((OUT / "figures" / "03_model_scale_summary.csv").stat().st_size > 50, "missing scale csv")

    for doc in ("phase4_report.md", "milp_formulation.md", "robust_milp_formulation.md", "test_results.md"):
        check((OUT / doc).stat().st_size > 200, f"missing doc {doc}")

    print("Phase 4 independent reconciliation PASS")


def files() -> list[Path]:
    paths = [ROOT / "tests/test_phase4.py"]
    for parent in (ROOT / "src/optimization", OUT):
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
    check(not verify(ROOT, MANIFEST), "Phase 4 artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 4 file set mismatch",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"handoff hash mismatch: {path}")
    print(f"{len(files())} Phase 4 artifacts and {len(meta['input_sha256'])} handoff inputs PASS")


def deliver() -> None:
    integrity()
    reconcile()
    upstream = "phase3c/phase4_input_manifest.json"
    meta = read_json(ROOT / upstream)

    added_paths = [
        upstream,
        "phase3c/artifact_manifest.csv",
        *(p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "src/optimization").glob("*.py"))),
        "phase4/milp_formulation.md",
        "phase4/robust_milp_formulation.md",
        "phase4/phase4_report.md",
        "phase4/ww_oracle_validation.csv",
        "phase4/robust_math_validation.csv",
        "phase4/information_parity.csv",
        "phase4/period200_milp_comparison.csv",
        "phase4/rolling_integration.csv",
        "phase4/rolling_weekly_diagnostics.csv",
        "phase4/test_results.md",
    ]
    payload = dict(
        project=meta["project"],
        version="4.1.0",
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        milp_apis=dict(
            config="src.optimization.OptimizationConfig",
            solver_config="src.optimization.SolverConfig",
            forecast_builder="src.optimization.build_milp_input_from_context",
            b4_solver="src.optimization.solve_deterministic_milp",
            b5_solver="src.optimization.solve_robust_milp",
            rolling_policy="src.optimization.make_milp_policy",
            ww_degeneration_bridge="src.optimization.solve_simplified_lot_sizing_milp",
        ),
        b4_b5_modeling_baseline=dict(
            rolling_horizon_weeks=8,
            uncertainty_set_dimension="per_sku_temporal_budget",
            gamma_range=[0.0, 8.0],
            controllable_saturation_gamma=7.0,
            deviation_half_width_rule="1.0 * historical_std_ddof1_24w",
            solver_defaults=dict(mip_gap=0.01, time_limit_seconds=20.0, threads=4, seed=42),
            sku_separable_for_lagrangian=True,
        ),
        validation_periods_executed=[200, 207],
        stages_done=meta["stages_done"] + ["deterministic_milp_b4", "robust_milp_b5"],
        not_executed=[
            "oracle_b6",
            "conservatism_gap_study_phase5",
            "lagrangian_decomposition",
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
