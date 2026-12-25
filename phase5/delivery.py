"""Reconcile Phase 5 artifacts independently and write versioned handoff for Phase 6."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

from phase2.delivery import verify_delivery as verify_phase2
from phase3a.delivery import verify_package as verify_phase3a
from phase3b.delivery import verify_package as verify_phase3b
from phase3c.delivery import verify_package as verify_phase3c
from phase4.delivery import verify_package as verify_phase4
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import BACK, LOST, MONEY_EPS, check
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase6_input_manifest.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def reconcile() -> None:
    cg = read("conservatism_gap")
    val = read("validation_26w_summary")
    vd = read("value_decomposition")
    crowd = read("crowding_out_diagnostics")
    defer = read("capacity_deferral_diagnostics")
    units = read("unit_results")

    # Task 2: Conservatism Gap zero violations across all instances
    check(len(cg) >= 100 and cg.inequality_holds.all(), "conservatism gap inequality PASS")
    check(
        (cg.independent_worst_total_cost + 1e-6 >= cg.joint_worst_total_cost).all()
        and (cg.joint_worst_total_cost + 1e-6 >= cg.nominal_total_cost).all(),
        "three-way conservatism inequality",
    )

    # Task 1 & 3: 52 full 26-week Validation trajectories (33 Lost Sales + 19 Backorder)
    check(len(val) == 52 and val.status.eq("PASS").all(), "52 26-week validation trajectories PASS")
    check((val.periods == 26).all(), "all trajectories cover full 26 weeks (200-225)")
    check((val.fulfillment_mode == LOST).sum() == 33, "33 Lost Sales trajectories")
    check((val.fulfillment_mode == BACK).sum() == 19, "19 Backorder trajectories")
    check(val.max_balance_error.max() == 0.0, "zero balance error")
    check(val.max_budget_violation.max() == 0.0, "zero budget violation")
    check(val.max_capacity_violation.max() == 0.0, "zero capacity violation")
    check(val.max_accounting_error.max() <= MONEY_EPS, "accounting tolerance")
    check(val.all_optimal.all(), "all MILP and B6 steps OPTIMAL")

    # Verify B6 dominance over all online policies in both modes
    for mode in (LOST, BACK):
        sub = val[val.fulfillment_mode == mode]
        b6_p = float(sub[sub.policy_id == "B6"].terminal_adjusted_economic_profit.iloc[0])
        online_max = float(sub[sub.is_online_implementable].terminal_adjusted_economic_profit.max())
        check(b6_p >= online_max, f"B6 upper bound dominance in {mode}")

    # Value decomposition & diagnostics
    check(len(vd) >= 18, "value decomposition rows")
    check(len(crowd) == 120, "120 SKU-policy crowding-out rows")
    check(len(defer) == 338, "338 weekly capacity deferral rows")

    # Unit tests: Phase 1 (19+1 BLOCKED) + 2 (17) + 3A (14) + 3B (15) + 3C (15) + 4 (10) + 5 (8) = 98 PASS + 1 BLOCKED
    check(
        units.status.eq("PASS").sum() == 98
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 99,
        "unit test counts (98 PASS + 1 BLOCKED)",
    )

    # Task 6: 4 static figures (PNG + SVG + CSV)
    for stem in (
        "01_validation_26w_panorama",
        "02_gamma_kappa_sensitivity",
        "03_conservatism_gap_decomposition",
        "04_crowding_out_and_deferral",
    ):
        for ext in ("png", "svg"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing figure {stem}.{ext}")
    for csv_name in (
        "01_validation_26w_panorama.csv",
        "02_gamma_kappa_sensitivity.csv",
        "03_conservatism_gap_decomposition.csv",
        "04_crowding_out_by_cv_tier.csv",
    ):
        check((OUT / "figures" / csv_name).stat().st_size > 50, f"missing figure csv {csv_name}")

    for doc in (
        "phase5_report.md",
        "conservatism_gap_analysis.md",
        "b6_oracle_specification.md",
        "test_results.md",
    ):
        check((OUT / doc).stat().st_size > 200, f"missing doc {doc}")

    print("Phase 5 independent reconciliation PASS")


def files() -> list[Path]:
    paths = [ROOT / "tests/test_phase5.py"]
    for parent in (ROOT / "src/robust_analysis", OUT):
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
    check(not verify(ROOT, MANIFEST), "Phase 5 artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 5 file set mismatch",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"handoff hash mismatch: {path}")
    print(f"{len(files())} Phase 5 artifacts and {len(meta['input_sha256'])} handoff inputs PASS")


def deliver() -> None:
    integrity()
    reconcile()
    upstream = "phase4/phase5_input_manifest.json"
    meta = read_json(ROOT / upstream)

    added_paths = [
        upstream,
        "phase4/artifact_manifest.csv",
        *(
            p.relative_to(ROOT).as_posix()
            for p in sorted((ROOT / "src/robust_analysis").glob("*.py"))
        ),
        "phase5/phase5_report.md",
        "phase5/conservatism_gap_analysis.md",
        "phase5/b6_oracle_specification.md",
        "phase5/conservatism_gap.csv",
        "phase5/validation_26w_summary.csv",
        "phase5/value_decomposition.csv",
        "phase5/crowding_out_diagnostics.csv",
        "phase5/capacity_deferral_diagnostics.csv",
        "phase5/test_results.md",
    ]

    val = read("validation_26w_summary")
    ls = val[val.fulfillment_mode == LOST]
    bo = val[val.fulfillment_mode == BACK]
    ls_b5_best = ls[ls.policy_id == "B5"].sort_values("terminal_adjusted_economic_profit", ascending=False).iloc[0]
    bo_b5_best = bo[bo.policy_id == "B5"].sort_values("terminal_adjusted_economic_profit", ascending=False).iloc[0]

    payload = dict(
        project=meta["project"],
        version="5.1.0",
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        milp_apis=meta["milp_apis"],
        robust_analysis_apis=dict(
            oracle_builder="src.robust_analysis.build_oracle_context",
            b6_solver="src.robust_analysis.solve_b6_perfect_information",
            conservatism_per_sku="src.robust_analysis.evaluate_conservatism_gap_per_sku",
            conservatism_cross_sku="src.robust_analysis.evaluate_conservatism_gap_cross_sku",
        ),
        phase5_validation_benchmarks=dict(
            validation_periods=[200, 225],
            b5_gamma_grid=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0],
            b5_kappa_grid=[0.5, 1.0, 1.5],
            lost_sales=dict(
                b6_upper_bound_profit=float(ls[ls.policy_id == "B6"].terminal_adjusted_economic_profit.iloc[0]),
                b4_profit=float(ls[ls.policy_id == "B4"].terminal_adjusted_economic_profit.iloc[0]),
                best_b5_label=str(ls_b5_best.policy_label),
                best_b5_profit=float(ls_b5_best.terminal_adjusted_economic_profit),
                best_b5_k1_label="B5_G1.0_K1.0",
                best_b5_k1_profit=float(ls[ls.policy_label == "B5_G1.0_K1.0"].terminal_adjusted_economic_profit.iloc[0]),
            ),
            backorder=dict(
                b6_upper_bound_profit=float(bo[bo.policy_id == "B6"].terminal_adjusted_economic_profit.iloc[0]),
                b4_profit=float(bo[bo.policy_id == "B4"].terminal_adjusted_economic_profit.iloc[0]),
                best_b5_label=str(bo_b5_best.policy_label),
                best_b5_profit=float(bo_b5_best.terminal_adjusted_economic_profit),
            ),
        ),
        lagrangian_decomposition_readiness=dict(
            sku_separable_structure=True,
            coupling_constraints=[
                "shared_weekly_purchasing_budget",
                "shared_closing_warehouse_capacity",
                "shared_arrival_peak_warehouse_capacity",
            ],
            recommended_benchmark_configs=[
                dict(policy_id="B4", gamma=0.0, kappa=1.0),
                dict(policy_id="B5", gamma=1.0, kappa=1.0),
                dict(policy_id="B5", gamma=1.5, kappa=0.5),
            ],
            monolithic_reference_solver="gurobi_13_mipgap_1pct_threads4",
        ),
        stages_done=meta["stages_done"] + [
            "oracle_b6",
            "conservatism_gap_study_phase5",
            "full_26w_validation_rq1",
        ],
        not_executed=[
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
