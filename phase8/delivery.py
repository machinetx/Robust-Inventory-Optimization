"""Reconcile Phase 8 artifacts independently and write versioned handoff for Phase 9."""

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
from phase7.delivery import verify_package as verify_phase7
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import MONEY_EPS, check
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase9_input_manifest.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def reconcile() -> None:
    res = read("resource_pricing_sweep")
    sh = read("shadow_vs_finite_diff")
    sku = read("tight_budget_sku_priority")
    moq = read("moq_sensitivity")
    lt = read("lead_time_sensitivity")
    prem = read("supplier_premium_breakeven")
    front = read("cost_service_frontier")
    units = read("unit_results")

    # Task 1: Resource pricing sweep (12 B4 + 12 B5 = 24 rows), Shadow vs FD (18 rows), SKU priority (24 rows)
    check(len(res) == 24 and res.all_optimal.all(), "24 resource pricing sweep rows all OPTIMAL")
    check(len(sh) == 18 and sh.single_step_monotone_ok.all(), "18 shadow vs FD single-step monotone PASS")
    check(len(sku) == 24 and set(sku.cv_tier) == {"Low_CV", "Mid_CV", "High_CV"}, "24 SKU priority rows")

    # Task 2: MOQ (10 rows), Lead Time (8 rows), Breakeven Premium (10 rows)
    check(len(moq) == 10 and moq.all_optimal.all(), "10 MOQ sensitivity rows all OPTIMAL")
    check(len(lt) == 8 and lt.all_optimal.all(), "8 lead-time sensitivity rows all OPTIMAL")
    check(set(lt.lead_time_weeks) == {0, 1, 2, 3}, "lead times cover {0, 1, 2, 3}")
    check(len(prem) == 10, "10 supplier breakeven premium rows")
    # Lead-time compression monotonicity check across L=3 -> 2 -> 1 -> 0 for both B4 & B5
    for plbl in ("B4", "B5_G1.0_K1.0"):
        sub = lt[lt.policy_label == plbl].sort_values("lead_time_weeks")
        profs = sub.terminal_adjusted_economic_profit.to_list()
        check(
            profs[0] >= profs[1] >= profs[2] >= profs[3],
            f"Lead-time profit monotonicity failed on {plbl}: {profs}",
        )

    # Task 3: Cost-Service frontier (8 B4 + 8 B5 x_extra + 5 B5 gamma + 7 Phase 5 refs = 28 rows)
    check(len(front) == 28 and front.all_optimal.all(), "28 cost-service frontier rows all OPTIMAL")
    check(front[front.policy_id == "B5"].fill_rate_pct.max() > front[front.policy_id == "B4"].fill_rate_pct.max(), "B5 extends max fill rate beyond B4")

    # Universal zero-violation Engine audit check across all rollout tables
    for tbl_name, df in (
        ("resource_pricing_sweep", res),
        ("moq_sensitivity", moq),
        ("lead_time_sensitivity", lt),
        ("cost_service_frontier", front),
    ):
        check(df.max_balance_error.max() == 0.0, f"{tbl_name} zero balance error")
        check(df.max_budget_violation.max() == 0.0, f"{tbl_name} zero budget violation")
        check(df.max_capacity_violation.max() == 0.0, f"{tbl_name} zero capacity violation")
        check(df.max_accounting_error.max() <= MONEY_EPS, f"{tbl_name} accounting tolerance")

    # Unit tests: Phase 1 (19+1 BLOCKED) + 2(17) + 3A(14) + 3B(15) + 3C(15) + 4(10) + 5(8) + 6(8) + 7(8) + 8(8) = 122 PASS + 1 BLOCKED
    check(
        units.status.eq("PASS").sum() == 122
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 123,
        "unit test counts (122 PASS + 1 BLOCKED)",
    )

    # Task 5: 4 static research figures (PNG + SVG + CSVs)
    for stem in (
        "01_resource_pricing_marginal_value",
        "02_supplier_negotiation_value",
        "03_cost_service_frontier",
        "04_tight_budget_sku_priority",
    ):
        for ext in ("png", "svg"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing figure {stem}.{ext}")
    for csv_name in (
        "01_resource_pricing_curves.csv",
        "01_shadow_vs_fd_comparison.csv",
        "02_moq_sensitivity_chart.csv",
        "02_lead_time_sensitivity_chart.csv",
        "02_supplier_breakeven_chart.csv",
        "03_cost_service_frontier_chart.csv",
        "04_tight_budget_sku_priority_chart.csv",
    ):
        check((OUT / "figures" / csv_name).stat().st_size > 50, f"missing figure csv {csv_name}")

    for doc in ("phase8_report.md", "economic_methodology.md", "test_results.md"):
        check((OUT / doc).stat().st_size > 200, f"missing doc {doc}")

    print("Phase 8 independent reconciliation PASS")


def files() -> list[Path]:
    paths = [ROOT / "tests/test_phase8.py"]
    for parent in (ROOT / "src/decision_analysis", OUT):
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
    verify_phase7()
    check(not verify(ROOT, MANIFEST), "Phase 8 artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 8 file set mismatch",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"handoff hash mismatch: {path}")
    print(f"{len(files())} Phase 8 artifacts and {len(meta['input_sha256'])} handoff inputs PASS")


def deliver() -> None:
    integrity()
    reconcile()
    upstream = "phase7/phase8_input_manifest.json"
    meta = read_json(ROOT / upstream)

    added_paths = [
        upstream,
        "phase7/artifact_manifest.csv",
        *(
            p.relative_to(ROOT).as_posix()
            for p in sorted((ROOT / "src/decision_analysis").glob("*.py"))
        ),
        "phase8/phase8_report.md",
        "phase8/economic_methodology.md",
        "phase8/resource_pricing_sweep.csv",
        "phase8/shadow_vs_finite_diff.csv",
        "phase8/tight_budget_sku_priority.csv",
        "phase8/moq_sensitivity.csv",
        "phase8/lead_time_sensitivity.csv",
        "phase8/supplier_premium_breakeven.csv",
        "phase8/cost_service_frontier.csv",
        "phase8/test_results.md",
    ]

    prem = read("supplier_premium_breakeven").set_index(["offer_id", "policy_label"])
    sh = read("shadow_vs_finite_diff").set_index(["regime", "policy_label", "perturbation"])

    payload = dict(
        project=meta["project"],
        version="8.1.0",
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        milp_apis=meta["milp_apis"],
        robust_analysis_apis=meta["robust_analysis_apis"],
        decomposition_apis=meta["decomposition_apis"],
        parallel_decomposition_apis=meta["parallel_decomposition_apis"],
        decision_analysis_apis=dict(
            scenarios="src.decision_analysis.scenarios",
            rollout_runner="src.decision_analysis.run_validated_26w_rollout",
            l0_runner="src.decision_analysis.run_instant_lead_time_zero_rollout",
            resource_pricing="src.decision_analysis.run_resource_pricing_sweep",
            shadow_vs_fd="src.decision_analysis.run_shadow_vs_finite_diff_audit",
            sku_priority="src.decision_analysis.build_tight_budget_sku_priority_table",
            moq_sweep="src.decision_analysis.run_moq_sensitivity_sweep",
            lead_time_sweep="src.decision_analysis.run_lead_time_sensitivity_sweep",
            breakeven_premium="src.decision_analysis.run_supplier_breakeven_premium_study",
            service_frontier="src.decision_analysis.run_cost_service_frontier_study",
        ),
        phase8_rq3_summary=dict(
            validation_periods=[200, 225],
            b5_tight_budget_shadow_vs_fd_rel_err_pct=float(
                sh.loc[("P200_TightBudget_0.8B_1.0C", "B5_G1.0_K1.0", "uniform_8w_budget"), "rel_diff_pct"]
            ),
            b5_tight_capacity_shadow_vs_fd_rel_err_pct=float(
                sh.loc[("P200_TightCapacity_1.0B_0.6C", "B5_G1.0_K1.0", "uniform_8w_capacity"), "rel_diff_pct"]
            ),
            b5_lt_2w_to_1w_profit_gain_usd=float(
                prem.loc[("LeadTime_2w_to_1w", "B5_G1.0_K1.0"), "profit_gain_zero_premium_usd"]
            ),
            b5_lt_2w_to_1w_exact_breakeven_pct=float(
                prem.loc[("LeadTime_2w_to_1w", "B5_G1.0_K1.0"), "bisection_breakeven_premium_pct"]
            ),
            b5_combined_agile_exact_breakeven_pct=float(
                prem.loc[("Combined_L2M50_to_L1M10", "B5_G1.0_K1.0"), "bisection_breakeven_premium_pct"]
            ),
            b4_max_fill_rate_pct=98.67769271707537,
            b5_sweet_spot_fill_rate_pct=99.52306873541573,
            b5_max_fill_rate_pct=99.79326155483686,
            cost_inflection_service_pct=99.52306873541573,
        ),
        phase9_testing_handoff_notes=dict(
            sealed_test_periods_to_unseal_in_phase9=[226, 277],
            locked_online_policies=[
                "B0+R1",
                "B1-Flexible+R1",
                "B2+R1",
                "B3+R1",
                "B4",
                "B5_G1.0_K1.0",
                "B5_G1.5_K0.5",
                "Lagrangian_B5_G1.0_K1.0",
            ],
            offline_upper_bound="B6_Oracle",
            no_parameter_tuning_on_testing=True,
        ),
        stages_done=meta["stages_done"] + ["economic_pricing_phase8"],
        not_executed=[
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
