"""Reconcile Phase 9 final artifacts independently and verify full Phase 2-9 seal."""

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
from phase8.delivery import verify_package as verify_phase8
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import BACK, LOST, MONEY_EPS, check
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
SEAL = OUT / "project_final_seal.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def reconcile() -> None:
    summ = read("testing_52w_summary")
    decomp = read("testing_value_decomposition")
    traj = read("testing_weekly_trajectories")
    mgr = read("testing_managerial_verification")
    units = read("unit_results")

    # Task 1: 16 Lost Sales + 4 Backorder = 20 rows total
    check(len(summ) == 20, f"expected 20 testing summary rows, got {len(summ)}")
    check(int((summ.fulfillment_mode == LOST).sum()) == 16, "16 Lost Sales testing rows")
    check(int((summ.fulfillment_mode == BACK).sum()) == 4, "4 Backorder testing rows")
    check(summ.max_balance_error.max() == 0.0, "zero balance error on Testing")
    check(summ.max_budget_violation.max() == 0.0, "zero budget violation on Testing")
    check(summ.max_capacity_violation.max() == 0.0, "zero capacity violation on Testing")
    check(summ.max_accounting_error.max() <= MONEY_EPS, "accounting tolerance on Testing")
    check(int(summ.weak_duality_violations.max()) == 0, "zero weak duality violations")

    # B6 dominance & trajectory row completeness (20 policies * 52 weeks = 1,040 rows)
    check(len(traj) == 20 * 52, f"expected 1040 trajectory rows, got {len(traj)}")
    for mode in (LOST, BACK):
        sub = summ[summ.fulfillment_mode == mode]
        b6_p = float(sub[sub.policy_label == "B6_Oracle"].terminal_adjusted_economic_profit.iloc[0])
        on_max = float(sub[sub.is_online_implementable].terminal_adjusted_economic_profit.max())
        check(b6_p >= on_max - 1e-4, f"B6 dominance failed in {mode}")

    # Value decomposition identity
    for mode in (LOST, BACK):
        sub = decomp[decomp.fulfillment_mode == mode].set_index("metric_id")
        for col in ("validation_26w_usd", "testing_52w_usd"):
            lhs = (
                float(sub.loc["JOV_vs_best_classical", col])
                + float(sub.loc["VOR_b5_best_vs_b4", col])
                + float(sub.loc["EVPI_vs_best_b5", col])
            )
            rhs = float(sub.loc["total_improvement_space", col])
            check(abs(lhs - rhs) <= 1e-6, f"value decomposition mismatch {mode} {col}")

    # Task 2: 9 managerial verification rows (3 B4 res + 3 B5 res + 3 B5 cost-service)
    check(len(mgr) == 9, f"expected 9 managerial verification rows, got {len(mgr)}")
    check(mgr.max_balance_error.max() == 0.0, "mgr zero balance error")
    check(mgr.max_budget_violation.max() == 0.0, "mgr zero budget violation")
    check(mgr.max_capacity_violation.max() == 0.0, "mgr zero capacity violation")
    check(mgr.max_accounting_error.max() <= MONEY_EPS, "mgr accounting tolerance")

    # Task 3: 4 final figures (PNG + SVG + CSV)
    for stem in (
        "01_testing_52w_panorama",
        "02_validation_vs_testing_generalization",
        "03_testing_52w_trajectories",
        "04_project_rq123_overview",
    ):
        for ext in ("png", "svg"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing {stem}.{ext}")
    for csv_name in (
        "01_testing_52w_panorama.csv",
        "02_validation_vs_testing_generalization.csv",
        "03_testing_52w_trajectories.csv",
        "04_project_rq123_overview.csv",
    ):
        check((OUT / "figures" / csv_name).stat().st_size > 50, f"missing {csv_name}")

    # Task 4: Final documents
    for doc in (
        "FINAL_RESEARCH_REPORT.md",
        "README_GITHUB_DRAFT.md",
        "REPRODUCIBILITY_GUIDE.md",
        "test_results.md",
    ):
        check((OUT / doc).stat().st_size > 300, f"missing doc {doc}")

    # Task 5: Full Phase 1-9 unit tests (130 PASS + 1 BLOCKED)
    check(
        units.status.eq("PASS").sum() == 130
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 131,
        f"expected 130 PASS + 1 BLOCKED, got PASS={units.status.eq('PASS').sum()}, BLOCKED={units.status.eq('BLOCKED').sum()}",
    )

    print("Phase 9 independent reconciliation PASS")


def files() -> list[Path]:
    paths = [ROOT / "tests/test_phase9.py"]
    for parent in (ROOT / "src/final_evaluation", OUT):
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
    verify_phase8()
    check(not verify(ROOT, MANIFEST), "Phase 9 artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 9 file set mismatch",
    )
    seal = read_json(SEAL)
    for path, sha in seal["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"final seal hash mismatch: {path}")
    print(f"{len(files())} Phase 9 artifacts and {len(seal['input_sha256'])} sealed inputs PASS")


def deliver() -> None:
    protected_count, _ = integrity()
    reconcile()
    upstream = "phase8/phase9_input_manifest.json"
    meta = read_json(ROOT / upstream)
    audit = read_json(OUT / "testing_unseal_audit.json")
    summ = read("testing_52w_summary")
    ls = summ[summ.fulfillment_mode == LOST].set_index("policy_label")
    bo = summ[summ.fulfillment_mode == BACK].set_index("policy_label")

    added_paths = [
        upstream,
        "phase8/artifact_manifest.csv",
        *(
            p.relative_to(ROOT).as_posix()
            for p in sorted((ROOT / "src/final_evaluation").glob("*.py"))
        ),
        "phase9/FINAL_RESEARCH_REPORT.md",
        "phase9/README_GITHUB_DRAFT.md",
        "phase9/REPRODUCIBILITY_GUIDE.md",
        "phase9/test_results.md",
        "phase9/testing_unseal_audit.json",
        "phase9/testing_52w_summary.csv",
        "phase9/testing_value_decomposition.csv",
        "phase9/testing_weekly_trajectories.csv",
        "phase9/testing_managerial_verification.csv",
    ]

    payload = dict(
        project=meta["project"],
        version="9.0.0-final",
        status="PROJECT_SEALED_COMPLETE",
        upstream=upstream,
        scope="one_shot_read_only_52w_testing_complete",
        protected_upstream_files_verified=protected_count,
        testing_periods=[226, 277],
        testing_date_range=[audit["testing_start_date"], audit["testing_end_date"]],
        testing_total_demand=audit["testing_total_demand"],
        no_parameter_tuning_on_testing=True,
        testing_52w_headline=dict(
            lost_sales=dict(
                b0_profit_usd=float(ls.loc["B0+R1", "terminal_adjusted_economic_profit"]),
                b1_flex_r1_profit_usd=float(ls.loc["B1-Flexible+R1", "terminal_adjusted_economic_profit"]),
                b4_profit_usd=float(ls.loc["B4", "terminal_adjusted_economic_profit"]),
                b5_k1_profit_usd=float(ls.loc["B5_G1.0_K1.0", "terminal_adjusted_economic_profit"]),
                b5_grid_profit_usd=float(ls.loc["B5_G7.0_K0.5", "terminal_adjusted_economic_profit"]),
                b5_g5_profit_usd=float(ls.loc["B5_G5.0_K1.0", "terminal_adjusted_economic_profit"]),
                lagrangian_b5_profit_usd=float(ls.loc["Lagrangian_B5_G1.0_K1.0", "terminal_adjusted_economic_profit"]),
                b6_oracle_profit_usd=float(ls.loc["B6_Oracle", "terminal_adjusted_economic_profit"]),
            ),
            backorder=dict(
                b1_flex_r1_profit_usd=float(bo.loc["B1-Flexible+R1", "terminal_adjusted_economic_profit"]),
                b4_profit_usd=float(bo.loc["B4", "terminal_adjusted_economic_profit"]),
                b5_k1_profit_usd=float(bo.loc["B5_G1.0_K1.0", "terminal_adjusted_economic_profit"]),
                b6_oracle_profit_usd=float(bo.loc["B6_Oracle", "terminal_adjusted_economic_profit"]),
            ),
        ),
        stages_done=meta["stages_done"] + ["final_52w_testing_and_portfolio_delivery_phase9"],
        phase1_blocked=["test_legacy"],
        input_sha256=meta["input_sha256"] | {p: digest(ROOT / p) for p in added_paths},
    )
    write_json(SEAL, payload)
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
