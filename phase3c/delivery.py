"""Reconcile Phase 3C artifacts independently and write versioned handoff for Phase 4."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from math import fsum
import pandas as pd

from src.dp import ORACLE_ABS_TOL, ORACLE_REL_TOL, compare_objectives
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import check
from phase2.delivery import verify_delivery as verify_phase2
from phase3a.delivery import verify_package as verify_phase3a
from phase3b.delivery import verify_package as verify_phase3b
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase4_input_manifest.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def reconcile() -> None:
    hand = read("hand_calculation_cases")
    enum_df = read("enumeration_validation")
    rnd = read("randomized_validation")
    scale = read("complexity_benchmark")
    m5 = read("m5_simplified_oracle_benchmarks")
    units = read("unit_results")

    check(hand.status.eq("PASS").all() and len(hand) >= 10, "hand calculation cases >= 10 PASS")
    check(hand.abs_error.max() <= 1e-10, "hand calculation max abs error")

    check(enum_df.status.eq("PASS").all() and len(enum_df) >= 50, "enumeration cases >= 50 PASS")
    check(
        (enum_df.enum_mode == "regeneration_and_full_integer").sum() >= 10,
        "full integer action-space cases >= 10",
    )
    for r in enum_df.itertuples():
        ok, _, _, _ = compare_objectives(r.j_dp, r.j_enum_regen)
        check(ok, f"regen tolerance exceeded on instance {r.instance_id}")
        if pd.notna(r.j_enum_full_int):
            ok_i, _, _, _ = compare_objectives(r.j_dp, r.j_enum_full_int)
            check(ok_i, f"full-int tolerance exceeded on instance {r.instance_id}")

    check(rnd.status.eq("PASS").all() and len(rnd) >= 500, "randomized validation >= 500 PASS")
    check(rnd.max_balance_error.max() <= 1e-10, "randomized balance error")
    check(rnd.cost_recompute_error.max() <= 1e-10, "randomized cost recompute error")
    check(rnd.max_zio_product.max() <= 1e-10, "randomized ZIO product")
    check(rnd.deterministic_ok.all(), "randomized determinism")
    check({12, 24, 52, 104}.issubset(set(scale.horizon)), "complexity horizons 12/24/52/104")

    check(len(m5) == 12 and m5.validation_status.eq("PASS").all(), "12 SKU M5 benchmarks PASS")
    check(int(m5.period_start.min()) == 200 and int(m5.period_end.max()) == 223, "M5 slice 200-223")
    for r in m5.itertuples():
        dem = json.loads(r.demand_series)
        ord_p = json.loads(r.order_plan)
        inv_t = json.loads(r.inventory_trajectory)
        check(len(dem) == 24 and len(ord_p) == 24 and len(inv_t) == 24, "24-week series length")
        check(abs(fsum(ord_p) - fsum(dem)) <= 1e-10, f"M5 conservation {r.sku_id}")
        check(abs(inv_t[-1]) <= 1e-10, f"M5 terminal zero {r.sku_id}")
        check(
            abs((r.total_purchase_cost + r.total_fixed_cost + r.total_holding_cost) - r.optimal_total_cost)
            <= 1e-10,
            f"M5 cost split {r.sku_id}",
        )

    check(
        units.status.eq("PASS").sum() == 80
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 81,
        "unit test counts (80 PASS + 1 BLOCKED)",
    )

    for stem in ("01_ww_sawtooth_trajectories", "02_complexity_and_cost_breakdown"):
        for ext in ("png", "svg"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing figure {stem}.{ext}")
    for csv_name in (
        "01_ww_sawtooth_trajectories.csv",
        "02_complexity_scaling.csv",
        "02_m5_sku_cost_breakdown.csv",
    ):
        check((OUT / "figures" / csv_name).stat().st_size > 50, f"missing figure csv {csv_name}")

    for doc in ("phase3c_report.md", "wagner_whitin_specification.md", "test_results.md"):
        check((OUT / doc).stat().st_size > 200, f"missing doc {doc}")

    print("Phase 3C independent reconciliation PASS")


def files() -> list[Path]:
    paths = [ROOT / "tests/test_phase3c.py"]
    for parent in (ROOT / "src/dp", OUT):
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
    check(not verify(ROOT, MANIFEST), "Phase 3C artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 3C file set mismatch",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"handoff hash mismatch: {path}")
    print(f"{len(files())} Phase 3C artifacts and {len(meta['input_sha256'])} handoff inputs PASS")


def deliver() -> None:
    integrity()
    reconcile()
    upstream = "phase3b/phase3c_input_manifest.json"
    meta = read_json(ROOT / upstream)

    added_paths = [
        upstream,
        "phase3b/artifact_manifest.csv",
        *(p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "src/dp").glob("*.py"))),
        "phase3c/wagner_whitin_specification.md",
        "phase3c/phase3c_report.md",
        "phase3c/hand_calculation_cases.csv",
        "phase3c/enumeration_validation.csv",
        "phase3c/randomized_validation.csv",
        "phase3c/complexity_benchmark.csv",
        "phase3c/m5_simplified_oracle_benchmarks.csv",
        "phase3c/test_results.md",
    ]
    payload = dict(
        project=meta["project"],
        version="3C.1.0",
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        oracle_role="verification_oracle_only_not_online_policy",
        oracle_contract="src.simulation.offline_contracts.SimplifiedLotSizing",
        oracle_problem_class="src.dp.WagnerWhitinProblem",
        oracle_solver_api="src.dp.solve_wagner_whitin",
        oracle_solution_class="src.dp.WagnerWhitinSolution",
        oracle_validation_api="src.dp.validate_solution",
        oracle_objective_compare_api="src.dp.compare_objectives",
        oracle_enumeration_apis=[
            "src.dp.enumerate_regeneration_plans",
            "src.dp.enumerate_integer_actions",
        ],
        tolerance_protocol=dict(
            abs_tol=ORACLE_ABS_TOL,
            rel_tol=ORACLE_REL_TOL,
            formula="|J_1 - J_2| <= 1e-8 + 1e-10 * max(|J_1|, |J_2|)",
            relative_gap_denominator="max(1.0, |J_1|, |J_2|)",
        ),
        m5_simplified_benchmark=dict(
            path="phase3c/m5_simplified_oracle_benchmarks.csv",
            store="CA_1",
            sku_count=12,
            period_start=200,
            period_end=223,
            horizon=24,
            lead_time=0,
            initial_inventory=0.0,
            terminal_inventory=0.0,
            shared_constraints=False,
            moq_or_pack=False,
            disclaimer="Offline Phase 4 degraded-MILP verification benchmark only; not a realizable online policy.",
        ),
        stages_done=meta["stages_done"] + ["wagner_whitin_dp_oracle"],
        not_executed=[
            "deterministic_milp_b4",
            "robust_milp_b5",
            "oracle_b6",
            "lagrangian_decomposition",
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
