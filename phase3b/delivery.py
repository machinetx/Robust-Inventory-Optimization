"""Reconcile Phase 3B artifacts independently and write versioned handoff for Phase 3C."""

from math import fsum
import sys
import pandas as pd
from src.io import digest, read_json, save, verify, write_json
from src.simulation.state import EPS, MONEY_EPS, check
from phase2.delivery import verify_delivery as verify_phase2
from phase3a.delivery import verify_package as verify_phase3a
from .checks import OUT, ROOT, integrity

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase3c_input_manifest.json"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def reconcile():
    p200 = read("allocation_period200")
    summary = read("allocation_summary")
    rolling = read("rolling_integration")
    hand = read("hand_calculation_cases")
    exh = read("exhaustive_validation")
    rnd = read("randomized_validation")
    parity = read("information_parity")
    pert = read("perturbations")
    units = read("unit_results")

    check(len(p200) == 120, "expected 10 combos x 12 SKUs in allocation_period200")
    check(len(summary) == 100, "expected 5 periods x 10 combos x 2 cap modes in allocation_summary")
    check(len(rolling) == 30, "expected 30 rolling trajectories (10 combos x 3 modes)")
    check(hand.status.eq("PASS").all() and set(hand.case_id) == set(range(1, 16)), "hand cases 1-15")
    check(exh.status.eq("PASS").all() and len(exh) >= 40, "exhaustive validation")
    check(rnd.status.eq("PASS").all() and len(rnd) == 1000, "1000 randomized validation")
    check(parity.status.eq("PASS").all() and len(parity) == 130, "information parity")
    check(pert.status.eq("PASS").all() and len(pert) == 100, "perturbations")
    check(
        units.status.eq("PASS").sum() == 65
        and units.status.eq("BLOCKED").sum() == 1
        and len(units) == 66,
        "unit test counts",
    )

    # Independent cross-check of Period 200 sums vs summary
    s200 = summary[(summary.period == 200) & (summary.allocation_mode == "budget_only")].set_index(
        ["policy_label", "allocation_rule"]
    )
    for (label, rule), grp in p200.groupby(["policy_label", "allocation_rule"]):
        row = s200.loc[(label, rule)]
        check(len(grp) == 12, "12 SKUs per group")
        check(abs(fsum(grp.allocated_spending) - row.allocated_spending) <= MONEY_EPS, "spend sum")
        check(abs(fsum(grp.allocated_quantity) - row.allocated_quantity) <= EPS, "qty sum")
        check(fsum(grp.allocated_spending) <= row.purchasing_budget + EPS, "budget check")
        check((grp.allocated_quantity <= grp.requested_quantity + EPS).all(), "upper bound")
        check((grp.allocated_quantity >= 0).all(), "non-negative")
        if label == "B1-Strict":
            check(((grp.allocated_quantity == 0) | (grp.allocated_quantity == grp.requested_quantity)).all(), "strict intact")

    # Rolling audit maxima
    check(rolling.max_balance_error.max() == 0, "rolling balance error")
    check(rolling.max_budget_violation.max() == 0, "rolling budget violation")
    check(rolling.max_capacity_violation.max() == 0, "rolling capacity violation")
    check(rolling.max_accounting_error.max() <= MONEY_EPS, "rolling accounting error")

    # Figures + underlying CSVs
    for stem in (
        "01_requested_vs_allocated",
        "02_sku_level_allocation",
        "03_marginal_value_curve",
        "04_strict_vs_flexible_eoq",
    ):
        for ext in ("png", "svg", "csv"):
            check((OUT / "figures" / f"{stem}.{ext}").stat().st_size > 100, f"missing figure {stem}.{ext}")

    print("Phase 3B independent reconciliation PASS")


def files():
    paths = [ROOT / "tests/test_phase3b.py"]
    for parent in (ROOT / "src/allocation", OUT):
        paths.extend(
            p
            for p in parent.rglob("*")
            if p.is_file() and p != MANIFEST and "__pycache__" not in p.parts
        )
    return sorted(paths)


def verify_package():
    verify_phase2()
    verify_phase3a()
    check(not verify(ROOT, MANIFEST), "Phase 3B artifact hash mismatch")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()} == set(read("artifact_manifest").path),
        "Phase 3B file set mismatch",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, f"handoff hash mismatch: {path}")
    print(f"{len(files())} Phase 3B artifacts and {len(meta['input_sha256'])} handoff inputs PASS")


def deliver():
    integrity()
    reconcile()
    upstream = "phase3a/phase3b_input_manifest.json"
    meta = read_json(ROOT / upstream)

    added_paths = [
        upstream,
        "phase3a/artifact_manifest.csv",
        *(p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "src/allocation").glob("*.py"))),
        "phase3b/allocation_definitions.md",
        "phase3b/marginal_value_derivation.md",
        "phase3b/feasibility_rules.md",
        "phase3b/strict_vs_flexible.md",
        "phase3b/allocation_period200.csv",
        "phase3b/allocation_summary.csv",
        "phase3b/rolling_integration.csv",
        "phase3b/hand_calculation_cases.csv",
        "phase3b/exhaustive_validation.csv",
        "phase3b/randomized_validation.csv",
        "phase3b/information_parity.csv",
    ]
    payload = dict(
        project=meta["project"],
        version="3B.1.0",
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        allocator_api="src.allocation.Allocator.allocate",
        allocator_function="src.allocation.allocate",
        allocation_config="src.allocation.AllocationConfig",
        allocation_result="src.allocation.AllocationResult",
        executable_policy="src.allocation.make_executable_policy",
        allocation_rules=["R1", "R2"],
        b1_modes=["strict", "flexible"],
        allocation_modes=["budget_only", "budget_and_projected_capacity"],
        rolling_validation_periods=[200, 207],
        stages_done=[
            "theoretical",
            "sku_legalization",
            "resource_diagnostics",
            "shared_resource_allocation",
            "executable_rolling_validation",
        ],
        not_executed=[
            "wagner_whitin_dp",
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
