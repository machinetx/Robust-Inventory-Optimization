"""Reconcile saved proposals independently, then hand off versioned inputs."""

import sys
from math import ceil, sqrt, fsum
import numpy as np
import pandas as pd
from src.io import digest, read_json, write_json, verify
from src.simulation.state import check
from .checks import integrity, ANCHOR
from .study import ROOT, OUT, SPEC, NAMES, setup, table

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase3b_input_manifest.json"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def reconcile():
    case, h, opening = setup()
    data = read("cross_section_proposals")
    start = read("order_proposals_period200")
    pd.testing.assert_frame_equal(
        data[data.period == opening.period], start, check_dtype=False
    )
    by_key = data.set_index(["period", "policy_id", "sku_id"], verify_integrity=True)
    summaries = read("proposal_summary").set_index(
        ["period", "policy_id"], verify_integrity=True
    )
    risks = read("resource_conflicts").set_index(
        ["period", "policy_id", "arrival_period"], verify_integrity=True
    )
    grid = read("empirical_quantile_diagnostics").set_index(
        ["period", "sku_id", "alpha"], verify_integrity=True
    )
    exports = []
    check(
        SPEC["alpha"] == 0.95
        and len(grid) == 360
        and len(start) == 48
        and len(data) == 240,
        "cross-section scope",
    )
    for t in SPEC["periods"]:
        raw = h.get_sales_history(t, SPEC["history_window"]).pivot(
            index="period_id", columns="sku_id", values="observed_sales"
        )
        check(raw.index.tolist() == list(range(t - 24, t)), "history labels")
        for name in NAMES:
            diffs = []
            orders = []
            amounts = []
            for p, ip in zip(case.products, opening.on_hand, strict=True):
                x = by_key.loc[(t, name, p.sku_id)]
                y = raw[p.sku_id].to_numpy(dtype=float)
                m, v = y.mean(), y.std(ddof=1)
                L = p.lead_time + 1
                threshold = m * L + 1.6448536269514722 * sqrt(L) * v
                q = sqrt(2 * p.fixed_order_cost * m / p.holding_cost)
                samples = np.convolve(y, np.ones(L), mode="valid")
                target = np.quantile(samples, 0.95, method="inverted_cdf")
                if name == "B3":
                    for a in SPEC["alpha_grid"]:
                        r = grid.loc[(t, p.sku_id, a)]
                        check(
                            r.empirical_target
                            == np.quantile(samples, a, method="inverted_cdf"),
                            "empirical rank",
                        )
                        check(
                            r.tail_observation_count
                            == (samples > r.empirical_target).sum(),
                            "tail count",
                        )
                theory = {
                    "B0": max(0, threshold - ip),
                    "B1": q if ip <= threshold else 0,
                    "B2": threshold + q - ip if ip <= threshold else 0,
                    "B3": max(0, target - ip),
                }[name]
                units = (
                    ceil(max(p.minimum_order_quantity, theory) / p.order_multiple)
                    * p.order_multiple
                    if theory > 0
                    else 0
                )
                check(
                    x.proposed_quantity == units and x.inventory_position == ip,
                    "legal or state mismatch",
                )
                diffs.extend(
                    (
                        x.raw_order_quantity - theory,
                        x.requested_procurement_cost - units * p.purchase_cost,
                        x.integer_uplift_quantity
                        + x.moq_uplift_quantity
                        + x.pack_uplift_quantity
                        + theory
                        - units,
                    )
                )
                amounts.append(units * p.purchase_cost)
                orders.append(units)
            expected = fsum(amounts)
            r = summaries.loc[(t, name)]
            check(
                sum(orders) == r.proposed_quantity
                and r.budget_conflict == (expected > r.purchasing_budget + 1e-9),
                "resource mismatch",
            )
            check(
                risks.loc[(t, name, t + 1)].new_due_volume == sum(orders),
                "volume mismatch",
            )
            diffs.extend(
                [
                    r.requested_procurement_cost - expected,
                    r.budget_gap - max(0, expected - r.purchasing_budget),
                ]
            )
            worst = max(map(abs, diffs))
            check(worst <= 1e-9, "independent reproduction error")
            exports.append(
                dict(
                    period=t,
                    policy_id=name,
                    orders=sum(orders),
                    cost=expected,
                    max_error=worst,
                    status="PASS",
                )
            )
    table("reconciliation", exports)
    for key, n in (
        ("hand_calculation_cases", 63),
        ("policy_property_tests", 38),
        ("information_parity", 20),
        ("perturbations", 40),
    ):
        frame = read(key)
        check(len(frame) == n and frame.status.eq("PASS").all(), key)
    tests = read("unit_results")
    check(
        tests.status.eq("PASS").sum() == 50
        and tests.status.eq("BLOCKED").sum() == 1
        and len(tests) == 51,
        "unit counts",
    )
    for stem in ("01_response", "02_eoq", "03_cdf", "04_proposals"):
        for ext in ("png", "svg", "csv"):
            check((OUT / "figures" / (stem + "." + ext)).stat().st_size > 100, "figure")
    print("20 independent reconciliations PASS")


def files():
    paths = [ROOT / "tests/test_phase3a.py"]
    for parent in [ROOT / "src/policies", OUT]:
        paths.extend(
            p
            for p in parent.rglob("*")
            if p.is_file() and p != MANIFEST and "__pycache__" not in p.parts
        )
    return sorted(paths)


def verify_package():
    check(digest(ROOT / "phase2/artifact_manifest.csv") == ANCHOR, "upstream changed")
    check(not verify(ROOT, MANIFEST), "artifact verification")
    check(
        {p.relative_to(ROOT).as_posix() for p in files()}
        == set(read("artifact_manifest").path),
        "file set",
    )
    for path, sha in read_json(HANDOFF)["input_sha256"].items():
        check(digest(ROOT / path) == sha, path)
    print(len(files()), "Phase 3A artifacts and handoff inputs PASS")


def deliver():
    integrity()
    reconcile()
    upstream = "phase2/phase3_input_manifest.json"
    meta = read_json(ROOT / upstream)
    paths = [upstream, "phase2/artifact_manifest.csv"] + [
        p.relative_to(ROOT).as_posix()
        for p in sorted((ROOT / "src/policies").glob("*.py"))
    ]
    paths.extend(
        "phase3a/" + f
        for f in [
            "protocol.json",
            "policy_definitions.md",
            "order_proposals_period200.csv",
            "cross_section_proposals.csv",
            "proposal_summary.csv",
            "resource_conflicts.csv",
            "rounding_diagnostics.csv",
            "information_parity.csv",
            "study.py",
        ]
    )
    payload = dict(
        project=meta["project"],
        version=SPEC["version"],
        upstream=upstream,
        scope=meta["scope"],
        sealed_test_periods=meta["sealed_test_periods"],
        sku_ids=meta["sku_ids"],
        initial_state_sha256=meta["initial_state_sha256"],
        classical_proposal_api="src.policies.propose",
        config="src.policies.PolicyConfig",
        record="src.policies.PolicyProposal",
        diagnostics="src.policies.diagnostics.diagnose",
        snapshot_replay="phase3a.study.context_at",
        protocol=SPEC,
        decision_context="src.decision_context.build_context",
        cost_scope="variable procurement only",
        rule_defaults=dict(
            ddof=1,
            quantile_method="inverted_cdf",
            multi_batch=False,
            normal_on_totals=False,
            continuous_unit_pack=False,
            protection="review_period + lead_time",
        ),
        stages_done=["theoretical", "sku_legalization", "resource_diagnostics"],
        not_executed=[
            "allocation",
            "performance_ranking",
            "testing",
            "parameter_selection",
        ],
        phase1_blocked=["test_legacy"],
        input_sha256=meta["input_sha256"] | {p: digest(ROOT / p) for p in paths},
    )
    write_json(HANDOFF, payload)
    table(
        "artifact_manifest",
        [
            dict(
                path=p.relative_to(ROOT).as_posix(),
                bytes=p.stat().st_size,
                sha256=digest(p),
            )
            for p in files()
        ],
    )
    verify_package()


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify_package()
    else:
        deliver()
