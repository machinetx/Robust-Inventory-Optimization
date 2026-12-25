"""Verify exported evidence and write a versioned handoff, never Phase 1 outputs."""

import sys
from math import fsum
import pandas as pd
from src.freeze import load_frozen
from src.io import digest, read_json, write_json, verify
from src.simulation.state import Scenario, check, EPS, MONEY_EPS
from .experiments import OUT, save
from .checks import ROOT, ANCHOR, integrity
from .integration import token

MANIFEST = OUT / "artifact_manifest.csv"
HANDOFF = OUT / "phase3_input_manifest.json"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def validate_exports():
    snap, h = load_frozen(".")
    p = snap.products.set_index("sku_id")
    data = "integration_results/"
    sku = read(data + "sku_ledger")
    weekly = read(data + "weekly")
    orders = read(data + "orders")
    receipts = read(data + "receipts")
    kpis = read(data + "kpis")
    key = ["action", "mode", "period"]
    check(len(sku) == 768 and len(weekly) == 64 and len(kpis) == 8, "record count")
    check(
        not sku.duplicated(key + ["sku_id"]).any() and not weekly.duplicated(key).any(),
        "duplicate integration key",
    )
    check(
        not orders.duplicated(["action", "mode", "order_id"]).any(),
        "duplicate purchase",
    )
    check(not receipts.duplicated(key + ["order_id"]).any(), "duplicate receipt")
    check(
        set(weekly.period) == set(range(200, 208)) and set(sku.sku_id) == set(p.index),
        "integration domain",
    )
    check(
        sku.groupby(["period", "sku_id"]).new_demand.nunique().eq(1).all(),
        "unequal replay path",
    )
    check(
        (orders.period + orders.sku_id.map(p.lead_time) == orders.arrival_period).all(),
        "new order dates",
    )
    check((receipts.period >= receipts.arrival_period).all(), "early receipt")
    approved = read(data + "actions").set_index(["action", "period"])
    exports = []
    for row in kpis.itertuples():

        def scope(x):
            return x[(x.action == row.action) & (x["mode"] == row.mode)]

        w = scope(weekly).set_index("period").sort_index()
        s = scope(sku)
        check(len(w) == 8 and len(s) == 96, "trajectory size")
        for k in ("on_hand", "pipeline", "backorders"):
            check(
                w["closing_" + k].tolist()[:-1] == w["opening_" + k].tolist()[1:],
                "weekly continuity",
            )
        q = scope(orders)
        r = scope(receipts)
        for x in s.itertuples():
            check(
                approved.at[(row.action, x.period), x.sku_id] == x.ordered_quantity,
                "fixture action changed",
            )
        totals = s.groupby("period").sum(numeric_only=True)
        for k in totals:
            check(totals[k].eq(w[k]).all(), k)
        check(
            q.order_quantity.sum() == s.ordered_quantity.sum()
            and r.received.sum() == s.received_quantity.sum(),
            "quantity totals",
        )
        price = s.sku_id.map(p.selling_price_reference)
        cost = s.sku_id.map(p.purchase_cost)
        margin = fsum(
            (price - cost) * (s.immediate_fulfillment + s.fulfilled_old_backorders)
        )
        expense = (
            fsum(q.sku_id.map(p.fixed_order_cost))
            + fsum(s.closing_on_hand * s.sku_id.map(p.holding_cost))
            + fsum(s.closing_backorders * s.sku_id.map(p.backorder_cost))
            + fsum(s.lost_sales * s.sku_id.map(p.lost_sales_penalty))
        )
        procurement = fsum(q.order_quantity * q.sku_id.map(p.purchase_cost))
        last = s[s.period == 207]
        reserve = fsum(
            last.closing_backorders
            * last.sku_id.map(p.purchase_cost + p.backorder_cost)
        )
        delta = max(
            abs(row.economic_profit - (margin - expense)),
            abs(row.terminal_adjusted_economic_profit - (margin - expense - reserve)),
            abs(row.procurement_spending - procurement),
            abs(w.economic_profit.sum() - row.economic_profit),
        )
        check(delta <= MONEY_EPS, "independent export reconciliation")
        exports.append(
            dict(
                action=row.action,
                mode=row.mode,
                sku_periods=len(s),
                orders=len(q),
                receipt_attempts=len(r),
                demand=s.new_demand.sum(),
                immediate=s.immediate_fulfillment.sum(),
                old_fulfillment=s.fulfilled_old_backorders.sum(),
                lost=s.lost_sales.sum(),
                ending_debt=last.closing_backorders.sum(),
                closing_on_hand=last.closing_on_hand.sum(),
                closing_pipeline=last.closing_pipeline.sum(),
                economic_profit=row.economic_profit,
                terminal_adjusted=row.terminal_adjusted_economic_profit,
                max_error=delta,
                status="PASS",
            )
        )
    save("export_reconciliation.csv", exports)
    tests = read("unit_results")
    blocked = tests[tests.status == "BLOCKED"]
    check(
        len(tests[tests.suite == "phase1"]) == 20
        and len(tests[tests.suite == "phase2"]) >= 17
        and tests.status.isin(["PASS", "BLOCKED"]).all()
        and blocked.test.tolist() == ["tests.test_phase1.Foundation.test_legacy"],
        "regression status",
    )
    for name, count in [
        ("hand_calculation_cases", 96),
        ("performance_benchmark", 4),
        ("randomized_validation", 1000),
        ("perturbations", 10),
        ("accounting_validation", 64),
        ("information_parity", 64),
        ("initialization_feasibility", 6),
    ]:
        table = read(name)
        check(len(table) == count and table.status.eq("PASS").all(), name)
    random = read("randomized_validation")
    check(
        random.seed.is_unique
        and set(random.sku) == set(range(1, 101))
        and random.replay.eq("PASS").all(),
        "seed coverage",
    )
    check(
        random.loc[random.quantity_unit == "item", "balance_error"].max() == 0
        and random[["balance_error", "budget_violation", "capacity_violation"]]
        .max()
        .max()
        <= EPS
        and random.accounting_error.max() <= MONEY_EPS,
        "property results",
    )
    check(h.cut == 199 and h.limit == 225, "frozen window")
    return Scenario.from_snapshot(snap)


def files():
    paths = [
        ROOT / "src" / "decision_context.py",
        ROOT / "src" / "evaluation.py",
        ROOT / "tests" / "test_phase2.py",
    ]
    for folder in [OUT, ROOT / "src" / "simulation"]:
        paths.extend(
            f
            for f in folder.rglob("*")
            if f.is_file() and f != MANIFEST and "__pycache__" not in f.parts
        )
    return sorted(paths)


def deliver():
    case = validate_exports()
    integrity()
    v1 = "phase1/phase2_input_manifest.json"
    meta = read_json(v1)
    codes = [
        f for f in files() if "src" in f.relative_to(ROOT).parts and f.suffix == ".py"
    ]
    protocols = [
        "engine_specification",
        "state_transition",
        "information_protocol",
        "accounting_protocol",
        "kpi_dictionary",
        "objective_equivalence",
        "future_solver_validation_protocol",
    ]
    paths = (
        [f.relative_to(ROOT).as_posix() for f in codes]
        + [
            v1,
            "phase1/artifact_manifest.csv",
            "phase1/scenario_catalog.csv",
            "phase2/initialization_feasibility.csv",
            "phase2/initialization_by_sku.csv",
        ]
        + ["phase2/" + k + ".md" for k in protocols]
    )
    check(digest(ROOT / "phase1/artifact_manifest.csv") == ANCHOR, "Phase 1 anchor")
    payload = dict(
        version="2.0.0",
        project="Multi-SKU Inventory Optimization under Demand Uncertainty",
        runtime=meta["runtime"],
        upstream=v1,
        scope="validation_only",
        first_period=case.initial.period,
        last_allowed=meta["last_allowed"],
        phase2_replay=[200, 207],
        sealed_test_periods=meta["sealed_test_periods"],
        store=case.store_id,
        sku_ids=case.keys,
        upstream_paths=meta["paths"],
        input_sha256=meta["input_sha256"] | {p: digest(ROOT / p) for p in paths},
        initial_state_sha256=token(case.initial),
        initial_timing="before_receipts",
        loader="src.freeze.load_frozen",
        adapter="src.simulation.state.Scenario.from_snapshot",
        engine="src.simulation.engine.Engine",
        coordinator="src.evaluation.run_period",
        history_window=24,
        historical_cutoff="t-1",
        future_information=[],
        oracle_allowed=False,
        main_mode="lost_sales",
        supplementary_mode="backorder",
        price="frozen selling_price_reference",
        receipt_priority=["arrival_period", "order_period", "sku_id", "order_id"],
        budget="variable only on submission",
        terminal=dict(
            terminal_on_hand_recovery_rate=1,
            terminal_pipeline_recovery_rate=1,
            terminal_backorder_reserve=None,
            reserve_rule="purchase_cost + backorder_cost, reverse opening reserve",
        ),
        quantity_tolerance=dict(integer=0, continuous=EPS),
        money_tolerance=MONEY_EPS,
        phase1_blocked=["test_legacy"],
        strategies_implemented=[],
        integration_actions_are_policies=False,
    )
    write_json(HANDOFF, payload)
    save(
        MANIFEST.name,
        [
            dict(
                path=f.relative_to(ROOT).as_posix(),
                bytes=f.stat().st_size,
                sha256=digest(f),
            )
            for f in files()
        ],
    )
    verify_delivery()


def verify_delivery():
    check(not verify(ROOT, MANIFEST), "artifact hash")
    check(
        set(read("artifact_manifest").path)
        == {p.relative_to(ROOT).as_posix() for p in files()},
        "artifact paths",
    )
    meta = read_json(HANDOFF)
    for path, sha in meta["input_sha256"].items():
        check(digest(ROOT / path) == sha, path)
    s, _ = load_frozen(ROOT)
    check(
        token(Scenario.from_snapshot(s).initial) == meta["initial_state_sha256"],
        "opening fingerprint",
    )
    print(
        "Phase 2 files",
        len(files()),
        "upstream and runtime inputs",
        len(meta["input_sha256"]),
        "PASS",
    )


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify_delivery()
    else:
        deliver()
