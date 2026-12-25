"""Validation only. No optimization, ranking or parameter selection."""

from dataclasses import asdict
from copy import copy
from src.decision_context import build_context
from hashlib import sha256
import json
from math import fsum
import pandas as pd
from src.freeze import load_frozen
from src.simulation.engine import Engine
from src.simulation.state import Scenario, LOST, BACK, alternative_opening, check
from src.evaluation import run_period
from .experiments import save

PERIODS = range(200, 208)


class FixedMock:
    __slots__ = ("action", "context")

    def __init__(self, action):
        self.action = dict(action)

    def __call__(self, ctx):
        self.context = ctx
        return self.action.copy()


class VectorMock(FixedMock):
    __slots__ = ()

    def __call__(self, ctx):
        self.context = ctx
        return [(k, self.action[k]) for k in ctx.sku_ids]


def token(obj):
    return sha256(
        json.dumps(asdict(obj), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def forks(base):
    catalog = pd.read_csv("phase1/scenario_catalog.csv", float_precision="round_trip")
    summary = []
    by_sku = []
    scenarios = {}
    for row in catalog[catalog.factor == "capacity_weeks"].itertuples():
        alt, diff = alternative_opening(base, row.capacity)
        scenarios[row.value] = alt
        check(
            alt.initial.pipeline == base.normalize(base.initial).pipeline,
            "pipeline changed",
        )
        e = Engine(alt)
        state = e.begin_period(200)
        deferred = sum(o.remaining_quantity for o in state.pipeline)
        received = sum(state.on_hand) - sum(alt.initial.on_hand)
        check(
            received + deferred == 2602 and sum(state.on_hand) <= row.capacity,
            "scenario split",
        )
        kind = "opening_stock" if diff else "due_receipts" if deferred else "fits"
        summary.append(
            dict(
                scenario=row.scenario_id,
                coverage=row.value,
                capacity=row.capacity,
                phase1_feasible=row.opening_feasible,
                issue=kind,
                initial_on_hand=sum(base.initial.on_hand),
                adjustment=sum(x[1] for x in diff),
                adjusted_on_hand=sum(alt.initial.on_hand),
                adjusted_skus="|".join(x[0] for x in diff),
                asset_change_usd=fsum(x[2] for x in diff),
                initial_pipeline=2602,
                received=received,
                deferred=deferred,
                after_receipts=sum(state.on_hand),
                initial_state_sha256=token(alt.initial),
                status="PASS",
            )
        )
        for i, p in enumerate(alt.products):
            by_sku.append(
                dict(
                    scenario=row.scenario_id,
                    sku_id=p.sku_id,
                    before=base.initial.on_hand[i],
                    after=alt.initial.on_hand[i],
                    backorders=alt.initial.backorders[i],
                    asset_change=(alt.initial.on_hand[i] - base.initial.on_hand[i])
                    * p.purchase_cost,
                    receipt=state.on_hand[i] - alt.initial.on_hand[i],
                    after_receipts=state.on_hand[i],
                )
            )
    save("initialization_feasibility.csv", summary)
    save("initialization_by_sku.csv", by_sku)
    return scenarios


def validation_demand(history, t):
    check(t in PERIODS, "outside Phase 2 integration scope")
    one = history.get_sales_history(t + 1, 1)
    check(
        one.period_id.eq(t).all() and one.split.eq("validation").all(), "not validation"
    )
    return dict(zip(one.sku_id, one.observed_sales, strict=True))


def perturbations(history, case):
    e = Engine(case)
    e.begin_period(PERIODS.start)
    base = build_context(history, e)
    rows = []
    for column in ("observed_sales", "selling_price"):
        for lo, hi, expected in [
            (200, 200, True),
            (201, 207, True),
            (1, 175, True),
            (176, 176, False),
            (199, 199, False),
        ]:
            h = copy(history)
            h._data = history._data.loc[history._data.period_id <= 207].copy()
            mask = h._data.period_id.between(lo, hi)
            h._data.loc[mask, column] = 999999
            ctx = build_context(h, e)
            same = ctx == base
            check(
                mask.any()
                and same == expected
                and same == (base.exogenous_hash() == ctx.exogenous_hash()),
                "perturbation",
            )
            check(
                base.product_parameters == ctx.product_parameters
                and base.resource_constraints == ctx.resource_constraints,
                "thawed contracts",
            )
            rows.append(
                dict(
                    column=column,
                    start=lo,
                    end=hi,
                    rows=int(mask.sum()),
                    baseline=base.exogenous_hash(),
                    perturbed=ctx.exogenous_hash(),
                    expected_equal=expected,
                    actual_equal=same,
                    status="PASS",
                )
            )
    save("perturbations.csv", rows)


def integration():
    snapshot, history = load_frozen(".")
    case = Scenario.from_snapshot(snapshot)
    check(
        (
            case.initial.period,
            len(case.products),
            sum(case.initial.on_hand),
            sum(case.initial.transit(case.keys)),
            sum(case.initial.backorders),
            case.resources[0].warehouse_capacity,
            case.resources[0].purchasing_budget,
        )
        == (200, 12, 2602, 2602, 0, 7788.5, 3470.121875),
        "frozen baseline mismatch",
    )
    scenarios = forks(case)
    # All actions are frozen before the first call to validation_demand.
    actions = {
        "zero": (case, (0,) * 8),
        "fixed": (case, (1,) * 8),
        "pulse": (case, (4, 4, 0, 0, 4, 4, 0, 0)),
        "tight": (scenarios[1.5], (4,) * 8),
    }
    plans = {}
    for name, (s, mult) in actions.items():
        plans[name] = [
            {p.sku_id: p.minimum_order_quantity * m for p in s.products} for m in mult
        ]
        for plan, r in zip(plans[name], s.resources):
            check(
                fsum(p.purchase_cost * plan[p.sku_id] for p in s.products)
                <= r.purchasing_budget,
                "fixture budget",
            )
    save(
        "integration_results/actions.csv",
        [
            dict(action=k, period=t, **row)
            for k, plan in plans.items()
            for t, row in zip(PERIODS, plan)
        ],
    )
    perturbations(history, case)
    weekly = []
    sku = []
    kpis = []
    receipts = []
    commitments = []
    accounts = []
    parity = []
    for name, (s, _) in actions.items():
        for mode in (LOST, BACK):
            engine = Engine(s, mode)
            first_hash = token(engine.get_state())
            for t, plan in zip(PERIODS, plans[name]):
                key = dict(action=name, mode=mode, period=t)
                mock = FixedMock if name in ("zero", "tight") else VectorMock
                propose = mock(plan)

                def reveal(period):
                    check(engine.phase == "committed", "early reveal")
                    return validation_demand(history, period)

                x = run_period(engine, t, history, propose, reveal)
                ctx = propose.context
                parity.append(
                    key
                    | dict(
                        resource_set="tight" if name == "tight" else "base",
                        mock="traditional" if mock == FixedMock else "optimization",
                        window_start=ctx.history_window_start,
                        window_end=ctx.history_window_end,
                        exogenous_sha256=ctx.exogenous_hash(),
                        opening_sha256=first_hash,
                        decision_sha256=token(x.decision),
                    )
                )
                if t == 200 and name != "tight":
                    check(sum(x.decision.on_hand) == 5204, "receipt mismatch")
                for flow in x.flows:
                    sku.append(key | asdict(flow))
                for event in x.receipts:
                    receipts.append(
                        key
                        | asdict(event.order)
                        | {k: v for k, v in asdict(event).items() if k != "order"}
                    )
                for o in x.submitted:
                    commitments.append(key | asdict(o))
                totals = {
                    k: sum(getattr(f, k) for f in x.flows)
                    for k in x.flows[0].__dataclass_fields__
                    if k != "sku_id"
                }
                budget = x.resource.purchasing_budget
                cap = x.resource.warehouse_capacity
                weekly.append(
                    key
                    | totals
                    | dict(
                        budget=budget,
                        capacity=cap,
                        budget_utilization=x.money.variable_procurement_cost / budget,
                        capacity_utilization=x.audit.receipt_volume / cap,
                        closing_utilization=x.audit.closing_volume / cap,
                        demand_basis="M5 observed_sales",
                    )
                    | asdict(x.money)
                    | asdict(x.audit)
                )
                accounts.append(
                    key
                    | asdict(x.money)
                    | asdict(x.audit)
                    | dict(
                        profit_difference=x.money.economic_profit
                        - x.audit.margin_path_profit,
                        status="PASS",
                    )
                )
            kpis.append(
                dict(
                    action=name,
                    mode=mode,
                    periods=len(PERIODS),
                    opening_sha256=first_hash,
                )
                | engine.finalize()
            )
    for r in parity:
        group = [
            x
            for x in parity
            if x["period"] == r["period"] and x["resource_set"] == r["resource_set"]
        ]
        check(
            len(set(x["exogenous_sha256"] for x in group))
            == len(set(x["opening_sha256"] for x in group))
            == 1,
            "information mismatch",
        )
        r["status"] = "PASS"
    check(
        len(
            {
                x["decision_sha256"]
                for x in parity
                if x["period"] == 201 and x["resource_set"] == "base"
            }
        )
        > 1,
        "state isolation not exercised",
    )
    for name, rows in (
        ("weekly", weekly),
        ("sku_ledger", sku),
        ("receipts", receipts),
        ("orders", commitments),
        ("kpis", kpis),
    ):
        save("integration_results/" + name + ".csv", rows)
    save("accounting_validation.csv", accounts)
    save("information_parity.csv", parity)


if __name__ == "__main__":
    integration()
