"""The only input to an ordinary policy. All arrays use sku_ids order."""

import hashlib
import json
from dataclasses import dataclass, asdict, replace
from statistics import mean, stdev, quantiles
import pandas as pd
from .simulation.state import Product, Order, Resource, check

WINDOW = 24


@dataclass(frozen=True, slots=True)
class DecisionContext:
    period: int
    as_of_period: int
    history_window_start: int
    history_window_end: int
    store_id: str
    sku_ids: tuple[str, ...]
    historical_observed_sales: tuple[tuple, ...]
    historical_known_prices: tuple[tuple, ...]
    historical_mean: tuple
    historical_std: tuple
    historical_quantiles: tuple
    product_parameters: tuple[Product, ...]
    resource_constraints: Resource
    units: tuple
    allowed_future_information: tuple
    current_inventory: tuple
    current_backorders: tuple
    pipeline_orders: tuple[Order, ...]
    inventory_position: tuple

    def exogenous_hash(self):
        data = asdict(self)
        for k in (
            "current_inventory",
            "current_backorders",
            "pipeline_orders",
            "inventory_position",
        ):
            del data[k]
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()


def build_context(history, engine):
    if engine.phase != "decision":
        raise RuntimeError("context only at pre-order boundary")
    case = engine.case
    state = engine.get_state()
    t = state.period
    check(
        history.store == case.store_id and tuple(history.keys) == case.keys,
        "store or SKU mismatch",
    )
    h = history.get_sales_history(t, WINDOW)
    check(h.quantity_unit.eq(case.quantity_unit).all(), "history quantity unit")
    if h.source.iloc[0] == "M5":
        check(case.time_unit == "week" and case.currency == "USD", "M5 history units")
    sales = []
    prices = []
    qs = []
    for p in case.products:
        x = h.loc[h.sku_id == p.sku_id].sort_values("period_id")
        check(x.period_id.tolist() == list(range(t - WINDOW, t)), "incomplete history")
        y = tuple(p.quantity(v) for v in x.observed_sales)
        sales.append(y)
        prices.append(tuple(None if pd.isna(v) else float(v) for v in x.selling_price))
        q = quantiles(y, n=10, method="inclusive")
        qs.append((q[0], q[4], q[8]))
    return DecisionContext(
        t,
        t,
        t - WINDOW,
        t - 1,
        case.store_id,
        case.keys,
        tuple(sales),
        tuple(prices),
        tuple(map(mean, sales)),
        tuple(map(stdev, sales)),
        tuple(qs),
        tuple(replace(p) for p in case.products),
        replace(engine.resource),
        (case.quantity_unit, case.currency, case.capacity_unit, case.time_unit),
        (),
        state.on_hand,
        state.backorders,
        tuple(replace(o) for o in state.pipeline),
        state.position(case.keys),
    )
