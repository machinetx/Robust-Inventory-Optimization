"""Runtime counterfactual scenario builders for Phase 8 (zero mutation of frozen configs).

All counterfactual modifications operate strictly on in-memory immutable copies of
`Scenario`, `Product`, `Resource`, `State`, and `Order`. Frozen Phase 0-7 artifacts and
`configs/benchmark.json` are NEVER modified, and sealed Testing periods (226-277) are
strictly inaccessible.
"""

from __future__ import annotations

from dataclasses import replace
from math import ceil, fsum

from src.simulation.state import (
    EPS,
    Order,
    Product,
    Scenario,
    alternative_opening,
    check,
    scalar,
    volume,
)

VALIDATION_PERIODS: tuple[int, ...] = tuple(range(200, 226))


def scale_budget(case: Scenario, multiplier: float) -> Scenario:
    """Return a runtime copy of `case` with weekly purchasing budget scaled by `multiplier`."""
    scalar(multiplier, "budget_multiplier", positive=True)
    new_res = tuple(
        replace(r, purchasing_budget=r.purchasing_budget * multiplier) for r in case.resources
    )
    return replace(case, resources=new_res)


def scale_capacity(case: Scenario, multiplier: float) -> tuple[Scenario, tuple]:
    """Return a runtime copy of `case` with shared warehouse capacity scaled by `multiplier`.

    If scaled capacity falls below opening stock volume (before Period 200 receipts),
    delegates to Phase 2 `alternative_opening` and returns explicit opening adjustments.
    """
    scalar(multiplier, "capacity_multiplier", positive=True)
    base_cap = case.resources[0].warehouse_capacity
    new_cap = base_cap * multiplier
    open_vol = volume(case.products, case.initial.on_hand)
    if open_vol > new_cap + EPS:
        return alternative_opening(case, new_cap)
    new_res = tuple(replace(r, warehouse_capacity=new_cap) for r in case.resources)
    return replace(case, resources=new_res), ()


def adjust_moq_ratio(
    case: Scenario,
    moq_ratio: float,
    reference_weekly_demand: dict[str, float],
) -> Scenario:
    """Return a runtime copy of `case` with MOQ set to `ceil(moq_ratio * d_bar_i)`.

    When `moq_ratio == 0.0`, sets MOQ = 0 (unconstrained minimum order quantity).
    Preserves existing opening pipeline legality by ensuring initial pipeline orders
    remain >= new MOQ (if any new MOQ exceeds an initial pipeline order quantity,
    lifts that initial pipeline order quantity to match only if needed — never happens
    for moq_ratio <= 1.0 since baseline initial pipeline is ~1.0 week of demand).
    """
    scalar(moq_ratio, "moq_ratio")
    new_prods = []
    moq_map: dict[str, int] = {}
    for p in case.products:
        d_ref = reference_weekly_demand[p.sku_id]
        if moq_ratio <= 1e-12:
            new_moq = 0
        else:
            raw = int(ceil(moq_ratio * d_ref - 1e-12))
            mult = int(p.order_multiple)
            new_moq = int(ceil(raw / mult) * mult)
        moq_map[p.sku_id] = new_moq
        new_prods.append(replace(p, minimum_order_quantity=new_moq))

    # Ensure initial opening pipeline order_quantity satisfies new MOQ if moq_ratio == 1.0
    # (baseline initial pipeline is round(d_ref), which could be 1 unit below ceil(1.0 * d_ref))
    new_pipe = []
    for o in case.initial.pipeline:
        req = moq_map[o.sku_id]
        if req > o.order_quantity:
            new_pipe.append(replace(o, order_quantity=req, remaining_quantity=req))
        else:
            new_pipe.append(o)
    new_init = replace(case.initial, pipeline=tuple(new_pipe))
    return replace(case, products=tuple(new_prods), initial=new_init)


def adjust_lead_time_steady_state(case: Scenario, lead_time: int) -> Scenario:
    """Return a runtime copy of `case` configured for steady-state lead time `L >= 1`.

    Steady-state warm-start pipeline protocol (documented in `economic_methodology.md`):
    - Baseline `L = 1` has `on_hand = 2,602` + 1 weekly order in transit arriving at `t = 200`
      (`2,602` units, ordered at `t = 199`), yielding decision stock `5,204` after Period 200 receipt.
    - For `L >= 2`, we preserve the EXACT same `on_hand` (`2,602`) and add `L` weekly steady-state
      in-transit orders arriving at `t = 200, 201, ..., 200 + L - 1` (ordered at `200 - L, ..., 199`),
      each equal to the SKU's baseline warm-start weekly shipment.
    - Because Phase 2 accounting values opening pipeline at `purchase_cost` (`-it0`), steady-state
      in-transit stock introduces ZERO free inventory or accounting subsidy while preventing an
      artificial cold-start dry spell in periods `201..200+L-1`.
    """
    check(isinstance(lead_time, int) and lead_time >= 1, "Engine scenario requires lead_time >= 1")
    if lead_time == 1 and all(p.lead_time == 1 for p in case.products):
        return case

    new_prods = tuple(replace(p, lead_time=lead_time) for p in case.products)
    t0 = case.initial.period
    base_ship = {o.sku_id: o.order_quantity for o in case.initial.pipeline}
    new_pipe: list[Order] = []
    for k in range(lead_time):
        arr_p = t0 + k
        ord_p = arr_p - lead_time
        check(1 <= ord_p < t0 <= arr_p, f"invalid steady-state warm-start dates: {ord_p}->{arr_p}")
        for p in new_prods:
            qty = base_ship.get(p.sku_id, 0)
            if qty > 0:
                new_pipe.append(
                    Order(
                        order_id=f"init_L{lead_time}_p{ord_p}/{p.sku_id}",
                        sku_id=p.sku_id,
                        order_period=ord_p,
                        arrival_period=arr_p,
                        order_quantity=qty,
                        remaining_quantity=qty,
                    )
                )
    new_init = replace(case.initial, pipeline=tuple(new_pipe))
    return replace(case, products=new_prods, initial=new_init)


def adjust_purchase_price_premium(
    case: Scenario,
    premium_pct: float,
    *,
    scale_holding_with_cost: bool = True,
) -> Scenario:
    """Return a runtime copy of `case` with unit purchase cost scaled by `(1 + premium_pct)`.

    - `selling_price_reference` remains fixed (retail shelf price is fixed by market competition).
    - `purchase_cost_new = purchase_cost * (1 + premium_pct)` (must stay strictly < selling price).
    - When `scale_holding_with_cost=True`, weekly holding cost scales proportionally
      (`h_new = h * (1 + premium_pct)`, preserving the frozen 25% annual holding rate on cost).
    - `fixed_order_cost` remains fixed at the baseline dollar amount (administrative/truck fee).
    """
    check(premium_pct > -1.0, "premium_pct must be > -1.0")
    mult = 1.0 + float(premium_pct)
    new_prods: list[Product] = []
    for p in case.products:
        new_c = p.purchase_cost * mult
        check(
            new_c < p.selling_price_reference + 1e-9,
            f"Premium {premium_pct:.4f} pushes cost {new_c:.4f} >= price {p.selling_price_reference:.4f}",
        )
        new_h = p.holding_cost * mult if scale_holding_with_cost else p.holding_cost
        new_prods.append(replace(p, purchase_cost=new_c, holding_cost=new_h))
    return replace(case, products=tuple(new_prods))


def adjust_lost_sales_penalty(case: Scenario, extra_penalty: float) -> Scenario:
    """Return a runtime copy of `case` with `lost_sales_penalty = extra_penalty` for all SKUs."""
    scalar(extra_penalty, "extra_penalty")
    new_prods = tuple(replace(p, lost_sales_penalty=float(extra_penalty)) for p in case.products)
    return replace(case, products=new_prods)


def scenario_average_unit_cost(case: Scenario, reference_weekly_demand: dict[str, float]) -> float:
    """Demand-weighted average unit purchase cost across the 12-SKU pool."""
    tot_cost = fsum(p.purchase_cost * reference_weekly_demand[p.sku_id] for p in case.products)
    tot_qty = fsum(reference_weekly_demand[p.sku_id] for p in case.products)
    return tot_cost / max(1e-9, tot_qty)
