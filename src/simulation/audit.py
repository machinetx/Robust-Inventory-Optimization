"""Independent replay of order and stock events. No engine, receipt or posting calls."""

from dataclasses import dataclass
from math import fsum, isfinite
from .state import EPS, MONEY_EPS, LOST


class AuditError(ArithmeticError):
    pass


def require(ok, reason):
    if not ok:
        raise AuditError(reason)


@dataclass(frozen=True, slots=True)
class Audit:
    balance_error: float
    accounting_error: float
    capacity_violation: float
    budget_violation: float
    receipt_volume: float
    closing_volume: float
    margin_path_profit: float


def verify(
    products,
    resource,
    mode,
    opening,
    decision,
    closing,
    receipts,
    submitted,
    flows,
    money,
):
    t = resource.period_id
    require(t == opening.period == decision.period == closing.period - 1, "clock")
    n = len(products)
    require(
        len(flows) == n
        and all(
            len(x.on_hand) == len(x.backorders) == n
            for x in (opening, decision, closing)
        ),
        "dimensions",
    )
    sku = {p.sku_id: p for p in products}

    def orders(rows):
        d = {o.order_id: o for o in rows}
        require(
            len(d) == len(rows) and all(o.sku_id in sku for o in rows),
            "duplicate/foreign order",
        )
        return d

    before = orders(opening.pipeline)
    mid = orders(decision.pipeline)
    after = orders(closing.pipeline)
    new = orders(submitted)
    require(set(before).isdisjoint(new) and after == mid | new, "unmatched orders")
    qty = dict.fromkeys(sku, 0)
    for o in submitted:
        p = sku[o.sku_id]
        q = o.order_quantity
        require(
            o.order_id == f"p{t}/{p.sku_id}"
            and o.order_period == t
            and o.arrival_period == t + p.lead_time
            and q == o.remaining_quantity
            and q > 0
            and qty[p.sku_id] == 0,
            "lead or repeated purchase",
        )
        lot = q / p.order_multiple
        require(
            q >= p.minimum_order_quantity
            and round(lot) > 0
            and abs(lot - round(lot)) <= (EPS if p.is_divisible else 0),
            "lot",
        )
        qty[p.sku_id] = q
    expected = sorted(
        (o for o in opening.pipeline if o.arrival_period <= t),
        key=lambda o: (o.arrival_period, o.order_period, o.sku_id, o.order_id),
    )
    require(
        [e.order for e in receipts] == expected,
        "early, missing, duplicate or out of order receipt",
    )
    received = dict.fromkeys(sku, 0)
    due = dict.fromkeys(sku, 0)
    space = resource.warehouse_capacity - fsum(
        p.unit_volume * x for p, x in zip(products, opening.on_hand)
    )
    residual = before.copy()
    err = 0
    for event in receipts:
        o = event.order
        p = sku[o.sku_id]
        a, b = event.received, event.deferred
        tol = EPS if p.is_divisible else 0
        diff = abs(o.remaining_quantity - a - b)
        err = max(err, diff)
        require(
            diff <= tol
            and a >= 0
            and b >= 0
            and (p.is_divisible or (a == int(a) and b == int(b))),
            "receipt split",
        )
        require(
            event.periods_late == t - o.arrival_period
            and event.delay_if_deferred == (t - o.arrival_period + 1 if b else 0),
            "delay",
        )
        space -= p.unit_volume * a
        require(
            space >= -EPS
            and (not b or (space <= EPS if p.is_divisible else space < p.unit_volume)),
            "capacity or non-maximal receipt",
        )
        received[o.sku_id] += a
        due[o.sku_id] += o.remaining_quantity
        if b:
            r = mid.get(o.order_id)
            require(
                r
                and r.remaining_quantity == b
                and (r.sku_id, r.order_quantity, r.arrival_period, r.order_period)
                == (o.sku_id, o.order_quantity, o.arrival_period, o.order_period),
                "changed commitment",
            )
            residual[o.order_id] = r
        else:
            del residual[o.order_id]
    require(mid == residual, "pipeline mismatch")

    def transit(book):
        totals = dict.fromkeys(sku, 0)
        for o in book.values():
            totals[o.sku_id] += o.remaining_quantity
        return totals

    it0, it1, itd = map(transit, (before, after, mid))
    volumes = []
    ending = []
    gross = []
    for i, (p, x) in enumerate(zip(products, flows)):
        k = p.sku_id
        a, r, b = opening.on_hand[i], received[k], opening.backorders[i]
        z, y = closing.on_hand[i], closing.backorders[i]
        old = min(a + r, b)
        d = x.new_demand
        f = min(a + r - old, d)
        miss = d - f
        q = qty[k]
        start_ip = a + it0[k] - b
        end_ip = z + it1[k] - y
        vals = (
            x.opening_on_hand,
            x.opening_pipeline,
            x.opening_backorders,
            x.scheduled_arrivals,
            x.received_quantity,
            x.deferred_quantity,
            x.fulfilled_old_backorders,
            x.ordered_quantity,
            d,
            x.immediate_fulfillment,
            x.lost_sales,
            x.new_backorders,
            x.closing_on_hand,
            x.closing_pipeline,
            x.closing_backorders,
        )
        require(
            k == x.sku_id and all(isfinite(v) and v >= 0 for v in vals),
            "invalid quantity",
        )
        require(p.is_divisible or all(v == int(v) for v in vals), "integrality")
        diffs = (
            x.opening_on_hand - a,
            x.opening_pipeline - it0[k],
            x.opening_backorders - b,
            x.scheduled_arrivals - due[k],
            x.received_quantity - r,
            x.deferred_quantity - (due[k] - r),
            x.fulfilled_old_backorders - old,
            x.ordered_quantity - q,
            x.immediate_fulfillment - f,
            x.lost_sales - (miss if mode == LOST else 0),
            x.new_backorders - (0 if mode == LOST else miss),
            x.closing_on_hand - z,
            x.closing_pipeline - it1[k],
            x.closing_backorders - y,
            z - (a + r - old - f),
            it1[k] - (it0[k] + q - r),
            y - (b - old + x.new_backorders),
            d - (f + x.lost_sales + x.new_backorders),
            decision.on_hand[i] - (a + r - old),
            decision.backorders[i] - (b - old),
            x.decision_inventory_position - start_ip,
            x.decision_inventory_position
            - (decision.on_hand[i] + itd[k] - decision.backorders[i]),
            x.closing_inventory_position - end_ip,
            end_ip - (start_ip + q - (f if mode == LOST else d)),
        )
        worst = max(map(abs, diffs))
        require(worst <= (EPS if p.is_divisible else 0), f"balance {t}/{k} {worst}")
        require(mode != LOST or b == y == 0, "lost sales with backlog")
        err = max(err, worst)
        volumes.append((a + r) * p.unit_volume)
        ending.append(z * p.unit_volume)
        gross.append((p.selling_price_reference - p.purchase_cost) * (old + f))
    post, close = fsum(volumes), fsum(ending)
    buy = fsum(o.order_quantity * sku[o.sku_id].purchase_cost for o in submitted)
    fixed = fsum(sku[o.sku_id].fixed_order_cost for o in submitted)
    cap = max(0, max(post, close) - resource.warehouse_capacity)
    over = max(0, buy - resource.purchasing_budget)
    require(max(cap, over) <= EPS, "resource violation")

    def total(fn):
        return fsum(fn(p, x) for p, x in zip(products, flows))

    hold = total(lambda p, x: p.holding_cost * x.closing_on_hand)
    penalty = total(lambda p, x: p.backorder_cost * x.closing_backorders)
    extra = total(lambda p, x: p.lost_sales_penalty * x.lost_sales)
    revenue = total(
        lambda p, x: p.selling_price_reference
        * (x.fulfilled_old_backorders + x.immediate_fulfillment)
    )
    margin = fsum(gross)
    alt = margin - fixed - hold - penalty - extra
    errors = [
        money.variable_procurement_cost - buy,
        money.fixed_order_cost - fixed,
        money.holding_cost - hold,
        money.backorder_penalty - penalty,
        money.additional_lost_sales_penalty - extra,
        money.realized_sales_revenue - revenue,
        money.cost_of_goods_sold - (revenue - margin),
        money.realized_gross_margin - margin,
        money.economic_profit - alt,
    ]
    for state, pipe, oh_value, it_value in (
        (opening, it0, money.opening_on_hand_value, money.opening_pipeline_value),
        (closing, it1, money.closing_on_hand_value, money.closing_pipeline_value),
    ):
        errors.extend(
            [
                oh_value
                - fsum(p.purchase_cost * h for p, h in zip(products, state.on_hand)),
                it_value - fsum(p.purchase_cost * pipe[p.sku_id] for p in products),
            ]
        )
    if mode == LOST:
        possible = total(
            lambda p, x: (p.selling_price_reference - p.purchase_cost) * x.new_demand
        )
        errors.extend(
            [
                money.operating_loss + alt - possible,
                money.unrealized_gross_margin + margin - possible,
            ]
        )
    else:
        require(
            money.operating_loss is None and money.unrealized_gross_margin is None,
            "backorder loss",
        )
    worst = max(map(abs, errors))
    require(
        all(isfinite(e) for e in errors) and worst <= MONEY_EPS, f"accounting {worst}"
    )
    return Audit(err, worst, cap, over, post, close, alt)
