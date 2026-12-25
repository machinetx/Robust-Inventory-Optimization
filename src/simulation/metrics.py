"""Network KPIs. None marks undefined ratios or non-applicable diagnostics."""

from math import fsum


def ratio(n, d):
    return n / d if d else None


def summarize(case, ledger, terminal):
    count = len(ledger)
    n = len(case.products)
    demand = [0] * n
    fill = [0] * n
    stockouts = orders = hand = pipe = lost = deferred = scheduled = 0
    for r in ledger:
        for i, x in enumerate(r.flows):
            demand[i] += x.new_demand
            fill[i] += x.immediate_fulfillment
            stockouts += x.new_demand > x.immediate_fulfillment
            orders += x.ordered_quantity > 0
            hand += x.closing_on_hand
            pipe += x.closing_pipeline
            lost += x.lost_sales
            deferred += x.deferred_quantity
            scheduled += x.scheduled_arrivals
    valid = [f / d for f, d in zip(fill, demand) if d]

    def amount(k):
        return fsum(getattr(r.money, k) for r in ledger)

    cogs = amount("cost_of_goods_sold")
    avg = amount("closing_on_hand_value") / count
    multiple = ratio(cogs, avg)
    days = {"week": 7, "day": 1}.get(case.time_unit)
    year = {"week": 52, "day": 365}.get(case.time_unit)
    cap = fsum(r.resource.warehouse_capacity for r in ledger)
    spending = amount("variable_procurement_cost")
    metrics = dict(
        micro_immediate_fill_rate=ratio(sum(fill), sum(demand)),
        macro_immediate_fill_rate=ratio(fsum(valid), len(valid)),
        macro_skus=len(valid),
        sku_period_stockout_rate=stockouts / (n * count),
        lost_sales_quantity=lost,
        ending_backorders=sum(ledger[-1].closing.backorders),
        average_on_hand_inventory=hand / count,
        average_pipeline_inventory=pipe / count,
        days_of_inventory=ratio(days * count * avg, cogs) if days else None,
        inventory_turnover=multiple,
        annualized_turnover=multiple * year / count
        if year and multiple is not None
        else None,
        order_frequency=orders / (count * n),
        budget_utilization=ratio(
            spending, fsum(r.resource.purchasing_budget for r in ledger)
        ),
        capacity_utilization=ratio(fsum(r.audit.receipt_volume for r in ledger), cap),
        closing_capacity_utilization=ratio(
            fsum(r.audit.closing_volume for r in ledger), cap
        ),
        deferred_receipt_rate=ratio(deferred, scheduled),
        sales_revenue=amount("realized_sales_revenue"),
        procurement_spending=spending,
        fixed_order_cost=amount("fixed_order_cost"),
        holding_cost=amount("holding_cost"),
        shortage_related_cost=amount("backorder_penalty")
        + amount("additional_lost_sales_penalty"),
        cost_of_goods_sold=cogs,
        realized_gross_margin=amount("realized_gross_margin"),
    )
    for k in ("operating_loss", "unrealized_gross_margin"):
        metrics[k] = None if getattr(ledger[0].money, k) is None else amount(k)
    return metrics | terminal.close(case.products, ledger)
