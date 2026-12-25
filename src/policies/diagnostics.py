"""Stage C only. Future receiving volumes are risk scenarios, never allocations."""

from collections import defaultdict
from math import fsum
from .statistics import require


def diagnose(context, rows):
    require(
        tuple(x.sku_id for x in rows) == context.sku_ids
        and len({x.policy_id for x in rows}) == 1
        and all(x.period == context.period for x in rows),
        "mixed or incomplete proposal",
    )
    ps = context.product_parameters
    t = context.period
    cap = context.resource_constraints.warehouse_capacity
    budget = context.resource_constraints.purchasing_budget

    def total(field):
        return fsum(getattr(x, field) for x in rows)

    def volume(amounts):
        return fsum(a * p.unit_volume for a, p in zip(amounts, ps, strict=True))

    requested = total("requested_procurement_cost")
    used = volume(context.current_inventory)
    key = dict(period=t, policy_id=rows[0].policy_id)
    arrivals = defaultdict(lambda: [0] * len(ps))
    inbound = defaultdict(lambda: [0] * len(ps))
    lookup = {p.sku_id: i for i, p in enumerate(ps)}
    for order in context.pipeline_orders:
        due = max(t + 1, order.arrival_period)
        inbound[due][lookup[order.sku_id]] += order.remaining_quantity
    for i, x in enumerate(rows):
        arrivals[t + x.lead_time][i] = x.proposed_quantity
    current = list(context.current_inventory)
    previous = t
    gross = used
    risk = []
    for due in sorted(set(arrivals) | set(inbound)):
        old = volume(inbound[due])
        new = volume(arrivals[due])
        before = [
            max(0, h - (due - previous) * x.estimated_mean)
            for x, h in zip(rows, current)
        ]
        current = [h + a + b for h, a, b in zip(before, inbound[due], arrivals[due])]
        projected = volume(current)
        gross += old + new
        risk.append(
            key
            | dict(
                arrival_period=due,
                capacity_assumed=cap,
                existing_due_volume=old,
                new_due_volume=new,
                current_capacity=cap,
                current_capacity_violation=used > cap + 1e-9,
                current_free_capacity=cap - used,
                decision_total_cost=requested,
                decision_budget=budget,
                budget_gap=max(0, requested - budget),
                budget_conflict=requested > budget + 1e-9,
                allocation_performed=False,
                opening_decision_volume=used,
                forecast_before_receipts=volume(before),
                projection_if_full_receipt=projected,
                projected_overflow=max(0, projected - cap),
                no_consumption_volume=gross,
                no_consumption_overflow=max(0, gross - cap),
                single_wave_excess=max(0, old + new - cap),
                future_actual_violation=None,
            )
        )
        previous = due
    summary = key | dict(
        skus=len(rows),
        triggered_skus=sum(x.triggered for x in rows),
        positive_skus=sum(x.proposed_quantity > 0 for x in rows),
        raw_quantity=total("raw_order_quantity"),
        proposed_quantity=total("proposed_quantity"),
        raw_cost=fsum(x.raw_order_quantity * x.purchase_cost for x in rows),
        requested_procurement_cost=requested,
        purchasing_budget=budget,
        budget_ratio=requested / budget if budget else None,
        budget_gap=max(0, requested - budget),
        budget_conflict=requested > budget + 1e-9,
        integer_uplift=total("integer_uplift_quantity"),
        moq_uplift=total("moq_uplift_quantity"),
        pack_uplift=total("pack_uplift_quantity"),
        additional_spending=total("additional_procurement_spending"),
        requested_volume=total("requested_volume"),
        current_capacity=cap,
        current_on_hand_volume=used,
        current_free_capacity=cap - used,
        current_capacity_violation=used > cap + 1e-9,
        pipeline_orders=len(context.pipeline_orders),
        pipeline_volume=fsum(r["existing_due_volume"] for r in risk),
        peak_projected_overflow=max(r["projected_overflow"] for r in risk),
        peak_no_consumption_overflow=max(r["no_consumption_overflow"] for r in risk),
        allocation_performed=False,
    )
    return summary, tuple(risk)
