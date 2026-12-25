"""Contract violations raise ContractError. Economic risks remain valid cases."""

import math
import numpy as np
import pandas as pd
from .contracts import require, minimum_lot, validate_products, validate_resources


def opening(s):
    v = s.products.set_index("sku_id").unit_volume
    hand = math.fsum(s.inventory.on_hand * s.inventory.sku_id.map(v))
    due = s.pipeline[s.pipeline.arrival_period == s.as_of_period]
    receipts = math.fsum(due.remaining_quantity * due.sku_id.map(v))
    cap = s.resources.loc[
        s.resources.period_id == s.as_of_period, "warehouse_capacity"
    ].iloc[0]
    return hand, receipts, cap


def require_opening(s):
    hand, due, cap = opening(s)
    require(
        hand + due <= cap + 1e-9,
        f"初始收货不可行，现货 {hand} + 当期到货 {due} > 仓容 {cap}，差 {hand + due - cap}",
    )


def inspect(mode, p, r, inv, pipeline=None):
    old = mode == "legacy"
    if not old:
        validate_products(p)
        validate_resources(r, p)
    notes = []

    def record(name, passed, kind, detail):
        notes.append(
            dict(
                mode=mode,
                check=name,
                result="PASS"
                if passed
                else "WARN"
                if old or kind == "business_risk"
                else "FAIL",
                classification="ok" if passed else "historical_issue" if old else kind,
                detail=detail,
            )
        )

    v = p.set_index("sku_id").unit_volume
    d = p.get("reference_weekly_demand")
    for k in ["currency", "capacity_unit", "time_unit"]:
        record(
            k,
            p[k].nunique() == 1 and r[k].eq(p[k].iloc[0]).all(),
            "configuration_error",
            p[k].iloc[0],
        )
    record(
        "quantity",
        p.quantity_unit.nunique() == 1
        and inv.quantity_unit.eq(p.quantity_unit.iloc[0]).all(),
        "data_error",
        p.quantity_unit.iloc[0],
    )
    record(
        "price_above_cost",
        (p.selling_price_reference > p.purchase_cost).all(),
        "business_risk",
        "正单位毛利",
    )
    costs = [
        "purchase_cost",
        "selling_price_reference",
        "holding_cost",
        "backorder_cost",
        "fixed_order_cost",
        "lost_sales_penalty",
    ]
    record(
        "cost_fields",
        p[costs].notna().all().all(),
        "data_error",
        "历史无失销成本" if old else "检查全部单价及费用",
    )
    if old:
        rate = (52 * p.holding_cost / p.purchase_cost).mean()
        record(
            "annual_rate",
            rate < 1,
            "business_risk",
            f"实际舍入后简单年化均值 {rate:.6f}",
        )
    elif "annual_holding_rate" in p:
        record(
            "annual_rate",
            np.allclose(
                p.holding_cost * 52,
                p.purchase_cost * p.annual_holding_rate,
                rtol=1e-12,
                atol=1e-12,
            ),
            "configuration_error",
            "年率除以52",
        )
    else:
        record(
            "weekly_input",
            p.time_unit.eq("week").all(),
            "configuration_error",
            "直接提供周费",
        )
    lot = p.minimum_order_quantity if old else minimum_lot(p)
    record(
        "order_multiple",
        not old
        and np.allclose(lot / p.order_multiple, (lot / p.order_multiple).round())
        and (lot >= p.minimum_order_quantity).all(),
        "configuration_error",
        "历史无倍数"
        if old
        else f"向上对齐包装 {(lot > p.minimum_order_quantity).sum()} 项",
    )
    record(
        "lead_time",
        p.lead_time.ge(1).all() and p.lead_time.mod(1).eq(0).all(),
        "configuration_error",
        "整周期",
    )
    fit = lot * p.unit_volume <= r.warehouse_capacity.min() + 1e-9
    record(
        "single_lot_fits",
        fit.all(),
        "business_risk",
        "超限 " + ",".join(p.sku_id[~fit]),
    )
    feasible = [
        int(
            (
                (lot * p.purchase_cost <= a.purchasing_budget + 1e-9)
                & (lot * p.unit_volume <= a.warehouse_capacity + 1e-9)
            ).sum()
        )
        for a in r.drop_duplicates(
            ["purchasing_budget", "warehouse_capacity"]
        ).itertuples()
    ]
    record(
        "at_least_one_order",
        min(feasible) > 0,
        "business_risk",
        f"最少可单独采购 {min(feasible)} 种",
    )
    if d is not None:
        spend = math.fsum(d * p.purchase_cost)
        record(
            "coverage",
            spend > 0 and r.purchasing_budget.min() >= spend - 1e-9,
            "business_risk",
            f"最低预算 {r.purchasing_budget.min()} / 参考需要 {spend}",
        )
        record(
            "nonzero_reference", d.gt(0).all(), "business_risk", "零均值对应比例留空"
        )
    record(
        "opening_nonnegative",
        (inv[["on_hand", "backorders"]] >= 0).all().all(),
        "data_error",
        "非负库存和欠交",
    )
    used = math.fsum(inv.on_hand * inv.sku_id.map(v))
    due = 0
    if pipeline is not None:
        t = inv.as_of_period.iloc[0]
        record(
            "pipeline_dates",
            ((pipeline.order_period < t) & (pipeline.arrival_period >= t)).all(),
            "data_error",
            "下单期 < t <= 到货期",
        )
        now = pipeline[pipeline.arrival_period == t]
        due = math.fsum(now.remaining_quantity * now.sku_id.map(v))
    cap = r.warehouse_capacity.iloc[0]
    record(
        "opening_capacity",
        used + due <= cap + 1e-9,
        "configuration_error",
        f"{used}+{due} / {cap}",
    )
    return pd.DataFrame(notes)


def metrics(mode, p, r, inv):
    d = p.reference_weekly_demand
    spend = math.fsum(p.purchase_cost * d)
    volume = math.fsum(p.unit_volume * d)
    budget = r.purchasing_budget.iloc[0]

    def ratio(a, b):
        return a / b if b else np.nan

    return dict(
        mode=mode,
        sku_count=len(p),
        reference_units=d.sum(),
        reference_spend=spend,
        budget=budget,
        budget_coverage=ratio(budget, spend),
        reference_volume=volume,
        capacity=r.warehouse_capacity.iloc[0],
        capacity_weeks=ratio(r.warehouse_capacity.iloc[0], volume),
        mean_margin=(1 - p.purchase_cost / p.selling_price_reference).mean(),
        mean_annual_holding=(p.holding_cost * 52 / p.purchase_cost).mean(),
        fixed_to_spend=ratio(p.fixed_order_cost.sum(), spend),
        moq_to_demand=ratio(p.minimum_order_quantity.sum(), d.sum()),
        on_hand=inv.on_hand.sum(),
        on_hand_weeks=ratio(inv.on_hand.sum(), d.sum()),
        in_transit=inv.in_transit.sum(),
        backorders=inv.backorders.sum(),
        structural_shortfall=budget < spend - 1e-9,
    )
