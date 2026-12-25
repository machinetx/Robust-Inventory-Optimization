"""Build start-of-period, pre-receipt stock, never truncate a shortfall."""

from math import ceil
import pandas as pd
from .contracts import require, Snapshot, PIPE, minimum_lot
from .validation import require_opening


def initialize(cfg, p, r):
    opts = cfg["initialization"]
    mode = opts["mode"]
    require(mode in ["cold", "warm"], "使用 custom() 导入企业初态")
    require(
        opts["on_hand_weeks"] >= 0
        and (mode == "cold" or opts["pipeline_weeks_per_order"] > 0),
        "非法初期覆盖周数",
    )
    t = int(r.period_id.min())
    require(
        p.as_of_period.eq(t).all() and p.latest_source_period.lt(t).all(),
        "基准期与历史不一致",
    )
    stock = []
    pipeline = []
    for row, lot in zip(p.itertuples(), minimum_lot(p)):
        d = row.reference_weekly_demand
        hand = ceil(d * opts["on_hand_weeks"])
        stock.append(
            dict(
                sku_id=row.sku_id,
                on_hand=hand,
                backorders=0,
                as_of_period=t,
                quantity_unit=row.quantity_unit,
            )
        )
        if mode == "warm" and d > 0:
            multiple = row.order_multiple
            q = int(
                max(
                    lot,
                    ceil(opts["pipeline_weeks_per_order"] * d / multiple) * multiple,
                )
            )
            for due in range(t, t + int(row.lead_time)):
                pipeline.append(
                    [
                        f"warm-{row.sku_id}-{due}",
                        row.sku_id,
                        due - int(row.lead_time),
                        due,
                        q,
                        q,
                        row.quantity_unit,
                    ]
                )
    s = Snapshot(
        p, r, pd.DataFrame(stock), pd.DataFrame(pipeline, columns=PIPE), t, cfg["store"]
    ).checked()
    require_opening(s)
    return s
