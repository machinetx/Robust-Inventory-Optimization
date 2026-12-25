"""External economic evaluation at constant reference and acquisition prices."""

from dataclasses import dataclass
from math import fsum
from .state import LOST, scalar, check


@dataclass(frozen=True, slots=True)
class Money:
    opening_on_hand_value: float
    opening_pipeline_value: float
    closing_on_hand_value: float
    closing_pipeline_value: float
    realized_sales_revenue: float
    variable_procurement_cost: float
    fixed_order_cost: float
    holding_cost: float
    backorder_penalty: float
    additional_lost_sales_penalty: float
    cost_of_goods_sold: float
    realized_gross_margin: float
    unrealized_gross_margin: float | None
    operating_loss: float | None
    economic_profit: float


def account(products, flows, mode):
    def total(fn):
        return fsum(fn(p, x) for p, x in zip(products, flows, strict=True))

    oh0 = total(lambda p, x: p.purchase_cost * x.opening_on_hand)
    it0 = total(lambda p, x: p.purchase_cost * x.opening_pipeline)
    oh1 = total(lambda p, x: p.purchase_cost * x.closing_on_hand)
    it1 = total(lambda p, x: p.purchase_cost * x.closing_pipeline)
    rev = total(
        lambda p, x: p.selling_price_reference
        * (x.immediate_fulfillment + x.fulfilled_old_backorders)
    )
    cost = total(
        lambda p, x: p.purchase_cost
        * (x.immediate_fulfillment + x.fulfilled_old_backorders)
    )
    buy = total(lambda p, x: p.purchase_cost * x.ordered_quantity)
    fixed = total(lambda p, x: p.fixed_order_cost if x.ordered_quantity else 0)
    hold = total(lambda p, x: p.holding_cost * x.closing_on_hand)
    delay = total(lambda p, x: p.backorder_cost * x.closing_backorders)
    extra = total(lambda p, x: p.lost_sales_penalty * x.lost_sales)
    missed = loss = None
    if mode == LOST:
        missed = total(
            lambda p, x: (p.selling_price_reference - p.purchase_cost) * x.lost_sales
        )
        loss = missed + fixed + hold + extra
    profit = fsum([rev, -buy, -fixed, -hold, -delay, -extra, oh1, it1, -oh0, -it0])
    return Money(
        oh0,
        it0,
        oh1,
        it1,
        rev,
        buy,
        fixed,
        hold,
        delay,
        extra,
        cost,
        rev - cost,
        missed,
        loss,
        profit,
    )


@dataclass(frozen=True, slots=True)
class Terminal:
    terminal_on_hand_recovery_rate: float = 1.0
    terminal_pipeline_recovery_rate: float = 1.0
    terminal_backorder_reserve: float | None = None

    def __post_init__(self):
        for rate in (
            self.terminal_on_hand_recovery_rate,
            self.terminal_pipeline_recovery_rate,
        ):
            check(scalar(rate, "recovery") <= 1, "recovery > 1")
        if self.terminal_backorder_reserve is not None:
            scalar(self.terminal_backorder_reserve, "reserve")

    def close(self, products, ledger):
        def provision(rows, field):
            return fsum(
                getattr(x, field)
                * (
                    p.purchase_cost + p.backorder_cost
                    if self.terminal_backorder_reserve is None
                    else self.terminal_backorder_reserve
                )
                for p, x in zip(products, rows)
            )

        first, last = ledger[0], ledger[-1]
        a = provision(first.flows, "opening_backorders")
        b = provision(last.flows, "closing_backorders")
        dh = (
            1 - self.terminal_on_hand_recovery_rate
        ) * last.money.closing_on_hand_value
        di = (
            1 - self.terminal_pipeline_recovery_rate
        ) * last.money.closing_pipeline_value
        profit = fsum(r.money.economic_profit for r in ledger)
        return dict(
            opening_reserve=a,
            ending_reserve=b,
            on_hand_write_down=dh,
            pipeline_write_down=di,
            economic_profit=profit,
            terminal_adjusted_economic_profit=profit - dh - di + a - b,
        )
