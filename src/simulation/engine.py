"""Finite state machine. Action proposals and demand revelation live outside it."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import fsum
from .state import LOST, BACK, EPS, State, Resource, Order, check, volume
from .receiving import receive, Receipt
from .accounting import account, Terminal, Money
from .audit import verify, Audit
from .metrics import summarize


@dataclass(frozen=True, slots=True)
class Flow:
    sku_id: str
    opening_on_hand: float
    opening_pipeline: float
    opening_backorders: float
    scheduled_arrivals: float
    received_quantity: float
    deferred_quantity: float
    fulfilled_old_backorders: float
    decision_inventory_position: float
    ordered_quantity: float
    new_demand: float
    immediate_fulfillment: float
    lost_sales: float
    new_backorders: float
    closing_on_hand: float
    closing_pipeline: float
    closing_backorders: float
    closing_inventory_position: float


@dataclass(frozen=True, slots=True)
class PeriodResult:
    resource: Resource
    opening: State
    decision: State
    closing: State
    receipts: tuple[Receipt, ...]
    submitted: tuple[Order, ...]
    flows: tuple[Flow, ...]
    money: Money
    audit: Audit


class Engine:
    def __init__(self, case, mode=LOST, terminal=Terminal()):
        check(mode in (LOST, BACK), "unknown fulfillment mode")
        self.case = case
        self.mode = mode
        self.terminal = terminal
        self.keys = case.keys
        self.index = {k: j for j, k in enumerate(self.keys)}
        self.reset()

    def _expect(self, phase):
        if self.phase != phase:
            raise RuntimeError(f"expected {phase}, found {self.phase}")

    def reset(self, initial_state=None):
        s = self.case.normalize(
            self.case.initial if initial_state is None else initial_state
        )
        check(
            self.mode == BACK or not any(s.backorders),
            "lost_sales rejects opening backlog",
        )
        check(
            volume(self.case.products, s.on_hand)
            <= self.case.resources[0].warehouse_capacity + EPS,
            "opening stock exceeds capacity",
        )
        self._state = s
        self._seen = {o.order_id for o in s.pipeline}
        self._ledger = []
        self._final = None
        self.phase = "ready"
        return s

    def get_state(self):
        return self._state

    def get_ledger(self):
        return tuple(self._ledger)

    def begin_period(self, period):
        self._expect("ready")
        check(
            type(period) is int
            and period == self._state.period
            and len(self._ledger) < len(self.case.resources),
            "invalid period or resource horizon",
        )
        resource = self.case.resources[len(self._ledger)]
        self._opening = self._state
        self._decision, self._events, self._due, self._old = receive(
            self._opening, self.case.products, self.index, resource.warehouse_capacity
        )
        self._state = self._decision
        self.resource = resource
        self.phase = "decision"
        return self._decision

    def submit_orders(self, plan):
        self._expect("decision")
        check(
            isinstance(plan, (Mapping, list, tuple)),
            "expected mapping or sequence of pairs",
        )
        proposed = {}
        for pair in plan.items() if isinstance(plan, Mapping) else plan:
            check(
                isinstance(pair, (tuple, list)) and len(pair) == 2,
                "expected (sku, quantity)",
            )
            k, x = pair
            check(
                isinstance(k, str) and k in self.index and k not in proposed,
                f"unknown or duplicate SKU {k}",
            )
            proposed[k] = self.case.products[self.index[k]].quantity(x, True)
        quantities = tuple(proposed.get(k, 0) for k in self.keys)
        value = fsum(
            p.purchase_cost * q for p, q in zip(self.case.products, quantities)
        )
        check(
            value <= self.resource.purchasing_budget + EPS, f"budget exceeded: {value}"
        )
        t = self.resource.period_id
        orders = tuple(
            Order(f"p{t}/{p.sku_id}", p.sku_id, t, t + p.lead_time, q, q)
            for p, q in zip(self.case.products, quantities)
            if q
        )
        check(not any(o.order_id in self._seen for o in orders), "duplicate order ID")
        self._submitted = orders
        self._quantities = quantities
        self._state = replace(self._decision, pipeline=self._decision.pipeline + orders)
        self._seen.update(o.order_id for o in orders)
        self.phase = "committed"
        return orders

    def settle_period(self, realized_demand):
        self._expect("committed")
        check(
            isinstance(realized_demand, Mapping)
            and set(realized_demand) == self.index.keys(),
            "demand must cover exactly the SKU set",
        )
        a, b = self._opening, self._decision
        initial = a.transit(self.keys)
        pos = b.position(self.keys)
        remaining = self._state.transit(self.keys)
        accepted = dict.fromkeys(self.keys, 0)
        deferred = dict.fromkeys(self.keys, 0)
        for event in self._events:
            k = event.order.sku_id
            accepted[k] += event.received
            deferred[k] += event.deferred
        rows = []
        for i, p in enumerate(self.case.products):
            d = p.quantity(realized_demand[p.sku_id])
            f = min(d, b.on_hand[i])
            lost, new = (d - f, 0) if self.mode == LOST else (0, d - f)
            h = b.on_hand[i] - f
            debt = b.backorders[i] + new
            received = accepted[p.sku_id]
            rows.append(
                Flow(
                    p.sku_id,
                    a.on_hand[i],
                    initial[i],
                    a.backorders[i],
                    self._due[i],
                    received,
                    deferred[p.sku_id],
                    self._old[i],
                    pos[i],
                    self._quantities[i],
                    d,
                    f,
                    lost,
                    new,
                    h,
                    remaining[i],
                    debt,
                    h + remaining[i] - debt,
                )
            )
        closing = State(
            a.period + 1,
            tuple(x.closing_on_hand for x in rows),
            tuple(x.closing_backorders for x in rows),
            self._state.pipeline,
        )
        flows = tuple(rows)
        money = account(self.case.products, flows, self.mode)
        audit = verify(
            self.case.products,
            self.resource,
            self.mode,
            a,
            b,
            closing,
            self._events,
            self._submitted,
            flows,
            money,
        )
        result = PeriodResult(
            self.resource,
            a,
            b,
            closing,
            self._events,
            self._submitted,
            flows,
            money,
            audit,
        )
        self._ledger.append(result)
        self._state = closing
        self.phase = "ready"
        return result

    def finalize(self):
        if self._final is None:
            self._expect("ready")
            check(self._ledger, "no settled period")
            self._final = summarize(self.case, self._ledger, self.terminal)
            self.phase = "final"
        return self._final.copy()
