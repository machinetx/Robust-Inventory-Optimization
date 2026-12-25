"""Immutable execution contracts. Vectors follow sorted SKU identifiers."""

from dataclasses import dataclass, replace
from math import ceil, fsum, isfinite
from numbers import Real, Integral

EPS = 1e-9
MONEY_EPS = 1e-8
LOST = "lost_sales"
BACK = "backorder"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def scalar(x, name, integer=False, positive=False):
    check(
        isinstance(x, Real)
        and not isinstance(x, bool)
        and isfinite(x)
        and (x > 0 if positive else x >= 0),
        f"{name}: invalid value {x!r}",
    )
    if integer:
        check(x == int(x), f"{name}: integer required")
        return int(x)
    return float(x)


@dataclass(frozen=True, slots=True)
class Product:
    sku_id: str
    purchase_cost: float
    selling_price_reference: float
    holding_cost: float = 0
    backorder_cost: float = 0
    lost_sales_penalty: float = 0
    fixed_order_cost: float = 0
    minimum_order_quantity: float = 0
    order_multiple: float = 1
    lead_time: int = 1
    unit_volume: float = 1
    is_divisible: bool = False

    def __post_init__(self):
        check(type(self.sku_id) is str and self.sku_id.strip(), "invalid SKU")
        check(type(self.is_divisible) is bool, "invalid divisibility")
        for k in ("purchase_cost", "selling_price_reference", "unit_volume"):
            scalar(getattr(self, k), k, positive=True)
        for k in (
            "holding_cost",
            "backorder_cost",
            "lost_sales_penalty",
            "fixed_order_cost",
        ):
            scalar(getattr(self, k), k)
        scalar(self.minimum_order_quantity, "MOQ", not self.is_divisible)
        scalar(self.order_multiple, "multiple", not self.is_divisible, True)
        check(
            type(self.lead_time) is int and self.lead_time >= 1,
            "lead_time must be integer >= 1",
        )

    def quantity(self, q, lot=False):
        q = scalar(q, self.sku_id, not self.is_divisible)
        if q and lot:
            check(q >= self.minimum_order_quantity, f"{self.sku_id}: MOQ")
            if self.is_divisible:
                n = q / self.order_multiple
                valid = isfinite(n) and round(n) > 0 and abs(n - round(n)) <= EPS
            else:
                valid = q % int(self.order_multiple) == 0
            check(valid, f"{self.sku_id}: order_multiple")
        return q


@dataclass(frozen=True, slots=True)
class Resource:
    period_id: int
    purchasing_budget: float
    warehouse_capacity: float

    def __post_init__(self):
        check(type(self.period_id) is int and self.period_id >= 1, "invalid period")
        scalar(self.purchasing_budget, "budget")
        scalar(self.warehouse_capacity, "capacity", positive=True)


@dataclass(frozen=True, slots=True)
class Order:
    order_id: str
    sku_id: str
    order_period: int
    arrival_period: int
    order_quantity: float
    remaining_quantity: float

    @property
    def priority(self):
        return (self.arrival_period, self.order_period, self.sku_id, self.order_id)


@dataclass(frozen=True, slots=True)
class State:
    period: int
    on_hand: tuple
    backorders: tuple
    pipeline: tuple[Order, ...]

    def transit(self, keys):
        totals = dict.fromkeys(keys, 0)
        for o in self.pipeline:
            totals[o.sku_id] += o.remaining_quantity
        return tuple(totals[k] for k in keys)

    def position(self, keys):
        return tuple(
            a + b - c
            for a, b, c in zip(
                self.on_hand, self.transit(keys), self.backorders, strict=True
            )
        )


@dataclass(frozen=True, slots=True)
class Scenario:
    store_id: str
    products: tuple[Product, ...]
    resources: tuple[Resource, ...]
    initial: State
    quantity_unit: str = "item"
    currency: str = "USD"
    capacity_unit: str = "standard_slot"
    time_unit: str = "week"

    @property
    def keys(self):
        return tuple(p.sku_id for p in self.products)

    def __post_init__(self):
        check(
            all(
                type(x) is str and x.strip()
                for x in (
                    self.store_id,
                    self.quantity_unit,
                    self.currency,
                    self.capacity_unit,
                    self.time_unit,
                )
            ),
            "invalid identifiers/units",
        )
        check(
            type(self.products) is tuple
            and self.products
            and tuple(sorted(set(self.keys))) == self.keys,
            "empty, duplicate or unsorted SKU",
        )
        check(
            type(self.resources) is tuple
            and self.resources
            and all(
                r.period_id == self.initial.period + j
                for j, r in enumerate(self.resources)
            ),
            "resource timeline",
        )
        check(
            all(
                (self.quantity_unit != "item" or not p.is_divisible)
                and (self.quantity_unit != "scaled_sales_unit" or p.is_divisible)
                for p in self.products
            ),
            "quantity unit mismatch",
        )
        object.__setattr__(self, "initial", self.normalize(self.initial))

    def normalize(self, s):
        check(
            type(s.period) is int and s.period == self.resources[0].period_id,
            "wrong opening period",
        )

        def vector(xs):
            return tuple(p.quantity(x) for p, x in zip(self.products, xs, strict=True))

        sku = dict(zip(self.keys, self.products))
        orders = []
        seen = set()
        for o in s.pipeline:
            check(
                type(o.order_id) is str
                and o.order_id.strip()
                and o.order_id not in seen
                and o.sku_id in sku,
                "duplicate or invalid initial order",
            )
            seen.add(o.order_id)
            check(
                all(
                    isinstance(x, Integral) and not isinstance(x, bool)
                    for x in (o.order_period, o.arrival_period)
                )
                and 1 <= o.order_period < s.period <= o.arrival_period,
                "invalid opening dates",
            )
            p = sku[o.sku_id]
            q = p.quantity(o.order_quantity, True)
            left = p.quantity(o.remaining_quantity)
            check(0 < left <= q, "invalid residual")
            orders.append(replace(o, order_quantity=q, remaining_quantity=left))
        return State(
            s.period,
            vector(s.on_hand),
            vector(s.backorders),
            tuple(sorted(orders, key=lambda o: o.priority)),
        )

    @classmethod
    def from_snapshot(cls, snapshot):
        s = snapshot.checked()

        def project(model, row):
            return model(**{k: getattr(row, k) for k in model.__dataclass_fields__})

        ps = tuple(
            project(Product, r) for r in s.products.sort_values("sku_id").itertuples()
        )
        rs = tuple(
            project(Resource, r)
            for r in s.resources.itertuples()
            if r.period_id >= s.as_of_period
        )
        i = s.inventory.sort_values("sku_id")
        state = State(
            int(s.as_of_period),
            tuple(i.on_hand),
            tuple(i.backorders),
            tuple(project(Order, r) for r in s.pipeline.itertuples()),
        )
        meta = s.products.iloc[0]
        return cls(
            s.store_id,
            ps,
            rs,
            state,
            meta.quantity_unit,
            meta.currency,
            meta.capacity_unit,
            meta.time_unit,
        )


def volume(products, stock):
    return fsum(p.unit_volume * q for p, q in zip(products, stock, strict=True))


def alternative_opening(case, capacity):
    """Explicit scenario fork. Remove only pre-start stock in reverse SKU order."""
    s = case.normalize(case.initial)
    hand = list(s.on_hand)
    adjustments = []
    for j in reversed(range(len(hand))):
        excess = volume(case.products, hand) - capacity
        if excess <= EPS:
            break
        p = case.products[j]
        need = excess / p.unit_volume
        cut = min(hand[j], need if p.is_divisible else ceil(need))
        hand[j] -= cut
        if cut:
            adjustments.append((p.sku_id, -cut, -cut * p.purchase_cost))
    rs = tuple(replace(r, warehouse_capacity=capacity) for r in case.resources)
    return replace(case, resources=rs, initial=replace(s, on_hand=tuple(hand))), tuple(
        adjustments
    )
