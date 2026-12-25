"""Receipt events retain original commitments even after repeated deferral."""

from dataclasses import dataclass, replace
from math import floor
from .state import State, Order, EPS, volume, check


@dataclass(frozen=True, slots=True)
class Receipt:
    order: Order
    received: float
    deferred: float
    periods_late: int
    delay_if_deferred: int
    fragment_skipped: bool


def receive(s, products, index, capacity):
    hand = list(s.on_hand)
    free = capacity - volume(products, hand)
    check(free >= -EPS, "opening stock exceeds capacity")
    due = [0] * len(hand)
    events = []
    pending = []
    for o in sorted(s.pipeline, key=lambda o: o.priority):
        if o.arrival_period > s.period:
            pending.append(o)
            continue
        j = index[o.sku_id]
        p = products[j]
        due[j] += o.remaining_quantity
        room = max(0, free) / p.unit_volume
        fit = room if p.is_divisible else floor(room)
        # Resolve binary round-off only at an exact unit boundary.
        if not p.is_divisible and 0 < (fit + 1) * p.unit_volume - free <= min(
            EPS, p.unit_volume * 1e-12
        ):
            fit += 1
        q = min(fit, o.remaining_quantity)
        hand[j] += q
        free -= q * p.unit_volume
        left = o.remaining_quantity - q
        late = s.period - o.arrival_period
        if left:
            pending.append(replace(o, remaining_quantity=left))
        events.append(
            Receipt(
                o,
                q,
                left,
                late,
                late + 1 if left else 0,
                bool(left and free > EPS and not p.is_divisible),
            )
        )
    check(volume(products, hand) <= capacity + EPS, "post-receipt capacity")
    paid = tuple(min(h, b) for h, b in zip(hand, s.backorders))
    decision = State(
        s.period,
        tuple(h - b for h, b in zip(hand, paid)),
        tuple(b - f for b, f in zip(s.backorders, paid)),
        tuple(pending),
    )
    return decision, tuple(events), tuple(due), paid
