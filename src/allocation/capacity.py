"""Forward-looking projected receiving capacity model (Task 3).

Never uses (warehouse_capacity - current_on_hand) as a hard ordering cap.
Accounts for current on-hand, backorders, existing pipeline (including already-deferred
orders), arrival periods, SKU lead times, visible historical demand, and FIFO priority.
Never accesses future actual demand.
"""

from collections import defaultdict
from dataclasses import replace
from math import floor, fsum
from ..decision_context import DecisionContext
from ..simulation.state import BACK, Order
from .contracts import EPS, AllocationConfig, CapacityWaveProjection


def _effective_capacity(context: DecisionContext, config: AllocationConfig) -> float:
    return float(context.resource_constraints.warehouse_capacity * config.capacity_buffer_ratio)


def _forecast_demand_vector(context: DecisionContext, aligned_inputs, config: AllocationConfig) -> tuple[float, ...]:
    if config.capacity_forecast_basis == "zero":
        return tuple(0.0 for _ in aligned_inputs)
    return tuple(float(context.historical_mean[idx]) for idx, _, _, _ in aligned_inputs)


def project_receiving_waves(
    context: DecisionContext,
    aligned_inputs,
    allocation_by_sku: dict[str, int | float],
    config: AllocationConfig,
) -> tuple[CapacityWaveProjection, ...]:
    """Deterministically simulate expected FIFO receiving across future arrival waves."""
    t = context.period
    cap = _effective_capacity(context, config)
    sku_to_pos = {sku: pos for pos, (_, sku, _, _) in enumerate(aligned_inputs)}
    products = tuple(prod for _, _, prod, _ in aligned_inputs)
    demand_rate = _forecast_demand_vector(context, aligned_inputs, config)

    # Initial decision-boundary state (already post-receipt & post-backlog for period t)
    on_hand = [float(context.current_inventory[idx]) for idx, _, _, _ in aligned_inputs]
    backorders = [float(context.current_backorders[idx]) for idx, _, _, _ in aligned_inputs]

    # Collect existing pipeline orders (deferred orders with arrival_period <= t retry at t+1)
    existing_orders = [replace(o) for o in context.pipeline_orders]

    # Build new orders for positive allocations (order_period = t, arrival_period = t + L_i)
    new_orders = []
    for _, sku, prod, _ in aligned_inputs:
        q = allocation_by_sku.get(sku, 0)
        if q > 0:
            new_orders.append(
                Order(f"p{t}/{sku}", sku, t, t + prod.lead_time, q, q)
            )

    # Determine horizon of waves to simulate
    arrival_periods = set()
    for o in existing_orders:
        arrival_periods.add(max(t + 1, o.arrival_period))
    for _, _, prod, _ in aligned_inputs:
        arrival_periods.add(t + prod.lead_time)
    if not arrival_periods:
        return ()
    max_tau = max(arrival_periods)

    # Track pending queues separately for clean attribution while executing unified FIFO
    # Note: every existing order has order_period < t, every new order has order_period == t.
    # For same arrival_period, existing orders strictly precede new orders under Phase 2 FIFO!
    pending_existing = list(existing_orders)
    pending_new = list(new_orders)
    new_ids = {o.order_id for o in pending_new}

    waves = []
    for tau in range(t + 1, max_tau + 1):
        # Step 1: Consume expected demand during period (tau - 1)
        for j, d in enumerate(demand_rate):
            fulfilled = min(on_hand[j], d)
            on_hand[j] -= fulfilled
            if config.fulfillment_mode == BACK:
                backorders[j] += d - fulfilled

        vol_before = fsum(products[j].unit_volume * on_hand[j] for j in range(len(products)))
        free = cap - vol_before

        # Step 2: Gather due orders (arrival_period <= tau) and sort by exact Phase 2 FIFO priority
        due_existing = [o for o in pending_existing if o.arrival_period <= tau]
        future_existing = [o for o in pending_existing if o.arrival_period > tau]
        due_new = [o for o in pending_new if o.arrival_period <= tau]
        future_new = [o for o in pending_new if o.arrival_period > tau]

        existing_due_vol = fsum(products[sku_to_pos[o.sku_id]].unit_volume * o.remaining_quantity for o in due_existing)
        new_due_vol = fsum(products[sku_to_pos[o.sku_id]].unit_volume * o.remaining_quantity for o in due_new)

        due_all = sorted(due_existing + due_new, key=lambda o: o.priority)
        existing_rec_vol = 0.0
        existing_def_vol = 0.0
        new_rec_vol = 0.0
        new_def_vol = 0.0
        carried_existing = []
        carried_new = []

        for o in due_all:
            j = sku_to_pos[o.sku_id]
            p = products[j]
            room = max(0.0, free) / p.unit_volume
            fit = room if p.is_divisible else floor(room)
            if not p.is_divisible and 0 < (fit + 1) * p.unit_volume - free <= min(EPS, p.unit_volume * 1e-12):
                fit += 1
            rec = min(fit, o.remaining_quantity)
            left = o.remaining_quantity - rec
            on_hand[j] += rec
            free -= rec * p.unit_volume
            rec_vol = rec * p.unit_volume
            left_vol = left * p.unit_volume
            if o.order_id in new_ids:
                new_rec_vol += rec_vol
                new_def_vol += left_vol
                if left > EPS:
                    carried_new.append(replace(o, remaining_quantity=left))
            else:
                existing_rec_vol += rec_vol
                existing_def_vol += left_vol
                if left > EPS:
                    carried_existing.append(replace(o, remaining_quantity=left))

        post_vol = fsum(products[j].unit_volume * on_hand[j] for j in range(len(products)))
        # Free space after existing orders alone (for diagnostics)
        free_after_existing = max(0.0, cap - vol_before - existing_rec_vol)
        overflow_full = max(0.0, vol_before + existing_due_vol + new_due_vol - cap)

        # Clear old backorders after receiving (Phase 2 sequence)
        if config.fulfillment_mode == BACK:
            for j in range(len(products)):
                paid = min(on_hand[j], backorders[j])
                on_hand[j] -= paid
                backorders[j] -= paid

        waves.append(
            CapacityWaveProjection(
                period=t,
                arrival_period=tau,
                capacity_limit=cap,
                projected_on_hand_before_receipts=vol_before,
                existing_due_volume=existing_due_vol,
                existing_received_volume=existing_rec_vol,
                existing_deferred_volume=existing_def_vol,
                new_order_volume=new_due_vol,
                new_received_volume=new_rec_vol,
                new_deferred_volume=new_def_vol,
                projected_post_receipt_volume=post_vol,
                projected_free_after_existing=free_after_existing,
                projected_overflow_if_full_receipt=overflow_full,
                is_capacity_feasible=(new_def_vol <= EPS),
            )
        )
        pending_existing = future_existing + carried_existing
        pending_new = future_new + carried_new

    return tuple(waves)


class ProjectedCapacityModel:
    """Reusable evaluator comparing candidate allocations against baseline (x=0) wave deferrals."""

    def __init__(self, context: DecisionContext, aligned_inputs, config: AllocationConfig):
        self.context = context
        self.aligned_inputs = aligned_inputs
        self.config = config
        zero_alloc = {sku: 0 for _, sku, _, _ in aligned_inputs}
        self.baseline_waves = project_receiving_waves(context, aligned_inputs, zero_alloc, config)
        self.baseline_existing_deferred = fsum(w.existing_deferred_volume for w in self.baseline_waves)
        self.free_by_wave = {
            w.arrival_period: w.projected_free_after_existing for w in self.baseline_waves
        }

    def evaluate(self, allocation_by_sku: dict[str, int | float]) -> tuple[bool, tuple[CapacityWaveProjection, ...]]:
        """Feasible iff no new order is deferred and no extra existing-order deferral is induced."""
        waves = project_receiving_waves(self.context, self.aligned_inputs, allocation_by_sku, self.config)
        new_def = fsum(w.new_deferred_volume for w in waves)
        exist_def = fsum(w.existing_deferred_volume for w in waves)
        ok = (new_def <= EPS) and (exist_def <= self.baseline_existing_deferred + EPS)
        return ok, waves

    def is_feasible(self, allocation_by_sku: dict[str, int | float]) -> bool:
        ok, _ = self.evaluate(allocation_by_sku)
        return ok

    def wave_free_margins(self, allocation_by_sku: dict[str, int | float]) -> dict[int, tuple[float, float]]:
        """Return {tau: (free_at_tau, min_free_from_tau_onward)} for exact O(1) fast-path screening."""
        _, waves = self.evaluate(allocation_by_sku)
        free_at = {w.arrival_period: max(0.0, w.capacity_limit - w.projected_post_receipt_volume) for w in waves}
        sorted_taus = sorted(free_at)
        suffix_min = {}
        running = float("inf")
        for tau in reversed(sorted_taus):
            running = min(running, free_at[tau])
            suffix_min[tau] = running
        return {tau: (free_at[tau], suffix_min[tau]) for tau in sorted_taus}

    def can_add(
        self,
        allocation_by_sku: dict[str, int | float],
        sku: str,
        delta: float,
        unit_volume: float,
        arrival_period: int,
        margins: dict[int, tuple[float, float]],
    ) -> bool:
        """Exact capacity feasibility check for adding delta to sku with O(1) fast accept/reject."""
        add_vol = delta * unit_volume
        free_here, min_from_here = margins.get(arrival_period, (0.0, 0.0))
        if add_vol > free_here + EPS:
            return False
        if add_vol <= min_from_here + EPS:
            return True
        return self.is_feasible(allocation_by_sku | {sku: allocation_by_sku[sku] + delta})

    def capacity_scaling_ratio(self, requests_by_sku: dict[str, int | float]) -> float:
        """Compute wave-wise proportional capacity ratio rho_cap in [0, 1] for R1."""
        t = self.context.period
        vol_by_wave = defaultdict(float)
        for _, sku, prod, _ in self.aligned_inputs:
            r = requests_by_sku.get(sku, 0)
            if r > 0:
                vol_by_wave[t + prod.lead_time] += prod.unit_volume * r
        rho = 1.0
        for tau, req_vol in vol_by_wave.items():
            if req_vol > EPS:
                avail = self.free_by_wave.get(tau, 0.0)
                rho = min(rho, max(0.0, avail) / req_vol)
        return min(1.0, max(0.0, rho))
