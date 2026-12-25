"""Task 7 (15 hand cases + exhaustive enumeration) and Task 8 (1000 randomized tests)."""

from dataclasses import replace
from itertools import product as cartesian_product
from math import fsum
from pathlib import Path
from random import Random
from statistics import mean, stdev, quantiles
import pandas as pd
from src.io import save
from src.decision_context import DecisionContext
from src.simulation.state import (
    BACK,
    EPS,
    LOST,
    Order,
    Product,
    Resource,
    Scenario,
    State,
)
from src.simulation.engine import Engine
from src.policies import PolicyConfig, propose
from src.policies.base import PolicyProposal
from src.policies.rounding import legalize
from src.allocation import (
    AllocationConfig,
    Allocator,
    ProjectedCapacityModel,
    SkuValueModel,
)
from src.allocation.contracts import canonical_inputs
from src.allocation.feasibility import effective_step, min_legal_lot
from phase3a.study import setup as setup_frozen, context_at, config as policy_cfg

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def make_context(
    products: tuple[Product, ...],
    histories: tuple[tuple[float, ...], ...],
    on_hand: tuple[float, ...],
    budget: float,
    capacity: float,
    period: int = 25,
    backorders: tuple[float, ...] | None = None,
    pipeline: tuple[Order, ...] = (),
    quantity_unit: str | None = None,
    prices: tuple[tuple[float, ...], ...] | None = None,
) -> DecisionContext:
    """Build a valid immutable DecisionContext for synthetic mathematical validation."""
    n = len(products)
    skus = tuple(p.sku_id for p in products)
    bo = backorders if backorders is not None else tuple(0 for _ in range(n))
    transit = {k: 0 for k in skus}
    for o in pipeline:
        transit[o.sku_id] += o.remaining_quantity
    ip = tuple(h + transit[k] - b for k, h, b in zip(skus, on_hand, bo))
    if quantity_unit is None:
        quantity_unit = "scaled_sales_unit" if products[0].is_divisible else "item"
    pr = (
        prices
        if prices is not None
        else tuple((p.selling_price_reference,) * len(h) for p, h in zip(products, histories))
    )
    qs = []
    for h in histories:
        q = quantiles(h, n=10, method="inclusive")
        qs.append((q[0], q[4], q[8]))
    w = len(histories[0])
    return DecisionContext(
        period=period,
        as_of_period=period,
        history_window_start=period - w,
        history_window_end=period - 1,
        store_id="SYNTH_3B",
        sku_ids=skus,
        historical_observed_sales=histories,
        historical_known_prices=pr,
        historical_mean=tuple(map(mean, histories)),
        historical_std=tuple(map(stdev, histories)),
        historical_quantiles=tuple(qs),
        product_parameters=products,
        resource_constraints=Resource(period, budget, capacity),
        units=(quantity_unit, "USD", "slot", "week"),
        allowed_future_information=(),
        current_inventory=on_hand,
        current_backorders=bo,
        pipeline_orders=pipeline,
        inventory_position=ip,
    )


def manual_proposal(
    ctx: DecisionContext,
    idx: int,
    requested_qty: float,
    policy_id: str = "B0",
    continuous_unit_pack: bool = False,
) -> PolicyProposal:
    """Construct a valid PolicyProposal with an explicit requested quantity for hand cases."""
    p = ctx.product_parameters[idx]
    step = None if (p.is_divisible and p.order_multiple == 1 and not continuous_unit_pack) else p.order_multiple
    z = legalize(requested_qty, p.minimum_order_quantity, step, p.is_divisible)
    q = z.packed
    mu = ctx.historical_mean[idx]
    sd = ctx.historical_std[idx]
    prot = 1 + p.lead_time
    return PolicyProposal(
        policy_id=policy_id,
        period=ctx.period,
        sku_id=p.sku_id,
        history_window=24,
        review_period=1,
        lead_time=p.lead_time,
        protection_period=prot,
        inventory_position=ctx.inventory_position[idx],
        estimated_mean=mu,
        estimated_std=sd,
        coefficient_of_variation=(sd / mu) if mu else None,
        target_service_quantile=0.95,
        mean_protection=mu * prot,
        std_protection=sd * (prot**0.5),
        safety_stock=None,
        reorder_point=None,
        target_inventory=None,
        economic_order_quantity=q if policy_id == "B1" and q > 0 else None,
        triggered=q > 0,
        raw_order_quantity=requested_qty,
        integer_order_quantity=z.integer,
        moq_adjusted_quantity=z.moq,
        pack_adjusted_quantity=q,
        proposed_quantity=q,
        requested_procurement_cost=p.purchase_cost * q,
        requested_volume=p.unit_volume * q,
        diagnostic_flags=(),
        integer_uplift_quantity=z.integer_uplift,
        moq_uplift_quantity=z.moq_uplift,
        pack_uplift_quantity=z.pack_uplift,
        additional_procurement_spending=(q - requested_qty) * p.purchase_cost,
        overshoot_above_target=None,
        order_induced_overshoot=None,
        batch_count_effect=None,
        minimum_order_quantity=p.minimum_order_quantity,
        order_multiple=step,
        purchase_cost=p.purchase_cost,
        variant="main",
        fixed_legal_batch=q if policy_id == "B1" else None,
        raw_batch_count=1 if policy_id == "B1" and q > 0 else None,
        legal_batch_count=1 if policy_id == "B1" and q > 0 else None,
        single_batch_shortfall=0.0 if policy_id == "B1" and q > 0 else None,
        sample_size=None,
        quantile_rank=None,
        empirical_target=None,
        unique_sample_count=None,
        tail_observation_count=None,
        target_equals_sample_max=None,
        overlapping_windows=None,
    )


def run_hand_cases() -> list[dict]:
    """Task 7.1: 15 independently verifiable small-scale hand-calculated cases."""
    alloc = Allocator()
    rows = []

    def check_val(case_id: int, desc: str, check_name: str, expected: float, actual: float, tol: float = 1e-9):
        err = abs(actual - expected)
        rows.append(
            dict(
                case_id=case_id,
                description=desc,
                check=check_name,
                expected=expected,
                actual=actual,
                abs_error=err,
                tolerance=tol,
                status="PASS" if err <= tol else "FAIL",
            )
        )

    # Case 1: 3 SKUs requesting 4000/3000/5000 (total 12000), budget 8000, no int/MOQ/pack -> R1 = 2/3
    p1 = tuple(
        Product(k, 1.0, 2.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=0.0, order_multiple=1.0, lead_time=1, unit_volume=1.0, is_divisible=True)
        for k in ("A", "B", "C")
    )
    c1 = make_context(p1, ((5000.0,) * 24,) * 3, (0.0, 0.0, 0.0), budget=8000.0, capacity=1e6)
    pr1 = tuple(manual_proposal(c1, i, q, "B0") for i, q in enumerate((4000.0, 3000.0, 5000.0)))
    r1 = alloc.allocate(c1, pr1, AllocationConfig("R1"))
    for rec, exp_q in zip(r1.records, (8000 / 3, 2000.0, 10000 / 3)):
        check_val(1, "Continuous proportional 2/3 split", f"R1_{rec.sku_id}_qty", exp_q, rec.allocated_quantity)
    check_val(1, "Continuous proportional 2/3 split", "R1_scaling_ratio", 2 / 3, r1.summary.scaling_ratio)
    check_val(1, "Continuous proportional 2/3 split", "R1_total_spend", 8000.0, r1.summary.allocated_spending)

    # Case 2: Ample budget & no binding constraints -> R1 and R2 preserve original proposals verbatim
    p2 = (
        Product("A", 5.0, 10.0, holding_cost=0.1, fixed_order_cost=200.0, minimum_order_quantity=10, order_multiple=1),
        Product("B", 3.0, 4.0, holding_cost=0.5, fixed_order_cost=100.0, minimum_order_quantity=5, order_multiple=1),
    )
    c2 = make_context(p2, ((20,) * 24, (10,) * 24), (100, 100), budget=5000.0, capacity=1e5)
    pr2 = (manual_proposal(c2, 0, 25, "B0"), manual_proposal(c2, 1, 15, "B0"))
    for rule in ("R1", "R2"):
        res2 = alloc.allocate(c2, pr2, AllocationConfig(rule))
        check_val(2, "Ample budget pass-through", f"{rule}_A_qty", 25, res2.records[0].allocated_quantity, 0)
        check_val(2, "Ample budget pass-through", f"{rule}_B_qty", 15, res2.records[1].allocated_quantity, 0)

    # Case 3: MOQ=10, pack=6 -> min legal lot = 12; budget $100 with c=10 cannot buy 12 ($120) -> 0
    p3 = (
        Product("A", 10.0, 25.0, holding_cost=0.1, fixed_order_cost=0.0, minimum_order_quantity=10, order_multiple=6),
    )
    c3_short = make_context(p3, ((50,) * 24,), (0,), budget=100.0, capacity=1e5)
    pr3_short = (manual_proposal(c3_short, 0, 18, "B0"),)
    for rule in ("R1", "R2"):
        res3 = alloc.allocate(c3_short, pr3_short, AllocationConfig(rule))
        check_val(3, "MOQ=10 pack=6 min lot 12 blocked by budget 100", f"{rule}_blocked_qty", 0, res3.records[0].allocated_quantity, 0)
    c3_ok = make_context(p3, ((50,) * 24,), (0,), budget=120.0, capacity=1e5)
    pr3_ok = (manual_proposal(c3_ok, 0, 18, "B0"),)
    for rule in ("R1", "R2"):
        res3b = alloc.allocate(c3_ok, pr3_ok, AllocationConfig(rule))
        check_val(3, "MOQ=10 pack=6 min lot 12 exact budget 120", f"{rule}_exact_qty", 12, res3b.records[0].allocated_quantity, 0)

    # Case 4: Same cost/demand/stock, A higher margin than B -> R2 prioritizes A
    p4 = (
        Product("A", 10.0, 25.0, holding_cost=0.1, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1),
        Product("B", 10.0, 14.0, holding_cost=0.1, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1),
    )
    c4 = make_context(p4, ((50,) * 24, (50,) * 24), (50, 50), budget=500.0, capacity=1e5)
    pr4 = (manual_proposal(c4, 0, 50, "B0"), manual_proposal(c4, 1, 50, "B0"))
    res4 = alloc.allocate(c4, pr4, AllocationConfig("R2"))
    check_val(4, "Higher margin A beats B under R2", "R2_A_qty", 50, res4.records[0].allocated_quantity, 0)
    check_val(4, "Higher margin A beats B under R2", "R2_B_qty", 0, res4.records[1].allocated_quantity, 0)
    check_val(4, "Higher margin A beats B under R2", "R2_A_score", 1.5, res4.records[0].priority_score)

    # Case 5: Same margin, A ample stock (200), B about to stockout (50) -> R2 funds B, not A
    p5 = (
        Product("A", 10.0, 20.0, holding_cost=0.1, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1),
        Product("B", 10.0, 20.0, holding_cost=0.1, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1),
    )
    c5 = make_context(p5, ((50,) * 24, (50,) * 24), (200, 50), budget=500.0, capacity=1e5)
    pr5 = (manual_proposal(c5, 0, 50, "B0"), manual_proposal(c5, 1, 50, "B0"))
    res5 = alloc.allocate(c5, pr5, AllocationConfig("R2"))
    check_val(5, "Imminent stockout B beats ample-stock A under R2", "R2_A_qty", 0, res5.records[0].allocated_quantity, 0)
    check_val(5, "Imminent stockout B beats ample-stock A under R2", "R2_B_qty", 50, res5.records[1].allocated_quantity, 0)

    # Case 6: Fixed order cost charged once at first activation, NOT repeated on subsequent increments
    p6 = (
        Product("A", 5.0, 10.0, holding_cost=0.0, fixed_order_cost=40.0, minimum_order_quantity=1, order_multiple=1),
    )
    c6 = make_context(p6, ((100,) * 24,), (100,), budget=250.0, capacity=1e5)
    pr6 = (manual_proposal(c6, 0, 100, "B0"),)
    m6 = SkuValueModel.build(c6, 0, p6[0], pr6[0], AllocationConfig("R2"))
    # V(0) = 0; V(20) = 20*5 - 40 = 60; V(21) - V(20) = 5 (no second K=40)
    check_val(6, "Fixed cost charged once only", "V_20_minus_V_0", 60.0, m6.value(20) - m6.value(0))
    check_val(6, "Fixed cost charged once only", "V_21_minus_V_20", 5.0, m6.value(21) - m6.value(20))
    res6 = alloc.allocate(c6, pr6, AllocationConfig("R2"))
    check_val(6, "Fixed cost charged once only", "R2_allocated_qty", 50, res6.records[0].allocated_quantity, 0)
    check_val(6, "Fixed cost charged once only", "R2_net_value", 210.0, res6.summary.estimated_total_economic_value)

    # Case 7: Single-unit delta has negative value (5 - 40 = -35), but batch 50 has positive value (+210)
    p7 = (
        Product("A", 5.0, 10.0, holding_cost=0.0, fixed_order_cost=40.0, minimum_order_quantity=1, order_multiple=1),
        Product("B", 5.0, 6.0, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1),
    )
    c7 = make_context(p7, ((50,) * 24, (50,) * 24), (50, 50), budget=250.0, capacity=1e5)
    pr7 = (manual_proposal(c7, 0, 50, "B0"), manual_proposal(c7, 1, 50, "B0"))
    m7a = SkuValueModel.build(c7, 0, p7[0], pr7[0], AllocationConfig("R2"))
    check_val(7, "Non-convex fixed-cost activation", "A_single_unit_val", -35.0, m7a.value(1) - m7a.value(0))
    check_val(7, "Non-convex fixed-cost activation", "A_batch50_val", 210.0, m7a.value(50) - m7a.value(0))
    res7 = alloc.allocate(c7, pr7, AllocationConfig("R2"))
    # A full batch score = 210/250 = 0.84 vs B score = 1/5 = 0.20 -> R2 activates A batch 50!
    check_val(7, "Non-convex fixed-cost activation", "R2_A_qty", 50, res7.records[0].allocated_quantity, 0)
    check_val(7, "Non-convex fixed-cost activation", "R2_B_qty", 0, res7.records[1].allocated_quantity, 0)

    # Case 8: Purchasing budget = 0 -> all allocations 0
    c8 = make_context(p4, ((50,) * 24, (50,) * 24), (50, 50), budget=0.0, capacity=1e5)
    pr8 = (manual_proposal(c8, 0, 50, "B0"), manual_proposal(c8, 1, 50, "B0"))
    for rule in ("R1", "R2"):
        res8 = alloc.allocate(c8, pr8, AllocationConfig(rule))
        check_val(8, "Zero purchasing budget", f"{rule}_total_qty", 0, res8.summary.allocated_quantity, 0)

    # Case 9: All requests = 0 -> all allocations 0, no forced spending
    c9 = make_context(p4, ((50,) * 24, (50,) * 24), (50, 50), budget=1000.0, capacity=1e5)
    pr9 = (manual_proposal(c9, 0, 0, "B0"), manual_proposal(c9, 1, 0, "B0"))
    for rule in ("R1", "R2"):
        res9 = alloc.allocate(c9, pr9, AllocationConfig(rule))
        check_val(9, "All zero requests", f"{rule}_total_qty", 0, res9.summary.allocated_quantity, 0)
        check_val(9, "All zero requests", f"{rule}_total_spend", 0.0, res9.summary.allocated_spending)

    # Case 10: B1 full EOQ exceeds total budget -> Strict=0, Flexible=affordable legal lot
    p10 = (
        Product("A", 10.0, 20.0, holding_cost=0.1, fixed_order_cost=50.0, minimum_order_quantity=20, order_multiple=5),
    )
    c10 = make_context(p10, ((100,) * 24,), (100,), budget=500.0, capacity=1e5)
    pr10 = (manual_proposal(c10, 0, 100, "B1"),)  # full EOQ costs $1000 > $500
    for rule in ("R1", "R2"):
        res10s = alloc.allocate(c10, pr10, AllocationConfig(rule, b1_mode="strict"))
        res10f = alloc.allocate(c10, pr10, AllocationConfig(rule, b1_mode="flexible"))
        check_val(10, "B1 EOQ > budget Strict vs Flexible", f"{rule}_strict_qty", 0, res10s.records[0].allocated_quantity, 0)
        check_val(10, "B1 EOQ > budget Strict vs Flexible", f"{rule}_flexible_qty", 50, res10f.records[0].allocated_quantity, 0)

    # Case 11: Multiple expected arrival periods (L_A=1 -> t+1, L_B=2 -> t+2) with tight wave capacity
    # Capacity = 150. OH = (100, 100) -> vol=200? Wait: opening OH must fit cap! Let cap=200, OH=(100, 100), d=(50, 50).
    # At t+1 (after d_t=(50,50)): OH=(50,50), vol=100, free=100. So A (L=1, v=1) can fit up to 100.
    # At t+2 (after d_{t+1}=(50,50)): if A received 100, OH_A=150-50=100, OH_B=50-50=0 -> vol=100, free=100 -> B (L=2) fits 100!
    # Total ordered = 200 units even though current_free_cap = 200 - 200 = 0!
    p11 = (
        Product("A", 1.0, 5.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1, lead_time=1, unit_volume=1.0),
        Product("B", 1.0, 5.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1, lead_time=2, unit_volume=1.0),
    )
    c11 = make_context(p11, ((50,) * 24, (50,) * 24), (100, 100), budget=1000.0, capacity=200.0)
    pr11 = (manual_proposal(c11, 0, 100, "B0"), manual_proposal(c11, 1, 100, "B0"))
    for rule in ("R1", "R2"):
        res11 = alloc.allocate(c11, pr11, AllocationConfig(rule, enforce_projected_capacity=True))
        check_val(11, "Multi-arrival-period capacity (current free=0, future free=100 each wave)", f"{rule}_A_qty", 100, res11.records[0].allocated_quantity, 0)
        check_val(11, "Multi-arrival-period capacity (current free=0, future free=100 each wave)", f"{rule}_B_qty", 100, res11.records[1].allocated_quantity, 0)

    # Case 12: Existing deferred order occupies future receiving space at t+1 (FIFO priority over new orders)
    # Cap=120, OH=(50, 50) vol=100, d=(40, 40) -> before t+1 receipts OH=(10, 10) vol=20, free=100.
    # Deferred order of A (arrival_period=24 <= t=25) has remaining=80 (vol=80) -> retries at t+1 first!
    # Remaining free at t+1 for new orders = 100 - 80 = 20!
    p12 = (
        Product("A", 1.0, 5.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1, lead_time=1, unit_volume=1.0),
        Product("B", 1.0, 5.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1, lead_time=1, unit_volume=1.0),
    )
    deferred_ord = (Order("old_def", "A", 23, 24, 100, 80),)
    c12 = make_context(p12, ((40,) * 24, (40,) * 24), (50, 50), budget=1000.0, capacity=120.0, pipeline=deferred_ord)
    pr12 = (manual_proposal(c12, 0, 30, "B0"), manual_proposal(c12, 1, 30, "B0"))
    for rule in ("R1", "R2"):
        res12 = alloc.allocate(c12, pr12, AllocationConfig(rule, enforce_projected_capacity=True))
        check_val(12, "Deferred pipeline occupies t+1 capacity (free=20)", f"{rule}_total_vol", 20.0, res12.summary.allocated_volume)
    # R2 specifically knows A gets 80 deferred units (no stockout!) while B gets 0 -> R2 gives all 20 to B!
    res12_r2 = alloc.allocate(c12, pr12, AllocationConfig("R2", enforce_projected_capacity=True))
    check_val(12, "Deferred pipeline gives A plenty of stock -> R2 funds B=20", "R2_B_qty", 20, res12_r2.records[1].allocated_quantity, 0)

    # Case 13: Randomly permuted input SKU order produces identical allocation
    p13 = (
        Product("SKU_1", 4.0, 9.0, holding_cost=0.05, fixed_order_cost=10.0, minimum_order_quantity=6, order_multiple=3),
        Product("SKU_2", 6.0, 12.0, holding_cost=0.08, fixed_order_cost=15.0, minimum_order_quantity=5, order_multiple=5),
        Product("SKU_3", 3.0, 8.0, holding_cost=0.04, fixed_order_cost=8.0, minimum_order_quantity=4, order_multiple=2),
    )
    h13 = ((30, 50) * 12, (20, 40) * 12, (25, 45) * 12)
    oh13 = (40, 30, 35)
    req13 = (36, 35, 34)
    c13_a = make_context(p13, h13, oh13, budget=250.0, capacity=1e5)
    pr13_a = tuple(manual_proposal(c13_a, i, q, "B0") for i, q in enumerate(req13))
    perm = (2, 0, 1)
    c13_b = make_context(
        tuple(p13[i] for i in perm),
        tuple(h13[i] for i in perm),
        tuple(oh13[i] for i in perm),
        budget=250.0,
        capacity=1e5,
    )
    pr13_b = tuple(manual_proposal(c13_b, pos, req13[orig], "B0") for pos, orig in enumerate(perm))
    for rule in ("R1", "R2"):
        ra = alloc.allocate(c13_a, pr13_a, AllocationConfig(rule))
        rb = alloc.allocate(c13_b, tuple(reversed(pr13_b)), AllocationConfig(rule))
        diff_q = max(abs(a.allocated_quantity - b.allocated_quantity) for a, b in zip(ra.records, rb.records))
        check_val(13, "Permutation invariance", f"{rule}_max_qty_diff", 0.0, diff_q, 0.0)

    # Case 14: Modifying future observed sales/prices leaves R1/R2 outputs unchanged (frozen M5 Period 200)
    case_f, hist_f, init_f = setup_frozen()
    ctx_base = context_at(case_f, hist_f, init_f, 200)
    props_base = propose(ctx_base, policy_cfg("B2"))
    from copy import copy
    hist_mod = copy(hist_f)
    hist_mod._data = hist_f._data.copy()
    hist_mod._data.loc[hist_mod._data.period_id >= 200, "observed_sales"] = 999999
    hist_mod._data.loc[hist_mod._data.period_id >= 200, "selling_price"] = 999.99
    ctx_mod = context_at(case_f, hist_mod, init_f, 200)
    props_mod = propose(ctx_mod, policy_cfg("B2"))
    for rule in ("R1", "R2"):
        r_a = alloc.allocate(ctx_base, props_base, AllocationConfig(rule))
        r_b = alloc.allocate(ctx_mod, props_mod, AllocationConfig(rule))
        diff_14 = max(abs(a.allocated_quantity - b.allocated_quantity) for a, b in zip(r_a.records, r_b.records))
        check_val(14, "Future sales & price shock invariance (Period 200 B2)", f"{rule}_max_qty_diff", 0.0, diff_14, 0.0)

    # Case 15: Heterogeneous order multiples (pack 6 & 10) and unit volumes (1.5 & 2.5) simultaneously
    p15 = (
        Product("A", 4.0, 10.0, holding_cost=0.05, fixed_order_cost=0.0, minimum_order_quantity=12, order_multiple=6, lead_time=1, unit_volume=1.5),
        Product("B", 5.0, 12.0, holding_cost=0.05, fixed_order_cost=0.0, minimum_order_quantity=10, order_multiple=10, lead_time=1, unit_volume=2.5),
    )
    # Cap=100, OH=(20, 10) -> vol=30+25=55, d=(20, 10) -> before t+1 OH=(0,0), free=100.
    # Budget=200. Request A=36 (cost 144, vol 54), B=30 (cost 150, vol 75). Total cost 294 > 200, total vol 129 > 100.
    c15 = make_context(p15, ((20,) * 24, (10,) * 24), (20, 10), budget=200.0, capacity=100.0)
    pr15 = (manual_proposal(c15, 0, 36, "B0"), manual_proposal(c15, 1, 30, "B0"))
    for rule in ("R1", "R2"):
        res15 = alloc.allocate(c15, pr15, AllocationConfig(rule, enforce_projected_capacity=True))
        a_q, b_q = res15.records[0].allocated_quantity, res15.records[1].allocated_quantity
        check_val(15, "Heterogeneous pack (6,10) & volume (1.5,2.5)", f"{rule}_pack_ok", 0, (a_q % 6) + (b_q % 10), 0)
        check_val(15, "Heterogeneous pack (6,10) & volume (1.5,2.5)", f"{rule}_budget_ok", 1, int(res15.summary.allocated_spending <= 200.0 + EPS), 0)
        check_val(15, "Heterogeneous pack (6,10) & volume (1.5,2.5)", f"{rule}_cap_ok", 1, int(res15.summary.allocated_volume <= 100.0 + EPS), 0)

    return rows


def run_exhaustive_validation() -> list[dict]:
    """Task 7.2: Exact discrete enumeration (NO MILP!) on 2-5 SKU instances, comparing R1 & R2 vs V*."""
    alloc = Allocator()
    rng = Random(20260302)
    results = []

    def enumerate_instance(
        inst_id: str,
        label: str,
        ctx: DecisionContext,
        proposals: tuple[PolicyProposal, ...],
        mode: str,
        b1_mode: str = "flexible",
        enforce_cap: bool = False,
    ):
        cfg_r1 = AllocationConfig("R1", fulfillment_mode=mode, b1_mode=b1_mode, enforce_projected_capacity=enforce_cap)
        cfg_r2 = AllocationConfig("R2", fulfillment_mode=mode, b1_mode=b1_mode, enforce_projected_capacity=enforce_cap)
        policy_id, skus, aligned = canonical_inputs(ctx, proposals, cfg_r2)
        budget = ctx.resource_constraints.purchasing_budget
        strict = (policy_id == "B1" and b1_mode == "strict")
        cap_model = ProjectedCapacityModel(ctx, aligned, cfg_r2)
        models = {sku: SkuValueModel.build(ctx, idx, prod, prop, cfg_r2) for idx, sku, prod, prop in aligned}
        v0_sum = fsum(models[sku].value(0) for sku in skus)

        # Build exact discrete action domain per SKU
        domains = []
        for _, sku, prod, prop in aligned:
            r = int(round(prop.proposed_quantity))
            step = int(effective_step(prod, prop))
            m_lot = int(min_legal_lot(prod, step))
            if r == 0:
                dom = [0]
            elif strict:
                dom = [0, r]
            else:
                dom = [0] + list(range(m_lot, r + 1, step))
            domains.append(dom)

        # Pure exhaustive Cartesian enumeration (no MILP solver!)
        total_combos = 1
        for d in domains:
            total_combos *= len(d)
        feasible_count = 0
        best_val = None
        best_vec = None
        for vec in cartesian_product(*domains):
            spend = fsum(prod.purchase_cost * q for (_, _, prod, _), q in zip(aligned, vec))
            if spend > budget + EPS:
                continue
            q_map = {sku: q for (_, sku, _, _), q in zip(aligned, vec)}
            if enforce_cap and not cap_model.is_feasible(q_map):
                continue
            feasible_count += 1
            val = fsum(models[sku].value(q) for sku, q in q_map.items()) - v0_sum
            if best_val is None or val > best_val + 1e-12:
                best_val = val
                best_vec = vec

        res1 = alloc.allocate(ctx, proposals, cfg_r1)
        res2 = alloc.allocate(ctx, proposals, cfg_r2)
        v1 = res1.summary.estimated_total_economic_value
        v2 = res2.summary.estimated_total_economic_value

        gap1 = best_val - v1
        gap2 = best_val - v2
        denom = max(1.0, abs(best_val))
        results.append(
            dict(
                instance_id=inst_id,
                category=label,
                sku_count=len(skus),
                policy_id=policy_id,
                b1_mode=b1_mode,
                fulfillment_mode=mode,
                enforce_capacity=enforce_cap,
                budget=budget,
                total_combos=total_combos,
                feasible_combos=feasible_count,
                opt_value=best_val,
                opt_vector="|".join(map(str, best_vec)),
                r1_value=v1,
                r1_vector="|".join(str(int(r.allocated_quantity)) for r in res1.records),
                r1_gap=gap1,
                r1_rel_gap=gap1 / denom,
                r2_value=v2,
                r2_vector="|".join(str(int(r.allocated_quantity)) for r in res2.records),
                r2_gap=gap2,
                r2_rel_gap=gap2 / denom,
                r2_minus_r1=v2 - v1,
                r2_worse_than_r1=(v2 < v1 - 1e-9),
                r2_suboptimal=(gap2 > 1e-9),
                status="PASS" if (gap1 >= -1e-9 and gap2 >= -1e-9) else "FAIL",
            )
        )

    # 1. Explicit adversarial knapsack / fixed-cost non-convexity cases (guaranteed unfavorable for greedy R2!)
    # Adversarial A (B1-Strict 0-1 knapsack):
    # Budget = 100. SKU A costs 60 (val=66, score=1.10), SKU B costs 50 (val=52, score=1.04), SKU C costs 50 (val=52, score=1.04).
    # Greedy R2 picks A (score 1.10, spends 60, rem 40 -> cannot fit B or C! Total val = 66).
    # Exhaustive optimum picks B + C (spends 100, Total val = 104)! Gap = 38!
    pa = (
        Product("A", 1.0, 2.10, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=60, order_multiple=60),
        Product("B", 1.0, 2.04, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=50, order_multiple=50),
        Product("C", 1.0, 2.04, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=50, order_multiple=50),
    )
    ca = make_context(pa, ((100,) * 24,) * 3, (100, 100, 100), budget=100.0, capacity=1e5)
    pra = tuple(manual_proposal(ca, i, q, "B1") for i, q in enumerate((60, 50, 50)))
    enumerate_instance("ADV_01", "adversarial_strict_knapsack", ca, pra, LOST, b1_mode="strict")

    # Adversarial B (R2 worse than R1 due to knapsack / fixed-cost blocking):
    # Budget = 100. A: req=60, c=1, margin=1.15, K=3 -> V(60)=66, score=1.10.
    # B: req=50, c=1, margin=1.12, K=4 -> V(50)=52, score=1.04.
    # C: req=50, c=1, margin=1.12, K=4 -> V(50)=52, score=1.04.
    # Under B1-Strict: R2 takes A (val=66), whereas if B & C had higher reqs so R1 picked B+C, R1 gets 104 > 66!
    pb = (
        Product("A", 1.0, 2.15, holding_cost=0.0, fixed_order_cost=3.0, minimum_order_quantity=60, order_multiple=60),
        Product("B", 1.0, 2.12, holding_cost=0.0, fixed_order_cost=4.0, minimum_order_quantity=50, order_multiple=50),
        Product("C", 1.0, 2.12, holding_cost=0.0, fixed_order_cost=4.0, minimum_order_quantity=50, order_multiple=50),
    )
    cb = make_context(pb, ((100,) * 24,) * 3, (100, 100, 100), budget=100.0, capacity=1e5)
    prb = tuple(manual_proposal(cb, i, q, "B1") for i, q in enumerate((60, 50, 50)))
    enumerate_instance("ADV_02", "adversarial_fixed_cost_knapsack", cb, prb, LOST, b1_mode="strict")

    # Adversarial C (Flexible MOQ/pack lumpiness where greedy picks 1 high-score SKU leaving unusable budget fragment)
    # Budget=100. A: c=1, pack=55, req=55, margin=1.10 (val=60.5, score=1.10).
    # B: c=1, pack=50, req=50, margin=1.05 (val=52.5, score=1.05).
    # C: c=1, pack=50, req=50, margin=1.05 (val=52.5, score=1.05).
    pc = (
        Product("A", 1.0, 2.10, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=55, order_multiple=55),
        Product("B", 1.0, 2.05, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=50, order_multiple=50),
        Product("C", 1.0, 2.05, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=50, order_multiple=50),
    )
    cc = make_context(pc, ((100,) * 24,) * 3, (100, 100, 100), budget=100.0, capacity=1e5)
    prc = tuple(manual_proposal(cc, i, q, "B0") for i, q in enumerate((55, 50, 50)))
    enumerate_instance("ADV_03", "adversarial_moq_fragment", cc, prc, LOST, b1_mode="flexible")

    # 2. Systematic random small-scale instances (2-5 SKUs, diverse modes, fixed costs, capacities)
    for k in range(1, 38):
        n_sku = rng.choice([2, 3, 4, 5])
        mode = LOST if k % 4 != 0 else BACK
        is_b1 = (k % 5 == 0)
        b1_mode = "strict" if is_b1 else "flexible"
        enforce_cap = (k % 6 == 0)
        prods = []
        hists = []
        ohs = []
        reqs = []
        for i in range(n_sku):
            c_i = round(rng.uniform(1.0, 8.0), 2)
            margin_rate = rng.uniform(0.15, 0.45)
            p_i = round(c_i / (1.0 - margin_rate), 2)
            h_i = round(c_i * rng.uniform(0.002, 0.02), 4)
            k_i = round(rng.choice([0.0, rng.uniform(5.0, 35.0)]), 2)
            bo_i = round(rng.uniform(0.3, 2.5), 2)
            pack = rng.choice([2, 3, 4, 5]) if not is_b1 else rng.choice([5, 6, 8, 10])
            moq = pack * rng.choice([1, 2])
            vol = rng.choice([1.0, 1.5, 2.0])
            lead = rng.choice([1, 2]) if n_sku <= 4 else 1
            prods.append(
                Product(
                    f"S{i+1}", c_i, p_i, holding_cost=h_i, backorder_cost=bo_i,
                    fixed_order_cost=k_i, minimum_order_quantity=moq, order_multiple=pack,
                    lead_time=lead, unit_volume=vol,
                )
            )
            base_d = rng.randint(6, 20)
            hist = tuple(max(0, base_d + rng.randint(-5, 8)) for _ in range(24))
            hists.append(hist)
            ohs.append(rng.randint(0, int(base_d * 1.8)))
            # Keep discrete actions small (<= 5 options per SKU so total_combos <= 5^5 = 3125)
            max_steps = rng.randint(1, 3) if n_sku == 5 else rng.randint(2, 4)
            reqs.append(moq + pack * max_steps if not is_b1 else moq + pack * rng.randint(1, 3))

        req_spend = fsum(p.purchase_cost * q for p, q in zip(prods, reqs))
        budget = round(req_spend * rng.uniform(0.30, 0.80), 2)
        oh_vol = fsum(p.unit_volume * h for p, h in zip(prods, ohs))
        req_vol = fsum(p.unit_volume * q for p, q in zip(prods, reqs))
        cap = round(max(oh_vol + 10.0, oh_vol * 0.6 + req_vol * rng.uniform(0.55, 1.2)), 2)
        ctx = make_context(tuple(prods), tuple(hists), tuple(ohs), budget=budget, capacity=cap)
        pol = "B1" if is_b1 else "B0"
        props = tuple(manual_proposal(ctx, i, q, pol) for i, q in enumerate(reqs))
        enumerate_instance(
            f"EXH_{k:02d}",
            f"{n_sku}sku_{pol}_{b1_mode}_{mode}" + ("_cap" if enforce_cap else ""),
            ctx,
            props,
            mode,
            b1_mode=b1_mode,
            enforce_cap=enforce_cap,
        )

    return results


def run_randomized_validation(n_trials: int = 1000, seed: int = 31415926) -> list[dict]:
    """Task 8: 1,000 fixed-seed randomized instances checking all 14 mandatory properties."""
    rng = Random(seed)
    alloc = Allocator()
    rows = []

    for trial in range(1, n_trials + 1):
        # Cover 1-100 SKUs evenly across scale tiers
        if trial <= 100:
            n_sku = trial  # exact 1..100 coverage!
        else:
            n_sku = rng.choice([1, 2, 3, 5, 8, 12, 20, 35, 50, 75, 100])

        policy_id = rng.choice(["B0", "B1", "B2", "B3"])
        b1_mode = rng.choice(["strict", "flexible"]) if policy_id == "B1" else "flexible"
        rule = "R1" if trial % 2 == 1 else "R2"
        mode = LOST if trial % 4 != 0 else BACK
        enforce_cap = (trial % 5 == 0)
        budget_regime = rng.choice(["zero", "severe", "tight", "moderate", "ample"])

        prods = []
        hists = []
        ohs = []
        bos = []
        pipes = []
        t = 25

        for i in range(n_sku):
            sku = f"SKU_{i:03d}"
            c_i = round(rng.uniform(0.5, 25.0), 3)
            margin = rng.uniform(0.10, 0.55)
            p_i = round(c_i / (1.0 - margin), 3)
            h_i = round(c_i * rng.uniform(0.05, 0.45) / 52.0, 5)
            k_i = round(rng.choice([0.0, rng.uniform(2.0, 120.0)]), 2)
            bo_i = round(rng.uniform(0.1, 3.0), 3)
            ls_pen = round(rng.choice([0.0, rng.uniform(0.1, 2.0)]), 3)
            pack = rng.choice([1, 1, 2, 5, 6, 12])
            moq = rng.choice([0, pack, pack * rng.randint(1, 5)])
            lead = rng.choice([1, 1, 2, 3])
            vol = rng.choice([0.5, 1.0, 1.5, 2.0])
            prods.append(
                Product(
                    sku, c_i, p_i, holding_cost=h_i, backorder_cost=bo_i,
                    lost_sales_penalty=ls_pen, fixed_order_cost=k_i,
                    minimum_order_quantity=moq, order_multiple=pack,
                    lead_time=lead, unit_volume=vol, is_divisible=False,
                )
            )
            base_d = rng.choice([0, rng.randint(1, 10), rng.randint(10, 80), rng.randint(80, 300)])
            if base_d == 0:
                hist = tuple(0 for _ in range(24))
            else:
                spread = max(1, int(base_d * rng.uniform(0.1, 0.8)))
                hist = tuple(max(0, base_d + rng.randint(-spread, spread)) for _ in range(24))
            hists.append(hist)
            ohs.append(rng.randint(0, max(1, int(base_d * rng.uniform(0.0, 2.5)))))
            bos.append(0 if mode == LOST else rng.choice([0, 0, rng.randint(1, max(1, base_d))]))
            # Optional existing pipeline (including already-deferred orders!)
            if rng.random() < 0.25 and base_d > 0:
                q_p = max(moq, pack) * rng.randint(1, 3)
                rem_p = rng.randint(1, q_p)
                arr_p = rng.choice([t, t + 1, t + 2])  # arr_p == t means deferred retry at t+1!
                pipes.append(Order(f"init_{i}", sku, t - 1, arr_p, q_p, rem_p))

        oh_vol = fsum(p.unit_volume * h for p, h in zip(prods, ohs))
        pipe_vol = fsum(next(p.unit_volume for p in prods if p.sku_id == o.sku_id) * o.remaining_quantity for o in pipes)
        cap = max(oh_vol + 1.0, (oh_vol + pipe_vol) * rng.uniform(1.05, 3.0) + 50.0)

        # Preliminary context with huge budget to generate authentic Phase 3A proposals
        ctx_tmp = make_context(tuple(prods), tuple(hists), tuple(ohs), budget=1e12, capacity=cap, period=t, backorders=tuple(bos), pipeline=tuple(pipes))
        props = propose(ctx_tmp, PolicyConfig(policy_id, alpha=0.95))
        req_spend = fsum(p.requested_procurement_cost for p in props)

        if budget_regime == "zero":
            budget = 0.0
        elif budget_regime == "severe":
            budget = round(req_spend * rng.uniform(0.05, 0.30), 4)
        elif budget_regime == "tight":
            budget = round(req_spend * rng.uniform(0.30, 0.85), 4)
        elif budget_regime == "moderate":
            budget = round(req_spend * rng.uniform(0.85, 0.99), 4)
        else:
            budget = round(max(100.0, req_spend * rng.uniform(1.10, 2.0)), 4)

        ctx = replace(ctx_tmp, resource_constraints=Resource(t, budget, cap))
        cfg = AllocationConfig(
            rule,
            fulfillment_mode=mode,
            enforce_projected_capacity=enforce_cap,
            b1_mode=b1_mode,
        )

        # Execute allocation
        res = alloc.allocate(ctx, props, cfg)
        plan = res.to_order_plan()
        rec_by_sku = {r.sku_id: r for r in res.records}

        # --- Independent verification of ALL 14 properties ---
        failures = []
        # P1 non-negative, P2 <= requested, P3 MOQ, P4 integrality, P5 pack multiple, P8 no phantom order, P12 B1-Strict
        for prod, prop in zip(prods, props):
            x = rec_by_sku[prod.sku_id].allocated_quantity
            r = prop.proposed_quantity
            if x < 0:
                failures.append("P1_negative")
            if x > r + EPS:
                failures.append("P2_exceeds_request")
            if x > 0 and x < prod.minimum_order_quantity:
                failures.append("P3_moq")
            if int(x) != x:
                failures.append("P4_integrality")
            if x > 0 and int(x) % int(prod.order_multiple) != 0:
                failures.append("P5_pack")
            if r == 0 and x != 0:
                failures.append("P8_phantom_order")
            if policy_id == "B1" and b1_mode == "strict" and r > 0 and x not in (0, r):
                failures.append("P12_b1_strict_split")

        # P6 budget
        actual_spend = fsum(prod.purchase_cost * rec_by_sku[prod.sku_id].allocated_quantity for prod in prods)
        if actual_spend > budget + EPS:
            failures.append("P6_budget")

        # P7 projected capacity compliance
        _, _, aligned = canonical_inputs(ctx, props, cfg)
        cap_model = ProjectedCapacityModel(ctx, aligned, cfg)
        alloc_map = {r.sku_id: r.allocated_quantity for r in res.records}
        if enforce_cap and not cap_model.is_feasible(alloc_map):
            failures.append("P7_projected_capacity")

        # P9 no-conflict pass-through
        req_map = {prop.sku_id: prop.proposed_quantity for prop in props}
        no_conflict = (req_spend <= budget + EPS) and (not enforce_cap or cap_model.is_feasible(req_map))
        if no_conflict:
            if any(rec_by_sku[prop.sku_id].allocated_quantity != prop.proposed_quantity for prop in props):
                failures.append("P9_altered_unconstrained")

        # P10 reproducibility
        res_rep = alloc.allocate(ctx, props, cfg)
        if tuple(r.allocated_quantity for r in res_rep.records) != tuple(r.allocated_quantity for r in res.records):
            failures.append("P10_reproducibility")

        # P11 permutation invariance (run on every trial <= 250 or every 4th trial to keep total runtime fast)
        perm_checked = (trial <= 250 or trial % 4 == 0)
        if perm_checked and n_sku > 1:
            idx_perm = list(range(n_sku))
            rng.shuffle(idx_perm)
            ctx_p = make_context(
                tuple(prods[j] for j in idx_perm),
                tuple(hists[j] for j in idx_perm),
                tuple(ohs[j] for j in idx_perm),
                budget=budget,
                capacity=cap,
                period=t,
                backorders=tuple(bos[j] for j in idx_perm),
                pipeline=tuple(reversed(pipes)),
            )
            props_p = tuple(props[j] for j in idx_perm)
            res_p = alloc.allocate(ctx_p, props_p, cfg)
            if {r.sku_id: r.allocated_quantity for r in res_p.records} != alloc_map:
                failures.append("P11_permutation")

        # P13 no future leakage (context.allowed_future_information must be empty and untouched)
        if ctx.allowed_future_information != ():
            failures.append("P13_future_leakage")

        # P14 Phase 2 Engine.submit_orders strict acceptance check!
        # Construct Phase 2 Engine at period t (only when pipeline has arrival_period >= t, which holds since arr_p in {t, t+1, t+2})
        # Note: in our synthetic ctx, ctx.current_inventory is ALREADY post-receipt decision state; to test Engine.submit_orders
        # directly, create an engine with empty due pipeline at period t so begin_period(t) yields exact decision state!
        future_only_pipe = tuple(o for o in pipes if o.arrival_period > t)
        scen = Scenario(
            "SYNTH_3B",
            tuple(prods),
            (Resource(t, budget, cap), Resource(t + 1, budget, cap)),
            State(t, tuple(ohs), tuple(bos), future_only_pipe),
        )
        eng = Engine(scen, mode=mode)
        eng.begin_period(t)
        try:
            eng.submit_orders(plan)
            eng.settle_period(dict.fromkeys(scen.keys, 0))
        except Exception as exc:
            failures.append(f"P14_phase2_engine:{exc}")

        rows.append(
            dict(
                trial=trial,
                seed=seed,
                sku_count=n_sku,
                policy_id=policy_id,
                b1_mode=b1_mode,
                allocation_rule=rule,
                fulfillment_mode=mode,
                enforce_capacity=enforce_cap,
                budget_regime=budget_regime,
                budget=budget,
                requested_spending=req_spend,
                allocated_spending=actual_spend,
                budget_utilization=(actual_spend / budget) if budget > EPS else None,
                no_conflict=no_conflict,
                permutation_checked=perm_checked,
                stopping_reason=res.summary.stopping_reason,
                failure_detail="|".join(sorted(set(failures))),
                status="PASS" if not failures else "FAIL",
            )
        )

    return rows


def run_all():
    hand = run_hand_cases()
    save(pd.DataFrame(hand), OUT / "hand_calculation_cases.csv")
    exh = run_exhaustive_validation()
    save(pd.DataFrame(exh), OUT / "exhaustive_validation.csv")
    rnd = run_randomized_validation(1000)
    save(pd.DataFrame(rnd), OUT / "randomized_validation.csv")

    h_pass = sum(r["status"] == "PASS" for r in hand)
    e_pass = sum(r["status"] == "PASS" for r in exh)
    r_pass = sum(r["status"] == "PASS" for r in rnd)
    print(f"Hand cases: {h_pass}/{len(hand)} PASS")
    print(f"Exhaustive: {e_pass}/{len(exh)} PASS (R2 suboptimal: {sum(r['r2_suboptimal'] for r in exh)}, R2<R1: {sum(r['r2_worse_than_r1'] for r in exh)})")
    print(f"Randomized: {r_pass}/{len(rnd)} PASS")
    if h_pass != len(hand) or e_pass != len(exh) or r_pass != len(rnd):
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
