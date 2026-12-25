"""R1 — Proportional Resource Allocation (Task 4).

Deterministic, permutation-invariant algorithm:
1. If shared constraints are non-binding on proposals, preserve proposals verbatim.
2. Compute proportional scaling ratio rho (min of budget ratio and optional capacity ratio).
3. Floor continuous proportional target y_i = rho * r_i to legal step/integrality.
4. Temporarily zero out positive floored quantities below minimum legal MOQ.
5. Recompute remaining budget and greedily redistribute legal increments by largest
   proportional-target shortfall (y_i - x_i) / r_i until no feasible increment remains.
For B1-Strict, each SKU is restricted to {0, r_i} (no batch splitting).
"""

import heapq
from math import fsum
from .capacity import ProjectedCapacityModel
from .contracts import EPS, AllocationConfig
from .feasibility import (
    effective_step,
    floor_to_legal,
    is_strict_b1,
    min_legal_lot,
    next_legal_increment,
)


def allocate_proportional(
    context,
    policy_id: str,
    aligned_inputs,
    config: AllocationConfig,
    cap_model: ProjectedCapacityModel,
):
    budget = float(context.resource_constraints.purchasing_budget)
    strict = is_strict_b1(policy_id, config)
    requests = {sku: prop.proposed_quantity for _, sku, _, prop in aligned_inputs}
    total_req_spend = fsum(prod.purchase_cost * prop.proposed_quantity for _, _, prod, prop in aligned_inputs)
    budget_conflict = total_req_spend > budget + EPS
    cap_feasible_raw = True if not config.enforce_projected_capacity else cap_model.is_feasible(requests)

    # Task 2: Non-binding shared constraints -> preserve original proposals unchanged
    if not budget_conflict and cap_feasible_raw:
        alloc = {
            sku: (int(round(prop.proposed_quantity)) if not prod.is_divisible else float(prop.proposed_quantity))
            for _, sku, prod, prop in aligned_inputs
        }
        meta = {}
        for _, sku, prod, prop in aligned_inputs:
            r = prop.proposed_quantity
            meta[sku] = dict(
                priority_score=1.0 if r > 0 else 0.0,
                allocation_reason="zero_request" if r == 0 else "no_binding_constraint",
                binding_constraint="none",
                moq_effect="none",
                pack_size_effect="none",
                prop_target_qty=float(r),
                prop_target_spend=prod.purchase_cost * r,
                est_total_val=None,
                est_marg_val=None,
            )
        return alloc, meta, dict(
            scaling_ratio=1.0,
            continuous_target_spending=total_req_spend,
            integerization_loss_spending=0.0,
            moq_excluded_skus=0,
            moq_excluded_spending=0.0,
            residual_reallocated_spending=0.0,
            binding_constraint="none",
            stopping_reason="no_binding_constraint",
            iterations=0,
        )

    # Determine binding resource(s) and proportional scaling factor rho
    rho_budget = min(1.0, max(0.0, budget / total_req_spend)) if total_req_spend > EPS else 1.0
    rho_cap = cap_model.capacity_scaling_ratio(requests) if config.enforce_projected_capacity else 1.0
    rho = min(rho_budget, rho_cap)

    if budget_conflict and not cap_feasible_raw:
        global_binding = "budget_and_projected_capacity"
    elif budget_conflict:
        global_binding = "budget"
    else:
        global_binding = "projected_capacity"

    prop_target_qty = {}
    prop_target_spend = {}
    for _, sku, prod, prop in aligned_inputs:
        y = rho * prop.proposed_quantity
        prop_target_qty[sku] = y
        prop_target_spend[sku] = prod.purchase_cost * y

    continuous_target_spending = fsum(prop_target_spend.values())

    # Helper to compute Step 1 (floor) + Step 2 (MOQ filter) at a given ratio
    def floor_and_filter(scale: float):
        x_map = {}
        int_loss = 0.0
        moq_excl = set()
        moq_excl_spend = 0.0
        floored_pack = set()
        for _, sku, prod, prop in aligned_inputs:
            r = prop.proposed_quantity
            if r <= 0:
                x_map[sku] = 0 if not prod.is_divisible else 0.0
                continue
            step = effective_step(prod, prop)
            y = scale * r
            if strict:
                # Strict EOQ cannot be split; full batch only if y >= r - EPS
                if y >= r - EPS and prod.purchase_cost * r <= budget + EPS:
                    x_map[sku] = int(round(r)) if not prod.is_divisible else float(r)
                else:
                    x_map[sku] = 0 if not prod.is_divisible else 0.0
                continue
            q1 = floor_to_legal(y, prod, step, r)
            if y - q1 > EPS:
                floored_pack.add(sku)
            int_loss += max(0.0, prod.purchase_cost * (y - q1))
            m_lot = min_legal_lot(prod, step)
            if q1 > 0 and q1 < m_lot - EPS:
                moq_excl.add(sku)
                moq_excl_spend += prod.purchase_cost * q1
                x_map[sku] = 0 if not prod.is_divisible else 0.0
            else:
                x_map[sku] = q1
        return x_map, int_loss, moq_excl, moq_excl_spend, floored_pack

    alloc, int_loss_spend, moq_excluded_set, moq_excluded_spend, floored_pack_set = floor_and_filter(rho)

    # Guard multi-wave carryover under projected capacity (if floor vector still overflows a later wave)
    if config.enforce_projected_capacity and not cap_model.is_feasible(alloc):
        lo, hi = 0.0, rho
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            cand, *_ = floor_and_filter(mid)
            if cap_model.is_feasible(cand):
                lo = mid
            else:
                hi = mid
        alloc, int_loss_spend, moq_excluded_set, moq_excluded_spend, floored_pack_set = floor_and_filter(lo)

    # Guard floating-point budget rounding in Step 1+2 (guaranteed <= budget, double-check)
    spent = fsum(prod.purchase_cost * alloc[sku] for _, sku, prod, _ in aligned_inputs)
    rem_budget = max(0.0, budget - spent)
    initial_spent = spent

    # Step 4: Deterministic residual redistribution by proportional target shortfall (heap-accelerated)
    t_now = context.period
    residual_added = set()
    moq_activated_in_residual = set()
    iterations = 0
    stopping_reason = "all_requests_satisfied"
    cap_margins = cap_model.wave_free_margins(alloc) if config.enforce_projected_capacity else None

    sku_info = {sku: (prod, prop, effective_step(prod, prop)) for _, sku, prod, prop in aligned_inputs}
    heap = []
    for _, sku, prod, prop in aligned_inputs:
        r = prop.proposed_quantity
        cur = alloc[sku]
        if r > 0 and cur < r - EPS:
            y = prop_target_qty[sku]
            key = (-round((y - cur) / r, 12), -round(prod.purchase_cost * (y - cur), 12), -round(y - cur, 12), sku)
            heapq.heappush(heap, (key, sku))

    blocked_by_budget = False
    blocked_by_cap = False
    while heap:
        _, sku = heapq.heappop(heap)
        prod, prop, step = sku_info[sku]
        r = prop.proposed_quantity
        cur = alloc[sku]
        if cur >= r - EPS:
            continue
        delta = next_legal_increment(cur, r, prod, step, strict_batch=strict)
        if delta is None or delta <= 0:
            continue
        inc_cost = prod.purchase_cost * delta
        if inc_cost > rem_budget + EPS:
            blocked_by_budget = True
            continue
        if config.enforce_projected_capacity:
            if not cap_model.can_add(alloc, sku, delta, prod.unit_volume, t_now + prod.lead_time, cap_margins):
                blocked_by_cap = True
                continue
        was_zero = cur == 0
        new_cur = cur + delta
        alloc[sku] = int(round(new_cur)) if not prod.is_divisible else new_cur
        spent += inc_cost
        rem_budget = max(0.0, budget - spent)
        if config.enforce_projected_capacity:
            cap_margins = cap_model.wave_free_margins(alloc)
        residual_added.add(sku)
        if was_zero and not strict:
            moq_activated_in_residual.add(sku)
        iterations += 1
        if alloc[sku] < r - EPS:
            y = prop_target_qty[sku]
            nxt = alloc[sku]
            key = (-round((y - nxt) / r, 12), -round(prod.purchase_cost * (y - nxt), 12), -round(y - nxt, 12), sku)
            heapq.heappush(heap, (key, sku))

    spent = fsum(p_.purchase_cost * alloc[k_] for _, k_, p_, _ in aligned_inputs)
    rem_budget = max(0.0, budget - spent)
    any_remaining_request = any(
        prop.proposed_quantity > 0 and alloc[sku] < prop.proposed_quantity - EPS
        for _, sku, _, prop in aligned_inputs
    )
    if not any_remaining_request:
        stopping_reason = "all_requests_satisfied"
    elif blocked_by_budget and blocked_by_cap:
        stopping_reason = "budget_and_projected_capacity_exhausted"
    elif blocked_by_cap:
        stopping_reason = "projected_capacity_exhausted"
    elif blocked_by_budget:
        stopping_reason = "budget_exhausted_no_feasible_lot"
    else:
        stopping_reason = "no_feasible_increment"

    residual_reallocated_spending = max(0.0, spent - initial_spent)

    # Assemble per-SKU metadata and audit reasons
    meta = {}
    for _, sku, prod, prop in aligned_inputs:
        r = prop.proposed_quantity
        x = alloc[sku]
        step = effective_step(prod, prop)
        m_lot = min_legal_lot(prod, step) if r > 0 else 0
        y = prop_target_qty[sku]
        if r == 0:
            reason = "zero_request"
            sku_binding = "none"
            moq_eff = "none"
            pack_eff = "none"
            score = 0.0
        else:
            score = x / r
            if x >= r - EPS:
                reason = "strict_batch_accepted" if strict else (
                    "proportional_residual_filled" if sku in residual_added else "proportional_full"
                )
                sku_binding = "none"
            elif x == 0:
                if strict:
                    if prod.purchase_cost * r > budget + EPS:
                        reason = "strict_batch_exceeds_total_budget"
                        sku_binding = "budget"
                    elif config.enforce_projected_capacity and not cap_model.is_feasible({sku: r}):
                        reason = "strict_batch_rejected_projected_capacity"
                        sku_binding = "projected_capacity"
                    else:
                        reason = "strict_batch_rejected_budget"
                        sku_binding = global_binding
                elif sku in moq_excluded_set:
                    reason = "proportional_moq_excluded"
                    sku_binding = "moq"
                elif prod.purchase_cost * m_lot > rem_budget + EPS:
                    reason = "rejected_budget_below_moq"
                    sku_binding = "budget"
                else:
                    reason = "rejected_projected_capacity"
                    sku_binding = "projected_capacity"
            else:
                reason = (
                    "proportional_residual_filled"
                    if sku in residual_added
                    else "proportional_scaled"
                )
                sku_binding = global_binding

            # MOQ effect classification
            if strict:
                moq_eff = "strict_batch_mode"
            elif x == 0 and sku in moq_excluded_set:
                moq_eff = "excluded_below_moq"
            elif x == 0 and prod.purchase_cost * m_lot > rem_budget + EPS:
                moq_eff = "blocked_by_moq_budget"
            elif sku in moq_activated_in_residual:
                moq_eff = "activated_at_moq_residual"
            elif x > 0 and x == m_lot and y < m_lot - EPS:
                moq_eff = "held_at_moq"
            else:
                moq_eff = "none"

            # Pack size effect classification
            if strict:
                pack_eff = "strict_batch_mode"
            elif sku in residual_added and sku in floored_pack_set:
                pack_eff = "floored_then_residual_pack_added"
            elif sku in residual_added:
                pack_eff = "residual_pack_added"
            elif sku in floored_pack_set:
                pack_eff = "floored_to_pack"
            else:
                pack_eff = "none"

        meta[sku] = dict(
            priority_score=score,
            allocation_reason=reason,
            binding_constraint=sku_binding,
            moq_effect=moq_eff,
            pack_size_effect=pack_eff,
            prop_target_qty=y,
            prop_target_spend=prop_target_spend[sku],
            est_total_val=None,
            est_marg_val=None,
        )

    return alloc, meta, dict(
        scaling_ratio=rho,
        continuous_target_spending=continuous_target_spending,
        integerization_loss_spending=int_loss_spend,
        moq_excluded_skus=len(moq_excluded_set),
        moq_excluded_spending=moq_excluded_spend,
        residual_reallocated_spending=residual_reallocated_spending,
        binding_constraint=global_binding,
        stopping_reason=stopping_reason,
        iterations=iterations,
    )
