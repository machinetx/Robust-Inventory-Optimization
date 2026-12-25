"""R2 — Marginal Economic Value Allocation (Task 5).

Iterative economic-value-per-dollar greedy heuristic using ONLY the 24-week empirical
observed sales history in DecisionContext (never future actual demand).

Key properties:
- Separate, double-counting-free economic value equations for Lost Sales and Backorder.
- Pre-arrival propagation separates irreversible pre-arrival lost sales (or accumulated
  pre-arrival backorders) from post-arrival fulfillment value.
- Fixed order cost K_i is charged once upon first activation (0 -> delta), never repeated
  on subsequent increments.
- Non-convex first-activation candidate generation evaluates MOQ, empirical demand kinks
  (where piecewise-linear concave benefit/cost changes slope), max feasible partial lot,
  and full requested lot, finding the exact maximum score-per-dollar activation lot per SKU.
- Preserves original proposals verbatim when shared constraints are non-binding.
- Explicitly heuristic; does not claim global optimality under non-convex fixed costs.
"""

from collections import defaultdict
from dataclasses import dataclass
import heapq
from math import floor, fsum
from ..simulation.state import BACK, LOST
from .capacity import ProjectedCapacityModel
from .contracts import EPS, VAL_EPS, AllocationConfig, require
from .feasibility import (
    ceil_to_legal,
    effective_step,
    floor_to_legal,
    is_strict_b1,
    max_affordable_legal,
    min_legal_lot,
    next_legal_increment,
)


@dataclass(frozen=True, slots=True)
class SkuValueModel:
    """Precomputed empirical trajectory evaluator for one SKU at period t."""

    sku_id: str
    product: object
    step: float | None
    mode: str
    include_fixed_cost: bool
    evaluation_periods: int
    # Each entry corresponds to one contiguous empirical path:
    # (pre_arrival_oh, pre_arrival_bo, post_demands_tuple, post_pipe_arrivals_tuple)
    paths: tuple[tuple[float, float, tuple[float, ...], tuple[float, ...]], ...]

    @classmethod
    def build(cls, context, idx: int, prod, prop, config: AllocationConfig):
        t = context.period
        L = prod.lead_time
        E = config.evaluation_periods
        horizon = L + E
        history = context.historical_observed_sales[idx]
        require(
            len(history) >= horizon,
            f"{prod.sku_id}: history length {len(history)} < lead_time + evaluation_periods ({horizon})",
        )
        # Aggregate existing pipeline arrivals for this SKU (deferred orders <= t retry at t+1)
        pipe_by_period = defaultdict(float)
        for o in context.pipeline_orders:
            if o.sku_id == prod.sku_id:
                due = max(t + 1, o.arrival_period)
                pipe_by_period[due] += o.remaining_quantity

        oh0 = float(context.current_inventory[idx])
        bo0 = float(context.current_backorders[idx])
        mode = config.fulfillment_mode
        n_paths = len(history) - horizon + 1

        paths = []
        for j in range(n_paths):
            seq = history[j : j + horizon]
            # Propagate pre-arrival periods k = 0 .. L-1 (x_i has NOT arrived yet!)
            oh = oh0
            bo = bo0
            for k in range(L):
                tau = t + k
                if k > 0:
                    oh += pipe_by_period.get(tau, 0.0)
                    if mode == BACK:
                        paid = min(oh, bo)
                        oh -= paid
                        bo -= paid
                d = float(seq[k])
                f = min(oh, d)
                oh -= f
                if mode == BACK:
                    bo += d - f
            # Now entering arrival period tau_arr = t + L: existing pipeline arrives too
            post_demands = tuple(float(seq[L + m]) for m in range(E))
            post_pipes = tuple(pipe_by_period.get(t + L + m, 0.0) for m in range(E))
            paths.append((oh, bo, post_demands, post_pipes))

        return cls(
            sku_id=prod.sku_id,
            product=prod,
            step=effective_step(prod, prop),
            mode=mode,
            include_fixed_cost=config.include_fixed_order_cost,
            evaluation_periods=E,
            paths=tuple(paths),
        )

    def value(self, x: float) -> float:
        """Expected incremental post-arrival economic value V_i(x) (includes -K_i if x > 0)."""
        p = self.product
        margin = p.selling_price_reference - p.purchase_cost
        extra_ls = p.lost_sales_penalty
        h_cost = p.holding_cost
        bo_cost = p.backorder_cost
        mode = self.mode

        total = 0.0
        for pre_oh, pre_bo, post_d, post_pipe in self.paths:
            oh = pre_oh + post_pipe[0] + x
            bo = pre_bo
            if mode == BACK:
                paid = min(oh, bo)
                oh -= paid
                bo -= paid
            path_val = 0.0
            for m, d in enumerate(post_d):
                if m > 0:
                    oh += post_pipe[m]
                    if mode == BACK:
                        paid = min(oh, bo)
                        oh -= paid
                        bo -= paid
                f = min(oh, d)
                oh -= f
                if mode == LOST:
                    lost = d - f
                    # Exact Phase 2 economic profit over evaluation window (NO double counting!)
                    path_val += margin * f - extra_ls * lost - h_cost * oh
                else:
                    bo += d - f
                    # Pure delay-avoidance minus holding (NO unconditional future sales revenue!)
                    path_val += -bo_cost * bo - h_cost * oh
            total += path_val

        expected = total / len(self.paths)
        if x > 0 and self.include_fixed_cost:
            expected -= p.fixed_order_cost
        return expected

    def empirical_kinks(self) -> tuple[float, ...]:
        """Return positive cumulative post-arrival demand shortfalls where V_i(x) changes slope."""
        kinks = set()
        for pre_oh, pre_bo, post_d, post_pipe in self.paths:
            cum_need = pre_bo - pre_oh
            for d, pipe_in in zip(post_d, post_pipe):
                cum_need += d - pipe_in
                if cum_need > EPS:
                    kinks.add(cum_need)
        return tuple(sorted(kinks))


def activation_candidates(
    model: SkuValueModel,
    requested: float,
    rem_budget: float,
    strict_batch: bool,
    enforce_cap: bool,
    cap_feasible_fn,
) -> tuple[int | float, ...]:
    """Generate feasible first-activation batches covering MOQ, kinks, max feasible, and full request."""
    prod = model.product
    step = model.step
    if requested <= 0:
        return ()
    if strict_batch:
        if prod.purchase_cost * requested <= rem_budget + EPS:
            q = int(round(requested)) if not prod.is_divisible else float(requested)
            if not enforce_cap or cap_feasible_fn(q):
                return (q,)
        return ()

    max_q = max_affordable_legal(rem_budget, prod, step, requested, strict_batch=False)
    m_lot = min_legal_lot(prod, step)
    if max_q < m_lot - EPS:
        return ()

    # If projected capacity is active, tighten max_q via binary search on legal lots
    if enforce_cap and not cap_feasible_fn(max_q):
        if not cap_feasible_fn(m_lot):
            return ()
        if not prod.is_divisible:
            s = int(step)
            lo_n = int(m_lot) // s
            hi_n = int(max_q) // s
            while lo_n < hi_n:
                mid_n = (lo_n + hi_n + 1) // 2
                if cap_feasible_fn(mid_n * s):
                    lo_n = mid_n
                else:
                    hi_n = mid_n - 1
            max_q = lo_n * s
        elif step is not None:
            lo_n = int(round(m_lot / step))
            hi_n = int(round(max_q / step))
            while lo_n < hi_n:
                mid_n = (lo_n + hi_n + 1) // 2
                if cap_feasible_fn(mid_n * step):
                    lo_n = mid_n
                else:
                    hi_n = mid_n - 1
            max_q = float(lo_n * step)
        else:
            lo_v, hi_v = float(m_lot), float(max_q)
            for _ in range(32):
                mid_v = 0.5 * (lo_v + hi_v)
                if cap_feasible_fn(mid_v):
                    lo_v = mid_v
                else:
                    hi_v = mid_v
            max_q = lo_v

    cands = {m_lot, max_q}
    if requested <= max_q + EPS:
        cands.add(int(round(requested)) if not prod.is_divisible else float(requested))

    # Add legal projections of empirical demand kinks (exact maximizers of (g(q) - K)/q)
    for k in model.empirical_kinks():
        q_lo = floor_to_legal(k, prod, step, max_q)
        if q_lo >= m_lot - EPS:
            cands.add(q_lo)
        q_hi = ceil_to_legal(k, prod, step, max_q)
        if q_hi is not None and q_hi >= m_lot - EPS:
            cands.add(q_hi)

    # Filter any candidate exceeding budget or capacity due to float rounding
    feasible = []
    for q in sorted(cands):
        if q < m_lot - EPS or q > max_q + EPS:
            continue
        if prod.purchase_cost * q > rem_budget + EPS:
            continue
        if enforce_cap and not cap_feasible_fn(q):
            continue
        feasible.append(int(round(q)) if not prod.is_divisible else float(q))
    return tuple(feasible)


def evaluate_value_curve(
    context,
    aligned_inputs,
    sku_id: str,
    quantities,
    config: AllocationConfig,
):
    """Helper for diagnostics & Figure 3: return V_i(q), V_i(q)-V_i(0), and incremental delta_V."""
    match = [(idx, prod, prop) for idx, k, prod, prop in aligned_inputs if k == sku_id]
    require(len(match) == 1, f"unknown SKU {sku_id}")
    idx, prod, prop = match[0]
    model = SkuValueModel.build(context, idx, prod, prop, config)
    v0 = model.value(0)
    rows = []
    prev_q = None
    prev_v = None
    for q in quantities:
        vq = model.value(q)
        net = vq - v0
        if prev_q is None:
            marg = 0.0
            marg_per_unit = 0.0
            marg_per_dollar = 0.0
        else:
            dq = q - prev_q
            marg = vq - prev_v
            marg_per_unit = marg / dq if dq else 0.0
            marg_per_dollar = marg / (prod.purchase_cost * dq) if dq else 0.0
        avg_per_dollar = net / (prod.purchase_cost * q) if q > 0 else 0.0
        rows.append(
            dict(
                sku_id=sku_id,
                quantity=q,
                spending=prod.purchase_cost * q,
                total_value=vq,
                net_value_vs_zero=net,
                incremental_value=marg,
                marginal_value_per_unit=marg_per_unit,
                marginal_value_per_dollar=marg_per_dollar,
                average_value_per_dollar=avg_per_dollar,
                fixed_order_cost=prod.fixed_order_cost if q > 0 and config.include_fixed_order_cost else 0.0,
            )
        )
        prev_q, prev_v = q, vq
    return rows


def allocate_marginal_value(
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

    # Precompute per-SKU empirical value models (also used for diagnostic value reporting)
    models = {
        sku: SkuValueModel.build(context, idx, prod, prop, config)
        for idx, sku, prod, prop in aligned_inputs
    }
    base_values = {sku: models[sku].value(0) for sku in models}

    # Task 2: Non-binding shared constraints -> preserve original proposals unchanged!
    if not budget_conflict and cap_feasible_raw:
        alloc = {
            sku: (int(round(prop.proposed_quantity)) if not prod.is_divisible else float(prop.proposed_quantity))
            for _, sku, prod, prop in aligned_inputs
        }
        meta = {}
        total_net_val = 0.0
        for _, sku, prod, prop in aligned_inputs:
            r = alloc[sku]
            net_v = models[sku].value(r) - base_values[sku] if r > 0 else 0.0
            total_net_val += net_v
            score = net_v / (prod.purchase_cost * r) if r > 0 else 0.0
            meta[sku] = dict(
                priority_score=score,
                allocation_reason="zero_request" if r == 0 else "no_binding_constraint",
                binding_constraint="none",
                moq_effect="none",
                pack_size_effect="none",
                prop_target_qty=None,
                prop_target_spend=None,
                est_total_val=net_v,
                est_marg_val=net_v,
            )
        return alloc, meta, dict(
            scaling_ratio=None,
            continuous_target_spending=None,
            integerization_loss_spending=None,
            moq_excluded_skus=0,
            moq_excluded_spending=0.0,
            residual_reallocated_spending=None,
            estimated_total_economic_value=total_net_val,
            binding_constraint="none",
            stopping_reason="no_binding_constraint",
            iterations=0,
        )

    if budget_conflict and not cap_feasible_raw:
        global_binding = "budget_and_projected_capacity"
    elif budget_conflict:
        global_binding = "budget"
    else:
        global_binding = "projected_capacity"

    t_now = context.period
    alloc = {sku: (0 if not prod.is_divisible else 0.0) for _, sku, prod, _ in aligned_inputs}
    current_val = dict(base_values)
    last_score = {sku: None for _, sku, _, _ in aligned_inputs}
    last_delta_v = {sku: 0.0 for _, sku, _, _ in aligned_inputs}
    activated_at_moq = set()
    activated_batch_size = {}
    spent = 0.0
    rem_budget = budget
    iterations = 0
    cap_margins = cap_model.wave_free_margins(alloc) if config.enforce_projected_capacity else None
    kinks_by_sku = {sku: models[sku].empirical_kinks() for sku in models}
    sku_lookup = {sku: (prod, prop) for _, sku, prod, prop in aligned_inputs}

    def compute_sku_candidate(sku):
        prod, prop = sku_lookup[sku]
        r = prop.proposed_quantity
        cur = alloc[sku]
        if r <= 0 or cur >= r - EPS:
            return ("done", None)
        model = models[sku]
        step = model.step
        m_lot = min_legal_lot(prod, step)
        arr_t = t_now + prod.lead_time

        if cur == 0:
            def cap_ok_fn(q_cand):
                return cap_model.can_add(alloc, sku, q_cand, prod.unit_volume, arr_t, cap_margins)

            cands = activation_candidates(
                model,
                r,
                rem_budget,
                strict_batch=strict,
                enforce_cap=config.enforce_projected_capacity,
                cap_feasible_fn=cap_ok_fn,
            )
            if not cands:
                min_needed = r if strict else m_lot
                if prod.purchase_cost * min_needed > rem_budget + EPS:
                    return ("blocked_budget", None)
                return ("blocked_cap", None)
            sku_best = None
            sku_best_key = None
            for q_cand in cands:
                vq = model.value(q_cand)
                dv = vq - current_val[sku]
                cost_q = prod.purchase_cost * q_cand
                sc = dv / cost_q
                ckey = (-round(sc, 12), -round(dv, 12), q_cand)
                if sku_best_key is None or ckey < sku_best_key:
                    sku_best_key = ckey
                    sku_best = (q_cand, dv, sc, vq, cost_q)
            return ("ok", sku_best)

        if strict:
            return ("done", None)
        if prod.is_divisible and step is None:
            max_more = min(r - cur, rem_budget / prod.purchase_cost)
            if max_more <= EPS:
                return ("blocked_budget", None)
            kinks_above = [k - cur for k in kinks_by_sku[sku] if k > cur + EPS and k - cur <= max_more + EPS]
            delta = min(kinks_above) if kinks_above else max_more
        else:
            delta = next_legal_increment(cur, r, prod, step, strict_batch=False)
            if delta is None or delta <= 0:
                return ("done", None)
        inc_cost = prod.purchase_cost * delta
        if inc_cost > rem_budget + EPS:
            return ("blocked_budget", None)
        if config.enforce_projected_capacity:
            if not cap_model.can_add(alloc, sku, delta, prod.unit_volume, arr_t, cap_margins):
                return ("blocked_cap", None)
        new_v = model.value(cur + delta)
        dv = new_v - current_val[sku]
        sc = dv / inc_cost
        return ("ok", (delta, dv, sc, new_v, inc_cost))

    # Max-heap (via negated key) of positive-value candidates; exact lazy re-validation on pop
    heap = []
    version = {sku: 0 for _, sku, _, _ in aligned_inputs}
    blocked_by_budget = False
    blocked_by_cap = False
    any_nonpos_feasible = False
    best_rejected_score = {}

    def push_sku(sku):
        nonlocal blocked_by_budget, blocked_by_cap, any_nonpos_feasible
        st, cand = compute_sku_candidate(sku)
        if st == "done":
            return
        if st == "blocked_budget":
            blocked_by_budget = True
            return
        if st == "blocked_cap":
            blocked_by_cap = True
            return
        delta, dv, sc, new_v, inc_cost = cand
        best_rejected_score[sku] = (sc, dv)
        if dv <= VAL_EPS:
            any_nonpos_feasible = True
            return
        version[sku] += 1
        gkey = (-round(sc, 12), -round(dv, 12), round(inc_cost, 12), sku)
        heapq.heappush(heap, (gkey, version[sku], sku, delta, dv, sc, new_v, inc_cost))

    for _, sku, _, _ in aligned_inputs:
        push_sku(sku)

    while heap:
        gkey, ver, sku, delta, dv, sc, new_v, inc_cost = heapq.heappop(heap)
        if ver != version[sku]:
            continue
        prod, prop = sku_lookup[sku]
        arr_t = t_now + prod.lead_time
        # Lazy feasibility re-check against current remaining budget & capacity
        if inc_cost > rem_budget + EPS or (
            config.enforce_projected_capacity
            and not cap_model.can_add(alloc, sku, delta, prod.unit_volume, arr_t, cap_margins)
        ):
            push_sku(sku)
            continue

        cur = alloc[sku]
        was_zero = cur == 0
        # Exact constant-slope multi-pack jump when already activated (cur > 0):
        # Between empirical demand kinks, each pack a_i yields IDENTICAL marginal score sc!
        steps_jumped = 1
        if not was_zero and not strict and models[sku].step is not None:
            step = models[sku].step
            r = prop.proposed_quantity
            # Next empirical kink strictly above cur (before which marginal slope is strictly constant)
            nxt_kink = next((k for k in kinks_by_sku[sku] if k > cur + EPS), r)
            # Last full pack strictly below or at nxt_kink
            limit_q = min(r, nxt_kink)
            max_by_kink = floor((limit_q - cur + EPS) / step)
            max_by_bud = floor((rem_budget + EPS) / inc_cost)
            max_m = min(max_by_kink, max_by_bud)
            if config.enforce_projected_capacity and max_m > 1:
                _, min_free = cap_margins.get(arr_t, (0.0, 0.0))
                max_by_cap = floor((min_free + EPS) / (step * prod.unit_volume))
                max_m = min(max_m, max(1, max_by_cap))
            if max_m > 1:
                # Commit m packs in one exact constant-slope jump (identical to m single-pack steps!)
                steps_jumped = max_m
                delta = step * steps_jumped
                inc_cost = prod.purchase_cost * delta
                new_v = models[sku].value(cur + delta)
                dv = new_v - current_val[sku]

        new_cur = cur + delta
        alloc[sku] = int(round(new_cur)) if not prod.is_divisible else new_cur
        current_val[sku] = new_v
        last_score[sku] = sc
        last_delta_v[sku] = dv / steps_jumped
        if was_zero:
            activated_batch_size[sku] = delta
            if not strict and abs(delta - min_legal_lot(prod, models[sku].step)) <= EPS:
                activated_at_moq.add(sku)
        spent += inc_cost
        rem_budget = max(0.0, budget - spent)
        if config.enforce_projected_capacity:
            cap_margins = cap_model.wave_free_margins(alloc)
        iterations += steps_jumped
        push_sku(sku)

    spent = fsum(p_.purchase_cost * alloc[k_] for _, k_, p_, _ in aligned_inputs)
    rem_budget = max(0.0, budget - spent)
    if config.enforce_projected_capacity:
        cap_margins = cap_model.wave_free_margins(alloc)
    any_remaining = False
    still_feasible_nonpos = False
    still_blocked_bud = False
    still_blocked_cap = False
    for _, sku, _, prop in aligned_inputs:
        if prop.proposed_quantity > 0 and alloc[sku] < prop.proposed_quantity - EPS:
            any_remaining = True
            st_end, cand_end = compute_sku_candidate(sku)
            if st_end == "ok":
                still_feasible_nonpos = True
                if last_score[sku] is None:
                    last_score[sku] = cand_end[2]
                    last_delta_v[sku] = cand_end[1]
            elif st_end == "blocked_budget":
                still_blocked_bud = True
            elif st_end == "blocked_cap":
                still_blocked_cap = True
    if not any_remaining:
        stopping_reason = "all_requests_satisfied"
    elif still_feasible_nonpos:
        stopping_reason = "non_positive_marginal_value"
    elif still_blocked_bud and still_blocked_cap:
        stopping_reason = "budget_and_projected_capacity_exhausted"
    elif still_blocked_cap:
        stopping_reason = "projected_capacity_exhausted"
    elif still_blocked_bud:
        stopping_reason = "budget_exhausted_no_feasible_lot"
    else:
        stopping_reason = "no_feasible_increment"
    for sku, (sc, dv) in best_rejected_score.items():
        if last_score[sku] is None:
            last_score[sku] = sc
            last_delta_v[sku] = dv

    # Assemble per-SKU metadata and audit reasons
    meta = {}
    total_net_val = 0.0
    moq_blocked_count = 0
    moq_blocked_spend = 0.0
    for _, sku, prod, prop in aligned_inputs:
        r = prop.proposed_quantity
        x = alloc[sku]
        model = models[sku]
        step = model.step
        m_lot = min_legal_lot(prod, step) if r > 0 else 0
        net_v = current_val[sku] - base_values[sku] if x > 0 else 0.0
        total_net_val += net_v

        if r == 0:
            reason = "zero_request"
            sku_binding = "none"
            moq_eff = "none"
            pack_eff = "none"
            sc_out = 0.0
        else:
            sc_out = last_score[sku]
            if sc_out is None:
                # Could not even afford first activation; compute full-request score for reference
                ref_dv = model.value(r) - base_values[sku]
                sc_out = ref_dv / (prod.purchase_cost * r)
                last_delta_v[sku] = ref_dv
            if x >= r - EPS:
                reason = "strict_batch_accepted" if strict else "marginal_value_full"
                sku_binding = "none"
            elif x == 0:
                if strict:
                    if prod.purchase_cost * r > budget + EPS:
                        reason = "strict_batch_exceeds_total_budget"
                        sku_binding = "budget"
                    elif config.enforce_projected_capacity and not cap_model.is_feasible({sku: r}):
                        reason = "strict_batch_rejected_projected_capacity"
                        sku_binding = "projected_capacity"
                    elif last_delta_v[sku] <= VAL_EPS and prod.purchase_cost * r <= rem_budget + EPS:
                        reason = "strict_batch_non_positive_value"
                        sku_binding = "none"
                    else:
                        reason = "strict_batch_rejected_budget"
                        sku_binding = global_binding
                else:
                    if prod.purchase_cost * m_lot > rem_budget + EPS:
                        reason = "marginal_value_rejected_budget_below_moq"
                        sku_binding = "budget"
                        moq_blocked_count += 1
                        moq_blocked_spend += prod.purchase_cost * min(r, m_lot)
                    elif config.enforce_projected_capacity and not cap_model.is_feasible(alloc | {sku: m_lot}):
                        reason = "marginal_value_rejected_projected_capacity"
                        sku_binding = "projected_capacity"
                    else:
                        reason = "marginal_value_rejected_non_positive"
                        sku_binding = "none"
            else:
                # Partially satisfied (0 < x < r)
                next_inc = next_legal_increment(x, r, prod, step, strict_batch=False)
                if next_inc is not None and prod.purchase_cost * next_inc <= rem_budget + EPS:
                    if config.enforce_projected_capacity and not cap_model.is_feasible(alloc | {sku: x + next_inc}):
                        reason = "marginal_value_partial_capacity_capped"
                        sku_binding = "projected_capacity"
                    else:
                        reason = "marginal_value_partial_stopped_non_positive"
                        sku_binding = "none"
                else:
                    reason = "marginal_value_partial_budget_capped"
                    sku_binding = "budget"

            # MOQ effect
            if strict:
                moq_eff = "strict_batch_mode"
            elif x == 0 and prod.purchase_cost * m_lot > rem_budget + EPS:
                moq_eff = "blocked_by_moq_budget"
            elif sku in activated_at_moq:
                moq_eff = "activated_at_moq"
            elif x > 0 and activated_batch_size.get(sku, 0) > m_lot + EPS:
                moq_eff = "activated_above_moq_fixed_cost_batch"
            else:
                moq_eff = "none"

            # Pack size effect
            if strict:
                pack_eff = "strict_batch_mode"
            elif x > 0 and x < r - EPS:
                next_inc = next_legal_increment(x, r, prod, step, strict_batch=False)
                if next_inc is not None and prod.purchase_cost * next_inc > rem_budget + EPS and rem_budget > EPS:
                    pack_eff = "blocked_by_pack_budget"
                else:
                    pack_eff = "incremental_pack_allocated"
            else:
                pack_eff = "none"

        meta[sku] = dict(
            priority_score=sc_out,
            allocation_reason=reason,
            binding_constraint=sku_binding,
            moq_effect=moq_eff,
            pack_size_effect=pack_eff,
            prop_target_qty=None,
            prop_target_spend=None,
            est_total_val=net_v,
            est_marg_val=last_delta_v[sku],
        )

    return alloc, meta, dict(
        scaling_ratio=None,
        continuous_target_spending=None,
        integerization_loss_spending=None,
        moq_excluded_skus=moq_blocked_count,
        moq_excluded_spending=moq_blocked_spend,
        residual_reallocated_spending=None,
        estimated_total_economic_value=total_net_val,
        binding_constraint=global_binding,
        stopping_reason=stopping_reason,
        iterations=iterations,
    )
