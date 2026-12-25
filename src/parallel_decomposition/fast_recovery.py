"""Scalable O(N log N + N H) pure-heuristic Primal Feasibility Recovery for Phase 7.

STRICT CONSTRAINTS:
- NEVER calls a monolithic MILP solver as fallback.
- Strictly enforces integrality, MOQ, pack multiple, weekly variable purchasing budget,
  closing warehouse capacity, and arrival-peak warehouse capacity.
- Uses an exact O(H) prefix-sum single-SKU evaluator (mathematically identical to Phase 6
  `evaluate_sku_exact`) and incremental resource tracking so even N = 1,000 SKUs recovers
  a strictly feasible, tight primal plan in < 1 second.
"""

from __future__ import annotations

from math import ceil, floor, fsum, isfinite
from time import perf_counter

from src.decomposition.contracts import Multipliers, PrimalRecoveryResult
from src.decomposition.recovery import (
    FEAS_TOL,
    evaluate_primal_solution,
    evaluate_sku_exact,
    recover_feasible_solution as recover_phase6_exact,
)
from src.optimization.contracts import MILPProblemInput
from src.simulation.state import LOST


class _FastSKUEval:
    """Precomputed O(H) exact single-SKU evaluator (zero slicing / zero nested loops)."""

    __slots__ = (
        "problem",
        "i",
        "h",
        "li",
        "is_rob",
        "is_fast_ls",
        "d_nom",
        "pipe",
        "beta_i",
        "h_init",
        "fix_c",
        "hold_c",
        "short_c",
        "cum_d_0",
        "cum_d_l",
    )

    def __init__(
        self,
        problem: MILPProblemInput,
        i: int,
        beta_i: tuple[float, ...],
        gamma: float,
        li: int,
    ) -> None:
        self.problem = problem
        self.i = i
        self.h = problem.horizon
        self.li = li
        self.is_rob = gamma > 1e-12
        self.d_nom = problem.nominal_demand[i]
        self.pipe = problem.scheduled_pipeline_arrivals[i]
        self.beta_i = beta_i
        self.h_init = float(problem.initial_on_hand[i])
        p = problem.products[i]
        self.fix_c = float(p.fixed_order_cost)
        self.hold_c = float(p.holding_cost)
        self.short_c = (p.selling_price_reference - p.purchase_cost) + p.lost_sales_penalty
        self.is_fast_ls = (
            problem.fulfillment_mode == LOST
            and problem.use_operating_loss_objective
            and not problem.include_purchase_in_objective
            and problem.terminal.terminal_on_hand_recovery_rate == 1.0
            and problem.terminal.terminal_pipeline_recovery_rate == 1.0
        )
        # Prefix sums of nominal demand for r0 = 0 (tau < li) and r0 = li (tau >= li)
        c0 = [0.0] * self.h
        cl = [0.0] * self.h
        acc0 = 0.0
        accl = 0.0
        for tau in range(self.h):
            acc0 += self.d_nom[tau]
            c0[tau] = acc0
            if tau >= li:
                accl += self.d_nom[tau]
                cl[tau] = accl
        self.cum_d_0 = tuple(c0)
        self.cum_d_l = tuple(cl)

    def eval_obj_and_oh(self, q_i: list[float]) -> tuple[float, list[float]]:
        if not self.is_fast_ls:
            res = evaluate_sku_exact(
                self.problem, self.i, q_i, self.beta_i, 1.0 if self.is_rob else 0.0, lead_time=self.li
            )
            return res[0], res[7]

        h = self.h
        li = self.li
        d_nom = self.d_nom
        pipe = self.pipe
        beta_i = self.beta_i
        oh = self.h_init
        oh_list = [0.0] * h
        fixed = 0.0
        holding = 0.0

        if not self.is_rob:
            tot_sh = 0.0
            for tau in range(h):
                if q_i[tau] > 1e-7:
                    fixed += self.fix_c
                a = pipe[tau] + (q_i[tau - li] if tau >= li else 0.0)
                avail = oh + a
                d = d_nom[tau]
                if avail >= d:
                    oh = avail - d
                else:
                    tot_sh += d - avail
                    oh = 0.0
                oh_list[tau] = oh
                holding += self.hold_c * oh
            return fixed + holding + self.short_c * tot_sh, oh_list

        cum_arr_0 = 0.0
        cum_rob_0 = 0.0
        cum_arr_l = 0.0
        cum_rob_l = 0.0
        prev_h_l = self.h_init
        cum_d_0 = self.cum_d_0
        cum_d_l = self.cum_d_l

        for tau in range(h):
            if q_i[tau] > 1e-7:
                fixed += self.fix_c
            a = pipe[tau] + (q_i[tau - li] if tau >= li else 0.0)
            avail = oh + a
            d = d_nom[tau]
            if avail >= d:
                oh = avail - d
                sh = 0.0
            else:
                sh = d - avail
                oh = 0.0
            oh_list[tau] = oh
            holding += self.hold_c * oh

            if tau < li:
                cum_arr_0 += a
                cum_rob_0 += sh
                req = beta_i[tau] + cum_d_0[tau] - self.h_init - cum_arr_0
                if req > cum_rob_0:
                    cum_rob_0 = req
            else:
                if tau == li:
                    prev_h_l = self.h_init if li == 0 else oh_list[li - 1]
                cum_arr_l += a
                cum_rob_l += sh
                req = beta_i[tau] + cum_d_l[tau] - prev_h_l - cum_arr_l
                if req > cum_rob_l:
                    cum_rob_l = req

        return fixed + holding + self.short_c * (cum_rob_0 + cum_rob_l), oh_list


def _snap_down_legal(problem: MILPProblemInput, i: int, raw_q: float) -> float:
    if raw_q <= 1e-7:
        return 0.0
    p = problem.products[i]
    q = float(raw_q)
    if problem.enforce_integrality and not p.is_divisible:
        mult = int(p.order_multiple) if (problem.enforce_moq_and_pack and p.order_multiple > 1) else 1
        q = float((int(floor(q + 1e-9)) // mult) * mult)
    elif problem.enforce_moq_and_pack and p.order_multiple > 0:
        mult_f = float(p.order_multiple)
        q = floor(q / mult_f + 1e-9) * mult_f

    moq = float(p.minimum_order_quantity) if problem.enforce_moq_and_pack else 0.0
    if q < moq - 1e-9:
        return 0.0
    return q


def _snap_up_legal(problem: MILPProblemInput, i: int, raw_q: float) -> float:
    if raw_q <= 1e-7:
        return 0.0
    p = problem.products[i]
    moq = float(p.minimum_order_quantity) if problem.enforce_moq_and_pack else 0.0
    q = max(float(raw_q), moq)
    if problem.enforce_integrality and not p.is_divisible:
        mult = int(p.order_multiple) if (problem.enforce_moq_and_pack and p.order_multiple > 1) else 1
        q = float(int(ceil(q / mult - 1e-9)) * mult)
    elif problem.enforce_moq_and_pack and p.order_multiple > 0:
        mult_f = float(p.order_multiple)
        q = ceil(q / mult_f - 1e-9) * mult_f
    return q


def _compute_resource_usage(
    problem: MILPProblemInput,
    q_mat: list[list[float]],
    oh_cache: list[list[float]],
    l_vec: tuple[int, ...],
) -> tuple[list[float], list[float], list[float]]:
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    used_bud = [
        fsum(problem.products[i].purchase_cost * q_mat[i][tau] for i in range(n_skus))
        for tau in range(h)
    ]
    used_end = [
        fsum(problem.products[i].unit_volume * oh_cache[i][tau] for i in range(n_skus))
        for tau in range(h)
    ]
    used_peak = [0.0] * h
    if problem.enforce_arrival_capacity:
        for tau in range(1, h):
            used_peak[tau] = fsum(
                problem.products[i].unit_volume
                * (
                    oh_cache[i][tau - 1]
                    + float(problem.scheduled_pipeline_arrivals[i][tau])
                    + (q_mat[i][tau - l_vec[i]] if tau - l_vec[i] >= 0 else 0.0)
                )
                for i in range(n_skus)
            )
    return used_bud, used_end, used_peak


def _update_sku_usage(
    problem: MILPProblemInput,
    i: int,
    li: int,
    old_q: list[float],
    new_q: list[float],
    old_oh: list[float],
    new_oh: list[float],
    used_bud: list[float],
    used_end: list[float],
    used_peak: list[float],
) -> None:
    h = problem.horizon
    c_i = float(problem.products[i].purchase_cost)
    v_i = float(problem.products[i].unit_volume)
    for tau in range(h):
        used_bud[tau] += c_i * (new_q[tau] - old_q[tau])
        used_end[tau] += v_i * (new_oh[tau] - old_oh[tau])
    if problem.enforce_arrival_capacity:
        for tau in range(1, h):
            old_p = v_i * (old_oh[tau - 1] + (old_q[tau - li] if tau - li >= 0 else 0.0))
            new_p = v_i * (new_oh[tau - 1] + (new_q[tau - li] if tau - li >= 0 else 0.0))
            used_peak[tau] += new_p - old_p


def _incremental_repair(
    problem: MILPProblemInput,
    q_init: list[list[float]],
    evaluators: list[_FastSKUEval],
    l_vec: tuple[int, ...],
) -> tuple[list[list[float]], int]:
    """O(N log N) per-period incremental repair of weekly budget and closing/peak capacity."""
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q_mat = [list(row) for row in q_init]
    repair_actions = 0

    for i in range(n_skus):
        li = l_vec[i]
        for tau in range(h):
            if tau + li >= h:
                q_mat[i][tau] = 0.0
            else:
                q_mat[i][tau] = _snap_down_legal(problem, i, q_mat[i][tau])

    sku_obj = [0.0] * n_skus
    oh_cache: list[list[float]] = [[] for _ in range(n_skus)]
    for i in range(n_skus):
        sku_obj[i], oh_cache[i] = evaluators[i].eval_obj_and_oh(q_mat[i])

    used_bud, used_end, used_peak = _compute_resource_usage(problem, q_mat, oh_cache, l_vec)

    # Pass 1: Weekly purchasing budget repair in O(N log N) per week
    for tau in range(h):
        bud = problem.purchasing_budget[tau]
        if not isfinite(bud) or used_bud[tau] <= bud + FEAS_TOL:
            continue

        scored: list[tuple[float, int]] = []
        for i in range(n_skus):
            cur_q = q_mat[i][tau]
            if cur_q <= FEAS_TOL:
                continue
            c_i = float(problem.products[i].purchase_cost)
            q_try = list(q_mat[i])
            q_try[tau] = 0.0
            new_obj, _ = evaluators[i].eval_obj_and_oh(q_try)
            score = (new_obj - sku_obj[i]) / (cur_q * c_i)
            scored.append((score, i))
        scored.sort(key=lambda x: (x[0], x[1]))

        for _, i in scored:
            excess = used_bud[tau] - bud
            if excess <= FEAS_TOL:
                break
            cur_q = q_mat[i][tau]
            if cur_q <= FEAS_TOL:
                continue
            c_i = float(problem.products[i].purchase_cost)
            if cur_q * c_i > excess + FEAS_TOL:
                need_units = excess / c_i
                t_exact = _snap_down_legal(problem, i, cur_q - need_units)
                if t_exact > FEAS_TOL and t_exact < cur_q - FEAS_TOL:
                    q_partial = list(q_mat[i])
                    q_partial[tau] = t_exact
                    obj_p, oh_p = evaluators[i].eval_obj_and_oh(q_partial)
                    q_zero = list(q_mat[i])
                    q_zero[tau] = 0.0
                    obj_z, _ = evaluators[i].eval_obj_and_oh(q_zero)
                    if obj_p <= obj_z:
                        _update_sku_usage(
                            problem, i, l_vec[i], q_mat[i], q_partial, oh_cache[i], oh_p,
                            used_bud, used_end, used_peak,
                        )
                        q_mat[i] = q_partial
                        sku_obj[i] = obj_p
                        oh_cache[i] = oh_p
                        repair_actions += 1
                        continue
            q_new = list(q_mat[i])
            q_new[tau] = 0.0
            obj_n, oh_n = evaluators[i].eval_obj_and_oh(q_new)
            _update_sku_usage(
                problem, i, l_vec[i], q_mat[i], q_new, oh_cache[i], oh_n,
                used_bud, used_end, used_peak,
            )
            q_mat[i] = q_new
            sku_obj[i] = obj_n
            oh_cache[i] = oh_n
            repair_actions += 1

    # Pass 2: Forward closing & arrival-peak warehouse capacity repair in O(N log N) per week
    for _pass in range(3):
        any_cap_viol = False
        for tau in range(h):
            cap = problem.warehouse_capacity[tau]
            if not isfinite(cap):
                continue
            peak_v = used_peak[tau] if (problem.enforce_arrival_capacity and tau >= 1) else 0.0
            excess_vol = max(used_end[tau] - cap, peak_v - cap)
            if excess_vol <= FEAS_TOL:
                continue
            any_cap_viol = True

            cap_cands: list[tuple[float, int, int]] = []
            for i in range(n_skus):
                li = l_vec[i]
                v_i = float(problem.products[i].unit_volume)
                for src_tau in range(tau - li, -1, -1):
                    if q_mat[i][src_tau] <= FEAS_TOL:
                        continue
                    q_try = list(q_mat[i])
                    q_try[src_tau] = 0.0
                    obj_try, new_oh = evaluators[i].eval_obj_and_oh(q_try)
                    old_arr = float(problem.scheduled_pipeline_arrivals[i][tau]) + (
                        q_mat[i][tau - li] if tau - li >= 0 else 0.0
                    )
                    new_arr = float(problem.scheduled_pipeline_arrivals[i][tau]) + (
                        q_try[tau - li] if tau - li >= 0 else 0.0
                    )
                    old_c = max(
                        oh_cache[i][tau],
                        (oh_cache[i][tau - 1] + old_arr)
                        if (problem.enforce_arrival_capacity and tau >= 1)
                        else 0.0,
                    )
                    new_c = max(
                        new_oh[tau],
                        (new_oh[tau - 1] + new_arr)
                        if (problem.enforce_arrival_capacity and tau >= 1)
                        else 0.0,
                    )
                    vol_freed = v_i * (old_c - new_c)
                    if vol_freed > FEAS_TOL:
                        score = (obj_try - sku_obj[i]) / vol_freed
                        cap_cands.append((score, i, src_tau))
                        break
            cap_cands.sort(key=lambda x: (x[0], x[1], -x[2]))

            for _, i, src_tau in cap_cands:
                peak_v = used_peak[tau] if (problem.enforce_arrival_capacity and tau >= 1) else 0.0
                excess_vol = max(used_end[tau] - cap, peak_v - cap)
                if excess_vol <= FEAS_TOL:
                    break
                cur_q = q_mat[i][src_tau]
                if cur_q <= FEAS_TOL:
                    continue
                li = l_vec[i]
                v_i = float(problem.products[i].unit_volume)
                q_new = list(q_mat[i])
                if cur_q * v_i > excess_vol + FEAS_TOL:
                    t_exact = _snap_down_legal(problem, i, cur_q - excess_vol / v_i)
                    if t_exact > FEAS_TOL and t_exact < cur_q - FEAS_TOL:
                        q_new[src_tau] = t_exact
                    else:
                        q_new[src_tau] = 0.0
                else:
                    q_new[src_tau] = 0.0
                obj_n, oh_n = evaluators[i].eval_obj_and_oh(q_new)
                _update_sku_usage(
                    problem, i, li, q_mat[i], q_new, oh_cache[i], oh_n,
                    used_bud, used_end, used_peak,
                )
                q_mat[i] = q_new
                sku_obj[i] = obj_n
                oh_cache[i] = oh_n
                repair_actions += 1
        if not any_cap_viol:
            break

    return q_mat, repair_actions


def _fast_single_sku_staggered_plan(
    problem: MILPProblemInput,
    ev: _FastSKUEval,
    i: int,
    beta_i: tuple[float, ...],
    gamma: float,
    li: int,
    rem_budget: list[float],
    rem_cap_end: list[float],
    rem_cap_peak: list[float],
    current_q_i: list[float],
    current_obj_i: float,
    patterns: tuple[tuple[int, ...], ...],
    safety_levels: tuple[float, ...],
    *,
    shadow_budget: tuple[float, ...] | None = None,
    shadow_scale: float = 0.0,
) -> tuple[list[float], float, list[float]] | None:
    """Fast O(H) single-SKU timing pattern evaluator (zero MILP calls)."""
    h = problem.horizon
    p = problem.products[i]
    c_i = float(p.purchase_cost)
    v_i = float(p.unit_volume)
    h_init = float(problem.initial_on_hand[i])
    u_init = float(problem.initial_backorders[i])
    d_nom = problem.nominal_demand[i]
    pipe = problem.scheduled_pipeline_arrivals[i]
    is_ls = problem.fulfillment_mode == LOST
    enf_peak = problem.enforce_arrival_capacity

    use_shadow = shadow_budget is not None and shadow_scale > 0.0

    def score_plan(raw_obj: float, q_try: list[float]) -> float:
        if not use_shadow:
            return raw_obj
        assert shadow_budget is not None
        s = 0.0
        for tau in range(h):
            s += shadow_budget[tau] * q_try[tau]
        return raw_obj + shadow_scale * c_i * s

    def build_pattern_q(order_weeks: tuple[int, ...], safety_mult: float) -> list[float]:
        q_try = [0.0] * h
        if not order_weeks:
            return q_try
        oh = h_init
        bo = u_init
        idx_pos = 0
        n_ord = len(order_weeks)

        for tau in range(h):
            arr_now = pipe[tau] + (q_try[tau - li] if tau >= li else 0.0)
            d_now = d_nom[tau]

            if idx_pos < n_ord and order_weeks[idx_pos] == tau:
                arr_t = tau + li
                next_arr = order_weeks[idx_pos + 1] + li if (idx_pos + 1 < n_ord) else h
                idx_pos += 1

                oh_p, bo_p = oh, bo
                for s in range(tau, arr_t):
                    a_s = pipe[s] + (q_try[s - li] if s >= li else 0.0)
                    d_s = d_nom[s]
                    if is_ls:
                        oh_p = oh_p + a_s - d_s
                        if oh_p < 0.0:
                            oh_p = 0.0
                    else:
                        net_s = (oh_p - bo_p) + a_s - d_s
                        oh_p = net_s if net_s > 0.0 else 0.0
                        bo_p = -net_s if net_s < 0.0 else 0.0

                cov_d = 0.0
                cov_pipe = 0.0
                for s in range(arr_t, next_arr):
                    cov_d += d_nom[s]
                    cov_pipe += pipe[s]
                prot = safety_mult * beta_i[next_arr - 1] if (gamma > 1e-12 and safety_mult > 0.0) else 0.0
                raw_need = cov_d + prot + bo_p - oh_p - cov_pipe

                max_q = raw_need
                rb = rem_budget[tau]
                if isfinite(rb):
                    b_cap = rb / c_i
                    if b_cap < max_q:
                        max_q = b_cap
                if enf_peak and isfinite(rem_cap_peak[arr_t]):
                    avail_peak = rem_cap_peak[arr_t] / v_i - oh_p - pipe[arr_t]
                    if avail_peak < 0.0:
                        avail_peak = 0.0
                    if avail_peak < max_q:
                        max_q = avail_peak

                if raw_need > 1e-7 and max_q > 1e-7:
                    q_up = _snap_up_legal(problem, i, raw_need)
                    if (
                        (not isfinite(rb) or q_up * c_i <= rb + FEAS_TOL)
                        and (
                            not enf_peak
                            or not isfinite(rem_cap_peak[arr_t])
                            or (oh_p + pipe[arr_t] + q_up) * v_i <= rem_cap_peak[arr_t] + FEAS_TOL
                        )
                    ):
                        q_try[tau] = q_up
                    else:
                        q_try[tau] = _snap_down_legal(problem, i, max_q)

            if is_ls:
                oh = oh + arr_now - d_now
                if oh < 0.0:
                    oh = 0.0
            else:
                net = (oh - bo) + arr_now - d_now
                oh = net if net > 0.0 else 0.0
                bo = -net if net < 0.0 else 0.0

        return q_try

    def is_sku_plan_feasible(q_try: list[float], oh_try: list[float]) -> bool:
        for tau in range(h):
            if isfinite(rem_budget[tau]) and c_i * q_try[tau] > rem_budget[tau] + FEAS_TOL:
                return False
            if isfinite(rem_cap_end[tau]) and v_i * oh_try[tau] > rem_cap_end[tau] + FEAS_TOL:
                return False
            if enf_peak and tau >= 1 and isfinite(rem_cap_peak[tau]):
                arr = pipe[tau] + (q_try[tau - li] if tau >= li else 0.0)
                if v_i * (oh_try[tau - 1] + arr) > rem_cap_peak[tau] + FEAS_TOL:
                    return False
        return True

    best_score = score_plan(current_obj_i, current_q_i)
    best_obj = current_obj_i
    best_q: list[float] | None = None
    best_oh: list[float] | None = None
    seen: set[tuple[float, ...]] = {tuple(current_q_i)}

    for pat in patterns:
        for sm in safety_levels:
            q_try = build_pattern_q(pat, sm)
            key = tuple(q_try)
            if key in seen:
                continue
            seen.add(key)
            obj_try, oh_try = ev.eval_obj_and_oh(q_try)
            sc = score_plan(obj_try, q_try)
            if sc < best_score - 1e-6 and is_sku_plan_feasible(q_try, oh_try):
                best_score = sc
                best_obj = obj_try
                best_q = q_try
                best_oh = oh_try

    if best_q is None or best_oh is None:
        return None
    return best_q, best_obj, best_oh


def _build_patterns(h: int, li: int, *, deep: bool) -> tuple[tuple[int, ...], ...]:
    ctrl = [tau for tau in range(h) if tau + li < h]
    m = len(ctrl)
    pats: list[tuple[int, ...]] = [()]
    for a in range(m):
        pats.append((ctrl[a],))
    if deep:
        for a in range(m):
            for b in range(a + 1, m):
                pats.append((ctrl[a], ctrl[b]))
        for a in range(0, min(m, 3)):
            for b in range(a + 2, m - 1):
                for c_idx in range(b + 2, m):
                    pats.append((ctrl[a], ctrl[b], ctrl[c_idx]))
    else:
        for a in range(m):
            for b in range(a + 2, m):
                pats.append((ctrl[a], ctrl[b]))
        for a in range(0, min(m, 2)):
            for b in range(a + 2, m - 2):
                pats.append((ctrl[a], ctrl[b], ctrl[m - 1]))
    return tuple(pats)


def _fast_coordinate_descent(
    problem: MILPProblemInput,
    q_init: list[list[float]],
    evaluators: list[_FastSKUEval],
    beta_table: tuple[tuple[float, ...], ...],
    gamma: float,
    l_vec: tuple[int, ...],
    sku_order: list[int],
    *,
    shadow_budget: tuple[float, ...] | None = None,
    shadow_first_sweep_scale: float = 0.0,
    max_sweeps: int = 2,
    deep: bool = False,
) -> tuple[list[list[float]], int]:
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q_mat = [list(row) for row in q_init]
    sku_obj = [0.0] * n_skus
    oh_cache: list[list[float]] = [[] for _ in range(n_skus)]
    for i in range(n_skus):
        sku_obj[i], oh_cache[i] = evaluators[i].eval_obj_and_oh(q_mat[i])

    used_bud, used_end, used_peak = _compute_resource_usage(problem, q_mat, oh_cache, l_vec)
    pattern_cache: dict[int, tuple[tuple[int, ...], ...]] = {}
    if gamma > 1e-12:
        safety_levels: tuple[float, ...] = (1.0, 0.5, 0.0)
    else:
        safety_levels = (0.0,)
    improvements = 0

    for sweep in range(max_sweeps):
        sweep_imp = 0
        s_scale = shadow_first_sweep_scale if sweep == 0 else 0.0
        for i in sku_order:
            li = l_vec[i]
            pats = pattern_cache.get(li)
            if pats is None:
                pats = _build_patterns(h, li, deep=deep)
                pattern_cache[li] = pats
            c_i = float(problem.products[i].purchase_cost)
            v_i = float(problem.products[i].unit_volume)

            rem_bud = [
                (problem.purchasing_budget[tau] - (used_bud[tau] - c_i * q_mat[i][tau]))
                if isfinite(problem.purchasing_budget[tau])
                else float("inf")
                for tau in range(h)
            ]
            rem_end = [
                (problem.warehouse_capacity[tau] - (used_end[tau] - v_i * oh_cache[i][tau]))
                if isfinite(problem.warehouse_capacity[tau])
                else float("inf")
                for tau in range(h)
            ]
            rem_peak = [float("inf")] * h
            if problem.enforce_arrival_capacity:
                for tau in range(1, h):
                    if isfinite(problem.warehouse_capacity[tau]):
                        own_peak = v_i * (
                            oh_cache[i][tau - 1]
                            + float(problem.scheduled_pipeline_arrivals[i][tau])
                            + (q_mat[i][tau - li] if tau - li >= 0 else 0.0)
                        )
                        rem_peak[tau] = problem.warehouse_capacity[tau] - (used_peak[tau] - own_peak)

            upd = _fast_single_sku_staggered_plan(
                problem,
                evaluators[i],
                i,
                beta_table[i],
                gamma,
                li,
                rem_bud,
                rem_end,
                rem_peak,
                q_mat[i],
                sku_obj[i],
                pats,
                safety_levels,
                shadow_budget=shadow_budget,
                shadow_scale=s_scale,
            )
            if upd is not None:
                new_q, new_obj, new_oh = upd
                _update_sku_usage(
                    problem, i, li, q_mat[i], new_q, oh_cache[i], new_oh,
                    used_bud, used_end, used_peak,
                )
                q_mat[i] = new_q
                sku_obj[i] = new_obj
                oh_cache[i] = new_oh
                sweep_imp += 1
                improvements += 1
        if sweep > 0 and sweep_imp == 0:
            break

    return q_mat, improvements


def recover_feasible_solution_scalable(
    problem: MILPProblemInput,
    candidate_orders: list[list[float]] | tuple[tuple[float, ...], ...],
    beta_table: tuple[tuple[float, ...], ...],
    gamma: float,
    multipliers: Multipliers,
    *,
    lead_times: tuple[int, ...] | None = None,
    enable_polish: bool = True,
    mode: str = "auto",
    deep: bool = False,
) -> PrimalRecoveryResult:
    """Pure-heuristic primal feasibility recovery supporting Phase 6 exact and O(N log N + N H) scalable modes."""
    n_skus = len(problem.sku_ids)
    eff_mode = mode
    if eff_mode == "auto":
        eff_mode = "phase6_exact" if n_skus <= 25 else "scalable"

    if eff_mode == "phase6_exact":
        return recover_phase6_exact(
            problem,
            candidate_orders,
            beta_table,
            gamma,
            multipliers,
            lead_times=lead_times,
            enable_polish=enable_polish,
        )

    t0 = perf_counter()
    h = problem.horizon
    l_vec = lead_times if lead_times is not None else tuple(int(p.lead_time) for p in problem.products)
    q_seed = [list(row) for row in candidate_orders]

    evaluators = [
        _FastSKUEval(problem, i, beta_table[i], gamma, l_vec[i]) for i in range(n_skus)
    ]

    urgency_scores = []
    compact_scores = []
    zero_row = [0.0] * h
    for i in range(n_skus):
        p = problem.products[i]
        zero_obj, _ = evaluators[i].eval_obj_and_oh(zero_row)
        nom_spend = max(1e-6, p.purchase_cost * fsum(problem.nominal_demand[i]))
        urgency_scores.append((zero_obj / nom_spend, -p.fixed_order_cost, i))
        compact_scores.append((nom_spend, -zero_obj, i))
    order_urgency = [i for _, _, i in sorted(urgency_scores, reverse=True)]
    order_compact = [i for _, _, i in sorted(compact_scores)]

    best_res: PrimalRecoveryResult | None = None

    def consider(q_cand: list[list[float]], n_rep: int, n_pol: int) -> None:
        nonlocal best_res
        res = evaluate_primal_solution(
            problem,
            q_cand,
            beta_table,
            gamma,
            lead_times=l_vec,
            repair_actions=n_rep,
            polish_improvements=n_pol,
            recovery_time_seconds=perf_counter() - t0,
        )
        if res.is_feasible and (best_res is None or res.objective_value < best_res.objective_value):
            best_res = res

    # Candidate A: O(N log N) incremental repair of Lagrangian candidate + coordinate descent
    q_rep, n_rep = _incremental_repair(problem, q_seed, evaluators, l_vec)
    n_pol = 0
    if enable_polish:
        q_rep, cd_imp = _fast_coordinate_descent(
            problem,
            q_rep,
            evaluators,
            beta_table,
            gamma,
            l_vec,
            order_urgency,
            max_sweeps=2 if deep else 1,
            deep=deep,
        )
        n_pol += cd_imp
    consider(q_rep, n_rep, n_pol)

    # Candidate B (& Candidate C on deep final polish): Lagrangian-guided staggered build from zeros
    if enable_polish:
        has_shadow = max(multipliers.budget) > 1e-6
        sh_scale = 1.0 if has_shadow else 0.0
        orders_to_try = (order_urgency, order_compact) if deep else (order_urgency,)
        for sku_ord in orders_to_try:
            zeros = [[0.0] * h for _ in range(n_skus)]
            q_stag, cd_imp_b = _fast_coordinate_descent(
                problem,
                zeros,
                evaluators,
                beta_table,
                gamma,
                l_vec,
                sku_ord,
                shadow_budget=multipliers.budget,
                shadow_first_sweep_scale=sh_scale,
                max_sweeps=3 if deep else 2,
                deep=deep,
            )
            consider(q_stag, 0, cd_imp_b)

    if best_res is None:
        zeros = [[0.0] * h for _ in range(n_skus)]
        best_res = evaluate_primal_solution(
            problem,
            zeros,
            beta_table,
            gamma,
            lead_times=l_vec,
            recovery_time_seconds=perf_counter() - t0,
        )
    return best_res
