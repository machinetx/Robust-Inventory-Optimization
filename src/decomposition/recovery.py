"""Pure-heuristic, deterministic Primal Feasibility Recovery for Lagrangian Decomposition.

STRICT CONSTRAINTS:
- NEVER calls a store-wide monolithic MILP solver as fallback.
- Strictly enforces ALL original constraints: integrality, MOQ, pack multiple,
  weekly variable purchasing budget, closing warehouse capacity, and arrival-peak
  warehouse capacity.
- Anti-crowding-out design: ranks trim/shift/top-up actions by EXACT single-SKU
  marginal economic loss per dollar of budget (or per unit volume) rather than naive
  proportional scaling, protecting low-CV essential SKUs under tight budgets.
"""

from __future__ import annotations

from math import ceil, floor, fsum, isfinite
from time import perf_counter

from src.optimization.contracts import MILPProblemInput
from src.optimization.robust_milp import _window_start
from src.simulation.state import LOST
from .contracts import Multipliers, PrimalRecoveryResult

FEAS_TOL = 1e-7


def precompute_beta_table(
    problem: MILPProblemInput,
    gamma: float,
    lead_times: tuple[int, ...] | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Closed-form exact Bertsimas-Sim protection beta_{i, tau}(Gamma) for all (i, tau).

    For window W_{i, tau} = [r0, tau], max_{z in [0,1]^m, sum z <= Gamma} sum d_hat_s z_s
    is attained by greedily assigning 1 to the top floor(Gamma) largest d_hat_s values
    and (Gamma - floor(Gamma)) to the next largest.
    """
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    l_vec = lead_times if lead_times is not None else tuple(int(p.lead_time) for p in problem.products)

    if gamma <= 1e-12:
        return tuple((0.0,) * h for _ in range(n_skus))

    k_full = int(floor(gamma + 1e-12))
    frac = max(0.0, gamma - k_full)
    table: list[tuple[float, ...]] = []
    for i in range(n_skus):
        li = l_vec[i]
        row: list[float] = []
        for tau in range(h):
            r0 = _window_start(problem, li, tau)
            d_hats = sorted(problem.deviation_half_width[i][r0 : tau + 1], reverse=True)
            val = fsum(d_hats[:k_full])
            if frac > 1e-12 and k_full < len(d_hats):
                val += frac * d_hats[k_full]
            row.append(val)
        table.append(tuple(row))
    return tuple(table)


def evaluate_sku_exact(
    problem: MILPProblemInput,
    i: int,
    q_i: list[float] | tuple[float, ...],
    beta_i: tuple[float, ...],
    gamma: float,
    *,
    lead_time: int | None = None,
) -> tuple[float, float, float, float, float, float, list[int], list[float], list[float], list[float]]:
    """Compute exact single-SKU B4/B5 objective & state trajectories in O(H) time.

    Returns:
        (total_obj, fixed, holding, shortage_cost, purchase, terminal,
         y_list, oh_list, sh_list, rob_sh_list)
    """
    p = problem.products[i]
    h = problem.horizon
    li = int(lead_time) if lead_time is not None else int(p.lead_time)
    is_rob = gamma > 1e-12
    rho_h = problem.terminal.terminal_on_hand_recovery_rate
    rho_i = problem.terminal.terminal_pipeline_recovery_rate

    y_list = [1 if q_i[tau] > 1e-7 else 0 for tau in range(h)]
    oh_list = [0.0] * h
    sh_list = [0.0] * h
    arr_list = [0.0] * h

    oh = float(problem.initial_on_hand[i])
    bo = float(problem.initial_backorders[i])
    for tau in range(h):
        a = float(problem.scheduled_pipeline_arrivals[i][tau])
        if tau - li >= 0:
            a += float(q_i[tau - li])
        arr_list[tau] = a
        d_nom = float(problem.nominal_demand[i][tau])
        if problem.fulfillment_mode == LOST:
            avail = oh + a
            fill = min(d_nom, avail)
            oh = avail - fill
            sh = d_nom - fill
            oh_list[tau] = oh
            sh_list[tau] = sh
        else:
            net = (oh - bo) + a - d_nom
            oh = max(0.0, net)
            bo = max(0.0, -net)
            oh_list[tau] = oh
            sh_list[tau] = bo

    if not is_rob:
        rob_list = list(sh_list)
    elif problem.fulfillment_mode == LOST:
        # Exact optimal R_{i,s} for Lost Sales: all R_{i,s} share identical unit cost (m_i + x_i).
        # Forward greedy allocation within each window group ([0..L-1] and [L..H-1]) achieves
        # the exact LP minimum of sum_s R_{i,s} subject to R_s >= l_s and sum_{s=r0}^tau R_s >= req_tau.
        rob_list = list(sh_list)
        h_init = float(problem.initial_on_hand[i])
        for tau in range(h):
            r0 = _window_start(problem, li, tau)
            prev_h = h_init if r0 == 0 else oh_list[r0 - 1]
            cum_nom_d = fsum(problem.nominal_demand[i][s] for s in range(r0, tau + 1))
            cum_arr = fsum(arr_list[s] for s in range(r0, tau + 1))
            req = beta_i[tau] + cum_nom_d - prev_h - cum_arr
            cur_cum = fsum(rob_list[s] for s in range(r0, tau + 1))
            if req > cur_cum:
                rob_list[tau] += req - cur_cum
    else:
        # Exact closed-form for Backorder: R_{i, tau} = max(U_{i, tau}, beta_{i, tau} - (H - U))
        rob_list = [
            max(sh_list[tau], beta_i[tau] - (oh_list[tau] - sh_list[tau]))
            for tau in range(h)
        ]

    fixed = fsum(p.fixed_order_cost * y_list[tau] for tau in range(h))
    holding = fsum(p.holding_cost * oh_list[tau] for tau in range(h))
    purchase = (
        fsum(p.purchase_cost * q_i[tau] for tau in range(h))
        if problem.include_purchase_in_objective
        else 0.0
    )

    short_cost = 0.0
    term_cost = 0.0
    if problem.use_operating_loss_objective:
        if problem.fulfillment_mode == LOST:
            unit_s = (p.selling_price_reference - p.purchase_cost) + p.lost_sales_penalty
            short_cost = unit_s * fsum(rob_list)
        else:
            short_cost = p.backorder_cost * fsum(rob_list)
            z_term = (
                p.purchase_cost + p.backorder_cost
                if problem.terminal.terminal_backorder_reserve is None
                else problem.terminal.terminal_backorder_reserve
            )
            term_cost += ((p.selling_price_reference - p.purchase_cost) + z_term) * rob_list[h - 1]

        if rho_h < 1.0:
            term_cost += (1.0 - rho_h) * p.purchase_cost * oh_list[h - 1]
        if rho_i < 1.0:
            pipe_close = float(problem.existing_pipeline_beyond_horizon[i]) + fsum(
                q_i[tau] for tau in range(h) if tau + li >= h
            )
            term_cost += (1.0 - rho_i) * p.purchase_cost * pipe_close

    total = fixed + holding + short_cost + purchase + term_cost
    return total, fixed, holding, short_cost, purchase, term_cost, y_list, oh_list, sh_list, rob_list


def _snap_down_legal(
    problem: MILPProblemInput,
    i: int,
    raw_q: float,
) -> float:
    """Snap a non-negative quantity DOWN to the largest legal value (0 or >= MOQ & pack mult)."""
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


def _snap_up_legal(
    problem: MILPProblemInput,
    i: int,
    raw_q: float,
) -> float:
    """Snap a positive quantity UP to the smallest legal value (>= MOQ & pack mult)."""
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


def _pack_step(problem: MILPProblemInput, i: int) -> float:
    p = problem.products[i]
    if problem.enforce_moq_and_pack and p.order_multiple > 0:
        return float(p.order_multiple)
    return 1.0


def evaluate_primal_solution(
    problem: MILPProblemInput,
    q_mat: list[list[float]],
    beta_table: tuple[tuple[float, ...], ...],
    gamma: float,
    *,
    lead_times: tuple[int, ...] | None = None,
    repair_actions: int = 0,
    polish_improvements: int = 0,
    recovery_time_seconds: float = 0.0,
) -> PrimalRecoveryResult:
    """Assemble full `PrimalRecoveryResult` and verify all coupling & lot-sizing constraints."""
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    l_vec = lead_times if lead_times is not None else tuple(int(p.lead_time) for p in problem.products)

    tot_obj = 0.0
    tot_fix = 0.0
    tot_hold = 0.0
    tot_short = 0.0
    tot_buy = 0.0
    tot_term = 0.0
    y_mat: list[tuple[int, ...]] = []
    oh_mat: list[tuple[float, ...]] = []
    sh_mat: list[tuple[float, ...]] = []
    rsh_mat: list[tuple[float, ...]] = []

    lot_ok = True
    for i in range(n_skus):
        p = problem.products[i]
        moq = float(p.minimum_order_quantity) if problem.enforce_moq_and_pack else 0.0
        for tau in range(h):
            qv = q_mat[i][tau]
            if qv < -FEAS_TOL:
                lot_ok = False
            if qv > FEAS_TOL:
                if qv < moq - FEAS_TOL:
                    lot_ok = False
                if problem.enforce_integrality and not p.is_divisible:
                    if abs(qv - round(qv)) > FEAS_TOL:
                        lot_ok = False
                    if problem.enforce_moq_and_pack and p.order_multiple > 1:
                        if int(round(qv)) % int(p.order_multiple) != 0:
                            lot_ok = False
        res = evaluate_sku_exact(problem, i, q_mat[i], beta_table[i], gamma, lead_time=l_vec[i])
        tot_obj += res[0]
        tot_fix += res[1]
        tot_hold += res[2]
        tot_short += res[3]
        tot_buy += res[4]
        tot_term += res[5]
        y_mat.append(tuple(res[6]))
        oh_mat.append(tuple(res[7]))
        sh_mat.append(tuple(res[8]))
        rsh_mat.append(tuple(res[9]))

    max_bud_viol = 0.0
    max_end_viol = 0.0
    max_peak_viol = 0.0
    for tau in range(h):
        bud = problem.purchasing_budget[tau]
        if isfinite(bud):
            spend = fsum(problem.products[i].purchase_cost * q_mat[i][tau] for i in range(n_skus))
            max_bud_viol = max(max_bud_viol, max(0.0, spend - bud))
        cap = problem.warehouse_capacity[tau]
        if isfinite(cap):
            end_vol = fsum(problem.products[i].unit_volume * oh_mat[i][tau] for i in range(n_skus))
            max_end_viol = max(max_end_viol, max(0.0, end_vol - cap))
            if problem.enforce_arrival_capacity and tau >= 1:
                peak_vol = 0.0
                for i in range(n_skus):
                    li = l_vec[i]
                    arr = float(problem.scheduled_pipeline_arrivals[i][tau])
                    if tau - li >= 0:
                        arr += q_mat[i][tau - li]
                    peak_vol += problem.products[i].unit_volume * (oh_mat[i][tau - 1] + arr)
                max_peak_viol = max(max_peak_viol, max(0.0, peak_vol - cap))

    feasible = (
        lot_ok
        and max_bud_viol <= FEAS_TOL
        and max_end_viol <= FEAS_TOL
        and max_peak_viol <= FEAS_TOL
    )
    return PrimalRecoveryResult(
        order_quantities=tuple(tuple(row) for row in q_mat),
        order_indicators=tuple(y_mat),
        on_hand_trajectory=tuple(oh_mat),
        shortage_trajectory=tuple(sh_mat),
        robust_shortage_trajectory=tuple(rsh_mat),
        objective_value=tot_obj,
        fixed_cost=tot_fix,
        holding_cost=tot_hold,
        shortage_cost=tot_short,
        purchase_cost=tot_buy,
        terminal_cost=tot_term,
        max_budget_violation=max_bud_viol,
        max_cap_end_violation=max_end_viol,
        max_cap_peak_violation=max_peak_viol,
        is_feasible=feasible,
        repair_actions=repair_actions,
        polish_improvements=polish_improvements,
        recovery_time_seconds=recovery_time_seconds,
    )


def _check_capacity_feasible_for_sku_change(
    problem: MILPProblemInput,
    q_mat: list[list[float]],
    oh_cache: list[list[float]],
    i: int,
    new_q_i: list[float],
    new_oh_i: list[float],
    l_vec: tuple[int, ...],
) -> bool:
    """Fast check whether replacing SKU i's plan keeps all closing & peak capacities feasible."""
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    v_i = float(problem.products[i].unit_volume)
    li = l_vec[i]

    for tau in range(h):
        cap = problem.warehouse_capacity[tau]
        if not isfinite(cap):
            continue
        end_vol = fsum(
            problem.products[j].unit_volume * (new_oh_i[tau] if j == i else oh_cache[j][tau])
            for j in range(n_skus)
        )
        if end_vol > cap + FEAS_TOL:
            return False
        if problem.enforce_arrival_capacity and tau >= 1:
            peak_vol = 0.0
            for j in range(n_skus):
                lj = l_vec[j]
                arr = float(problem.scheduled_pipeline_arrivals[j][tau])
                if tau - lj >= 0:
                    arr += new_q_i[tau - lj] if j == i else q_mat[j][tau - lj]
                prev_oh = new_oh_i[tau - 1] if j == i else oh_cache[j][tau - 1]
                peak_vol += problem.products[j].unit_volume * (prev_oh + arr)
            if peak_vol > cap + FEAS_TOL:
                return False
    _ = v_i, li
    return True


def _repair_and_polish_candidate(
    problem: MILPProblemInput,
    q_init: list[list[float]],
    beta_table: tuple[tuple[float, ...], ...],
    gamma: float,
    multipliers: Multipliers,
    l_vec: tuple[int, ...],
    *,
    enable_polish: bool,
    allow_shift_on_trim: bool,
) -> tuple[list[list[float]], int, int]:
    """Deterministic forward budget+capacity repair followed by exact local-search polish."""
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q_mat = [list(row) for row in q_init]
    repair_actions = 0
    polish_improvements = 0

    # Zero out useless post-horizon orders & snap all entries legal
    for i in range(n_skus):
        li = l_vec[i]
        for tau in range(h):
            if tau + li >= h:
                q_mat[i][tau] = 0.0
            else:
                q_mat[i][tau] = _snap_down_legal(problem, i, q_mat[i][tau])

    # Cache exact SKU objective & on-hand trajectories
    sku_obj = [0.0] * n_skus
    oh_cache: list[list[float]] = [[] for _ in range(n_skus)]
    rob_cache: list[list[float]] = [[] for _ in range(n_skus)]

    def refresh_sku(i: int) -> None:
        res = evaluate_sku_exact(problem, i, q_mat[i], beta_table[i], gamma, lead_time=l_vec[i])
        sku_obj[i] = res[0]
        oh_cache[i] = res[7]
        rob_cache[i] = res[9]

    for i in range(n_skus):
        refresh_sku(i)

    # -------------------------------------------------------------------------
    # STAGE 1A: Forward Weekly Purchasing Budget Repair (exact marginal loss / $)
    # -------------------------------------------------------------------------
    for tau in range(h):
        bud = problem.purchasing_budget[tau]
        if not isfinite(bud):
            continue
        while True:
            spend = fsum(problem.products[i].purchase_cost * q_mat[i][tau] for i in range(n_skus))
            excess = spend - bud
            if excess <= FEAS_TOL:
                break

            best_score = float("inf")
            best_action = None  # (i, new_q_tau, new_q_next)

            for i in range(n_skus):
                cur_q = q_mat[i][tau]
                if cur_q <= FEAS_TOL:
                    continue
                p = problem.products[i]
                c_i = float(p.purchase_cost)
                step = _pack_step(problem, i)
                moq = float(p.minimum_order_quantity) if problem.enforce_moq_and_pack else 0.0
                need_units = excess / c_i

                # Candidate reductions at period tau:
                # 1) Drop entire order to 0 (saves K_i!)
                # 2) Trim by exact needed units (or chunky fraction) while staying >= MOQ
                cand_targets: set[float] = {0.0}
                if cur_q > moq + FEAS_TOL:
                    # Exact trim to resolve excess if feasible >= moq
                    t_exact = _snap_down_legal(problem, i, cur_q - need_units)
                    if t_exact < cur_q - FEAS_TOL:
                        cand_targets.add(t_exact)
                    # Moderate step trim (25% of excess or at least 1 pack) for fine marginal ranking
                    chunk = max(step, ceil((0.25 * need_units) / step) * step)
                    t_chunk = _snap_down_legal(problem, i, cur_q - chunk)
                    if t_chunk < cur_q - FEAS_TOL:
                        cand_targets.add(t_chunk)
                    # Trim to MOQ floor
                    t_moq = _snap_up_legal(problem, i, moq) if moq > 0 else step
                    if t_moq < cur_q - FEAS_TOL:
                        cand_targets.add(t_moq)

                can_shift_next = allow_shift_on_trim and (tau + 1 + l_vec[i] < h)
                for tgt in sorted(cand_targets):
                    freed_qty = cur_q - tgt
                    freed_usd = freed_qty * c_i
                    if freed_usd <= FEAS_TOL:
                        continue
                    # Option A: Pure trim (no shift)
                    q_try = list(q_mat[i])
                    q_try[tau] = tgt
                    new_obj = evaluate_sku_exact(
                        problem, i, q_try, beta_table[i], gamma, lead_time=l_vec[i]
                    )[0]
                    # Score = exact marginal loss per dollar freed (lower is better; negative = gain!)
                    score_a = (new_obj - sku_obj[i]) / freed_usd
                    if score_a < best_score - 1e-12:
                        best_score = score_a
                        best_action = (i, tgt, None)

                    # Option B: Shift trimmed amount to week tau + 1 (if next period has capacity/need)
                    if can_shift_next:
                        next_q = _snap_up_legal(problem, i, q_mat[i][tau + 1] + freed_qty)
                        # Only consider shift if next period budget isn't already hugely penalized
                        q_try2 = list(q_mat[i])
                        q_try2[tau] = tgt
                        q_try2[tau + 1] = next_q
                        new_obj2 = evaluate_sku_exact(
                            problem, i, q_try2, beta_table[i], gamma, lead_time=l_vec[i]
                        )[0]
                        # Include Lagrangian shadow price of next period budget to avoid blind cascading
                        next_shadow = multipliers.budget[tau + 1] * c_i * (next_q - q_mat[i][tau + 1])
                        score_b = (new_obj2 - sku_obj[i] + 0.5 * next_shadow) / freed_usd
                        if score_b < best_score - 1e-12:
                            best_score = score_b
                            best_action = (i, tgt, next_q)

            if best_action is None:
                break
            bi, new_qt, new_qn = best_action
            q_mat[bi][tau] = new_qt
            if new_qn is not None:
                q_mat[bi][tau + 1] = new_qn
            refresh_sku(bi)
            repair_actions += 1

    # -------------------------------------------------------------------------
    # STAGE 1B: Forward Warehouse Capacity Repair (Peak & Closing, exact loss / vol)
    # -------------------------------------------------------------------------
    for tau in range(h):
        cap = problem.warehouse_capacity[tau]
        if not isfinite(cap):
            continue
        for _guard in range(500):
            end_vol = fsum(problem.products[i].unit_volume * oh_cache[i][tau] for i in range(n_skus))
            peak_vol = 0.0
            if problem.enforce_arrival_capacity and tau >= 1:
                for i in range(n_skus):
                    li = l_vec[i]
                    arr = float(problem.scheduled_pipeline_arrivals[i][tau])
                    if tau - li >= 0:
                        arr += q_mat[i][tau - li]
                    peak_vol += problem.products[i].unit_volume * (oh_cache[i][tau - 1] + arr)
            excess_vol = max(end_vol - cap, peak_vol - cap)
            if excess_vol <= FEAS_TOL:
                break

            best_score = float("inf")
            best_cap_act = None  # (i, src_tau, new_q_src)

            # Controllable orders that contribute to stock at period tau: src_tau <= tau - L_i
            for i in range(n_skus):
                li = l_vec[i]
                v_i = float(problem.products[i].unit_volume)
                step = _pack_step(problem, i)
                moq = float(problem.products[i].minimum_order_quantity) if problem.enforce_moq_and_pack else 0.0
                # Prefer trimming the most recent controllable arrival (tau - li), then earlier ones
                for src_tau in range(tau - li, -1, -1):
                    cur_q = q_mat[i][src_tau]
                    if cur_q <= FEAS_TOL:
                        continue
                    need_u = excess_vol / v_i
                    cands = {0.0}
                    if cur_q > moq + FEAS_TOL:
                        t1 = _snap_down_legal(problem, i, cur_q - need_u)
                        if t1 < cur_q - FEAS_TOL:
                            cands.add(t1)
                        chunk = max(step, ceil((0.35 * need_u) / step) * step)
                        t2 = _snap_down_legal(problem, i, cur_q - chunk)
                        if t2 < cur_q - FEAS_TOL:
                            cands.add(t2)
                    for tgt in sorted(cands):
                        q_try = list(q_mat[i])
                        q_try[src_tau] = tgt
                        res_try = evaluate_sku_exact(
                            problem, i, q_try, beta_table[i], gamma, lead_time=li
                        )
                        new_oh = res_try[7]
                        # Measure actual volume reduction achieved at period tau (peak or closing)
                        old_arr = float(problem.scheduled_pipeline_arrivals[i][tau]) + (
                            q_mat[i][tau - li] if tau - li >= 0 else 0.0
                        )
                        new_arr = float(problem.scheduled_pipeline_arrivals[i][tau]) + (
                            q_try[tau - li] if tau - li >= 0 else 0.0
                        )
                        old_c = max(
                            oh_cache[i][tau],
                            (oh_cache[i][tau - 1] + old_arr) if (problem.enforce_arrival_capacity and tau >= 1) else 0.0,
                        )
                        new_c = max(
                            new_oh[tau],
                            (new_oh[tau - 1] + new_arr) if (problem.enforce_arrival_capacity and tau >= 1) else 0.0,
                        )
                        vol_freed = v_i * (old_c - new_c)
                        if vol_freed <= FEAS_TOL:
                            continue
                        score = (res_try[0] - sku_obj[i]) / vol_freed
                        if score < best_score - 1e-12:
                            best_score = score
                            best_cap_act = (i, src_tau, tgt)
                    # If the latest arrival for SKU i already has candidates, no need to scan much older orders unless zero
                    if best_cap_act is not None and best_cap_act[0] == i:
                        break

            if best_cap_act is None:
                break
            bi, bsrc, btgt = best_cap_act
            q_mat[bi][bsrc] = btgt
            refresh_sku(bi)
            repair_actions += 1

    if not enable_polish:
        return q_mat, repair_actions, polish_improvements

    # -------------------------------------------------------------------------
    # STAGE 2: Deterministic Feasibility-Preserving Local Polish
    #   (A) Lot Consolidation (merge adjacent orders to save fixed cost K_i)
    #   (B) Profitable Top-up using leftover weekly budget & capacity slack
    #   (C) Single-order shift to adjacent periods
    # -------------------------------------------------------------------------
    for _pass in range(2):
        improved_any = False

        # (A) Lot consolidation: merge q_{i, tau+1} into q_{i, tau} or vice versa
        for i in range(n_skus):
            li = l_vec[i]
            c_i = float(problem.products[i].purchase_cost)
            for tau in range(h - 1):
                if tau + 1 + li >= h:
                    continue
                if q_mat[i][tau] <= FEAS_TOL or q_mat[i][tau + 1] <= FEAS_TOL:
                    continue
                for src, dst in ((tau + 1, tau), (tau, tau + 1)):
                    add_q = q_mat[i][src]
                    bud_dst = problem.purchasing_budget[dst]
                    if isfinite(bud_dst):
                        spend_dst = fsum(
                            problem.products[j].purchase_cost * q_mat[j][dst] for j in range(n_skus)
                        )
                        if spend_dst + c_i * add_q > bud_dst + FEAS_TOL:
                            continue
                    q_try = list(q_mat[i])
                    q_try[src] = 0.0
                    q_try[dst] = q_mat[i][dst] + add_q
                    res_try = evaluate_sku_exact(problem, i, q_try, beta_table[i], gamma, lead_time=li)
                    if res_try[0] < sku_obj[i] - 1e-6:
                        if _check_capacity_feasible_for_sku_change(
                            problem, q_mat, oh_cache, i, q_try, res_try[7], l_vec
                        ):
                            q_mat[i] = q_try
                            sku_obj[i] = res_try[0]
                            oh_cache[i] = res_try[7]
                            rob_cache[i] = res_try[9]
                            polish_improvements += 1
                            improved_any = True
                            break

        # (B) Profitable top-up for SKUs with residual shortage using leftover budget
        for tau in range(h):
            bud = problem.purchasing_budget[tau]
            for _step in range(n_skus * 2):
                spend = fsum(problem.products[i].purchase_cost * q_mat[i][tau] for i in range(n_skus))
                rem_bud = (bud - spend) if isfinite(bud) else float("inf")
                if rem_bud <= FEAS_TOL:
                    break

                best_gain_per_usd = 0.0
                best_topup = None  # (i, new_q_i, res_try)

                for i in range(n_skus):
                    li = l_vec[i]
                    if tau + li >= h:
                        continue
                    rem_short = fsum(rob_cache[i][tau + li :])
                    if rem_short <= 1e-6:
                        continue
                    c_i = float(problem.products[i].purchase_cost)
                    cur_q = q_mat[i][tau]
                    max_add_bud = rem_bud / c_i if isfinite(rem_bud) else rem_short * 2.0

                    # Try adding exact remaining shortage (or max affordable)
                    desired_total = cur_q + min(rem_short, max_add_bud)
                    cand_totals = set()
                    t_up = _snap_up_legal(problem, i, desired_total)
                    if t_up > cur_q + FEAS_TOL and (t_up - cur_q) * c_i <= rem_bud + FEAS_TOL:
                        cand_totals.add(t_up)
                    t_dn = _snap_down_legal(problem, i, cur_q + max_add_bud)
                    if t_dn > cur_q + FEAS_TOL and (t_dn - cur_q) * c_i <= rem_bud + FEAS_TOL:
                        cand_totals.add(t_dn)

                    for new_qt in sorted(cand_totals):
                        q_try = list(q_mat[i])
                        q_try[tau] = new_qt
                        res_try = evaluate_sku_exact(
                            problem, i, q_try, beta_table[i], gamma, lead_time=li
                        )
                        gain = sku_obj[i] - res_try[0]
                        if gain <= 1e-6:
                            continue
                        if not _check_capacity_feasible_for_sku_change(
                            problem, q_mat, oh_cache, i, q_try, res_try[7], l_vec
                        ):
                            continue
                        gain_per_usd = gain / ((new_qt - cur_q) * c_i)
                        if gain_per_usd > best_gain_per_usd + 1e-12:
                            best_gain_per_usd = gain_per_usd
                            best_topup = (i, q_try, res_try)

                if best_topup is None:
                    break
                bi, bq, bres = best_topup
                q_mat[bi] = bq
                sku_obj[bi] = bres[0]
                oh_cache[bi] = bres[7]
                rob_cache[bi] = bres[9]
                polish_improvements += 1
                improved_any = True

        # (C) Single-SKU trim check (in case an order is strictly uneconomic after shifts)
        for i in range(n_skus):
            li = l_vec[i]
            for tau in range(h):
                if q_mat[i][tau] <= FEAS_TOL:
                    continue
                q_try = list(q_mat[i])
                q_try[tau] = 0.0
                res_try = evaluate_sku_exact(problem, i, q_try, beta_table[i], gamma, lead_time=li)
                if res_try[0] < sku_obj[i] - 1e-6:
                    if _check_capacity_feasible_for_sku_change(
                        problem, q_mat, oh_cache, i, q_try, res_try[7], l_vec
                    ):
                        q_mat[i] = q_try
                        sku_obj[i] = res_try[0]
                        oh_cache[i] = res_try[7]
                        rob_cache[i] = res_try[9]
                        polish_improvements += 1
                        improved_any = True

        if not improved_any:
            break

    return q_mat, repair_actions, polish_improvements


def _best_single_sku_staggered_plan(
    problem: MILPProblemInput,
    i: int,
    beta_i: tuple[float, ...],
    gamma: float,
    li: int,
    rem_budget: list[float],
    rem_cap_end: list[float],
    rem_cap_peak: list[float],
    current_q_i: list[float],
    current_obj_i: float,
    *,
    shadow_budget: tuple[float, ...] | None = None,
    shadow_scale: float = 0.0,
) -> tuple[list[float], float, list[float]] | None:
    """Pure-heuristic O(H^2) single-SKU lot-staggering optimizer under residual budget & capacity.

    ZERO MILP/Gurobi calls. Evaluates closed-form 0-, 1-, 2-, and 3-order timing patterns
    where each order covers demand + robust buffer until the next order arrival, capped by
    remaining weekly budget & warehouse capacity. When `shadow_scale > 0`, ranks patterns
    by Lagrangian-guided cost J_i(q) + shadow_scale * sum_tau lambda_bud[tau] * c_i * q_tau
    to prevent early SKUs from hoarding scarce week-0/1 budget.
    """
    h = problem.horizon
    p = problem.products[i]
    c_i = float(p.purchase_cost)
    v_i = float(p.unit_volume)
    h_init = float(problem.initial_on_hand[i])
    u_init = float(problem.initial_backorders[i])
    ctrl_weeks = [tau for tau in range(h) if tau + li < h]
    if not ctrl_weeks:
        return None

    def score_plan(raw_obj: float, q_try: list[float]) -> float:
        if shadow_budget is None or shadow_scale <= 0.0:
            return raw_obj
        return raw_obj + shadow_scale * c_i * fsum(
            shadow_budget[tau] * q_try[tau] for tau in range(h)
        )

    def build_pattern_q(order_weeks: tuple[int, ...], safety_mult: float) -> list[float]:
        q_try = [0.0] * h
        if not order_weeks:
            return q_try
        oh = h_init
        bo = u_init
        idx_pos = 0
        n_ord = len(order_weeks)

        for tau in range(h):
            arr_now = float(problem.scheduled_pipeline_arrivals[i][tau])
            if tau - li >= 0:
                arr_now += q_try[tau - li]
            d_now = float(problem.nominal_demand[i][tau])

            if idx_pos < n_ord and order_weeks[idx_pos] == tau:
                arr_t = tau + li
                next_arr = order_weeks[idx_pos + 1] + li if (idx_pos + 1 < n_ord) else h
                idx_pos += 1

                oh_p, bo_p = oh, bo
                for s in range(tau, arr_t):
                    a_s = float(problem.scheduled_pipeline_arrivals[i][s]) + (
                        q_try[s - li] if s - li >= 0 else 0.0
                    )
                    d_s = float(problem.nominal_demand[i][s])
                    if problem.fulfillment_mode == LOST:
                        oh_p = max(0.0, oh_p + a_s - d_s)
                    else:
                        net_s = (oh_p - bo_p) + a_s - d_s
                        oh_p = max(0.0, net_s)
                        bo_p = max(0.0, -net_s)

                cov_d = fsum(problem.nominal_demand[i][s] for s in range(arr_t, next_arr))
                cov_pipe = fsum(problem.scheduled_pipeline_arrivals[i][s] for s in range(arr_t, next_arr))
                prot = safety_mult * beta_i[next_arr - 1] if gamma > 1e-12 else 0.0
                raw_need = cov_d + prot + bo_p - oh_p - cov_pipe

                max_q = raw_need
                if isfinite(rem_budget[tau]):
                    max_q = min(max_q, rem_budget[tau] / c_i)
                if problem.enforce_arrival_capacity and isfinite(rem_cap_peak[arr_t]):
                    avail_peak = (
                        rem_cap_peak[arr_t] / v_i
                        - oh_p
                        - float(problem.scheduled_pipeline_arrivals[i][arr_t])
                    )
                    max_q = min(max_q, max(0.0, avail_peak))

                if raw_need > 1e-7 and max_q > 1e-7:
                    q_up = _snap_up_legal(problem, i, raw_need)
                    if (
                        (not isfinite(rem_budget[tau]) or q_up * c_i <= rem_budget[tau] + FEAS_TOL)
                        and (
                            not problem.enforce_arrival_capacity
                            or not isfinite(rem_cap_peak[arr_t])
                            or (oh_p + float(problem.scheduled_pipeline_arrivals[i][arr_t]) + q_up) * v_i
                            <= rem_cap_peak[arr_t] + FEAS_TOL
                        )
                    ):
                        q_try[tau] = q_up
                    else:
                        q_try[tau] = _snap_down_legal(problem, i, max_q)

            if problem.fulfillment_mode == LOST:
                oh = max(0.0, oh + arr_now - d_now)
            else:
                net = (oh - bo) + arr_now - d_now
                oh = max(0.0, net)
                bo = max(0.0, -net)

        return q_try

    def is_sku_plan_feasible(q_try: list[float], oh_try: list[float]) -> bool:
        for tau in range(h):
            if isfinite(rem_budget[tau]) and c_i * q_try[tau] > rem_budget[tau] + FEAS_TOL:
                return False
            if isfinite(rem_cap_end[tau]) and v_i * oh_try[tau] > rem_cap_end[tau] + FEAS_TOL:
                return False
            if problem.enforce_arrival_capacity and tau >= 1 and isfinite(rem_cap_peak[tau]):
                arr = float(problem.scheduled_pipeline_arrivals[i][tau]) + (
                    q_try[tau - li] if tau - li >= 0 else 0.0
                )
                if v_i * (oh_try[tau - 1] + arr) > rem_cap_peak[tau] + FEAS_TOL:
                    return False
        return True

    patterns: list[tuple[int, ...]] = [()]
    m = len(ctrl_weeks)
    for a in range(m):
        patterns.append((ctrl_weeks[a],))
    for a in range(m):
        for b in range(a + 1, m):
            patterns.append((ctrl_weeks[a], ctrl_weeks[b]))
    for a in range(0, min(m, 3)):
        for b in range(a + 2, m - 1):
            for c_idx in range(b + 2, m):
                patterns.append((ctrl_weeks[a], ctrl_weeks[b], ctrl_weeks[c_idx]))
    cur_pat = tuple(tau for tau in ctrl_weeks if current_q_i[tau] > FEAS_TOL)
    if cur_pat:
        patterns.append(cur_pat)

    safety_levels = (1.0, 0.5) if gamma > 1e-12 else (0.0,)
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
            res = evaluate_sku_exact(problem, i, q_try, beta_i, gamma, lead_time=li)
            sc = score_plan(res[0], q_try)
            if sc < best_score - 1e-6 and is_sku_plan_feasible(q_try, res[7]):
                best_score = sc
                best_obj = res[0]
                best_q = q_try
                best_oh = res[7]

    if best_q is None or best_oh is None:
        return None
    return best_q, best_obj, best_oh


def _coordinate_descent_staggering(
    problem: MILPProblemInput,
    q_init: list[list[float]],
    beta_table: tuple[tuple[float, ...], ...],
    gamma: float,
    l_vec: tuple[int, ...],
    sku_order: list[int],
    *,
    shadow_budget: tuple[float, ...] | None = None,
    shadow_first_sweep_scale: float = 0.0,
    max_sweeps: int = 3,
) -> tuple[list[list[float]], int]:
    """Pure-heuristic Gauss-Seidel single-SKU block coordinate descent (ZERO MILP calls).

    On sweep 0 (if `shadow_first_sweep_scale > 0`), uses Lagrangian shadow prices to
    discourage early SKUs from hoarding tight week-0/1 budget; subsequent sweeps use
    exact unpenalized objective to guarantee monotonic primal improvement.
    """
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q_mat = [list(row) for row in q_init]
    sku_obj = [0.0] * n_skus
    oh_cache: list[list[float]] = [[] for _ in range(n_skus)]

    for i in range(n_skus):
        res = evaluate_sku_exact(problem, i, q_mat[i], beta_table[i], gamma, lead_time=l_vec[i])
        sku_obj[i] = res[0]
        oh_cache[i] = res[7]

    used_bud = [
        fsum(problem.products[i].purchase_cost * q_mat[i][tau] for i in range(n_skus))
        for tau in range(h)
    ]
    used_end = [
        fsum(problem.products[i].unit_volume * oh_cache[i][tau] for i in range(n_skus))
        for tau in range(h)
    ]
    used_peak = [0.0] * h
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

    improvements = 0
    for sweep in range(max_sweeps):
        sweep_imp = 0
        s_scale = shadow_first_sweep_scale if sweep == 0 else 0.0
        for i in sku_order:
            li = l_vec[i]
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
            for tau in range(1, h):
                if isfinite(problem.warehouse_capacity[tau]):
                    own_peak = v_i * (
                        oh_cache[i][tau - 1]
                        + float(problem.scheduled_pipeline_arrivals[i][tau])
                        + (q_mat[i][tau - li] if tau - li >= 0 else 0.0)
                    )
                    rem_peak[tau] = problem.warehouse_capacity[tau] - (used_peak[tau] - own_peak)

            upd = _best_single_sku_staggered_plan(
                problem,
                i,
                beta_table[i],
                gamma,
                li,
                rem_bud,
                rem_end,
                rem_peak,
                q_mat[i],
                sku_obj[i],
                shadow_budget=shadow_budget,
                shadow_scale=s_scale,
            )
            if upd is not None:
                new_q, new_obj, new_oh = upd
                for tau in range(h):
                    used_bud[tau] += c_i * (new_q[tau] - q_mat[i][tau])
                    used_end[tau] += v_i * (new_oh[tau] - oh_cache[i][tau])
                for tau in range(1, h):
                    old_p = v_i * (
                        oh_cache[i][tau - 1]
                        + (q_mat[i][tau - li] if tau - li >= 0 else 0.0)
                    )
                    new_p = v_i * (
                        new_oh[tau - 1]
                        + (new_q[tau - li] if tau - li >= 0 else 0.0)
                    )
                    used_peak[tau] += new_p - old_p
                q_mat[i] = new_q
                sku_obj[i] = new_obj
                oh_cache[i] = new_oh
                sweep_imp += 1
                improvements += 1
        if sweep > 0 and sweep_imp == 0:
            break

    return q_mat, improvements


def recover_feasible_solution(
    problem: MILPProblemInput,
    candidate_orders: list[list[float]] | tuple[tuple[float, ...], ...],
    beta_table: tuple[tuple[float, ...], ...],
    gamma: float,
    multipliers: Multipliers,
    *,
    lead_times: tuple[int, ...] | None = None,
    enable_polish: bool = True,
) -> PrimalRecoveryResult:
    """Recover a 100% strictly feasible primal solution from Lagrangian subproblem orders.

    Pure deterministic heuristic (ZERO monolithic MILP calls):
    - Candidate A: Forward exact marginal-value repair of Lagrangian orders + local polish +
      single-SKU coordinate-descent staggering.
    - Candidate B: Lagrangian-guided anti-crowding-out staggered lot-sizing build (using
      shadow prices `multipliers.budget` on sweep 0 so early SKUs respect scarce budget weeks,
      followed by exact unpenalized coordinate-descent sweeps).
    - Candidate C: Reverse-size (small-lot-first) Lagrangian-guided staggered build to pack
      many low-CV staples cleanly before placing bulk lots.
    Returns the strictly feasible solution with the lowest exact primal objective.
    """
    t0 = perf_counter()
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    l_vec = lead_times if lead_times is not None else tuple(int(p.lead_time) for p in problem.products)
    q_seed = [list(row) for row in candidate_orders]

    # Priority 1: Economic urgency (zero-order loss avoided per dollar of nominal spend)
    urgency_scores = []
    # Priority 2: Compactness (lowest total nominal spend first, packing small/low-CV SKUs tightly)
    compact_scores = []
    for i in range(n_skus):
        p = problem.products[i]
        zero_obj = evaluate_sku_exact(
            problem, i, [0.0] * h, beta_table[i], gamma, lead_time=l_vec[i]
        )[0]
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

    # Candidate A: Repair Lagrangian candidate (with shift+local polish) + coordinate descent
    q_rep, n_rep, n_pol = _repair_and_polish_candidate(
        problem,
        q_seed,
        beta_table,
        gamma,
        multipliers,
        l_vec,
        enable_polish=enable_polish,
        allow_shift_on_trim=True,
    )
    if enable_polish:
        q_rep, cd_imp = _coordinate_descent_staggering(
            problem, q_rep, beta_table, gamma, l_vec, order_urgency, max_sweeps=3
        )
        n_pol += cd_imp
    consider(q_rep, n_rep, n_pol)

    # Candidate B & C: Lagrangian-guided staggered builds from zero orders (two anti-crowding orders)
    if enable_polish:
        has_shadow = max(multipliers.budget) > 1e-6
        sh_scale = 1.0 if has_shadow else 0.0
        for sku_ord in (order_urgency, order_compact):
            zeros = [[0.0] * h for _ in range(n_skus)]
            q_stag, cd_imp_b = _coordinate_descent_staggering(
                problem,
                zeros,
                beta_table,
                gamma,
                l_vec,
                sku_ord,
                shadow_budget=multipliers.budget,
                shadow_first_sweep_scale=sh_scale,
                max_sweeps=4,
            )
            consider(q_stag, 0, cd_imp_b)

    # Zero-order fallback guarantee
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
