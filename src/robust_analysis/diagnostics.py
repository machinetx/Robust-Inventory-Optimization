"""Phase 5 Diagnostics: Tight-Budget High-Gamma Crowding-Out & Downside-Demand Capacity Deferral."""

from __future__ import annotations

from math import fsum

import numpy as np

from src.simulation.state import Scenario


def compute_sku_cv_profile(
    case: Scenario,
    history,
    reference_period: int = 200,
    window: int = 24,
) -> dict[str, dict[str, float | int | str]]:
    """Compute non-anticipative [reference_period - window, reference_period - 1] CV stats per SKU.

    Strictly uses training history before `reference_period` (e.g., Periods 176-199).
    """
    hist = history.get_sales_history(reference_period, window)
    stats: list[tuple[str, float, float, float]] = []
    for p in case.products:
        sub = hist[hist.sku_id == p.sku_id].sort_values("period_id")
        vals = sub.observed_sales.to_numpy(dtype=float)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        cv = sd / mu if mu > 0 else 0.0
        stats.append((p.sku_id, mu, sd, cv))

    # Rank descending by CV (1 = highest volatility SKU)
    ranked = sorted(stats, key=lambda x: (-x[3], x[0]))
    n = len(ranked)
    profile: dict[str, dict[str, float | int | str]] = {}
    for rank_idx, (sku, mu, sd, cv) in enumerate(ranked, start=1):
        if rank_idx <= n // 3:
            tier = "High_CV"
        elif rank_idx <= (2 * n) // 3:
            tier = "Mid_CV"
        else:
            tier = "Low_CV"
        profile[sku] = dict(
            sku_id=sku,
            hist_mean_24w=mu,
            hist_std_24w=sd,
            hist_cv=cv,
            cv_rank=rank_idx,
            cv_tier=tier,
        )
    return profile


def compute_crowding_out_rows(
    case: Scenario,
    ledger: tuple,
    cv_profile: dict[str, dict[str, float | int | str]],
    *,
    policy_label: str,
    policy_id: str,
    gamma: float,
    kappa: float,
) -> list[dict]:
    """Aggregate 26-week SKU-level budget share, orders, stock, and lost sales for crowding-out analysis."""
    n = len(case.products)
    spend = [0.0] * n
    fixed = [0.0] * n
    order_qty = [0.0] * n
    order_cnt = [0] * n
    demand = [0.0] * n
    fill = [0.0] * n
    lost = [0.0] * n
    lost_margin = [0.0] * n
    oh_sum = [0.0] * n
    defer_sum = [0.0] * n
    periods = len(ledger)

    for res in ledger:
        for i, (p, fl) in enumerate(zip(case.products, res.flows, strict=True)):
            spend[i] += p.purchase_cost * fl.ordered_quantity
            if fl.ordered_quantity > 0:
                fixed[i] += p.fixed_order_cost
                order_cnt[i] += 1
            order_qty[i] += fl.ordered_quantity
            demand[i] += fl.new_demand
            fill[i] += fl.immediate_fulfillment
            lost[i] += fl.lost_sales
            lost_margin[i] += (p.selling_price_reference - p.purchase_cost) * fl.lost_sales
            oh_sum[i] += fl.closing_on_hand
            defer_sum[i] += fl.deferred_quantity

    total_spend = fsum(spend)
    total_lost = fsum(lost)
    total_lost_margin = fsum(lost_margin)

    rows = []
    for i, p in enumerate(case.products):
        prof = cv_profile[p.sku_id]
        rows.append(
            dict(
                policy_label=policy_label,
                policy_id=policy_id,
                gamma=gamma,
                kappa=kappa,
                sku_id=p.sku_id,
                cv_rank=prof["cv_rank"],
                cv_tier=prof["cv_tier"],
                hist_mean_24w=prof["hist_mean_24w"],
                hist_std_24w=prof["hist_std_24w"],
                hist_cv=prof["hist_cv"],
                purchase_cost=p.purchase_cost,
                unit_margin=p.selling_price_reference - p.purchase_cost,
                total_demand=demand[i],
                total_ordered_qty=order_qty[i],
                order_weeks=order_cnt[i],
                procurement_spending=spend[i],
                budget_share=spend[i] / total_spend if total_spend > 0 else 0.0,
                fixed_order_cost=fixed[i],
                immediate_fulfillment=fill[i],
                sku_fill_rate=fill[i] / demand[i] if demand[i] > 0 else 1.0,
                lost_sales_qty=lost[i],
                lost_sales_qty_share=lost[i] / total_lost if total_lost > 0 else 0.0,
                lost_sales_margin=lost_margin[i],
                lost_sales_margin_share=(
                    lost_margin[i] / total_lost_margin if total_lost_margin > 0 else 0.0
                ),
                avg_closing_on_hand=oh_sum[i] / periods,
                total_deferred_qty=defer_sum[i],
            )
        )
    return rows


def compute_capacity_deferral_rows(
    case: Scenario,
    history,
    ledger: tuple,
    *,
    policy_label: str,
    policy_id: str,
    gamma: float | None,
    kappa: float | None,
    window: int = 24,
) -> list[dict]:
    """Compute weekly downside-demand vs FIFO capacity deferral diagnostics from an Engine ledger."""
    rows = []
    prev_demand_surprise: float | None = None
    prev_demand_ratio: float | None = None

    for res in ledger:
        t = int(res.resource.period_id)
        # Non-anticipative 24-week mean forecast available at period t
        hist = history.get_sales_history(t, window)
        mean_map = hist.groupby("sku_id")["observed_sales"].mean().to_dict()
        nominal_total = fsum(float(mean_map[p.sku_id]) for p in case.products)
        actual_total = fsum(float(fl.new_demand) for fl in res.flows)
        surprise = actual_total - nominal_total
        ratio = actual_total / nominal_total if nominal_total > 0 else 1.0

        opening_vol = fsum(
            p.unit_volume * fl.opening_on_hand for p, fl in zip(case.products, res.flows, strict=True)
        )
        sched_vol = fsum(
            p.unit_volume * fl.scheduled_arrivals
            for p, fl in zip(case.products, res.flows, strict=True)
        )
        recv_vol = fsum(
            p.unit_volume * fl.received_quantity
            for p, fl in zip(case.products, res.flows, strict=True)
        )
        def_vol = fsum(
            p.unit_volume * fl.deferred_quantity
            for p, fl in zip(case.products, res.flows, strict=True)
        )
        cap = float(res.resource.warehouse_capacity)
        pre_cap_peak_vol = opening_vol + sched_vol
        post_recv_vol = float(res.audit.receipt_volume)
        closing_vol = float(res.audit.closing_volume)

        rows.append(
            dict(
                policy_label=policy_label,
                policy_id=policy_id,
                gamma=gamma,
                kappa=kappa,
                period=t,
                warehouse_capacity=cap,
                nominal_demand_total=nominal_total,
                actual_demand_total=actual_total,
                demand_surprise=surprise,
                demand_vs_nominal_ratio=ratio,
                prev_week_demand_surprise=prev_demand_surprise,
                prev_week_demand_ratio=prev_demand_ratio,
                prev_week_below_nominal=(
                    None if prev_demand_surprise is None else bool(prev_demand_surprise < 0.0)
                ),
                opening_on_hand_volume=opening_vol,
                scheduled_arrivals_volume=sched_vol,
                pre_cap_peak_volume=pre_cap_peak_vol,
                pre_cap_excess_volume=max(0.0, pre_cap_peak_vol - cap),
                received_volume=recv_vol,
                deferred_volume=def_vol,
                deferral_triggered=bool(def_vol > 1e-9),
                weekly_deferral_rate=def_vol / sched_vol if sched_vol > 0 else 0.0,
                post_receipt_volume=post_recv_vol,
                closing_volume=closing_vol,
                receipt_capacity_util=post_recv_vol / cap,
                closing_capacity_util=closing_vol / cap,
            )
        )
        prev_demand_surprise = surprise
        prev_demand_ratio = ratio

    return rows
