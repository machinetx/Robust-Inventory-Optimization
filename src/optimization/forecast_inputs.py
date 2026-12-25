"""Strictly non-anticipative forecast & MILP input builders from DecisionContext."""

from __future__ import annotations

from src.decision_context import DecisionContext
from .contracts import ForecastHorizon, MILPProblemInput, OptimizationConfig


def build_forecast_from_context(
    ctx: DecisionContext,
    cfg: OptimizationConfig,
) -> ForecastHorizon:
    """Construct nominal demand and deviation half-widths strictly from [t-24, t-1] history.

    Nominal demand: 24-week historical mean `ctx.historical_mean[i]` repeated across horizon H.
    Deviation half-width: `cfg.deviation_scale * ctx.historical_std[i]` (ddof=1 sample std).
    No future observations or future prices are ever accessed.
    """
    h = cfg.horizon
    nominal = tuple(
        (float(mu),) * h for mu in ctx.historical_mean
    )
    half_width = tuple(
        (float(cfg.deviation_scale * sd),) * h for sd in ctx.historical_std
    )
    return ForecastHorizon(
        period=ctx.period,
        horizon=h,
        sku_ids=ctx.sku_ids,
        nominal_demand=nominal,
        deviation_half_width=half_width,
        history_window_start=ctx.history_window_start,
        history_window_end=ctx.history_window_end,
        deviation_scale=cfg.deviation_scale,
    )


def build_milp_input_from_context(
    ctx: DecisionContext,
    cfg: OptimizationConfig,
) -> MILPProblemInput:
    """Map an online `DecisionContext` into a self-contained `MILPProblemInput`.

    Timing alignment with Phase 2 `Engine`:
    - `begin_period(t)` has ALREADY processed receipts due at <= t and cleared old backorders.
    - Therefore `scheduled_pipeline_arrivals[i][0]` is strictly 0.0.
    - Any remaining pipeline order with `arrival_period <= t + 1` (including orders deferred
      at period t due to capacity) is scheduled for arrival at tau = 1 (period t + 1).
    - Orders with `t + 2 <= arrival_period <= t + H - 1` map to tau = arrival_period - t.
    - Orders with `arrival_period >= t + H` remain in closing pipeline at tau = H - 1.
    - Future budgets and capacities are held constant at `ctx.resource_constraints` (no future peek).
    """
    forecast = build_forecast_from_context(ctx, cfg)
    n_skus = len(ctx.sku_ids)
    h = cfg.horizon
    t_now = ctx.period
    sku_to_idx = {sku: i for i, sku in enumerate(ctx.sku_ids)}

    pipe_arr = [[0.0] * h for _ in range(n_skus)]
    pipe_beyond = [0.0] * n_skus

    for order in ctx.pipeline_orders:
        rem = float(order.remaining_quantity)
        if rem <= 0.0:
            continue
        i = sku_to_idx[order.sku_id]
        # Period t receipts already occurred; earliest next receipt is period t + 1 (tau = 1)
        rel = order.arrival_period - t_now
        if rel <= 1:
            if h > 1:
                pipe_arr[i][1] += rem
            else:
                pipe_beyond[i] += rem
        elif rel < h:
            pipe_arr[i][rel] += rem
        else:
            pipe_beyond[i] += rem

    budget = float(ctx.resource_constraints.purchasing_budget)
    capacity = float(ctx.resource_constraints.warehouse_capacity)

    return MILPProblemInput(
        sku_ids=ctx.sku_ids,
        products=ctx.product_parameters,
        horizon=h,
        nominal_demand=forecast.nominal_demand,
        deviation_half_width=forecast.deviation_half_width,
        initial_on_hand=tuple(float(x) for x in ctx.current_inventory),
        initial_backorders=tuple(float(x) for x in ctx.current_backorders),
        scheduled_pipeline_arrivals=tuple(tuple(row) for row in pipe_arr),
        existing_pipeline_beyond_horizon=tuple(pipe_beyond),
        purchasing_budget=(budget,) * h,
        warehouse_capacity=(capacity,) * h,
        fulfillment_mode=cfg.fulfillment_mode,
        terminal=cfg.terminal,
        allow_shortage=True,
        enforce_terminal_zero=False,
        enforce_moq_and_pack=True,
        enforce_integrality=True,
        enforce_arrival_capacity=cfg.enforce_arrival_capacity,
        capacity_slack_penalty=cfg.capacity_slack_penalty,
        include_purchase_in_objective=False,
        use_operating_loss_objective=True,
    )
