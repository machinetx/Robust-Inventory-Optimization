"""Public immutable inputs and proposal records. One row per SKU and period."""

from dataclasses import dataclass
from math import isclose
from ..decision_context import DecisionContext, WINDOW
from .statistics import Weekly, valid, require
from .rounding import Legal, legalize


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    policy_id: str
    alpha: float = 0.95
    history_window: int = WINDOW
    review_period: int = 1
    safety_stock_multiplier: float = 1.0
    order_gap_multiplier: float = 1.0
    multi_batch: bool = False
    normal_on_totals: bool = False
    # A unit step of 1 is ambiguous for divisible Phase 2 products.
    continuous_unit_pack: bool = False

    def __post_init__(self):
        require(self.policy_id in ("B0", "B1", "B2", "B3"), "unsupported policy")
        require(valid(self.alpha) and 0.5 <= self.alpha < 1, "alpha must be in [0.5,1)")
        require(
            type(self.history_window) is int and self.history_window == WINDOW,
            "frozen history length",
        )
        require(
            type(self.review_period) is int and self.review_period >= 1,
            "invalid review period",
        )
        require(
            all(
                valid(x) and x >= 0
                for x in (self.safety_stock_multiplier, self.order_gap_multiplier)
            ),
            "invalid B2 multiplier",
        )
        require(
            self.policy_id == "B2"
            or self.safety_stock_multiplier == self.order_gap_multiplier == 1,
            "multipliers only for B2",
        )
        require(
            all(
                type(x) is bool
                for x in (
                    self.multi_batch,
                    self.normal_on_totals,
                    self.continuous_unit_pack,
                )
            ),
            "invalid variant flag",
        )
        require(
            not self.multi_batch or self.policy_id == "B1", "multi_batch only for B1"
        )
        require(
            not self.normal_on_totals or self.policy_id == "B0",
            "normal_on_totals only for B0",
        )


@dataclass(frozen=True, slots=True)
class PolicyProposal:
    policy_id: str
    period: int
    sku_id: str
    history_window: int
    review_period: int
    lead_time: int
    protection_period: int
    inventory_position: float
    estimated_mean: float
    estimated_std: float
    coefficient_of_variation: float | None
    target_service_quantile: float
    mean_protection: float
    std_protection: float | None
    safety_stock: float | None
    reorder_point: float | None
    target_inventory: float | None
    economic_order_quantity: float | None
    triggered: bool
    raw_order_quantity: float
    integer_order_quantity: int | None
    moq_adjusted_quantity: float
    pack_adjusted_quantity: float
    proposed_quantity: float
    requested_procurement_cost: float
    requested_volume: float
    diagnostic_flags: tuple[str, ...]
    integer_uplift_quantity: float
    moq_uplift_quantity: float
    pack_uplift_quantity: float
    additional_procurement_spending: float
    overshoot_above_target: float | None
    order_induced_overshoot: float | None
    batch_count_effect: float | None
    minimum_order_quantity: float
    order_multiple: float | None
    purchase_cost: float
    variant: str
    fixed_legal_batch: float | None
    raw_batch_count: int | None
    legal_batch_count: int | None
    single_batch_shortfall: float | None
    sample_size: int | None
    quantile_rank: int | None
    empirical_target: float | None
    unique_sample_count: int | None
    tail_observation_count: int | None
    target_equals_sample_max: bool | None
    overlapping_windows: bool | None


@dataclass(frozen=True, slots=True)
class Rule:
    m: float
    sd: float | None
    raw: float
    trigger: bool
    safety: float | None = None
    s: float | None = None
    target: float | None = None
    eoq: float | None = None
    flags: tuple = ()
    variant: str = "main"
    legal: Legal | None = None
    batch: float | None = None
    raw_n: int | None = None
    legal_n: int | None = None
    shortfall: float | None = None
    samples: tuple = ()
    rank: int | None = None


def inputs(ctx: DecisionContext, cfg: PolicyConfig):
    require(
        isinstance(ctx, DecisionContext) and isinstance(cfg, PolicyConfig),
        "context/config required",
    )
    t = ctx.period
    require(
        t == ctx.as_of_period == ctx.resource_constraints.period_id
        and ctx.history_window_end == t - 1
        and ctx.history_window_start == t - cfg.history_window
        and not ctx.allowed_future_information,
        "time or information violation",
    )
    require(ctx.units[-1] == "week", "weekly units required")
    keys = ctx.sku_ids
    require(
        keys
        and len(set(keys)) == len(keys)
        and tuple(p.sku_id for p in ctx.product_parameters) == keys,
        "misaligned products",
    )
    transit = dict.fromkeys(keys, 0)
    ids = set()
    for o in ctx.pipeline_orders:
        require(
            o.sku_id in transit
            and o.order_id not in ids
            and 0 < o.order_period < t
            and o.arrival_period > o.order_period
            and valid(o.remaining_quantity)
            and 0 < o.remaining_quantity <= o.order_quantity,
            "invalid pipeline",
        )
        transit[o.sku_id] += o.remaining_quantity
        ids.add(o.order_id)
    for p, y, prices, h, b, ip, mu, sd in zip(
        ctx.product_parameters,
        ctx.historical_observed_sales,
        ctx.historical_known_prices,
        ctx.current_inventory,
        ctx.current_backorders,
        ctx.inventory_position,
        ctx.historical_mean,
        ctx.historical_std,
        strict=True,
    ):
        require(len(y) == len(prices) == cfg.history_window, "incomplete history")
        require(
            all(valid(v) and v >= 0 for v in (h, b)) and valid(ip), "invalid inventory"
        )
        if not p.is_divisible:
            require(
                all(int(v) == v for v in (h, b, transit[p.sku_id], ip, *y)),
                "fractional integer goods",
            )
        expected = h + transit[p.sku_id] - b
        require(
            isclose(expected, ip, rel_tol=0, abs_tol=1e-9 if p.is_divisible else 0),
            "position inconsistent",
        )
        w = Weekly.estimate(y, cfg.review_period + p.lead_time)
        require(
            isclose(mu, w.mu, rel_tol=1e-12, abs_tol=1e-12)
            and isclose(sd, w.sigma, rel_tol=1e-12, abs_tol=1e-12),
            "inconsistent history statistics",
        )
        step = (
            None
            if p.is_divisible and p.order_multiple == 1 and not cfg.continuous_unit_pack
            else p.order_multiple
        )
        yield p, w, ip, step


def proposal(ctx, cfg, p, w, ip, step, r):
    z = r.legal or legalize(r.raw, p.minimum_order_quantity, step, p.is_divisible)
    q = z.packed
    flags = list(r.flags)
    for key, amount in (
        ("integer_uplift", z.integer_uplift),
        ("moq_uplift", z.moq_uplift),
        ("pack_uplift", z.pack_uplift),
    ):
        if amount > 1e-12:
            flags.append(key)
    if step is None:
        flags.append("continuous_no_explicit_step")
        if q and (round(q) == 0 or abs(q - round(q)) > 1e-9):
            flags.append("phase2_unit_step_incompatible")
    if not w.mu:
        flags.append("zero_mean")
    samples = r.samples
    cost = p.purchase_cost * q
    vol = p.unit_volume * q
    require(
        all(valid(x) and x >= 0 for x in (cost, vol, r.raw, q)),
        "nonfinite or negative proposal",
    )
    return PolicyProposal(
        policy_id=cfg.policy_id,
        period=ctx.period,
        sku_id=p.sku_id,
        history_window=cfg.history_window,
        review_period=cfg.review_period,
        lead_time=p.lead_time,
        protection_period=w.protection,
        inventory_position=ip,
        estimated_mean=w.mu,
        estimated_std=w.sigma,
        coefficient_of_variation=w.sigma / w.mu if w.mu else None,
        target_service_quantile=cfg.alpha,
        mean_protection=r.m,
        std_protection=r.sd,
        safety_stock=r.safety,
        reorder_point=r.s,
        target_inventory=r.target,
        economic_order_quantity=r.eoq,
        triggered=r.trigger,
        raw_order_quantity=r.raw,
        integer_order_quantity=z.integer,
        moq_adjusted_quantity=z.moq,
        pack_adjusted_quantity=q,
        proposed_quantity=q,
        requested_procurement_cost=cost,
        requested_volume=vol,
        diagnostic_flags=tuple(flags),
        integer_uplift_quantity=z.integer_uplift,
        moq_uplift_quantity=z.moq_uplift,
        pack_uplift_quantity=z.pack_uplift,
        additional_procurement_spending=(q - r.raw) * p.purchase_cost,
        overshoot_above_target=None if r.target is None else max(0, ip + q - r.target),
        order_induced_overshoot=None
        if r.target is None
        else max(0, ip + q - r.target) - max(0, ip - r.target),
        batch_count_effect=(r.legal_n - r.raw_n) * (r.raw / r.raw_n)
        if r.raw_n
        else None,
        minimum_order_quantity=p.minimum_order_quantity,
        order_multiple=step,
        purchase_cost=p.purchase_cost,
        variant=r.variant,
        fixed_legal_batch=r.batch,
        raw_batch_count=r.raw_n,
        legal_batch_count=r.legal_n,
        single_batch_shortfall=r.shortfall,
        sample_size=len(samples) if samples else None,
        quantile_rank=r.rank,
        empirical_target=r.target if samples else None,
        unique_sample_count=len(set(samples)) if samples else None,
        tail_observation_count=sum(v > r.target for v in samples) if samples else None,
        target_equals_sample_max=r.target == max(samples) if samples else None,
        overlapping_windows=len(samples) > 1 and w.protection > 1 if samples else None,
    )
