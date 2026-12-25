"""Controlled Multi-Scale Synthetic Benchmark Generator (12 -> 1,000 SKUs, Phase 7 Task 3).

EXPLICIT PROVENANCE DECLARATION:
- Instances produced by this module are **SYNTHETIC SCALABILITY BENCHMARKS** calibrated
  from the frozen CA_1 12-SKU Training-window (Periods 176-199) empirical parameter pool.
- They are NEVER claimed to be real Walmart store data, and NEVER access sealed Testing
  data (Periods 226-277).
- Designed to preserve real SKU heterogeneity (prices, margins, fixed costs, MOQ, pack
  multiples, demand means, CVs, unit volumes) and genuinely binding cross-SKU coupling
  constraints (weekly purchasing budget & shared warehouse capacity) so Gurobi Presolve
  cannot trivially decompose or eliminate integer variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, fsum
from pathlib import Path

import numpy as np

from src.decision_context import build_context
from src.decomposition.contracts import Multipliers
from src.decomposition.subproblem import SKUSubproblemPool
from src.freeze import load_frozen
from src.optimization.contracts import MILPProblemInput, OptimizationConfig, SolverConfig
from src.optimization.forecast_inputs import build_milp_input_from_context
from src.simulation.engine import Engine
from src.simulation.state import LOST, Product, Scenario, check, scalar

SCALE_GRID: tuple[int, ...] = (12, 50, 100, 250, 500, 1000)


@dataclass(frozen=True, slots=True)
class EmpiricalParentSKU:
    """Frozen CA_1 training-period empirical template for one parent SKU."""

    parent_sku_id: str
    selling_price: float
    purchase_cost: float
    gross_margin: float
    annual_holding_rate: float
    fixed_order_ratio: float  # K / (c * d_bar)
    moq_ratio: float  # MOQ / d_bar
    demand_mean: float
    demand_cv: float
    initial_stock_weeks: float
    unit_volume: float


@dataclass(frozen=True, slots=True)
class SyntheticScaleConfig:
    """Reproducible configuration for synthetic 12-1,000 SKU scaling benchmarks."""

    n_skus: int
    horizon: int = 8
    seed: int = 202607
    budget_coverage_ratio: float = 0.95  # weekly budget / sum(c_i * d_bar_i), within [0.85, 1.10]
    capacity_weeks_ratio: float = 2.60  # shared warehouse capacity / sum(v_i * d_bar_i)
    opening_stock_weeks_range: tuple[float, float] = (0.95, 1.75)
    fulfillment_mode: str = LOST
    deviation_scale: float = 1.0
    enforce_arrival_capacity: bool = True

    def __post_init__(self) -> None:
        check(isinstance(self.n_skus, int) and self.n_skus >= 1, "n_skus >= 1")
        check(isinstance(self.horizon, int) and self.horizon >= 2, "horizon >= 2")
        scalar(self.budget_coverage_ratio, "budget_coverage_ratio", positive=True)
        scalar(self.capacity_weeks_ratio, "capacity_weeks_ratio", positive=True)
        check(
            0.0 < self.opening_stock_weeks_range[0] <= self.opening_stock_weeks_range[1],
            "invalid opening_stock_weeks_range",
        )


@dataclass(frozen=True, slots=True)
class GeneratedScaleInstance:
    """Self-contained synthetic scaling benchmark instance with calibration metadata."""

    instance_id: str
    provenance: str
    config: SyntheticScaleConfig
    problem: MILPProblemInput
    nominal_weekly_spend: float
    nominal_weekly_volume: float
    weekly_budget: float
    warehouse_capacity: float
    opening_volume: float
    opening_capacity_utilization: float
    active_binary_vars: int
    mean_cv: float
    min_cv: float
    max_cv: float
    nonzero_pack_multiple_skus: int


def load_ca1_empirical_parent_pool(root: str | Path = ".") -> tuple[EmpiricalParentSKU, ...]:
    """Extract the 12 frozen CA_1 parent templates strictly from Training freeze (Period <= 199)."""
    snap, history = load_frozen(root)
    case = Scenario.from_snapshot(snap)
    eng = Engine(case, mode=LOST)
    eng.begin_period(200)
    ctx = build_context(history, eng)
    prob = build_milp_input_from_context(
        ctx,
        OptimizationConfig(policy_id="B5", horizon=8, fulfillment_mode=LOST, gamma=1.0, deviation_scale=1.0),
    )

    templates: list[EmpiricalParentSKU] = []
    for i, p in enumerate(prob.products):
        d_mean = float(prob.nominal_demand[i][0])
        d_std = float(prob.deviation_half_width[i][0])
        cv = d_std / max(1e-9, d_mean)
        gross_margin = (p.selling_price_reference - p.purchase_cost) / p.selling_price_reference
        ann_hold = p.holding_cost * 52.0 / p.purchase_cost
        k_ratio = p.fixed_order_cost / max(1e-9, p.purchase_cost * d_mean)
        moq_ratio = p.minimum_order_quantity / max(1e-9, d_mean)
        oh_weeks = float(prob.initial_on_hand[i]) / max(1e-9, d_mean)
        templates.append(
            EmpiricalParentSKU(
                parent_sku_id=p.sku_id,
                selling_price=float(p.selling_price_reference),
                purchase_cost=float(p.purchase_cost),
                gross_margin=float(gross_margin),
                annual_holding_rate=float(ann_hold),
                fixed_order_ratio=float(k_ratio),
                moq_ratio=float(moq_ratio),
                demand_mean=d_mean,
                demand_cv=cv,
                initial_stock_weeks=oh_weeks,
                unit_volume=float(p.unit_volume),
            )
        )
    return tuple(templates)


def generate_scaled_instance(
    cfg: SyntheticScaleConfig,
    parent_pool: tuple[EmpiricalParentSKU, ...] | None = None,
    root: str | Path = ".",
) -> GeneratedScaleInstance:
    """Generate a reproducible, tightly coupled synthetic N-SKU benchmark instance.

    Sampling protocol:
    - Stratified round-robin cycling through all 12 CA_1 parent templates + deterministic RNG
      bounded perturbations so every scale preserves full parent-pool heterogeneity.
    - Perturbation bounds:
        * selling_price:      parent * U(0.85, 1.20)
        * gross_margin:       clip(parent * U(0.82, 1.24), 0.18, 0.34)
        * annual_hold_rate:   parent * U(0.82, 1.20)
        * fixed_order_ratio:  parent * U(0.85, 1.30)  (always > 0 -> active binary y_{i,tau})
        * moq_ratio:          parent * U(0.85, 1.30)  (always >= 1 -> active MOQ)
        * order_multiple:     70% mult=1, 20% mult=2, 10% mult=4 (MOQ rounded up to multiple)
        * unit_volume:        U(0.75, 1.30)
        * demand_mean:        parent * U(0.80, 1.25) with mild weekly SKU-specific ripple (+/-8%)
        * demand_cv:          clip(parent * U(0.85, 1.18), 0.08, 1.05)
        * initial_on_hand:    rounded demand_mean * U(opening_stock_weeks_range)
    - Coupling calibration:
        * weekly_budget      = budget_coverage_ratio * sum_i(c_i * mean_d_i)
        * warehouse_capacity = capacity_weeks_ratio * sum_i(v_i * mean_d_i)
    """
    pool = parent_pool if parent_pool is not None else load_ca1_empirical_parent_pool(root)
    rng = np.random.default_rng(cfg.seed + cfg.n_skus * 1009)
    n_p = len(pool)
    h = cfg.horizon

    sku_ids: list[str] = []
    products: list[Product] = []
    nom_demands: list[tuple[float, ...]] = []
    dev_widths: list[tuple[float, ...]] = []
    init_oh: list[float] = []
    cvs: list[float] = []
    mean_spends: list[float] = []
    mean_vols: list[float] = []
    nonzero_pack = 0

    for idx in range(cfg.n_skus):
        tpl = pool[idx % n_p]
        sku_id = f"SYN_{cfg.n_skus:04d}_SKU_{idx + 1:04d}"
        sku_ids.append(sku_id)

        price = round(tpl.selling_price * float(rng.uniform(0.85, 1.20)), 4)
        margin = float(np.clip(tpl.gross_margin * float(rng.uniform(0.82, 1.24)), 0.18, 0.34))
        cost = round(price * (1.0 - margin), 4)
        ann_hold = tpl.annual_holding_rate * float(rng.uniform(0.82, 1.20))
        hold_cost = round(ann_hold * cost / 52.0, 6)

        d_base = tpl.demand_mean * float(rng.uniform(0.80, 1.25))
        # Mild deterministic weekly profile prevents trivial Gurobi period symmetry
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amp = float(rng.uniform(0.03, 0.10))
        d_week = tuple(
            round(max(5.0, d_base * (1.0 + amp * float(np.sin(phase + 0.8 * tau)))), 3)
            for tau in range(h)
        )
        d_mean_eff = fsum(d_week) / h

        cv = float(np.clip(tpl.demand_cv * float(rng.uniform(0.85, 1.18)), 0.08, 1.05))
        cvs.append(cv)
        dev_week = tuple(round(cfg.deviation_scale * cv * d_tau, 4) for d_tau in d_week)

        k_ratio = tpl.fixed_order_ratio * float(rng.uniform(0.85, 1.30))
        fixed_cost = round(max(2.0, k_ratio * cost * d_mean_eff), 4)

        u_pack = float(rng.random())
        if u_pack < 0.70:
            pack_mult = 1
        elif u_pack < 0.90:
            pack_mult = 2
            nonzero_pack += 1
        else:
            pack_mult = 4
            nonzero_pack += 1

        moq_ratio = tpl.moq_ratio * float(rng.uniform(0.85, 1.30))
        raw_moq = max(pack_mult, int(ceil(moq_ratio * d_mean_eff)))
        moq = int(ceil(raw_moq / pack_mult) * pack_mult)

        unit_vol = round(float(rng.uniform(0.75, 1.30)), 4)

        prod = Product(
            sku_id=sku_id,
            purchase_cost=cost,
            selling_price_reference=price,
            holding_cost=hold_cost,
            backorder_cost=0.25,
            lost_sales_penalty=0.0,
            fixed_order_cost=fixed_cost,
            minimum_order_quantity=moq,
            order_multiple=pack_mult,
            lead_time=1,
            unit_volume=unit_vol,
            is_divisible=False,
        )
        products.append(prod)
        nom_demands.append(d_week)
        dev_widths.append(dev_week)

        oh_wks = float(rng.uniform(*cfg.opening_stock_weeks_range))
        init_oh.append(float(int(round(oh_wks * d_mean_eff))))
        mean_spends.append(cost * d_mean_eff)
        mean_vols.append(unit_vol * d_mean_eff)

    nom_weekly_spend = fsum(mean_spends)
    nom_weekly_vol = fsum(mean_vols)
    weekly_budget = round(cfg.budget_coverage_ratio * nom_weekly_spend, 4)
    warehouse_capacity = round(cfg.capacity_weeks_ratio * nom_weekly_vol, 4)
    opening_vol = fsum(products[i].unit_volume * init_oh[i] for i in range(cfg.n_skus))

    # Guarantee zero-order opening feasibility with comfortable headroom
    check(
        opening_vol <= 0.85 * warehouse_capacity,
        f"Opening volume ({opening_vol:.1f}) too close to capacity ({warehouse_capacity:.1f})",
    )

    problem = MILPProblemInput(
        sku_ids=tuple(sku_ids),
        products=tuple(products),
        horizon=h,
        nominal_demand=tuple(nom_demands),
        deviation_half_width=tuple(dev_widths),
        initial_on_hand=tuple(init_oh),
        initial_backorders=(0.0,) * cfg.n_skus,
        scheduled_pipeline_arrivals=((0.0,) * h,) * cfg.n_skus,
        existing_pipeline_beyond_horizon=(0.0,) * cfg.n_skus,
        purchasing_budget=(weekly_budget,) * h,
        warehouse_capacity=(warehouse_capacity,) * h,
        fulfillment_mode=cfg.fulfillment_mode,
        allow_shortage=True,
        enforce_terminal_zero=False,
        enforce_moq_and_pack=True,
        enforce_integrality=True,
        enforce_arrival_capacity=cfg.enforce_arrival_capacity,
        capacity_slack_penalty=1e4,
        include_purchase_in_objective=False,
        use_operating_loss_objective=True,
    )

    return GeneratedScaleInstance(
        instance_id=f"SYN_SCALE_{cfg.n_skus:04d}_H{h}_S{cfg.seed}",
        provenance="synthetic_scalability_benchmark_calibrated_from_CA1_training_freeze",
        config=cfg,
        problem=problem,
        nominal_weekly_spend=nom_weekly_spend,
        nominal_weekly_volume=nom_weekly_vol,
        weekly_budget=weekly_budget,
        warehouse_capacity=warehouse_capacity,
        opening_volume=opening_vol,
        opening_capacity_utilization=opening_vol / warehouse_capacity,
        active_binary_vars=cfg.n_skus * (h - 1),
        mean_cv=fsum(cvs) / len(cvs),
        min_cv=min(cvs),
        max_cv=max(cvs),
        nonzero_pack_multiple_skus=nonzero_pack,
    )


def verify_instance_tightness(
    inst: GeneratedScaleInstance,
    gamma: float = 0.0,
) -> dict[str, float | bool | int]:
    """Verify that the lambda=0 uncoupled solution genuinely violates coupling constraints.

    Confirms that the synthetic instance is NOT trivially decoupled by Gurobi Presolve:
    - Fixed ordering costs K_i > 0 and MOQ > 0 hold for 100% of SKUs.
    - Opening zero-order state is strictly capacity-feasible.
    - Uncoupled (lambda=0) solution strictly violates weekly purchasing budget.
    """
    prob = inst.problem
    n_skus = len(prob.sku_ids)
    h = prob.horizon

    all_k_pos = all(p.fixed_order_cost > 0.0 for p in prob.products)
    all_moq_pos = all(p.minimum_order_quantity >= 1 for p in prob.products)
    opening_feasible = inst.opening_volume <= inst.warehouse_capacity - 1e-6

    solver_cfg = SolverConfig(mip_gap=1e-3, time_limit_seconds=5.0, threads=1, seed=42)
    with SKUSubproblemPool(prob, gamma, solver_cfg) as pool:
        _lb, _val, sub_res, _u, _s = pool.solve_all(Multipliers.zeros(h))

    max_bud_ratio = 0.0
    max_peak_ratio = 0.0
    bud_viol_weeks = 0
    cap_viol_weeks = 0
    for tau in range(h):
        spend = fsum(prob.products[i].purchase_cost * sub_res[i].order_quantities[tau] for i in range(n_skus))
        ratio_b = spend / prob.purchasing_budget[tau]
        max_bud_ratio = max(max_bud_ratio, ratio_b)
        if spend > prob.purchasing_budget[tau] + 1e-6:
            bud_viol_weeks += 1

        if tau >= 1:
            peak_vol = fsum(
                prob.products[i].unit_volume
                * (sub_res[i].on_hand[tau - 1] + sub_res[i].order_quantities[tau - 1])
                for i in range(n_skus)
            )
            ratio_c = peak_vol / prob.warehouse_capacity[tau]
            max_peak_ratio = max(max_peak_ratio, ratio_c)
            if peak_vol > prob.warehouse_capacity[tau] + 1e-6:
                cap_viol_weeks += 1

    tight_ok = all_k_pos and all_moq_pos and opening_feasible and (max_bud_ratio > 1.05) and (bud_viol_weeks >= 1)
    return dict(
        n_skus=n_skus,
        gamma=float(gamma),
        all_fixed_costs_positive=all_k_pos,
        all_moq_positive=all_moq_pos,
        opening_feasible=opening_feasible,
        uncoupled_max_budget_ratio=max_bud_ratio,
        uncoupled_budget_viol_weeks=bud_viol_weeks,
        uncoupled_max_peak_cap_ratio=max_peak_ratio,
        uncoupled_cap_viol_weeks=cap_viol_weeks,
        tight_coupling_verified=tight_ok,
    )
