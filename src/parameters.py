"""Separate regression, experimental and direct enterprise input paths."""

import math
from pathlib import Path
import pandas as pd
from .contracts import (
    require,
    Snapshot,
    UNITS,
    minimum_lot,
    validate_products,
    validate_resources,
)
from .io import read_json


def units(cfg):
    return {k: cfg[k] for k in UNITS}


def resources(cfg, periods, budget, capacity):
    return pd.DataFrame(
        {
            "period_id": list(periods),
            "purchasing_budget": budget,
            "warehouse_capacity": capacity,
            **units(cfg),
        }
    )


def build_parameters(cfg, inputs, selection, periods, absolute_budget=None):
    """Use a frozen training-end input frame only. No access to raw future rows."""
    require(cfg["mode"] in ["benchmark", "scenario"], "基准生成器拒绝其他模式")
    require(
        cfg["time_unit"] == "week" and cfg["quantity_unit"] == "item",
        "本生成公式适用于整件周度数据",
    )
    chosen = selection[selection.selected]
    require(
        len(chosen) > 0
        and chosen.selection_period.nunique() == 1
        and set(inputs.sku_id) == set(chosen.sku_id)
        and inputs.sku_id.is_unique
        and chosen.store_id.eq(cfg["store"]).all()
        and inputs.store_id.eq(cfg["store"]).all(),
        "冻结商品集不匹配",
    )
    cut = int(chosen.selection_period.iloc[0])
    require(
        inputs.as_of_period.eq(cut + 1).all()
        and inputs.selection_period.eq(cut).all()
        and inputs.window_end.eq(cut).all()
        and inputs.latest_source_period.eq(cut).all()
        and inputs.window_start.eq(cut + 1 - cfg["window"]).all()
        and inputs.price_age_periods.eq(
            cut + 1 - inputs.price_latest_source_period
        ).all()
        and inputs.price_age_periods.between(1, cfg["selection"]["max_price_age"]).all()
        and inputs.price_latest_source_period.le(cut).all()
        and inputs.status.eq("ok").all()
        and inputs.window.eq(cfg["window"]).all()
        and inputs.observation_count.eq(cfg["window"]).all()
        and inputs.quantity_unit.eq(cfg["quantity_unit"]).all(),
        "资源基准必须使用完整的训练末窗口",
    )
    require(
        inputs.selling_price_reference.notna().all(), "缺少有效历史价，不允许静默补价"
    )
    require(set(cfg["sku_overrides"]) <= set(inputs.sku_id), "覆盖参数引用未知商品")
    categories = chosen.set_index("sku_id").category
    records = []
    for row in inputs.sort_values("sku_id").itertuples():
        override = cfg["sku_overrides"].get(row.sku_id, {})
        require(
            set(override)
            <= set(
                "gross_margin annual_holding_rate kappa fixed_mode fixed_currency_amount extra_loss_factor backorder_cost moq_mode moq_ratio fixed_moq order_multiple lead_time unit_volume".split()
            ),
            "未知商品覆盖参数",
        )
        c = cfg | override
        require(
            0 <= c["gross_margin"] < 1
            and c["extra_loss_factor"] >= 0
            and c["moq_ratio"] >= 0
            and c["annual_holding_rate"] >= 0
            and c["kappa"] >= 0,
            "费率或比例非法",
        )
        price = row.selling_price_reference
        cost = price * (1 - c["gross_margin"])
        d = row.rolling_mean
        require(math.isfinite(d) and d >= 0, "无效参考需求")
        require(
            c["fixed_mode"] in ["normalized_fixed_cost", "fixed_currency_amount"],
            "固定费模式非法",
        )
        fixed = (
            c["kappa"] * cost * d
            if c["fixed_mode"] == "normalized_fixed_cost"
            else c["fixed_currency_amount"]
        )
        method = c["moq_mode"]
        require(method in ["ratio", "fixed", "pack"], "MOQ 模式非法")
        if method == "ratio":
            moq = max(1, math.ceil(c["moq_ratio"] * d)) if c["moq_ratio"] > 0 else 0
        else:
            moq = c["fixed_moq"] if method == "fixed" else c["order_multiple"]
        margin = price - cost
        records.append(
            dict(
                sku_id=row.sku_id,
                category=categories.at[row.sku_id],
                purchase_cost=cost,
                selling_price_reference=price,
                holding_cost=cost * c["annual_holding_rate"] / 52,
                backorder_cost=c["backorder_cost"],
                lost_sales_penalty=margin * c["extra_loss_factor"],
                unit_margin=margin,
                unrealized_margin=margin,
                fixed_order_cost=fixed,
                minimum_order_quantity=moq,
                order_multiple=c["order_multiple"],
                lead_time=c["lead_time"],
                unit_volume=c["unit_volume"],
                quantity_unit=c["quantity_unit"],
                is_divisible=False,
                reference_weekly_demand=d,
                gross_margin=c["gross_margin"],
                annual_holding_rate=c["annual_holding_rate"],
                as_of_period=cut + 1,
                latest_source_period=cut,
                price_period=row.price_latest_source_period,
                window_start=row.window_start,
                window_end=row.window_end,
                observation_count=row.observation_count,
                estimation_method="training_freeze",
                **units(c),
            )
        )
    p = validate_products(pd.DataFrame(records))
    p["minimum_feasible_order"] = minimum_lot(p).astype(int)
    bref = math.fsum(p.purchase_cost * p.reference_weekly_demand)
    cref = math.fsum(p.unit_volume * p.reference_weekly_demand)
    require(bref > 0 and cref > 0, "参考需求全零，无法定义相对资源")
    require(cfg["budget_mode"] in ["absolute", "coverage"], "预算模式非法")
    budget = (
        absolute_budget
        if cfg["budget_mode"] == "absolute"
        else round(cfg["beta"] * bref, 10)
    )
    require(budget is not None, "绝对预算必须提供金额")
    r = resources(cfg, periods, budget, cfg["capacity_weeks"] * cref)
    require(r.period_id.min() == cut + 1, "有效资源必须从冻结后首期开始")
    return p, validate_resources(r, p)


def scenarios(base, catalog, inputs, selection, periods):
    require(
        catalog["mode"] == "scenario" and base["mode"] == "benchmark", "情景配置错误"
    )
    _, r = build_parameters(base, inputs, selection, periods)
    for name, values in catalog["factors"].items():
        require(name in base, "未知情景因子")
        modes = (
            catalog["margin_budget_modes"] if name == "gross_margin" else ["coverage"]
        )
        for mode in modes:
            for value in values:
                cfg = base | {"mode": "scenario", name: value, "budget_mode": mode}
                p, res = build_parameters(
                    cfg, inputs, selection, periods, r.purchasing_budget.iloc[0]
                )
                yield f"{name}_{value}_{mode}", name, value, cfg, p, res


def legacy(root, cfg):
    require(
        cfg["mode"] == "legacy" and cfg["purpose"] == "regression_only",
        "禁止将旧参数生成器用于主实验",
    )
    original = read_json(Path(root) / cfg["snapshot"])
    h = pd.read_csv(Path(root) / cfg["weekly"])
    records = []
    for idx, (i, x) in enumerate(h.groupby("item_id", sort=True)):
        y = x.loc[x.t <= original["train_weeks"], "demand"]
        avg = float(y.mean())
        ref = round(avg, 2)
        price = float(x.sell_price.mean())
        cost = round(price * cfg["purchase_ratio"], 2)

        def cycle(k):
            return cfg[k][idx % len(cfg[k])]

        records.append(
            dict(
                sku_id=i,
                category=x.cat_id.iloc[0],
                selling_price_reference=price,
                purchase_cost=cost,
                fixed_order_cost=cfg["fixed_order_cost"],
                holding_cost=round(cost * cfg["weekly_holding"], 3),
                backorder_cost=round(cfg["backorder_ratio"] * price, 2),
                lost_sales_penalty=None,
                minimum_order_quantity=int(round(ref * cfg["moq_ratio"])),
                order_multiple=None,
                lead_time=cycle("lead_cycle"),
                unit_volume=cycle("volume_cycle"),
                quantity_unit=cfg["quantity_unit"],
                is_divisible=True,
                reference_weekly_demand=ref,
                on_hand=cfg["opening_weeks"] * ref,
                backorders=cfg["initial_backorders"],
                in_transit=cfg["pipeline"],
                demand_deviation=round(
                    max(float(y.max()) - avg, cfg["radius_floor"] * avg), 2
                ),
                **units(cfg),
            )
        )
    p = pd.DataFrame(records).set_index("sku_id").loc[original["skus"]].reset_index()

    def total(k):
        value = 0.0
        for a, b in zip(p[k], p.reference_weekly_demand):
            value += a * b
        return value

    require(
        cfg["capacity_rounding"] == "sequential_float_in_sku_order_then_round_2",
        "历史舍入配置不匹配",
    )
    r = resources(
        cfg,
        range(1, original["num_weeks"] + 1),
        round(total("purchase_cost") * cfg["beta"], 2),
        round(total("unit_volume") * cfg["capacity_weeks"], 2),
    )
    return p, r


def custom(root, cfg):
    """Enterprise files are authoritative. No inferred/default financial fields."""
    require(
        cfg["mode"] == "custom" and type(cfg["synthetic"]) is bool,
        "企业导入模式或合成标志错误",
    )

    def load(k):
        return pd.read_csv(
            Path(root) / cfg[k], dtype={"sku_id": str, "order_id": str, "category": str}
        )

    s = Snapshot(
        *(load(k) for k in ["products", "resources", "inventory", "pipeline"]),
        cfg["as_of_period"],
        cfg["store"],
    ).checked()
    for k in [*UNITS, "quantity_unit"]:
        require(s.products[k].eq(cfg[k]).all(), f"企业 {k} 与配置不一致")
    from .validation import require_opening

    require_opening(s)
    return s
