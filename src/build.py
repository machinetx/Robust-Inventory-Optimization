"""Generate pre-decision artifacts. Does not solve or replay any policy."""

from pathlib import Path
import math
import pandas as pd
from .io import read_json, save
from .contracts import validate_links, require, ContractError, minimum_lot
from .history import History
from .m5 import select_skus
from .parameters import build_parameters, legacy, scenarios, custom
from .initial import initialize
from .validation import inspect, metrics, opening


def registry(mode, p, r, inv, cfg, source):
    custom_input = mode == "custom"
    old = mode == "legacy"
    rows = []
    base = "USD" if old else cfg["currency"]
    unit = cfg["quantity_unit"]
    formulas = {
        "purchase_cost": (
            "price*0.6, round(2)" if old else "price*(1-gross_margin)",
            base + "/" + unit,
        ),
        "selling_price_reference": (
            "mean(24 labels)" if old else "last closed valid price",
            base + "/" + unit,
        ),
        "holding_cost": (
            "round(0.03*c,3)" if old else "c*annual_holding_rate/52",
            base + "/" + unit + "/week",
        ),
        "backorder_cost": (
            "round(1.8*price,2)" if old else "independent configured weekly delay cost",
            base + "/" + unit + "/week",
        ),
        "lost_sales_penalty": ("unit_margin*extra_loss_factor", base + "/" + unit),
        "unit_margin": ("price-c", base + "/" + unit),
        "unrealized_margin": ("unit_margin per missed sale", base + "/" + unit),
        "fixed_order_cost": (
            "40" if old else "kappa*c*reference_weekly_demand or fixed amount",
            base + "/sku-order",
        ),
        "minimum_order_quantity": (
            "round(0.5*mean)" if old else "ratio ceiling / fixed / pack",
            unit + "/order",
        ),
        "order_multiple": ("pack size", unit + "/lot"),
        "lead_time": ("cycle by sku" if old else "configured", "week"),
        "unit_volume": (
            "cycle by sku" if old else "configured",
            cfg["capacity_unit"] + "/" + unit,
        ),
        "minimum_feasible_order": ("max(1,ceil(MOQ/multiple))*multiple", unit),
        "reference_weekly_demand": (
            "first 16 mean rounded" if old else "training tail mean",
            unit + "/week",
        ),
        "demand_deviation": ("round(max(max-mean,floor*mean),2)", unit + "/week"),
        "gross_margin": ("configured", "fraction"),
        "annual_holding_rate": ("configured", "fraction/year"),
        "is_divisible": ("quantity convention", "boolean"),
    }

    def add(sku, name, value, formula, units, level, where):
        rows.append(
            dict(
                mode=mode,
                sku_id=sku,
                parameter_name=name,
                current_value=value,
                unit=units,
                evidence_level=level,
                source_file=where,
                calculation_formula=formula,
                provenance="synthetic_example"
                if custom_input and cfg["synthetic"]
                else "enterprise_input"
                if custom_input
                else "historical_statistic"
                if level == "B"
                else "observation"
                if level == "A"
                else "experimental_assumption"
                if level == "E"
                else "not_implemented",
            )
        )

    for x in p.to_dict("records"):
        for k, (formula, u) in formulas.items():
            if k not in x:
                continue
            level = (
                "B"
                if k == "reference_weekly_demand"
                else ("B" if old else "A")
                if k == "selling_price_reference"
                else "E"
            )
            where = source
            if level in ["A", "B"] or k == "demand_deviation":
                where = cfg["weekly"] if old else "phase1/decision_inputs.csv"
            if x[k] is None:
                level = "U"
                formula = "not modelled"
            if custom_input:
                where = cfg["products"]
                level = "E" if cfg["synthetic"] else "CUSTOM"
                formula = "explicit CSV"
            add(x["sku_id"], k, x[k], formula, u, level, where)
    for k, u, formula in [
        ("purchasing_budget", base + "/week", "beta*sum(c*d)"),
        ("warehouse_capacity", cfg["capacity_unit"], "capacity_weeks*sum(v*d)"),
    ]:
        for row in r.to_dict("records") if custom_input else [r.iloc[0]]:
            add(
                "ALL",
                k,
                row[k],
                f"CSV period {row['period_id']}" if custom_input else formula,
                u,
                "CUSTOM" if custom_input and not cfg["synthetic"] else "E",
                cfg["resources"] if custom_input else source,
            )
    for x in inv.to_dict("records"):
        for k in ["on_hand", "backorders", "in_transit"]:
            where = (
                cfg["pipeline" if k == "in_transit" else "inventory"]
                if custom_input
                else source
            )
            add(
                x["sku_id"],
                k,
                x[k],
                "opening balance / sum remaining",
                unit,
                "CUSTOM" if custom_input and not cfg["synthetic"] else "E",
                where,
            )
    for k, value in cfg.items():
        if k not in (
            "mode",
            "paths",
            "snapshot",
            "weekly",
            "phase0_selection",
            "products",
            "inventory",
            "resources",
            "pipeline",
            "store",
            "version",
            "purpose",
        ):
            add(
                "CONFIG",
                k,
                str(value),
                "explicit configuration",
                "see data_contract.md",
                "CUSTOM" if custom_input and not cfg["synthetic"] else "E",
                source,
            )
    return pd.DataFrame(rows)


def run(root):
    out = root / "phase1"
    cfg, old, cat, example = [
        read_json(root / f"configs/{name}.json")
        for name in ("benchmark", "legacy", "scenarios", "custom_example")
    ]
    w = pd.read_csv(out / "time_split_manifest.csv")
    periods = w.loc[w.split.eq("validation"), "period_id"].tolist()
    t = periods[0]
    h = pd.read_parquet(out / "development_sales.parquet")
    require(h.period_id.max() == periods[-1], "开发集超界或不完整")
    s = select_skus(h, cfg["store"], t - 1, cfg["selection"])
    save(s, out / "sku_selection.csv")
    chosen = s[s.selected]
    original = read_json(root / old["snapshot"])
    a = set(original["skus"])
    changes = old["phase0_selection"]
    b = a.difference(changes["removed"]).union(changes["added"])
    c = set(chosen.sku_id)
    comp = s[s.sku_id.isin(a | b | c)].copy()
    for name, keys in [("course", a), ("phase0_cutoff", b), ("training", c)]:
        comp[name] = comp.sku_id.isin(keys)
    save(comp, out / "sku_selection_comparison.csv")
    selected = h[h.sku_id.isin(c)].copy()
    selected.to_parquet(out / "selected_sales.parquet", index=False)
    api = History(selected, s, periods[-1], cfg["selection"]["max_price_age"])
    examples = [api.estimate_demand_parameters(t, n) for n in cfg["windows"]]
    save(pd.concat(examples), out / "demand_parameter_examples.csv")
    save(api.historical_mean(t), out / "historical_mean.csv")
    save(
        pd.concat([api.get_reference_prices(u) for u in periods]),
        out / "price_audit.csv",
    )
    x = api.build_decision_inputs(t, cfg["window"])
    save(x, out / "decision_inputs.csv")
    p, r = build_parameters(cfg, x, s, periods)
    validate_links(selected, p, cfg["store"])
    snap = initialize(cfg, p, r)
    for frame, name in [
        (p, "benchmark_product_master"),
        (r, "resource_constraints"),
        (snap.inventory, "initial_inventory"),
        (snap.pipeline, "initial_pipeline"),
    ]:
        save(frame, out / (name + ".csv"))
    scale = []
    for n in cfg["interface_counts"]:
        opts = cfg["selection"] | {"count": n}
        ss = select_skus(h, cfg["store"], t - 1, opts)
        hh = h[h.sku_id.isin(ss.loc[ss.selected, "sku_id"])]
        data = History(
            hh, ss, periods[-1], opts["max_price_age"]
        ).build_decision_inputs(t, cfg["window"])
        pp, rr = build_parameters(cfg, data, ss, periods)
        z = initialize(cfg, pp, rr)
        scale.append(
            dict(
                requested=n,
                returned=len(pp),
                training_rows=len(hh[hh.period_id < t]),
                pipeline_rows=len(z.pipeline),
            )
        )
    save(pd.DataFrame(scale), out / "scale_checks.csv")
    lp, lr = legacy(root, old)
    save(lp, out / "legacy_regression_only.csv")
    save(lr, out / "legacy_resources.csv")
    cs = custom(root, example)
    save(cs.inventory, out / "custom_templates/synthetic_derived_positions.csv")
    checks = [
        inspect("legacy", lp, lr, lp),
        inspect("benchmark", p, r, snap.inventory, snap.pipeline),
    ]
    # Custom has no historical demand. Skip only checks that require a demand reference.
    checks.append(
        inspect(
            "custom_synthetic", cs.products, cs.resources, cs.inventory, cs.pipeline
        )
    )
    save(pd.concat(checks), out / "parameter_validation.csv")
    save(
        pd.DataFrame(
            [metrics("legacy", lp, lr, lp), metrics("benchmark", p, r, snap.inventory)]
        ),
        out / "legacy_vs_benchmark.csv",
    )
    reg = [
        registry("benchmark", p, r, snap.inventory, cfg, "configs/benchmark.json"),
        registry("legacy", lp, lr, lp, old, "configs/legacy.json"),
        registry(
            "custom",
            cs.products,
            cs.resources,
            cs.inventory,
            example,
            "configs/custom_example.json",
        ),
    ]
    catalog = []
    for key, name, value, settings, sp, sr in scenarios(cfg, cat, x, s, periods):
        a = sr.iloc[0]
        bref = math.fsum(sp.purchase_cost * sp.reference_weekly_demand)
        lot = minimum_lot(sp)
        ready = True
        msg = ""
        try:
            initialize(settings, sp, sr)
        except ContractError as e:
            if "初始收货不可行" not in str(e):
                raise
            ready = False
            msg = str(e)
        catalog.append(
            dict(
                scenario_id=key,
                factor=name,
                value=value,
                base_value=cfg[name],
                mode=settings["budget_mode"],
                evidence_level="E",
                source="configs/scenarios.json",
                reference_spend=bref,
                budget=a.purchasing_budget,
                effective_beta=a.purchasing_budget / bref,
                capacity=a.warehouse_capacity,
                feasible_lot_count=int(
                    (
                        (lot * sp.purchase_cost <= a.purchasing_budget)
                        & (lot * sp.unit_volume <= a.warehouse_capacity)
                    ).sum()
                ),
                opening_feasible=ready,
                issue=msg,
                structural_shortfall=a.purchasing_budget < bref - 1e-9,
            )
        )
        reg.append(
            pd.DataFrame(
                [
                    dict(
                        mode="scenario",
                        sku_id="ALL",
                        parameter_name=name,
                        current_value=value,
                        unit={
                            "lead_time": "week",
                            "order_multiple": "item/lot",
                            "capacity_weeks": "week",
                        }.get(name, "fraction"),
                        evidence_level="E",
                        source_file="configs/scenarios.json",
                        calculation_formula=key,
                        provenance="experimental_assumption",
                    )
                ]
            )
        )
    save(pd.concat(reg), out / "parameter_registry.csv")
    save(pd.DataFrame(catalog), out / "scenario_catalog.csv")
    print(
        "Frozen",
        metrics("benchmark", p, r, snap.inventory),
        "opening",
        opening(snap),
        "scenarios",
        len(catalog),
    )


if __name__ == "__main__":
    run(Path.cwd())
