"""Run the global-Gamma study and save reproducible tables."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

import gurobipy as gp

from models import load_data, solve
from plots import save_diagnostic_plots, save_plots


SCENARIOS = ("actual", "volatile", "spike")
BUDGET_MULTIPLIERS = (0.9, 1.0, 1.2, 1.5)
REPRESENTATIVE_GAMMAS = (0, 1)


def backtest(data, plan, gamma, scenario, include_history=False):
    records, params = data["lookup"], data["sku_params"]
    train, horizon = data["train_weeks"], data["num_weeks"]
    spike_start = train + min(3, horizon - train)
    details = []
    for i in data["skus"]:
        p = params[i]
        net = records[i, 1]["d_bar"]
        for t in range(1, horizon + 1):
            record = records[i, t]
            demand = record["demand"]
            if t > train and scenario != "actual":
                multiplier = (2 * ((t - train) % 2) if scenario == "volatile"
                              else 2 * (spike_start <= t <= spike_start + 1))
                demand = record["d_bar"] + multiplier * record["d_hat"]
            order_week = t - p["lead_time"]
            arrival = plan[i, order_week]["q"] if order_week >= 1 else 0.0
            available = max(0.0, net + arrival)
            unmet = max(0.0, demand - available)
            opening_backlog = max(0.0, -net)
            cleared_backlog = min(opening_backlog, arrival)
            net += arrival - demand
            if include_history or t > train:
                inventory, backlog = max(0.0, net), max(0.0, -net)
                order = plan[i, t]
                details.append(dict(
                    gamma=gamma, scenario=scenario, sku=i, week=t, demand=demand,
                    arrival=arrival, order_quantity=order["q"], unmet=unmet,
                    opening_backlog=opening_backlog, cleared_backlog=cleared_backlog,
                    inventory=inventory, backlog=backlog, occupied_volume=inventory*p["unit_vol"],
                    fixed_cost=p["fixed_order_cost"]*order["y"],
                    purchase_cost=p["unit_cost"]*order["q"],
                    holding_cost=p["holding_cost"]*inventory,
                    shortage_cost=p["shortage_cost"]*backlog))
    test = [row for row in details if row["week"] > train]
    summary = dict(gamma=gamma, scenario=scenario, model="Deterministic" if gamma == 0 else "Robust")
    for key in ("demand", "unmet", "backlog", "fixed_cost", "purchase_cost",
                "holding_cost", "shortage_cost"):
        summary[key] = sum(row[key] for row in test)
    summary.update(
        total_cost=sum(summary[k] for k in ("fixed_cost", "purchase_cost", "holding_cost", "shortage_cost")),
        shortage_rate=summary["unmet"]/summary["demand"] if summary["demand"] else 0.0,
        mean_week_end_inventory=sum(row["inventory"] for row in test)/(horizon-train),
        final_inventory=sum(row["inventory"] for row in test if row["week"] == horizon),
        final_backlog=sum(row["backlog"] for row in test if row["week"] == horizon),
        peak_capacity_used=max(sum(row["occupied_volume"] for row in test if row["week"] == t)
                               for t in range(train+1, horizon+1)))
    summary["fill_rate"] = 1 - summary["shortage_rate"]
    return summary, details


def resource_rows(data, prices, histories, multiplier):
    limits = {"budget": data["budget_limit"], "warehouse": data["capacity_limit"]}
    rows = []
    for price in prices:
        week, resource = price["week"], price["resource"]
        limit = limits[resource]
        nominal = max(0.0, limit - price["slack"])
        measure = "purchase_cost" if resource == "budget" else "occupied_volume"
        realized = {scenario: sum(r[measure] for r in history if r["week"] == week)
                    for scenario, history in histories.items()}
        if resource == "budget" and any(abs(v - nominal) > 1e-5 for v in realized.values()):
            raise RuntimeError(f"Backtest procurement differs from plan in week {week}")
        rows.append(dict(
            **price, budget_multiplier=multiplier,
            phase="history" if week <= data["train_weeks"] else "test",
            limit=limit, nominal_usage=nominal, nominal_utilization=nominal/limit,
            binding=abs(price["slack"]) <= 1e-5,
            **{f"{s}_usage": v for s, v in realized.items()},
            **{f"{s}_utilization": v/limit for s, v in realized.items()}))
    return rows


def shortage_breakdown(data, details):
    """Compare both plans over contiguous test segments and the entire test."""
    train, horizon = data["train_weeks"], data["num_weeks"]
    width, extra = divmod(horizon - train, 3)
    segments = []
    first = train + 1
    for j, label in enumerate(("early", "middle", "late")):
        last = first + width + (j < extra) - 1
        if last >= first:
            segments.append((label, first, last))
        first = last + 1
    segments.append(("all", train + 1, horizon))
    indexed = {(r["gamma"], r["scenario"], r["sku"], r["week"]): r for r in details}
    rows = []
    for scenario in SCENARIOS:
        for label, first, last in segments:
            pairs = []
            for sku in data["skus"]:
                pair = {}
                for gamma in REPRESENTATIVE_GAMMAS:
                    weeks = [indexed[gamma, scenario, sku, t] for t in range(first, last+1)]
                    pair[gamma] = dict(
                        opening_backlog=weeks[0]["opening_backlog"],
                        unmet=sum(r["unmet"] for r in weeks),
                        cleared_backlog=sum(r["cleared_backlog"] for r in weeks),
                        final_backlog=weeks[-1]["backlog"])
                    m = pair[gamma]
                    if abs(m["opening_backlog"] + m["unmet"] - m["cleared_backlog"]
                           - m["final_backlog"]) > 1e-6:
                        raise RuntimeError(f"Backlog reconciliation failed for {sku}/{scenario}/{label}")
                pairs.append((sku, pair))
            totals = {g: {k: sum(pair[g][k] for _, pair in pairs) for k in pairs[0][1][g]}
                      for g in REPRESENTATIVE_GAMMAS}
            for sku, pair in [*pairs, ("ALL", totals)]:
                rows.append(dict(
                    scenario=scenario, segment=label, start_week=first, end_week=last, sku=sku,
                    **{f"gamma{g}_{k}": v for g, values in pair.items() for k, v in values.items()},
                    **{f"delta_{k}": pair[1][k] - v for k, v in pair[0].items()}))
    return rows


def resource_stats(rows):
    stats = {}
    for resource in ("budget", "warehouse"):
        group = [r for r in rows if r["resource"] == resource]
        stats.update({
            f"{resource}_binding_weeks": sum(r["binding"] for r in group),
            f"{resource}_positive_price_weeks": sum(r["marginal_saving"] > 1e-8 for r in group),
            f"{resource}_mean_utilization": mean(r["nominal_utilization"] for r in group),
            f"{resource}_peak_utilization": max(r["nominal_utilization"] for r in group),
            f"{resource}_peak_actual_utilization": max(r["actual_utilization"] for r in group),
            f"{resource}_min_slack": min(r["slack"] for r in group),
            f"{resource}_mean_marginal_saving": mean(r["marginal_saving"] for r in group),
            f"{resource}_max_marginal_saving": max(r["marginal_saving"] for r in group),
        })
    return stats


def evaluate(data, plan, gamma, prices, multiplier):
    histories, summaries = {}, []
    for scenario in SCENARIOS:
        summary, histories[scenario] = backtest(data, plan, gamma, scenario, include_history=True)
        summaries.append(summary)
    resources = resource_rows(data, prices, histories, multiplier)
    return summaries, histories, resources


def budget_sensitivity(data, reference, gap, time_limit):
    summaries, resources = [], []
    for gamma in REPRESENTATIVE_GAMMAS:
        base_fit, base_plan, base_summaries, base_resources = reference[gamma]
        base = {r["scenario"]: r for r in base_summaries}
        for multiplier in BUDGET_MULTIPLIERS:
            adjusted = dict(data, budget_limit=data["budget_limit"] * multiplier)
            if multiplier == 1:
                fit, scenarios, usage = base_fit, base_summaries, base_resources
            else:
                start = {key: r["y"] for key, r in base_plan.items()}
                fit, plan, prices = solve(adjusted, gamma, gap, time_limit, start)
                scenarios, _, usage = evaluate(adjusted, plan, gamma, prices, multiplier)
            stats = resource_stats(usage)
            resources.extend(usage)
            for row in scenarios:
                compare = base[row["scenario"]]
                summaries.append(dict(
                    **row, budget_multiplier=multiplier, budget_limit=adjusted["budget_limit"],
                    milp_status=fit["milp_status"], mip_gap=fit["gap"],
                    objective=fit["objective"], objective_bound=fit["bound"],
                    shortage_rate_delta_pp=100*(row["shortage_rate"] - compare["shortage_rate"]),
                    total_cost_delta=row["total_cost"] - compare["total_cost"], **stats))
            actual = scenarios[0]
            print(f"Budget {multiplier:g}x, Gamma={gamma}: actual shortage "
                  f"{actual['shortage_rate']:.1%}, cost {actual['total_cost']:,.2f}, "
                  f"budget priced weeks {stats['budget_positive_price_weeks']}, gap {fit['gap']:.3%}",
                  flush=True)
    return summaries, resources


def rank_skus(data, gamma, prices):
    """Value a possible extra unit at its order week and stock-holding week."""
    price = {(r["resource"], r["week"]): r["marginal_saving"] for r in prices}
    rankings = []
    for i in data["skus"]:
        p = data["sku_params"][i]
        c, v, penalty = (p[k] for k in ("unit_cost", "unit_vol", "shortage_cost"))
        score = risk = resource_charge = 0.0
        for t in range(data["train_weeks"] + 1, data["num_weeks"] + 1):
            deviation = data["lookup"][i, t]["d_hat"]
            order_week = t - p["lead_time"]
            if order_week >= 1:
                charge = c*price["budget", order_week] + v*price["warehouse", t]
                score += deviation * penalty / (c + charge)
                risk += deviation
                resource_charge += deviation * charge
        rankings.append(dict(gamma=gamma, sku=i, score=score, test_deviation_sum=risk,
                             unit_cost=c, shortage_cost=penalty, unit_vol=v,
                             deviation_weighted_resource_charge=resource_charge/risk if risk else 0.0))
    rankings.sort(key=lambda r: (-r["score"], r["sku"]))
    for rank, row in enumerate(rankings, 1):
        row["rank"] = rank
    return rankings


def margin_analysis(models, summaries):
    rows, knee, peak = [], None, 0.0
    by_key = {(r["gamma"], r["scenario"]): r for r in summaries}
    for left, right in zip(models, models[1:]):
        lo, hi = left["gamma"], right["gamma"]
        improvements = {s: by_key[lo, s]["unmet"]-by_key[hi, s]["unmet"] for s in SCENARIOS}
        cost = right["objective"] - left["objective"]
        improvement = mean(improvements.values())
        efficiency = improvement / cost if cost > 1e-6 else None
        possible_change_with_solver_gap = right["bound"] - left["objective"] <= 1e-6
        row = dict(gamma_from=lo, gamma_to=hi, incremental_objective=cost,
                   incremental_pretest_investment=right["pretest_investment"]-left["pretest_investment"],
                   mean_unmet_reduction=improvement, units_saved_per_objective_cost=efficiency,
                   cost_increase_uncertain=possible_change_with_solver_gap,
                   **{f"{s}_unmet_reduction": value for s, value in improvements.items()})
        rows.append(row)
        if efficiency is not None:
            if knee is None and peak > 0 and efficiency < 0.5 * peak:
                knee = row
            peak = max(peak, efficiency)
    return rows, knee


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gammas", type=float, nargs="+")
    parser.add_argument("--time-limit", type=float, default=30, help="Seconds per MILP")
    parser.add_argument("--mip-gap", type=float, default=0.001)
    args = parser.parse_args()
    if not (math.isfinite(args.time_limit) and args.time_limit > 0 and 0 <= args.mip_gap < 1):
        parser.error("Invalid time limit or MIP gap")
    data = load_data(args.data_dir)
    maximum = len(data["skus"]) * data["num_weeks"]
    default = [0, 0.5, 1, 2, 4, 8, 12, 18, 24, maximum]
    gammas = sorted({*REPRESENTATIVE_GAMMAS, *(args.gammas or [v for v in default if v <= maximum])})
    if any(not math.isfinite(g) or not 0 <= g <= maximum for g in gammas):
        parser.error(f"Gamma must be in [0, {maximum}]")
    out = args.output_dir or args.data_dir / "results"
    out.mkdir(parents=True, exist_ok=True)
    fits, summaries, details, all_prices, rankings, plans = [], [], [], [], [], []
    utilization, reference = [], {}
    start = None
    for gamma in gammas:
        fit, plan, prices = solve(data, gamma, args.mip_gap, args.time_limit, start)
        start = {key: row["y"] for key, row in plan.items()}
        params = data["sku_params"]
        train = data["train_weeks"]
        fit["pretest_investment"] = sum(
            params[i]["fixed_order_cost"]*r["y"] + params[i]["unit_cost"]*r["q"]
            for (i, t), r in plan.items() if t <= train)
        fit["test_opening_nominal_inventory"] = sum(plan[i, train]["inventory"] for i in data["skus"])
        fits.append(fit)
        all_prices.extend(prices)
        rankings.extend(rank_skus(data, gamma, prices))
        plans.extend(dict(gamma=gamma, sku=i, week=t, **r) for (i, t), r in plan.items())
        scenarios, histories, usage = evaluate(data, plan, gamma, prices, 1.0)
        summaries.extend(scenarios)
        utilization.extend(usage)
        details.extend(r for history in histories.values() for r in history if r["week"] > train)
        if gamma in REPRESENTATIVE_GAMMAS:
            reference[gamma] = fit, plan, scenarios, usage
        print(f"Gamma={gamma:g} objective={fit['objective']:.2f} gap={fit['gap']:.3%}", flush=True)
    margins, knee = margin_analysis(fits, summaries)
    selected = knee["gamma_from"] if knee else gammas[-1]
    selected_prices = [r for r in all_prices if r["gamma"] == selected]
    selected_rankings = [r for r in rankings if r["gamma"] == selected]
    resource_advice = {}
    for resource in ("warehouse", "budget"):
        binding = sorted((r for r in selected_prices if r["resource"] == resource
                          and r["marginal_saving"] > 1e-8),
                         key=lambda r: (-r["marginal_saving"], r["week"]))
        resource_advice[resource] = {
            "weeks_with_positive_marginal_savings": binding,
            "interpretation": "优先评估边际节省最大的周，扩容单位成本低于边际节省时再小幅增加。"
            if binding else "本订货开关组合下未观察到该资源扩张的正边际节省。",
        }
    breakdown = shortage_breakdown(data, details)
    shortage_totals = [r for r in breakdown if r["sku"] == "ALL"]
    actual = next(r for r in shortage_totals if r["scenario"] == "actual" and r["segment"] == "all")
    utilization_summary = [
        dict(gamma=g, **resource_stats([r for r in utilization if r["gamma"] == g])) for g in gammas]
    gamma_one = next(r for r in utilization_summary if r["gamma"] == 1)
    print(f"Gamma=1: budget at limit in {gamma_one['budget_binding_weeks']}/{data['num_weeks']} weeks; "
          f"nominal warehouse peak {gamma_one['warehouse_peak_utilization']:.1%}, "
          f"warehouse priced weeks {gamma_one['warehouse_positive_price_weeks']}.", flush=True)
    print("Actual backlog change (Gamma=1 minus Gamma=0): "
          f"{actual['delta_opening_backlog']:+,.1f} at test start "
          f"+ ({actual['delta_unmet']:+,.1f}) new unmet "
          f"- ({actual['delta_cleared_backlog']:+,.1f}) cleared "
          f"= {actual['delta_final_backlog']:+,.1f} at test end.", flush=True)
    sensitivity, sensitivity_usage = budget_sensitivity(data, reference, args.mip_gap, args.time_limit)
    tables = dict(model_results=fits, scenario_summary=summaries, backtest_detail=details,
                  shadow_prices=all_prices, sku_priority=rankings, marginal_analysis=margins, order_plan=plans,
                  resource_utilization=utilization, resource_utilization_summary=utilization_summary,
                  shortage_breakdown=breakdown, budget_sensitivity=sensitivity,
                  budget_sensitivity_weekly=sensitivity_usage)
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    report = dict(
        gamma_grid=gammas, gamma_max=maximum, requested_mip_gap=args.mip_gap,
        time_limit_seconds=args.time_limit, marginal_knee=knee,
        ranking_gamma=selected, resource_advice=resource_advice,
        top_skus=selected_rankings[:5],
        ranking_advice="按保供评分先评估前列 SKU，在下单周与期末资源约束成立时验证增量订货方案。",
        models=fits, scenario_summary=summaries, resource_utilization=utilization_summary,
        shortage_segment_totals=shortage_totals, budget_sensitivity=sensitivity)
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                 allow_nan=False), encoding="utf-8")
    save_plots(out, fits, summaries, margins, selected_prices, selected_rankings)
    save_diagnostic_plots(out, utilization, shortage_totals, sensitivity)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, gp.GurobiError) as exc:
        print(f"Experiment failed: {exc}", file=sys.stderr)
        sys.exit(1)
