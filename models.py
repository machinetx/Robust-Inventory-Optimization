"""Inventory MILPs and conditional resource prices."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB


def load_data(directory):
    directory = Path(directory)
    data = json.loads((directory / "model_input_data.json").read_text(encoding="utf-8-sig"))
    skus = data["skus"]
    horizon = data["num_weeks"]
    if len(set(skus)) != len(skus) or not 0 < data["train_weeks"] < horizon:
        raise ValueError("Invalid SKU list or train/test split")
    keys = {(i, t) for i in skus for t in range(1, horizon + 1)}
    for name in ("capacity_limit", "budget_limit"):
        if not math.isfinite(data[name]) or data[name] <= 0:
            raise ValueError(f"Invalid {name}")
    for i in skus:
        p = data["sku_params"][i]
        for name in ("unit_cost", "holding_cost", "shortage_cost", "unit_vol",
                     "fixed_order_cost", "moq", "lead_time"):
            if not math.isfinite(p[name]) or p[name] < 0:
                raise ValueError(f"Invalid {name} for {i}")
        if (min(p[k] for k in ("unit_cost", "holding_cost", "shortage_cost", "unit_vol")) <= 0
                or int(p["lead_time"]) != p["lead_time"]):
            raise ValueError(f"Invalid cost, volume or lead time for {i}")
        p["lead_time"] = int(p["lead_time"])

    def index(rows):
        lookup = {}
        for row in rows:
            key = row["item_id"], int(row["t"])
            values = {k: float(row[k]) for k in ("demand", "d_bar", "d_hat")}
            if key in lookup or any(v < 0 or not math.isfinite(v) for v in values.values()):
                raise ValueError(f"Duplicate or invalid demand record for {key}")
            lookup[key] = values
        if lookup.keys() != keys:
            raise ValueError("Demand records must cover exactly the SKU/week grid")
        return lookup

    records = index(data["records"])
    with (directory / "m5_subset_weekly.csv").open(encoding="utf-8-sig", newline="") as fp:
        weekly = index(csv.DictReader(fp))
    for key in keys:
        for name, value in records[key].items():
            if not math.isclose(value, weekly[key][name], rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError(f"JSON/CSV mismatch for {key} {name}")
    data["lookup"] = records
    return data


def solve(data, gamma, gap=0.001, time_limit=120, start=None):
    skus = data["skus"]
    weeks = range(1, data["num_weeks"] + 1)
    params, records = data["sku_params"], data["lookup"]
    keys = [(i, t) for i in skus for t in weeks]
    if not math.isfinite(gamma) or not 0 <= gamma <= len(keys):
        raise ValueError(f"Gamma must be in [0, {len(keys)}]")
    with gp.Model("inventory") as model:
        model.Params.OutputFlag = 0
        model.Params.MIPGap = gap
        model.Params.TimeLimit = time_limit
        model.Params.Threads = 4
        q = model.addVars(keys, name="q")
        y = model.addVars(keys, vtype=GRB.BINARY, name="y")
        inventory = model.addVars(keys, name="I")
        backlog = model.addVars(keys, name="B")
        risk = model.addVars(keys, name="R") if gamma else backlog
        supports = {}
        objective = gp.LinExpr()
        for n, (i, t) in enumerate(keys):
            key = i, t
            p = params[i]
            previous = inventory[i, t - 1] - backlog[i, t - 1] if t > 1 else records[i, 1]["d_bar"]
            order_week = t - p["lead_time"]
            arrival = q[i, order_week] if order_week >= 1 else 0
            net = inventory[key] - backlog[key]
            model.addConstr(net == previous + arrival - records[key]["d_bar"])
            model.addConstr(q[key] >= p["moq"] * y[key])
            model.addConstr(q[key] <= data["budget_limit"] / p["unit_cost"] * y[key])
            if start is not None:
                y[key].Start = start[key]
            if gamma:
                deviations = [records[i, s]["d_hat"] for s in range(1, t + 1)]
                # Primal max over the whole global set. Omitted coefficients are zero.
                # Group equal positive coefficients in the dual; their slacks can coincide.
                alpha = model.addVar(ub=max(deviations), name=f"alpha_{n}")
                support = gp.LinExpr(gamma * alpha)
                for value, count in Counter(deviations).items():
                    if value:
                        beta = model.addVar(name=f"beta_{n}")
                        model.addConstr(alpha + beta >= value)
                        support += count * beta
                model.addConstr(risk[key] >= support - net)
                # Independent support-value calculation for verification only.
                ordered = sorted(deviations, reverse=True)
                whole = min(int(gamma), len(ordered))
                exact = sum(ordered[:whole])
                if whole < len(ordered):
                    exact += (gamma - whole) * ordered[whole]
                supports[key] = support, exact
            objective += (p["fixed_order_cost"] * y[key] + p["unit_cost"] * q[key]
                          + p["holding_cost"] * inventory[key] + p["shortage_cost"] * risk[key])
        warehouse = {}
        budget = {}
        for t in weeks:
            warehouse[t] = model.addConstr(
                gp.quicksum(params[i]["unit_vol"] * inventory[i, t] for i in skus)
                <= data["capacity_limit"], name=f"warehouse[{t}]")
            budget[t] = model.addConstr(
                gp.quicksum(params[i]["unit_cost"] * q[i, t] for i in skus)
                <= data["budget_limit"], name=f"budget[{t}]")
        model.setObjective(objective, GRB.MINIMIZE)
        model.optimize()
        if not model.SolCount:
            raise RuntimeError(f"Gamma {gamma}: MILP produced no incumbent (status {model.Status})")
        result = dict(gamma=gamma, milp_status=model.Status, milp_objective=model.ObjVal,
                      bound=model.ObjBound, gap=model.MIPGap, runtime=model.Runtime)
        switches = {key: round(y[key].X) for key in keys}
        for key in keys:
            y[key].VType = GRB.CONTINUOUS
            y[key].LB = y[key].UB = switches[key]
        model.Params.TimeLimit = GRB.INFINITY
        model.Params.Method = 1
        model.optimize()
        if model.Status != GRB.OPTIMAL or model.IsMIP:
            raise RuntimeError(f"Gamma {gamma}: fixed-switch LP failed (status {model.Status})")
        primal = model.ObjVal
        dual = (sum(c.RHS * c.Pi for c in model.getConstrs())
                + sum(v.RC * v.X for v in model.getVars()))
        if not math.isclose(primal, dual, rel_tol=1e-8, abs_tol=1e-5) or model.ConstrVio > 1e-5:
            raise RuntimeError(f"Gamma {gamma}: fixed-switch primal/dual check failed")
        prices = []
        for t in weeks:
            for name, row in (("warehouse", warehouse[t]), ("budget", budget[t])):
                if row.Pi > 1e-7 or row.Slack < -1e-5 or abs(row.Pi * row.Slack) > 1e-4:
                    raise RuntimeError(f"Gamma {gamma}: invalid resource dual at {name}/{t}")
                prices.append(dict(gamma=gamma, week=t, resource=name, pi=row.Pi,
                                   marginal_saving=-row.Pi, slack=row.Slack))
        max_error = 0.0
        for key, (support, exact) in supports.items():
            net = inventory[key].X - backlog[key].X
            certificate = support.getValue()
            max_error = max(max_error, exact - certificate,
                            abs(risk[key].X - max(0.0, exact - net)))
        if max_error > 1e-5:
            raise RuntimeError(f"Gamma {gamma}: cumulative support or shortage verification failed")
        result.update(objective=primal, lp_dual_objective=dual, primal_dual_error=abs(primal-dual),
                      constraint_violation=model.ConstrVio, max_support_risk_error=max_error)
        plan = {key: dict(q=max(0.0, q[key].X), y=switches[key], inventory=inventory[key].X,
                          backlog=backlog[key].X, robust_backlog=risk[key].X) for key in keys}
        return result, plan, prices
