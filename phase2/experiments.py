"""Synthetic fixtures with independently predetermined orders and demand."""

import csv
import gc
import json
import random
import statistics
import time
import tracemalloc
from dataclasses import asdict
from math import fsum
from pathlib import Path
from src.simulation.engine import Engine
from src.simulation.state import (
    Scenario,
    Product,
    Resource,
    State,
    Order,
    LOST,
    BACK,
    volume,
)

OUT = Path(__file__).resolve().parent
SEED = 24002000


def save(name, rows):
    path = OUT / name
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def synthetic(seed, n, periods, continuous, mode):
    rng = random.Random(seed)
    start = 5
    ps = []
    oh = []
    bo = []
    pipe = []
    scale = 10 if continuous else 1

    def units(x):
        return x / scale if continuous else x

    for i in range(n):
        k = f"S{i:04d}"
        mult = units(rng.choice((1, 2, 3, 6)))
        cost = rng.randint(20, 950) / 100
        lead = rng.randint(1, 3)
        p = Product(
            k,
            cost,
            cost * 1.32,
            0.02,
            0.3,
            0.1,
            rng.randint(0, 10),
            mult * 2,
            mult,
            lead,
            rng.choice((0.5, 1, 1.5, 2)),
            continuous,
        )
        ps.append(p)
        oh.append(units(rng.randrange(17)))
        bo.append(units(rng.randrange(8)) if mode == BACK and not oh[-1] else 0)
        for j in range(rng.randrange(3)):
            q = mult * rng.randint(2, 10)
            due = start + rng.randrange(lead)
            pipe.append(Order(f"init-{i}-{j}", k, due - lead, due, q, q))
    rng.shuffle(pipe)
    capacity = volume(ps, oh) + units(rng.choice((1, 2, n, 10 * n)))
    schedules = []
    resources = []
    for t in range(start, start + periods):
        plan = {
            p.sku_id: p.order_multiple * rng.randint(2, 7)
            for p in ps
            if rng.random() < 0.65
        }
        budget = fsum(p.purchase_cost * plan.get(p.sku_id, 0) for p in ps) + rng.choice(
            [0, 0.5, 10, 200]
        )
        resources.append(Resource(t, budget, capacity))
        schedules.append((plan, {p.sku_id: units(rng.randrange(20)) for p in ps}))
    case = Scenario(
        "synthetic",
        tuple(ps),
        tuple(resources),
        State(start, tuple(oh), tuple(bo), tuple(pipe)),
        "scaled_sales_unit" if continuous else "item",
        currency="synthetic",
    )
    return case, schedules


def step(e, plan, demand):
    e.begin_period(e.get_state().period)
    e.submit_orders(plan)
    return e.settle_period(demand)


def randomized(count=1000):
    rows = []
    for j in range(count):
        seed = SEED + j
        n = 1 + j % 100
        periods = random.Random(seed).randint(3, 10)
        mode = BACK if (j + j // 100) % 2 else LOST
        div = bool((j // 2 + j // 100) % 2)
        case, path = synthetic(seed, n, periods, div, mode)
        start = time.perf_counter()
        i = 0
        try:
            a, b = Engine(case, mode), Engine(case, mode)
            paid = {o.order_id for o in case.initial.pipeline}
            for i, (plan, demand) in enumerate(path):
                prev = a.get_state()
                x = step(a, plan, demand)
                y = step(b, plan, demand)
                if x != y or x.opening != prev or x.closing != a.get_state():
                    raise AssertionError("trajectory replay or state continuity")
                for o in x.submitted:
                    if o.order_id in paid:
                        raise AssertionError("repeated charge")
                    paid.add(o.order_id)
                if any(r.order.order_id not in paid for r in x.receipts):
                    raise AssertionError("unfunded receipt")
            if a.finalize() != b.finalize():
                raise AssertionError("KPI replay")
        except Exception as exc:
            failure = dict(
                seed=seed,
                mode=mode,
                case=asdict(case),
                shortest_failing_prefix=path[: i + 1],
                error=repr(exc),
            )
            (OUT / f"failure-{seed}-{time.time_ns()}.json").write_text(
                json.dumps(failure, indent=2), encoding="utf8"
            )
            raise
        elapsed = time.perf_counter() - start
        ledger = a.get_ledger()
        events = [e for r in ledger for e in r.receipts]
        rows.append(
            dict(
                seed=seed,
                sku=n,
                periods=periods,
                sku_periods=n * periods,
                mode=mode,
                quantity_unit=case.quantity_unit,
                capacity=case.resources[0].warehouse_capacity,
                min_budget=min(r.purchasing_budget for r in case.resources),
                max_budget=max(r.purchasing_budget for r in case.resources),
                initial_stock=sum(case.initial.on_hand),
                lead_times="|".join(
                    map(str, sorted(set(p.lead_time for p in case.products)))
                ),
                max_delay=max(
                    (max(e.periods_late, e.delay_if_deferred) for e in events),
                    default=0,
                ),
                **{
                    k: max(getattr(r.audit, k) for r in ledger)
                    for k in (
                        "balance_error",
                        "accounting_error",
                        "capacity_violation",
                        "budget_violation",
                    )
                },
                elapsed_with_replay_s=elapsed,
                replay="PASS",
                status="PASS",
            )
        )
    save("randomized_validation.csv", rows)


def performance():
    rows = []
    for n in (50, 100, 500, 1000):
        case, path = synthetic(SEED + n, n, 12, False, LOST)

        def run():
            engine = Engine(case)
            for q, d in path:
                step(engine, q, d)
            return engine.finalize()

        ref = run()
        samples = []
        for _ in range(5):
            gc.collect()
            start = time.perf_counter()
            result = run()
            samples.append(time.perf_counter() - start)
            if ref != result:
                raise AssertionError("timing replay")
        gc.collect()
        tracemalloc.start()
        try:
            run()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        seconds = statistics.median(samples)
        rows.append(
            dict(
                sku=n,
                periods=len(path),
                repetitions=len(samples),
                median_seconds=seconds,
                min_seconds=min(samples),
                max_seconds=max(samples),
                peak_python_mib=peak / 2**20,
                sku_periods_per_second=n * len(path) / seconds,
                status="PASS",
            )
        )
    save("performance_benchmark.csv", rows)


if __name__ == "__main__":
    randomized()
    performance()
