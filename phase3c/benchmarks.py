"""Task 5: Generate real M5 Validation-slice (Period 200-223) simplified oracle benchmarks for Phase 4.

STRICT BOUNDARY:
- Uses ONLY frozen Phase 1 validation sales (Period 200-223, 24 weeks) via `src.freeze.load_frozen`.
- NEVER accesses or touches sealed Testing periods (Period 226-277).
- Clearly labeled as an offline simplified MILP verification benchmark (L=0, I_0=I_T=0, no shared
  constraints/MOQ), NOT a realizable online forecasting/replenishment policy.
"""

from __future__ import annotations

import json
from math import fsum
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from src.dp import solve_wagner_whitin, validate_solution
from src.freeze import load_frozen
from src.io import save
from src.simulation.offline_contracts import SimplifiedLotSizing

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent

BENCHMARK_START = 200
BENCHMARK_END = 223
BENCHMARK_HORIZON = 24
BENCHMARK_LABEL = (
    "Phase 4 退化 MILP 离线验算基准（Period 200–223 确定性验证切片，零提前期、零期初期末库存、"
    "无共享资源/MOQ 约束），不代表真实可实现的在线预测策略"
)


def run_m5_benchmarks() -> pd.DataFrame:
    snap, history = load_frozen(ROOT)
    # get_sales_history(t=224, window=24) strictly returns closed validation periods 200..223 (< 226)
    sales = history.get_sales_history(BENCHMARK_END + 1, window=BENCHMARK_HORIZON)
    if int(sales.period_id.min()) != BENCHMARK_START or int(sales.period_id.max()) != BENCHMARK_END:
        raise AssertionError("Unexpected period slice for M5 validation benchmark")
    if (sales.period_id >= 226).any():
        raise PermissionError("Sealed testing periods accessed")

    prods = snap.products.set_index("sku_id")
    rows = []
    timing_repeats = 30

    for sku_id in sorted(prods.index):
        grp = sales[sales.sku_id == sku_id].sort_values("period_id")
        periods = tuple(int(p) for p in grp.period_id)
        demand = tuple(float(x) for x in grp.observed_sales)
        row = prods.loc[sku_id]
        c = float(row.purchase_cost)
        k_val = float(row.fixed_order_cost)
        h_val = float(row.holding_cost)

        spec_incl = SimplifiedLotSizing(
            demand=demand,
            purchase_cost=c,
            fixed_order_cost=k_val,
            holding_cost=h_val,
            include_purchase=True,
        )
        spec_excl = SimplifiedLotSizing(
            demand=demand,
            purchase_cost=c,
            fixed_order_cost=k_val,
            holding_cost=h_val,
            include_purchase=False,
        )

        # Solve with full transition table and validate independently
        sol = solve_wagner_whitin(spec_incl, record_table=True)
        sol_excl = solve_wagner_whitin(spec_excl, record_table=False)
        rep = validate_solution(spec_incl, sol)
        rep_excl = validate_solution(spec_excl, sol_excl)
        if not (rep.passed and rep_excl.passed):
            raise AssertionError(f"M5 benchmark validation failed for {sku_id}")

        # Verify cost convention equivalence: J_incl - J_excl == c * sum(d)
        conv_diff = abs((sol.total_cost - sol_excl.total_cost) - c * fsum(demand))
        if conv_diff > 1e-9:
            raise AssertionError(f"Cost convention mismatch for {sku_id}: {conv_diff}")

        # Accurate solve timing (median and mean over repeated runs without table allocation)
        run_ms = []
        for _ in range(timing_repeats):
            t0 = perf_counter()
            solve_wagner_whitin(spec_incl, record_table=False)
            run_ms.append((perf_counter() - t0) * 1000.0)

        order_count = len(sol.regeneration_points)
        regen_periods = tuple(periods[idx - 1] for idx in sol.regeneration_points)
        if order_count >= 2:
            # Average spacing between consecutive orders across the 24-week horizon
            mean_interval = float(BENCHMARK_HORIZON / order_count)
            mean_gap_between_orders = float(np.mean(np.diff(sol.regeneration_points)))
        elif order_count == 1:
            mean_interval = float(BENCHMARK_HORIZON)
            mean_gap_between_orders = float(BENCHMARK_HORIZON)
        else:
            mean_interval = float("nan")
            mean_gap_between_orders = float("nan")

        tot_demand = fsum(demand)
        rows.append(
            dict(
                sku_id=sku_id,
                store_id=history.store,
                period_start=BENCHMARK_START,
                period_end=BENCHMARK_END,
                horizon=BENCHMARK_HORIZON,
                total_demand=tot_demand,
                mean_weekly_demand=tot_demand / BENCHMARK_HORIZON,
                zero_demand_periods=sum(1 for x in demand if x == 0.0),
                purchase_cost_unit=c,
                fixed_order_cost_unit=k_val,
                holding_cost_unit=h_val,
                k_over_h=k_val / h_val,
                optimal_total_cost=sol.total_cost,
                optimal_cost_excl_purchase=sol_excl.total_cost,
                total_purchase_cost=sol.purchase_cost,
                total_fixed_cost=sol.fixed_order_cost,
                total_holding_cost=sol.holding_cost,
                fixed_share_of_non_purchase=(
                    sol.fixed_order_cost / sol_excl.total_cost if sol_excl.total_cost > 0 else 0.0
                ),
                holding_share_of_non_purchase=(
                    sol.holding_cost / sol_excl.total_cost if sol_excl.total_cost > 0 else 0.0
                ),
                order_count=order_count,
                mean_order_interval_weeks=mean_interval,
                mean_interorder_gap_weeks=mean_gap_between_orders,
                mean_order_size=tot_demand / order_count if order_count > 0 else 0.0,
                max_inventory=max(sol.inventory_trajectory),
                mean_inventory=float(np.mean(sol.inventory_trajectory)),
                regeneration_indices=",".join(map(str, sol.regeneration_points)),
                regeneration_periods=",".join(map(str, regen_periods)),
                demand_series=json.dumps(list(demand)),
                order_plan=json.dumps(list(sol.order_plan)),
                inventory_trajectory=json.dumps(list(sol.inventory_trajectory)),
                solve_time_ms_median=float(np.median(run_ms)),
                solve_time_ms_mean=float(np.mean(run_ms)),
                max_balance_error=rep.max_balance_error,
                max_zio_product=rep.max_zio_product,
                cost_recompute_error=rep.cost_recompute_error,
                validation_status="PASS",
                benchmark_disclaimer=BENCHMARK_LABEL,
            )
        )

    df = pd.DataFrame(rows)
    save(df, OUT / "m5_simplified_oracle_benchmarks.csv")
    print(f"Generated M5 simplified oracle benchmarks for {len(df)} SKUs (Period {BENCHMARK_START}-{BENCHMARK_END})")
    print(
        f"  Total optimal cost (incl purchase): ${df.optimal_total_cost.sum():,.2f} "
        f"(Purchase=${df.total_purchase_cost.sum():,.2f}, "
        f"Fixed=${df.total_fixed_cost.sum():,.2f}, Holding=${df.total_holding_cost.sum():,.2f})"
    )
    print(
        f"  Median solve time per SKU: {df.solve_time_ms_median.median():.4f} ms "
        f"(sum across 12 SKUs: {df.solve_time_ms_median.sum():.4f} ms)"
    )
    return df


if __name__ == "__main__":
    run_m5_benchmarks()
