"""Phase 8 Master Study Script (Tasks 1, 2, and 3 — RQ3 Managerial & Economic Analysis).

STRICT BOUNDARIES:
- All counterfactual sweeps run strictly on the 26-week CA_1 Validation period (200-225, Lost Sales)
  via runtime Scenario copies and frozen Phase 2 Engine (zero mutation of frozen configs or Phase 0-7 files).
- NEVER accesses sealed Testing data (Periods 226-277).
- Outputs all 7 required Phase 8 CSV tables under `phase8/`.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from src.decision_analysis import (
    build_tight_budget_sku_priority_table,
    run_cost_service_frontier_study,
    run_lead_time_sensitivity_sweep,
    run_moq_sensitivity_sweep,
    run_resource_pricing_sweep,
    run_shadow_vs_finite_diff_audit,
    run_supplier_breakeven_premium_study,
)
from src.freeze import load_frozen
from src.io import save
from src.simulation.state import Scenario, check

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def run_all() -> None:
    t0 = perf_counter()
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    snap, history = load_frozen(ROOT)
    check(history.cut == 199 and history.limit == 225, "Validation-only history seal check")
    base_case = Scenario.from_snapshot(snap)
    ref_demand = dict(
        zip(
            snap.products.sku_id,
            snap.products.reference_weekly_demand.astype(float),
            strict=True,
        )
    )

    print("[1/4] Task 1A: 26-Week Shared Resource Pricing Sweep (Budget & Capacity)...", flush=True)
    df_res, sweep_cache = run_resource_pricing_sweep(base_case, history)
    save(df_res, OUT / "resource_pricing_sweep.csv")

    print("\n[1B/4] Task 1B: Lagrangian Shadow Prices vs. Exact MILP Finite Differences...", flush=True)
    df_shadow = run_shadow_vs_finite_diff_audit(base_case, history)
    save(df_shadow, OUT / "shadow_vs_finite_diff.csv")

    print("\n[1C/4] Task 1C: Tight-Budget (80% vs. 100% vs. 120%) SKU Allocation Priority...", flush=True)
    df_sku = build_tight_budget_sku_priority_table(base_case, history, sweep_cache)
    save(df_sku, OUT / "tight_budget_sku_priority.csv")

    print("\n[2/4] Task 2: Supplier Valuation (MOQ, Lead Time L=0..3 & Breakeven Price Premium)...", flush=True)
    df_moq, moq_cache = run_moq_sensitivity_sweep(
        base_case, history, ref_demand, baseline_cache=sweep_cache
    )
    save(df_moq, OUT / "moq_sensitivity.csv")

    df_lt, lt_cache = run_lead_time_sensitivity_sweep(
        base_case, history, baseline_cache=sweep_cache
    )
    save(df_lt, OUT / "lead_time_sensitivity.csv")

    df_prem = run_supplier_breakeven_premium_study(
        base_case, history, ref_demand, moq_cache, lt_cache, bisection_steps=6
    )
    save(df_prem, OUT / "supplier_premium_breakeven.csv")

    print("\n[3/4] Task 3: Cost-Service Trade-Off Frontier (B4 vs. B5 vs. Phase 5 Baselines)...", flush=True)
    df_front = run_cost_service_frontier_study(
        base_case, history, ROOT, baseline_cache=sweep_cache
    )
    save(df_front, OUT / "cost_service_frontier.csv")

    print(
        f"\nPhase 8 study complete in {(perf_counter() - t0) / 60.0:.2f} min! "
        f"(res={len(df_res)}, shadow={len(df_shadow)}, sku={len(df_sku)}, "
        f"moq={len(df_moq)}, lt={len(df_lt)}, prem={len(df_prem)}, front={len(df_front)})",
        flush=True,
    )


if __name__ == "__main__":
    run_all()
