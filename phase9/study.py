"""Phase 9 Master Execution Script: 52-Week Out-of-Time Testing (Periods 226-277).

ONE-SHOT READ-ONLY UNSEALING PROTOCOL:
- Verifies all Phase 0-8 frozen manifests BEFORE touching Testing periods 226-277.
- Evaluates strictly pre-registered policies (NO hyperparameter tuning on Testing).
- Outputs:
  - `phase9/testing_unseal_audit.json`
  - `phase9/testing_52w_summary.csv`
  - `phase9/testing_value_decomposition.csv`
  - `phase9/testing_weekly_trajectories.csv`
  - `phase9/testing_managerial_verification.csv`
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

from src.decision_analysis.scenarios import (
    adjust_lost_sales_penalty,
    scale_budget,
    scale_capacity,
)
from src.final_evaluation.runner import (
    CLASSICAL_COMBOS_P9,
    build_testing_value_decomposition,
    run_b6_testing_oracle,
    run_classical_testing_rollout,
    run_lagrangian_testing_rollout,
    run_milp_testing_rollout,
)
from src.final_evaluation.unseal import load_unsealed_testing_bundle
from src.io import read_json, save, write_json
from src.simulation.state import BACK, LOST, check

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
B6_CACHE = OUT / "_b6_testing_cache.json"


def _worker_milp(task: tuple[str, str, str, float, float]) -> dict:
    mode, label, pid, gamma, kappa = task
    bundle = load_unsealed_testing_bundle(ROOT)
    return run_milp_testing_rollout(
        bundle.case_test,
        bundle.test_history,
        label,
        pid,
        gamma,
        kappa,
        mode=mode,
    )


def _worker_managerial(task: tuple[str, str, str, str, float, float, float, float]) -> tuple[tuple, dict]:
    check_group, variant_label, policy_label, pid, gamma, bud_mult, cap_mult, x_ex = task
    bundle = load_unsealed_testing_bundle(ROOT)
    sc = bundle.case_test
    if bud_mult != 1.0:
        sc = scale_budget(sc, bud_mult)
    if cap_mult != 1.0:
        sc, _ = scale_capacity(sc, cap_mult)
    if x_ex != 0.0:
        sc = adjust_lost_sales_penalty(sc, x_ex)
    res = run_milp_testing_rollout(
        sc,
        bundle.test_history,
        f"{policy_label}_{variant_label}",
        pid,
        gamma,
        1.0,
        mode=LOST,
        base_case_for_economic_revaluation=bundle.case_test if x_ex != 0.0 else None,
    )
    return task, res["summary"]


def _worker_lagrangian() -> dict:
    bundle = load_unsealed_testing_bundle(ROOT)
    return run_lagrangian_testing_rollout(
        bundle.case_test,
        bundle.test_history,
        label="Lagrangian_B5_G1.0_K1.0",
        policy_id="B5",
        gamma=1.0,
        kappa=1.0,
        mode=LOST,
    )


def _worker_b6(mode: str) -> dict:
    bundle = load_unsealed_testing_bundle(ROOT)
    return run_b6_testing_oracle(bundle.case_test, bundle.test_history, mode=mode)


def run_b6_only() -> None:
    """Solve only the two global 52-week B6 Perfect Information Oracles (LS & BO) and cache."""
    t0 = perf_counter()
    bundle = load_unsealed_testing_bundle(ROOT)
    cached: dict[str, dict] = {}
    for mode in (LOST, BACK):
        res = run_b6_testing_oracle(bundle.case_test, bundle.test_history, mode=mode)
        s = res["summary"]
        print(
            f"  -> [B6 Oracle] ({mode}): profit=${s['terminal_adjusted_economic_profit']:,.2f}, "
            f"fill={100.0 * s['micro_immediate_fill_rate']:.2f}%, "
            f"fixed=${s['fixed_order_cost']:,.2f}, status={s['statuses']}, "
            f"gap={100.0 * s['max_mip_gap']:.4f}%, wall={s['wall_time_seconds']:.2f}s",
            flush=True,
        )
        cached[mode] = res
    write_json(B6_CACHE, cached)
    print(f"Cached 52-week B6 Oracle solutions in {perf_counter() - t0:.2f}s", flush=True)


def main() -> None:
    if "--b6-only" in sys.argv:
        run_b6_only()
        return

    t_start = perf_counter()
    print("=== Phase 9: 52-Week Out-of-Time Testing (Periods 226-277) ===", flush=True)

    bundle = load_unsealed_testing_bundle(ROOT)
    write_json(OUT / "testing_unseal_audit.json", bundle.audit_summary)
    print(
        f"Unsealed Testing read-only: {bundle.audit_summary['testing_weeks']} weeks "
        f"({bundle.audit_summary['testing_start_date']} to {bundle.audit_summary['testing_end_date']}), "
        f"total demand={bundle.audit_summary['testing_total_demand']:,} "
        f"(mean {bundle.audit_summary['testing_mean_weekly_demand']:.1f}/wk vs Val "
        f"{bundle.audit_summary['validation_mean_weekly_demand']:.1f}/wk)",
        flush=True,
    )

    summary_rows: list[dict] = []
    traj_rows: list[dict] = []
    ref_exo_hashes: list[str] = []

    # -------------------------------------------------------------------------
    # 1. Classical Baselines (Lost Sales: all 10 combos; Backorder: B1-Flex+R1)
    # -------------------------------------------------------------------------
    t_cl = perf_counter()
    for pid, b1m, base_lbl in CLASSICAL_COMBOS_P9:
        for rule in ("R1", "R2"):
            res = run_classical_testing_rollout(
                bundle.case_test, bundle.test_history, pid, b1m, base_lbl, rule, mode=LOST
            )
            if not ref_exo_hashes:
                ref_exo_hashes = res["exo_hashes"]
            else:
                check(res["exo_hashes"] == ref_exo_hashes, f"exo hash mismatch {base_lbl}+{rule}")
            summary_rows.append(res["summary"])
            traj_rows.extend(res["trajectories"])

    # Backorder core classical baseline: B1-Flexible+R1
    res_bo_cl = run_classical_testing_rollout(
        bundle.case_test, bundle.test_history, "B1", "flexible", "B1-Flexible", "R1", mode=BACK
    )
    check(res_bo_cl["exo_hashes"] == ref_exo_hashes, "exo hash mismatch B1-Flex+R1 BACK")
    summary_rows.append(res_bo_cl["summary"])
    traj_rows.extend(res_bo_cl["trajectories"])
    print(f"[1/4] Classical baselines (11 trajectories) done in {perf_counter() - t_cl:.2f}s", flush=True)

    # -------------------------------------------------------------------------
    # 2. Pre-Registered MILPs + B6 Oracles + Lagrangian + Managerial (Parallel)
    # -------------------------------------------------------------------------
    milp_tasks: list[tuple[str, str, str, float, float]] = [
        (LOST, "B4", "B4", 0.0, 1.0),
        (LOST, "B5_G1.0_K1.0", "B5", 1.0, 1.0),
        (LOST, "B5_G7.0_K0.5", "B5", 7.0, 0.5),
        (LOST, "B5_G5.0_K1.0", "B5", 5.0, 1.0),
        (BACK, "B4", "B4", 0.0, 1.0),
        (BACK, "B5_G1.0_K1.0", "B5", 1.0, 1.0),
    ]
    mgr_tasks: list[tuple[str, str, str, str, float, float, float, float]] = [
        ("resource_expansion", "Budget_1.20x", "B4", "B4", 0.0, 1.2, 1.0, 0.0),
        ("resource_expansion", "Capacity_1.20x", "B4", "B4", 0.0, 1.0, 1.2, 0.0),
        ("resource_expansion", "Budget_1.20x", "B5_G1.0_K1.0", "B5", 1.0, 1.2, 1.0, 0.0),
        ("resource_expansion", "Capacity_1.20x", "B5_G1.0_K1.0", "B5", 1.0, 1.0, 1.2, 0.0),
        ("cost_service_inflection", "B5_x0.5", "B5_G1.0_K1.0", "B5", 1.0, 1.0, 1.0, 0.5),
        ("cost_service_inflection", "B5_x2.0", "B5_G1.0_K1.0", "B5", 1.0, 1.0, 1.0, 2.0),
    ]

    t_opt = perf_counter()
    ls_baseline_map: dict[str, dict] = {}
    mgr_results: dict[tuple, dict] = {}
    use_b6_cache = B6_CACHE.is_file()
    if use_b6_cache:
        cached_b6 = read_json(B6_CACHE)
        for mode in (LOST, BACK):
            res = cached_b6[mode]
            s = res["summary"]
            summary_rows.append(s)
            traj_rows.extend(res["trajectories"])
            print(
                f"  -> [Task 1] B6_Oracle ({mode}) [cached]: "
                f"profit=${s['terminal_adjusted_economic_profit']:,.2f}, "
                f"fill={100.0 * s['micro_immediate_fill_rate']:.2f}%, "
                f"fixed=${s['fixed_order_cost']:,.2f}, def={s['deferral_rate_pct']:.2f}%",
                flush=True,
            )

    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {}
        # Submit Lagrangian first so it overlaps all MILPs, B6, and counterfactual checks
        futs[pool.submit(_worker_lagrangian)] = ("main", "Lagrangian_B5_G1.0_K1.0 (LS)")
        for task in milp_tasks:
            futs[pool.submit(_worker_milp, task)] = ("main", f"{task[1]} ({task[0]})")
        if not use_b6_cache:
            for mode in (LOST, BACK):
                futs[pool.submit(_worker_b6, mode)] = ("main", f"B6_Oracle ({mode})")
        for mtask in mgr_tasks:
            futs[pool.submit(_worker_managerial, mtask)] = ("mgr", f"{mtask[2]} {mtask[1]}")

        for fut in as_completed(futs):
            kind, tag = futs[fut]
            if kind == "main":
                res = fut.result()
                if "exo_hashes" in res:
                    check(res["exo_hashes"] == ref_exo_hashes, f"exo hash mismatch on {tag}")
                s = res["summary"]
                summary_rows.append(s)
                traj_rows.extend(res["trajectories"])
                if s["fulfillment_mode"] == LOST and s["policy_label"] in ("B4", "B5_G1.0_K1.0"):
                    ls_baseline_map[s["policy_label"]] = s
                print(
                    f"  -> [Task 1] {tag}: profit=${s['terminal_adjusted_economic_profit']:,.2f}, "
                    f"fill={100.0 * s['micro_immediate_fill_rate']:.2f}%, "
                    f"fixed=${s['fixed_order_cost']:,.2f}, "
                    f"def={s['deferral_rate_pct']:.2f}%, wall={s['wall_time_seconds']:.1f}s",
                    flush=True,
                )
            else:
                mtask, s = fut.result()
                mgr_results[mtask] = s
                print(
                    f"  -> [Task 2] {tag}: base_profit=${s['base_economic_profit_usd']:,.2f}, "
                    f"fill={100.0 * s['micro_immediate_fill_rate']:.2f}%, "
                    f"def={s['deferral_rate_pct']:.2f}%, wall={s['wall_time_seconds']:.1f}s",
                    flush=True,
                )
    print(f"[2/4] All 15 parallel optimization jobs done in {perf_counter() - t_opt:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 3. Assemble Summary Table (with % of B6) & Value Decomposition vs Validation
    # -------------------------------------------------------------------------
    sum_df = pd.DataFrame(summary_rows)
    b6_map = sum_df[sum_df.policy_label == "B6_Oracle"].set_index("fulfillment_mode")[
        "terminal_adjusted_economic_profit"
    ].to_dict()
    sum_df["pct_of_b6_profit"] = [
        100.0 * float(r.terminal_adjusted_economic_profit) / float(b6_map[r.fulfillment_mode])
        for r in sum_df.itertuples()
    ]
    for mode in (LOST, BACK):
        b6_p = float(b6_map[mode])
        online_max = float(
            sum_df[(sum_df.fulfillment_mode == mode) & (sum_df.is_online_implementable)][
                "terminal_adjusted_economic_profit"
            ].max()
        )
        check(b6_p >= online_max - 1e-4, f"B6 ({b6_p}) failed to dominate online ({online_max}) in {mode}")

    sum_df = sum_df.sort_values(
        ["fulfillment_mode", "is_online_implementable", "terminal_adjusted_economic_profit"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    save(sum_df, OUT / "testing_52w_summary.csv")

    traj_df = pd.DataFrame(traj_rows).sort_values(
        ["fulfillment_mode", "policy_label", "period_id"]
    ).reset_index(drop=True)
    save(traj_df, OUT / "testing_weekly_trajectories.csv")

    val_sum_df = pd.read_csv(ROOT / "phase5/validation_26w_summary.csv", float_precision="round_trip")
    decomp_df = build_testing_value_decomposition(sum_df, val_sum_df)
    save(decomp_df, OUT / "testing_value_decomposition.csv")
    print("[3/4] Saved testing_52w_summary.csv, testing_weekly_trajectories.csv, testing_value_decomposition.csv", flush=True)

    # -------------------------------------------------------------------------
    # 4. Assemble Task 2 Managerial Verification Table
    # -------------------------------------------------------------------------
    mgr_rows: list[dict] = []

    def add_mgr(
        check_group: str,
        variant_label: str,
        policy_label: str,
        pid: str,
        gamma: float,
        bud_mult: float,
        cap_mult: float,
        x_ex: float,
        summ: dict,
    ) -> None:
        base_ref = ls_baseline_map[policy_label]
        base_p_ref = float(base_ref["terminal_adjusted_economic_profit"])
        base_f_ref = 100.0 * float(base_ref["micro_immediate_fill_rate"])
        raw_p = float(summ["terminal_adjusted_economic_profit"])
        extra_pen = float(summ.get("shortage_related_cost", 0.0))
        base_eval_p = raw_p + extra_pen
        fix_hold = float(summ["fixed_order_cost"]) + float(summ["holding_cost"])
        cash_cost = float(summ["procurement_spending"]) + fix_hold
        fill_pct = 100.0 * float(summ["micro_immediate_fill_rate"])
        mgr_rows.append(
            dict(
                check_group=check_group,
                variant_label=variant_label,
                policy_label=policy_label,
                policy_id=pid,
                gamma=gamma,
                budget_multiplier=bud_mult,
                capacity_multiplier=cap_mult,
                extra_loss_factor=x_ex,
                terminal_adjusted_economic_profit=raw_p,
                base_economic_profit_usd=base_eval_p,
                profit_delta_vs_baseline_usd=base_eval_p - base_p_ref,
                fill_rate_pct=fill_pct,
                fill_delta_vs_baseline_pp=fill_pct - base_f_ref,
                total_lost_sales=float(summ["lost_sales_quantity"]),
                total_fixed_order_cost=float(summ["fixed_order_cost"]),
                total_holding_cost=float(summ["holding_cost"]),
                fix_plus_hold_cost_usd=fix_hold,
                total_cash_operating_cost_usd=cash_cost,
                total_deferred_quantity=float(summ["total_deferred_quantity"]),
                deferral_rate_pct=float(summ["deferral_rate_pct"]),
                budget_utilization_pct=100.0 * float(summ["budget_utilization"]),
                capacity_utilization_pct=100.0 * float(summ["closing_capacity_utilization"]),
                all_optimal=bool(summ["all_optimal"]),
                max_balance_error=float(summ["max_balance_error"]),
                max_budget_violation=float(summ["max_budget_violation"]),
                max_capacity_violation=float(summ["max_capacity_violation"]),
                max_accounting_error=float(summ["max_accounting_error"]),
            )
        )

    for plbl, pid, gamma in (("B4", "B4", 0.0), ("B5_G1.0_K1.0", "B5", 1.0)):
        add_mgr("resource_expansion", "Baseline_1.00x", plbl, pid, gamma, 1.0, 1.0, 0.0, ls_baseline_map[plbl])
        for mtask in mgr_tasks:
            if mtask[0] == "resource_expansion" and mtask[2] == plbl:
                add_mgr(*mtask, mgr_results[mtask])

    add_mgr(
        "cost_service_inflection",
        "B5_x0.0",
        "B5_G1.0_K1.0",
        "B5",
        1.0,
        1.0,
        1.0,
        0.0,
        ls_baseline_map["B5_G1.0_K1.0"],
    )
    for mtask in mgr_tasks:
        if mtask[0] == "cost_service_inflection":
            add_mgr(*mtask, mgr_results[mtask])

    save(pd.DataFrame(mgr_rows), OUT / "testing_managerial_verification.csv")
    if use_b6_cache and B6_CACHE.is_file():
        B6_CACHE.unlink()
    print("[4/4] Saved testing_managerial_verification.csv", flush=True)
    print(f"=== Phase 9 Master Study Complete in {(perf_counter() - t_start) / 60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
