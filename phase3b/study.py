"""Task 9: Frozen real-data cross-section allocation & 8-week rolling integration."""

from copy import copy
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import pandas as pd
from src.io import save
from src.evaluation import run_period
from src.simulation.engine import Engine
from src.simulation.state import BACK, LOST, MONEY_EPS, check
from src.policies import propose
from src.allocation import AllocationConfig, Allocator, make_executable_policy
from phase3a.study import SPEC, config as policy_cfg, context_at, setup

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent

COMBOS = (
    ("B0", "flexible", "B0"),
    ("B1", "strict", "B1-Strict"),
    ("B1", "flexible", "B1-Flexible"),
    ("B2", "flexible", "B2"),
    ("B3", "flexible", "B3"),
)
RULES = ("R1", "R2")
ROLLING_PERIODS = range(200, 208)


def token(obj) -> str:
    return sha256(
        json.dumps(asdict(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def validation_demand(history, t: int) -> dict[str, int]:
    check(t in ROLLING_PERIODS, "outside Phase 3B 8-week validation scope")
    one = history.get_sales_history(t + 1, 1)
    check(
        one.period_id.eq(t).all() and one.split.eq("validation").all(),
        "must only use closed validation observations",
    )
    return dict(zip(one.sku_id, one.observed_sales, strict=True))


def run_cross_sections(case, history, initial):
    alloc = Allocator()
    p200_rows = []
    all_summary = []
    parity_rows = []

    for t in SPEC["periods"]:
        ctx = context_at(case, history, initial, t)
        exo_hash = ctx.exogenous_hash()
        state_hash = sha256(
            json.dumps(
                [ctx.current_inventory, ctx.current_backorders, [asdict(o) for o in ctx.pipeline_orders], ctx.inventory_position],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

        for pol, b1m, label in COMBOS:
            props = propose(ctx, policy_cfg(pol))
            for rule in RULES:
                for enforce_cap in (False, True):
                    cfg = AllocationConfig(
                        rule,
                        fulfillment_mode=LOST,
                        enforce_projected_capacity=enforce_cap,
                        b1_mode=b1m,
                    )
                    res = alloc.allocate(ctx, props, cfg)
                    s_dict = asdict(res.summary)
                    all_summary.append(s_dict)

                    if t == 200 and not enforce_cap:
                        for rec in res.records:
                            p200_rows.append(asdict(rec))

                    if not enforce_cap:
                        parity_rows.append(
                            dict(
                                experiment="cross_section",
                                period=t,
                                policy_label=label,
                                allocation_rule=rule,
                                allocation_mode=cfg.mode_label,
                                fulfillment_mode=LOST,
                                window_start=ctx.history_window_start,
                                window_end=ctx.history_window_end,
                                exogenous_sha256=exo_hash,
                                state_sha256=state_hash,
                                allocation_sha256=sha256(
                                    json.dumps(
                                        [asdict(r) for r in res.records],
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ).encode()
                                ).hexdigest(),
                                status="PASS",
                            )
                        )

    # Verify exogenous parity within each period across all 10 combos
    for t in SPEC["periods"]:
        grp = [r for r in parity_rows if r["period"] == t]
        check(len({r["exogenous_sha256"] for r in grp}) == 1, f"exogenous parity mismatch at {t}")
        check(len({r["state_sha256"] for r in grp}) == 1, f"state parity mismatch at {t}")

    return p200_rows, all_summary, parity_rows


def run_rolling_integration(case, history):
    rolling_kpis = []
    rolling_weekly = []
    rolling_parity = []

    run_specs = [
        (LOST, False),  # Primary: lost_sales + budget_only
        (BACK, False),  # Supplementary: backorder + budget_only
        (LOST, True),   # Task 3 comparison: lost_sales + budget_and_projected_capacity
    ]

    for mode, enforce_cap in run_specs:
        for pol, b1m, label in COMBOS:
            for rule in RULES:
                eng = Engine(case, mode=mode)
                opening_hash = token(eng.get_state())
                alloc_cfg = AllocationConfig(
                    rule,
                    fulfillment_mode=mode,
                    enforce_projected_capacity=enforce_cap,
                    b1_mode=b1m,
                )
                exe = make_executable_policy(policy_cfg(pol), alloc_cfg)

                max_bal_err = 0.0
                max_acc_err = 0.0
                max_cap_viol = 0.0
                max_bud_viol = 0.0
                total_req_spend = 0.0
                total_alloc_spend = 0.0
                total_deferred_qty = 0.0
                total_received_qty = 0.0
                total_scheduled_qty = 0.0
                conflict_weeks = 0
                runtime_alloc = 0.0

                for t in ROLLING_PERIODS:
                    def reveal(period, _eng=eng):
                        check(_eng.phase == "committed", "early demand reveal")
                        return validation_demand(history, period)

                    p_res = run_period(eng, t, history, exe, reveal)
                    ctx, _, a_res = exe.history[-1]
                    a_sum = a_res.summary

                    # Strict Phase 2 audit assertions
                    check(p_res.audit.balance_error == 0, f"balance error {label} {rule} t={t}")
                    check(p_res.audit.budget_violation == 0, f"budget violation {label} {rule} t={t}")
                    check(p_res.audit.capacity_violation == 0, f"capacity violation {label} {rule} t={t}")
                    check(p_res.audit.accounting_error <= MONEY_EPS, f"accounting error {label} {rule} t={t}")

                    max_bal_err = max(max_bal_err, p_res.audit.balance_error)
                    max_acc_err = max(max_acc_err, p_res.audit.accounting_error)
                    max_cap_viol = max(max_cap_viol, p_res.audit.capacity_violation)
                    max_bud_viol = max(max_bud_viol, p_res.audit.budget_violation)
                    total_req_spend += a_sum.requested_spending
                    total_alloc_spend += a_sum.allocated_spending
                    runtime_alloc += a_sum.runtime_seconds
                    if a_sum.binding_constraint != "none":
                        conflict_weeks += 1

                    week_def = fsum(f.deferred_quantity for f in p_res.flows)
                    week_rec = fsum(f.received_quantity for f in p_res.flows)
                    week_sched = fsum(f.scheduled_arrivals for f in p_res.flows)
                    total_deferred_qty += week_def
                    total_received_qty += week_rec
                    total_scheduled_qty += week_sched

                    rolling_weekly.append(
                        dict(
                            policy_id=pol,
                            policy_label=label,
                            allocation_rule=rule,
                            allocation_mode=alloc_cfg.mode_label,
                            fulfillment_mode=mode,
                            period=t,
                            requested_quantity=a_sum.requested_quantity,
                            allocated_quantity=a_sum.allocated_quantity,
                            requested_spending=a_sum.requested_spending,
                            allocated_spending=a_sum.allocated_spending,
                            purchasing_budget=a_sum.purchasing_budget,
                            remaining_budget=a_sum.remaining_budget,
                            binding_constraint=a_sum.binding_constraint,
                            stopping_reason=a_sum.stopping_reason,
                            scheduled_arrivals=week_sched,
                            received_quantity=week_rec,
                            deferred_quantity=week_def,
                            immediate_fulfillment=fsum(f.immediate_fulfillment for f in p_res.flows),
                            fulfilled_old_backorders=fsum(f.fulfilled_old_backorders for f in p_res.flows),
                            lost_sales=fsum(f.lost_sales for f in p_res.flows),
                            closing_on_hand=fsum(f.closing_on_hand for f in p_res.flows),
                            closing_pipeline=fsum(f.closing_pipeline for f in p_res.flows),
                            closing_backorders=fsum(f.closing_backorders for f in p_res.flows),
                            receipt_volume=p_res.audit.receipt_volume,
                            closing_volume=p_res.audit.closing_volume,
                            economic_profit=p_res.money.economic_profit,
                            balance_error=p_res.audit.balance_error,
                            accounting_error=p_res.audit.accounting_error,
                            budget_violation=p_res.audit.budget_violation,
                            capacity_violation=p_res.audit.capacity_violation,
                        )
                    )

                    if mode == LOST and not enforce_cap:
                        rolling_parity.append(
                            dict(
                                experiment="rolling_200_207",
                                period=t,
                                policy_label=label,
                                allocation_rule=rule,
                                allocation_mode=alloc_cfg.mode_label,
                                fulfillment_mode=mode,
                                window_start=ctx.history_window_start,
                                window_end=ctx.history_window_end,
                                exogenous_sha256=ctx.exogenous_hash(),
                                state_sha256=token(p_res.decision),
                                allocation_sha256=sha256(
                                    json.dumps(
                                        [asdict(r) for r in a_res.records],
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ).encode()
                                ).hexdigest(),
                                status="PASS",
                            )
                        )

                kpis = eng.finalize()
                rolling_kpis.append(
                    dict(
                        policy_id=pol,
                        policy_label=label,
                        allocation_rule=rule,
                        allocation_mode=alloc_cfg.mode_label,
                        fulfillment_mode=mode,
                        periods=len(ROLLING_PERIODS),
                        opening_sha256=opening_hash,
                        conflict_weeks=conflict_weeks,
                        total_requested_spending=total_req_spend,
                        total_allocated_spending=total_alloc_spend,
                        total_scheduled_arrivals=total_scheduled_qty,
                        total_received_quantity=total_received_qty,
                        total_deferred_quantity=total_deferred_qty,
                        alloc_runtime_seconds=runtime_alloc,
                        max_balance_error=max_bal_err,
                        max_accounting_error=max_acc_err,
                        max_budget_violation=max_bud_viol,
                        max_capacity_violation=max_cap_viol,
                        status="PASS",
                    )
                    | kpis
                )

    # Verify exogenous parity at every rolling period across all 10 combos
    for t in ROLLING_PERIODS:
        grp = [r for r in rolling_parity if r["period"] == t]
        check(len({r["exogenous_sha256"] for r in grp}) == 1, f"rolling exogenous mismatch at {t}")
    # Verify Period 200 shares identical decision state across all 10 combos
    p200_states = {r["state_sha256"] for r in rolling_parity if r["period"] == 200}
    check(len(p200_states) == 1, "rolling period 200 opening decision state mismatch")

    return rolling_kpis, rolling_weekly, rolling_parity


def run_perturbations(case, history, initial):
    """Verify no future sales or price leakage into R1/R2 allocations at Period 200."""
    alloc = Allocator()
    t = initial.period
    base_ctx = context_at(case, history, initial, t)
    rows = []

    base_outputs = {}
    for pol, b1m, label in COMBOS:
        props = propose(base_ctx, policy_cfg(pol))
        for rule in RULES:
            cfg = AllocationConfig(rule, b1_mode=b1m)
            base_outputs[(label, rule)] = alloc.allocate(base_ctx, props, cfg).records

    for field in ("observed_sales", "selling_price"):
        for lo, hi, expect_ctx_eq in (
            (1, t - 25, True),
            (t - 24, t - 24, False),
            (t - 1, t - 1, False),
            (t, t, True),
            (t + 1, history.limit, True),
        ):
            altered = copy(history)
            altered._data = history._data.copy()
            mask = altered._data.period_id.between(lo, hi)
            altered._data.loc[mask, field] = 999999
            other_ctx = context_at(case, altered, initial, t)
            same_exo = base_ctx.exogenous_hash() == other_ctx.exogenous_hash()
            check(same_exo == expect_ctx_eq, f"exogenous hash check failed {field} {lo}-{hi}")

            for pol, b1m, label in COMBOS:
                props_other = propose(other_ctx, policy_cfg(pol))
                for rule in RULES:
                    cfg = AllocationConfig(rule, b1_mode=b1m)
                    other_recs = alloc.allocate(other_ctx, props_other, cfg).records
                    same_alloc = (other_recs == base_outputs[(label, rule)])
                    # Future/pre-window shocks MUST NOT change allocation; price history shocks
                    # also do not change allocation because purchase costs are frozen contracts.
                    must_equal = expect_ctx_eq or (field == "selling_price")
                    ok = (same_alloc is True) if must_equal else True
                    check(ok, f"leakage detected for {label} {rule} {field} {lo}-{hi}")
                    rows.append(
                        dict(
                            policy_label=label,
                            allocation_rule=rule,
                            field=field,
                            from_period=lo,
                            to_period=hi,
                            context_equal=same_exo,
                            expected_context_equal=expect_ctx_eq,
                            allocation_equal=same_alloc,
                            must_be_equal=must_equal,
                            status="PASS" if ok else "FAIL",
                        )
                    )
    return rows


def run_all():
    case, history, initial = setup()
    p200_rows, all_summary, cs_parity = run_cross_sections(case, history, initial)
    rolling_kpis, rolling_weekly, roll_parity = run_rolling_integration(case, history)
    pert_rows = run_perturbations(case, history, initial)

    save(pd.DataFrame(p200_rows), OUT / "allocation_period200.csv")
    save(pd.DataFrame(all_summary), OUT / "allocation_summary.csv")
    save(pd.DataFrame(rolling_kpis), OUT / "rolling_integration.csv")
    save(pd.DataFrame(rolling_weekly), OUT / "rolling_weekly.csv")
    save(pd.DataFrame(cs_parity + roll_parity), OUT / "information_parity.csv")
    save(pd.DataFrame(pert_rows), OUT / "perturbations.csv")

    print(
        f"Cross-sections: period200={len(p200_rows)} rows, summary={len(all_summary)} rows; "
        f"Rolling: {len(rolling_kpis)} trajectories ({len(rolling_weekly)} weekly rows); "
        f"Parity: {len(cs_parity) + len(roll_parity)} PASS; Perturbations: {len(pert_rows)} PASS"
    )


if __name__ == "__main__":
    run_all()
