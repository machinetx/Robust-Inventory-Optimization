"""Pre-specified cross sections. Never reveal or submit a validation-period action."""

from copy import copy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import json
import pandas as pd
from src.io import read_json, save
from src.freeze import load_frozen
from src.decision_context import build_context
from src.simulation.engine import Engine
from src.simulation.state import Scenario, State, check
from src.policies import PolicyConfig, propose
from src.policies.diagnostics import diagnose
from src.policies.statistics import protection_samples

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SPEC = read_json(OUT / "protocol.json")
NAMES = SPEC["policies"]


def config(name, **overrides):
    keys = (
        "alpha",
        "history_window",
        "review_period",
        "safety_stock_multiplier",
        "order_gap_multiplier",
    )
    return PolicyConfig(name, **({k: SPEC[k] for k in keys} | overrides))


def table(name, rows):
    save(pd.DataFrame(rows), OUT / (name + ".csv"))


def fingerprint(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def setup():
    snapshot, history = load_frozen(ROOT)
    case = Scenario.from_snapshot(snapshot)
    meta = read_json(ROOT / "phase2/phase3_input_manifest.json")
    check(
        fingerprint(asdict(case.initial)) == meta["initial_state_sha256"],
        "frozen initial state changed",
    )
    initial = Engine(case).begin_period(case.initial.period)
    check(
        not initial.pipeline
        and not any(initial.backorders)
        and sum(initial.on_hand) == 5204,
        "expected common post-receipt baseline",
    )
    return case, history, initial


def context_at(case, history, initial, t):
    check(
        t in SPEC["periods"] and case.initial.period <= t <= history.limit,
        "not a registered cross section",
    )
    if t != case.initial.period:
        case = replace(
            case,
            resources=tuple(r for r in case.resources if r.period_id == t),
            initial=State(t, initial.on_hand, initial.backorders, ()),
        )
    e = Engine(case)
    decision = e.begin_period(t)
    check(decision == replace(initial, period=t), "nonconstant opening state")
    return build_context(history, e)


def empirical_grid(c):
    grid = SPEC["alpha_grid"]
    samples = [
        protection_samples(y, p.lead_time + SPEC["review_period"])
        for y, p in zip(c.historical_observed_sales, c.product_parameters)
    ]
    results = {}
    for alpha in grid:
        results[alpha] = tuple(
            zip(
                propose(c, config("B3", alpha=alpha)),
                propose(c, config("B0", alpha=alpha)),
                propose(c, config("B0", alpha=alpha, normal_on_totals=True)),
            )
        )
    for alpha in grid:
        for i, (emp, normal, controlled) in enumerate(results[alpha]):
            matching = [
                str(a)
                for a in grid
                if a != alpha
                and results[a][i][0].target_inventory == emp.target_inventory
            ]
            yield dict(
                period=c.period,
                sku_id=emp.sku_id,
                alpha=alpha,
                protection_period=emp.protection_period,
                sample_size=emp.sample_size,
                quantile_rank=emp.quantile_rank,
                unique_sample_count=emp.unique_sample_count,
                empirical_target=emp.empirical_target,
                minimum=min(samples[i]),
                maximum=max(samples[i]),
                tail_observation_count=emp.tail_observation_count,
                observations_above_rank=emp.sample_size - emp.quantile_rank,
                target_equals_sample_max=emp.target_equals_sample_max,
                overlapping_windows=emp.overlapping_windows,
                same_target_alphas="|".join(matching),
                has_shared_target=bool(matching),
                iid_mean=normal.mean_protection,
                iid_std=normal.std_protection,
                iid_normal=normal.target_inventory,
                aggregate_mean=controlled.mean_protection,
                aggregate_std=controlled.std_protection,
                aggregate_normal=controlled.target_inventory,
                aggregation_difference=controlled.target_inventory
                - normal.target_inventory,
                distribution_difference=emp.empirical_target
                - controlled.target_inventory,
                empirical_minus_iid=emp.empirical_target - normal.target_inventory,
            )


def perturb(case, h, initial):
    t = initial.period
    c = context_at(case, h, initial, t)
    refs = {name: propose(c, config(name)) for name in NAMES}
    for field in ("observed_sales", "selling_price"):
        for lo, hi, equal in [
            (1, t - 25, True),
            (t - 24, t - 24, False),
            (t - 1, t - 1, False),
            (t, t, True),
            (t + 1, h.limit, True),
        ]:
            altered = copy(h)
            altered._data = h._data.copy()
            mask = altered._data.period_id.between(lo, hi)
            altered._data.loc[mask, field] = 999999
            other = context_at(case, altered, initial, t)
            for name in NAMES:
                modified = propose(other, config(name))
                same_proposal = refs[name] == modified
                same_info = c.exogenous_hash() == other.exogenous_hash()
                # Frozen purchase costs do not depend on a shock to the raw price history.
                wanted = equal or field == "selling_price"
                check(
                    same_info == equal and same_proposal == wanted and mask.any(),
                    "perturbation response",
                )
                yield dict(
                    policy_id=name,
                    field=field,
                    from_period=lo,
                    to_period=hi,
                    rows=int(mask.sum()),
                    original_hash=c.exogenous_hash(),
                    changed_hash=other.exogenous_hash(),
                    context_equal=same_info,
                    expected_context_equal=equal,
                    expected_proposal_equal=wanted,
                    proposal_equal=same_proposal,
                    status="PASS",
                )


def run():
    case, h, initial = setup()
    all_rows = []
    summaries = []
    risks = []
    parity = []
    empirical = []
    comparisons = []
    variants = []
    for t in SPEC["periods"]:
        c = context_at(case, h, initial, t)
        state_hash = fingerprint(
            [
                c.current_inventory,
                c.current_backorders,
                c.pipeline_orders,
                c.inventory_position,
            ]
        )
        original = fingerprint(asdict(c))
        empirical.extend(empirical_grid(c))
        proposals = {}
        for name in NAMES:
            rows = propose(c, config(name))
            check(
                rows == propose(c, config(name)) and fingerprint(asdict(c)) == original,
                "mutation or non-reproducibility",
            )
            proposals[name] = rows
            summary, waves = diagnose(c, rows)
            summaries.append(summary)
            risks.extend(waves)
            parity.append(
                dict(
                    period=t,
                    policy_id=name,
                    start=c.history_window_start,
                    end=c.history_window_end,
                    exogenous_hash=c.exogenous_hash(),
                    state_hash=state_hash,
                    context_hash=original,
                    proposal_hash=fingerprint([asdict(x) for x in rows]),
                    status="PASS",
                )
            )
            for row in rows:
                all_rows.append(
                    asdict(row) | dict(diagnostic_flags="|".join(row.diagnostic_flags))
                )
        multi = propose(c, config("B1", multi_batch=True))
        for x in multi:
            variants.append(
                asdict(x) | dict(diagnostic_flags="|".join(x.diagnostic_flags))
            )
        for b0, b1, b2, b3 in zip(*proposals.values(), strict=True):
            check(
                b1.reorder_point == b2.reorder_point == b0.target_inventory
                and b1.triggered == b2.triggered,
                "threshold mismatch",
            )
            comparisons.append(
                dict(
                    period=t,
                    sku_id=b0.sku_id,
                    ip=b0.inventory_position,
                    mean=b0.estimated_mean,
                    std=b0.estimated_std,
                    cv=b0.coefficient_of_variation,
                    safety=b0.safety_stock,
                    s=b1.reorder_point,
                    eoq=b1.economic_order_quantity,
                    b2_target=b2.target_inventory,
                    b3_target=b3.empirical_target,
                    b3_minus_b0_target=b3.target_inventory - b0.target_inventory,
                    b2_minus_b1_raw=b2.raw_order_quantity - b1.raw_order_quantity,
                    b2_minus_b1_proposed=b2.proposed_quantity - b1.proposed_quantity,
                    **{x.policy_id: x.proposed_quantity for x in (b0, b1, b2, b3)},
                )
            )
    check(len({r["state_hash"] for r in parity}) == 1, "unequal decision snapshots")
    check(
        all(
            len({r["exogenous_hash"] for r in parity if r["period"] == t}) == 1
            for t in SPEC["periods"]
        ),
        "parity",
    )
    table(
        "order_proposals_period200",
        [r for r in all_rows if r["period"] == initial.period],
    )
    table("cross_section_proposals", all_rows)
    table("proposal_summary", summaries)
    table("resource_conflicts", risks)
    table("information_parity", parity)
    table("empirical_quantile_diagnostics", empirical)
    table("policy_comparison", comparisons)
    table("b1_multibatch_diagnostics", variants)
    fields = "period policy_id sku_id raw_order_quantity minimum_order_quantity order_multiple integer_order_quantity integer_uplift_quantity moq_adjusted_quantity moq_uplift_quantity pack_adjusted_quantity pack_uplift_quantity proposed_quantity additional_procurement_spending overshoot_above_target order_induced_overshoot diagnostic_flags".split()
    table("rounding_diagnostics", [{k: r[k] for k in fields} for r in all_rows])
    table("perturbations", list(perturb(case, h, initial)))


if __name__ == "__main__":
    run()
