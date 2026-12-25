"""Allocator orchestration, diagnostics assembly, and executable policy wrapper."""

from math import fsum
from time import perf_counter
from ..policies import PolicyConfig, propose
from .capacity import ProjectedCapacityModel
from .contracts import (
    EPS,
    AllocationConfig,
    AllocationRecord,
    AllocationResult,
    AllocationSummary,
    canonical_inputs,
)
from .feasibility import is_strict_b1, min_legal_lot, effective_step, validate_allocation_vector
from .marginal_value import SkuValueModel, allocate_marginal_value
from .proportional import allocate_proportional


def _policy_label(policy_id: str, config: AllocationConfig) -> str:
    if policy_id != "B1":
        return policy_id
    return "B1-Strict" if config.b1_mode == "strict" else "B1-Flexible"


class Allocator:
    """Unified shared-resource allocator (R1 and R2). Stateless and deterministic."""

    def allocate(self, decision_context, policy_proposals, allocation_config: AllocationConfig) -> AllocationResult:
        t0 = perf_counter()
        policy_id, _, aligned = canonical_inputs(decision_context, policy_proposals, allocation_config)
        t = decision_context.period
        budget = float(decision_context.resource_constraints.purchasing_budget)
        cap = float(decision_context.resource_constraints.warehouse_capacity)
        strict = is_strict_b1(policy_id, allocation_config)
        label = _policy_label(policy_id, allocation_config)

        cap_model = ProjectedCapacityModel(decision_context, aligned, allocation_config)
        req_map = {sku: prop.proposed_quantity for _, sku, _, prop in aligned}
        _, waves_before = cap_model.evaluate(req_map)

        if allocation_config.allocation_rule == "R1":
            alloc, meta, stats = allocate_proportional(
                decision_context, policy_id, aligned, allocation_config, cap_model
            )
            # Post-hoc read-only economic value diagnostic on the identical valuation model (never affects R1)
            est_val_total = 0.0
            for idx, sku, prod, prop in aligned:
                m_val = SkuValueModel.build(decision_context, idx, prod, prop, allocation_config)
                x_val = alloc[sku]
                net_v = m_val.value(x_val) - m_val.value(0) if x_val > 0 else 0.0
                meta[sku]["est_total_val"] = net_v
                est_val_total += net_v
            stats["estimated_total_economic_value"] = est_val_total
        else:
            alloc, meta, stats = allocate_marginal_value(
                decision_context, policy_id, aligned, allocation_config, cap_model
            )

        # Independent strict feasibility validation (including Phase 2 Product.quantity lot check)
        validate_allocation_vector(
            alloc,
            aligned,
            budget,
            policy_id,
            allocation_config,
            capacity_checker=cap_model.evaluate if allocation_config.enforce_projected_capacity else None,
        )

        _, waves_after = cap_model.evaluate(alloc)
        elapsed = perf_counter() - t0

        total_req_qty = fsum(prop.proposed_quantity for _, _, _, prop in aligned)
        total_alloc_qty = fsum(alloc[sku] for _, sku, _, _ in aligned)
        total_req_spend = fsum(prod.purchase_cost * prop.proposed_quantity for _, _, prod, prop in aligned)
        total_alloc_spend = fsum(prod.purchase_cost * alloc[sku] for _, sku, prod, _ in aligned)
        rem_budget = max(0.0, budget - total_alloc_spend)
        total_req_vol = fsum(prod.unit_volume * prop.proposed_quantity for _, _, prod, prop in aligned)
        total_alloc_vol = fsum(prod.unit_volume * alloc[sku] for _, sku, prod, _ in aligned)

        records = []
        pos_req = full_sat = part_sat = comp_rej = zero_req = 0
        b1_split = b1_excl = b1_over_budget = 0
        b1_retentions = []
        fixed_total = 0.0

        for _, sku, prod, prop in aligned:
            r = prop.proposed_quantity
            x = alloc[sku]
            rej = max(0.0, r - x)
            req_s = prod.purchase_cost * r
            alloc_s = prod.purchase_cost * x
            req_v = prod.unit_volume * r
            alloc_v = prod.unit_volume * x
            fixed_k = prod.fixed_order_cost if x > 0 else 0.0
            fixed_total += fixed_k
            over_total = bool(r > 0 and req_s > budget + EPS)

            if r <= 0:
                zero_req += 1
            else:
                pos_req += 1
                if x >= r - EPS:
                    full_sat += 1
                elif x <= EPS:
                    comp_rej += 1
                else:
                    part_sat += 1

            if policy_id == "B1":
                if r > 0:
                    ret = x / r
                    b1_retentions.append(ret)
                    if over_total:
                        b1_over_budget += 1
                    if 0 < x < r - EPS:
                        b1_split += 1
                        batch_preserved = False
                    elif x <= EPS:
                        b1_excl += 1
                        batch_preserved = True if strict else False
                    else:
                        batch_preserved = True
                else:
                    ret = None
                    batch_preserved = True
            else:
                ret = None
                batch_preserved = None

            m = meta[sku]
            records.append(
                AllocationRecord(
                    policy_id=policy_id,
                    allocation_rule=allocation_config.allocation_rule,
                    period=t,
                    sku_id=sku,
                    requested_quantity=r,
                    allocated_quantity=x,
                    rejected_quantity=rej,
                    requested_spending=req_s,
                    allocated_spending=alloc_s,
                    remaining_budget=rem_budget,
                    requested_volume=req_v,
                    allocated_volume=alloc_v,
                    priority_score=m["priority_score"],
                    allocation_reason=m["allocation_reason"],
                    binding_constraint=m["binding_constraint"],
                    moq_effect=m["moq_effect"],
                    pack_size_effect=m["pack_size_effect"],
                    fixed_batch_preserved=batch_preserved,
                    expected_arrival_period=t + prod.lead_time,
                    raw_order_quantity=prop.raw_order_quantity,
                    policy_label=label,
                    b1_mode=allocation_config.b1_mode if policy_id == "B1" else None,
                    proportional_target_quantity=m["prop_target_qty"],
                    proportional_target_spending=m["prop_target_spend"],
                    estimated_total_value=m["est_total_val"],
                    estimated_marginal_value=m["est_marg_val"],
                    fixed_order_cost_applied=fixed_k,
                    batch_retention_ratio=ret,
                    single_batch_exceeds_budget=over_total,
                )
            )

        # MOQ budget fragment: remaining budget that cannot afford ANY unfulfilled SKU's next legal lot
        unfilled_needs = []
        for _, sku, prod, prop in aligned:
            r = prop.proposed_quantity
            x = alloc[sku]
            if r > 0 and x < r - EPS:
                step = effective_step(prod, prop)
                need_q = r if strict else (min_legal_lot(prod, step) if x == 0 else (step or 0.0))
                unfilled_needs.append(prod.purchase_cost * need_q)
        moq_fragment = rem_budget if (unfilled_needs and min(unfilled_needs) > rem_budget + EPS) else 0.0

        peak_ov_before = max((w.projected_overflow_if_full_receipt for w in waves_before), default=0.0)
        peak_ov_after = max((w.projected_overflow_if_full_receipt for w in waves_after), default=0.0)
        new_def_after = fsum(w.new_deferred_volume for w in waves_after)
        exist_def_after = fsum(w.existing_deferred_volume for w in waves_after)

        summary = AllocationSummary(
            policy_id=policy_id,
            policy_label=label,
            allocation_rule=allocation_config.allocation_rule,
            allocation_mode=allocation_config.mode_label,
            fulfillment_mode=allocation_config.fulfillment_mode,
            period=t,
            sku_count=len(aligned),
            positive_request_skus=pos_req,
            fully_satisfied_skus=full_sat,
            partially_satisfied_skus=part_sat,
            completely_rejected_skus=comp_rej,
            zero_request_skus=zero_req,
            purchasing_budget=budget,
            requested_quantity=total_req_qty,
            allocated_quantity=total_alloc_qty,
            rejected_quantity=max(0.0, total_req_qty - total_alloc_qty),
            requested_spending=total_req_spend,
            allocated_spending=total_alloc_spend,
            remaining_budget=rem_budget,
            budget_utilization=(total_alloc_spend / budget) if budget > EPS else None,
            requested_volume=total_req_vol,
            allocated_volume=total_alloc_vol,
            warehouse_capacity=cap,
            scaling_ratio=stats["scaling_ratio"],
            continuous_target_spending=stats["continuous_target_spending"],
            integerization_loss_spending=stats["integerization_loss_spending"],
            moq_excluded_skus=stats["moq_excluded_skus"],
            moq_excluded_spending=stats["moq_excluded_spending"],
            residual_reallocated_spending=stats["residual_reallocated_spending"],
            moq_budget_fragment=moq_fragment,
            fixed_order_cost_total=fixed_total,
            estimated_total_economic_value=stats.get("estimated_total_economic_value"),
            b1_strict_mode=strict,
            b1_split_skus=b1_split,
            b1_excluded_skus=b1_excl,
            b1_over_total_budget_skus=b1_over_budget,
            b1_mean_batch_retention=(fsum(b1_retentions) / len(b1_retentions)) if b1_retentions else None,
            projected_peak_overflow_before=peak_ov_before,
            projected_peak_overflow_after=peak_ov_after,
            projected_new_deferred_volume_after=new_def_after,
            projected_existing_deferred_volume_after=exist_def_after,
            binding_constraint=stats["binding_constraint"],
            stopping_reason=stats["stopping_reason"],
            iterations=stats["iterations"],
            runtime_seconds=elapsed,
        )

        return AllocationResult(
            config=allocation_config,
            records=tuple(records),
            summary=summary,
            waves_before=waves_before,
            waves_after=waves_after,
        )


def allocate(decision_context, policy_proposals, allocation_config: AllocationConfig) -> AllocationResult:
    """Module-level convenience wrapper around Allocator().allocate(...)."""
    return Allocator().allocate(decision_context, policy_proposals, allocation_config)


class ExecutablePolicy:
    """End-to-end online wrapper: DecisionContext -> Phase 3A propose -> Phase 3B allocate -> order plan.

    Retains full decision-chain history per period without mutating DecisionContext or Phase 3A outputs.
    """

    def __init__(self, policy_config: PolicyConfig, allocation_config: AllocationConfig, allocator: Allocator | None = None):
        self.policy_config = policy_config
        self.allocation_config = allocation_config
        self.allocator = allocator or Allocator()
        self.history: list[tuple] = []  # (context, proposals, allocation_result)

    def __call__(self, decision_context) -> dict[str, int | float]:
        proposals = propose(decision_context, self.policy_config)
        result = self.allocator.allocate(decision_context, proposals, self.allocation_config)
        self.history.append((decision_context, proposals, result))
        return result.to_order_plan()


def make_executable_policy(policy_config: PolicyConfig, allocation_config: AllocationConfig) -> ExecutablePolicy:
    return ExecutablePolicy(policy_config, allocation_config)
