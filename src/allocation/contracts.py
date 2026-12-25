"""Immutable contracts for Phase 3B shared resource allocation."""

from dataclasses import dataclass
from math import isfinite
from ..decision_context import DecisionContext
from ..policies.base import PolicyProposal
from ..simulation.state import LOST, BACK

EPS = 1e-9
VAL_EPS = 1e-12


def valid_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class AllocationConfig:
    allocation_rule: str  # "R1" or "R2"
    fulfillment_mode: str = LOST  # "lost_sales" or "backorder"
    enforce_projected_capacity: bool = False
    capacity_forecast_basis: str = "historical_mean"  # "historical_mean" or "zero"
    b1_mode: str = "flexible"  # "strict" or "flexible" (used when policy_id == "B1")
    evaluation_periods: int = 1  # post-arrival evaluation periods (default R=1)
    include_fixed_order_cost: bool = True
    capacity_buffer_ratio: float = 1.0  # fraction of warehouse_capacity used for projection (<=1)

    def __post_init__(self):
        require(self.allocation_rule in ("R1", "R2"), "allocation_rule must be R1 or R2")
        require(self.fulfillment_mode in (LOST, BACK), "fulfillment_mode must be lost_sales or backorder")
        require(type(self.enforce_projected_capacity) is bool, "enforce_projected_capacity must be bool")
        require(
            self.capacity_forecast_basis in ("historical_mean", "zero"),
            "capacity_forecast_basis must be historical_mean or zero",
        )
        require(self.b1_mode in ("strict", "flexible"), "b1_mode must be strict or flexible")
        require(
            type(self.evaluation_periods) is int and self.evaluation_periods >= 1,
            "evaluation_periods must be integer >= 1",
        )
        require(type(self.include_fixed_order_cost) is bool, "include_fixed_order_cost must be bool")
        require(
            valid_number(self.capacity_buffer_ratio) and 0 < self.capacity_buffer_ratio <= 1.0,
            "capacity_buffer_ratio must be in (0, 1]",
        )

    @property
    def mode_label(self) -> str:
        return "budget_and_projected_capacity" if self.enforce_projected_capacity else "budget_only"


@dataclass(frozen=True, slots=True)
class CapacityWaveProjection:
    period: int
    arrival_period: int
    capacity_limit: float
    projected_on_hand_before_receipts: float
    existing_due_volume: float
    existing_received_volume: float
    existing_deferred_volume: float
    new_order_volume: float
    new_received_volume: float
    new_deferred_volume: float
    projected_post_receipt_volume: float
    projected_free_after_existing: float
    projected_overflow_if_full_receipt: float
    is_capacity_feasible: bool


@dataclass(frozen=True, slots=True)
class AllocationRecord:
    policy_id: str
    allocation_rule: str
    period: int
    sku_id: str
    requested_quantity: float
    allocated_quantity: float
    rejected_quantity: float
    requested_spending: float
    allocated_spending: float
    remaining_budget: float
    requested_volume: float
    allocated_volume: float
    priority_score: float | None
    allocation_reason: str
    binding_constraint: str
    moq_effect: str
    pack_size_effect: str
    fixed_batch_preserved: bool | None
    expected_arrival_period: int
    # Additional audit & decision-chain traceability fields
    raw_order_quantity: float
    policy_label: str
    b1_mode: str | None
    proportional_target_quantity: float | None
    proportional_target_spending: float | None
    estimated_total_value: float | None
    estimated_marginal_value: float | None
    fixed_order_cost_applied: float
    batch_retention_ratio: float | None
    single_batch_exceeds_budget: bool


@dataclass(frozen=True, slots=True)
class AllocationSummary:
    policy_id: str
    policy_label: str
    allocation_rule: str
    allocation_mode: str
    fulfillment_mode: str
    period: int
    sku_count: int
    positive_request_skus: int
    fully_satisfied_skus: int
    partially_satisfied_skus: int
    completely_rejected_skus: int
    zero_request_skus: int
    purchasing_budget: float
    requested_quantity: float
    allocated_quantity: float
    rejected_quantity: float
    requested_spending: float
    allocated_spending: float
    remaining_budget: float
    budget_utilization: float | None
    requested_volume: float
    allocated_volume: float
    warehouse_capacity: float
    scaling_ratio: float | None
    continuous_target_spending: float | None
    integerization_loss_spending: float | None
    moq_excluded_skus: int
    moq_excluded_spending: float
    residual_reallocated_spending: float | None
    moq_budget_fragment: float
    fixed_order_cost_total: float
    estimated_total_economic_value: float | None
    b1_strict_mode: bool
    b1_split_skus: int
    b1_excluded_skus: int
    b1_over_total_budget_skus: int
    b1_mean_batch_retention: float | None
    projected_peak_overflow_before: float
    projected_peak_overflow_after: float
    projected_new_deferred_volume_after: float
    projected_existing_deferred_volume_after: float
    binding_constraint: str
    stopping_reason: str
    iterations: int
    runtime_seconds: float


@dataclass(frozen=True, slots=True)
class AllocationResult:
    config: AllocationConfig
    records: tuple[AllocationRecord, ...]
    summary: AllocationSummary
    waves_before: tuple[CapacityWaveProjection, ...]
    waves_after: tuple[CapacityWaveProjection, ...]

    def to_order_plan(self) -> dict[str, int | float]:
        """Return executable order mapping ready for Engine.submit_orders."""
        return {
            r.sku_id: r.allocated_quantity
            for r in self.records
            if r.allocated_quantity > 0
        }


def canonical_inputs(
    context: DecisionContext,
    proposals: tuple[PolicyProposal, ...] | list[PolicyProposal],
    config: AllocationConfig,
):
    """Validate inputs and return canonical SKU-sorted alignment (permutation-invariant)."""
    require(isinstance(context, DecisionContext), "DecisionContext required")
    require(isinstance(config, AllocationConfig), "AllocationConfig required")
    require(isinstance(proposals, (tuple, list)) and len(proposals) > 0, "non-empty proposals required")
    require(not context.allowed_future_information, "future information forbidden")
    t = context.period
    require(
        t == context.as_of_period == context.resource_constraints.period_id
        and context.history_window_end == t - 1,
        "context period/window mismatch",
    )
    policy_ids = {p.policy_id for p in proposals}
    require(len(policy_ids) == 1, "proposals must belong to a single policy")
    policy_id = next(iter(policy_ids))
    prop_by_sku = {}
    for prop in proposals:
        require(isinstance(prop, PolicyProposal), "expected PolicyProposal")
        require(prop.period == t, f"proposal period mismatch for {prop.sku_id}")
        require(prop.sku_id not in prop_by_sku, f"duplicate proposal for {prop.sku_id}")
        prop_by_sku[prop.sku_id] = prop

    ctx_index = {k: idx for idx, k in enumerate(context.sku_ids)}
    require(
        len(ctx_index) == len(context.sku_ids) and set(prop_by_sku) == set(ctx_index),
        "proposal SKUs must match DecisionContext SKUs exactly",
    )
    # Canonical sort by ascending sku_id guarantees permutation invariance!
    ordered_skus = tuple(sorted(ctx_index))
    aligned = []
    for sku in ordered_skus:
        idx = ctx_index[sku]
        prod = context.product_parameters[idx]
        prop = prop_by_sku[sku]
        require(prod.sku_id == sku, "context product alignment error")
        require(
            prop.lead_time == prod.lead_time
            and abs(prop.purchase_cost - prod.purchase_cost) <= EPS
            and abs(prop.minimum_order_quantity - prod.minimum_order_quantity) <= EPS,
            f"proposal/context parameter mismatch for {sku}",
        )
        require(
            valid_number(prop.proposed_quantity) and prop.proposed_quantity >= 0,
            f"invalid proposed_quantity for {sku}",
        )
        aligned.append((idx, sku, prod, prop))
    return policy_id, ordered_skus, tuple(aligned)
