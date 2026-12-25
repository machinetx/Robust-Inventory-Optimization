"""Unified SKU-level and shared-resource feasibility rules and validation."""

from math import floor, fsum, isclose, ulp
from ..policies.rounding import ceil_units
from .contracts import EPS, AllocationConfig, require, valid_number


def effective_step(product, proposal=None) -> float | None:
    """Return legal lot increment step. Preserves Phase 3A continuous convention."""
    if proposal is not None and proposal.order_multiple is None and product.is_divisible:
        return None
    if not product.is_divisible:
        return int(product.order_multiple)
    return float(product.order_multiple)


def snap_floor_units(x: float) -> int:
    """Floor positive value while snapping tiny negative round-off below an integer."""
    n = round(x)
    if n >= 0 and 0 < n - x <= min(1e-9, max(1e-12, 8 * ulp(max(1.0, abs(x))))):
        return int(n)
    return floor(x)


def min_legal_lot(product, step: float | None) -> int | float:
    """Smallest strictly positive legal order quantity respecting MOQ and step."""
    moq = product.minimum_order_quantity
    if not product.is_divisible:
        m = int(moq)
        s = int(step)
        if m == 0:
            return s
        return ((m + s - 1) // s) * s
    if step is None:
        return float(moq)
    if moq <= 0:
        return float(step)
    return float(ceil_units(moq / step) * step)


def floor_to_legal(qty: float, product, step: float | None, upper: float) -> int | float:
    """Largest legal quantity <= min(qty, upper) that satisfies step/integrality (may be 0 or < MOQ)."""
    cap = min(max(0.0, float(qty)), float(upper))
    if cap <= 0:
        return 0 if not product.is_divisible else 0.0
    if not product.is_divisible:
        s = int(step)
        q = snap_floor_units(cap / s) * s
        return int(min(q, int(round(upper))))
    if step is None:
        return cap
    q = snap_floor_units(cap / step) * step
    return float(min(q, upper))


def ceil_to_legal(qty: float, product, step: float | None, upper: float) -> int | float | None:
    """Smallest legal positive quantity >= max(qty, MOQ) that is <= upper, or None if infeasible."""
    if upper <= 0:
        return None
    m_lot = min_legal_lot(product, step)
    if m_lot > upper + EPS:
        return None
    target = max(float(qty), float(m_lot))
    if target > upper + EPS:
        return None
    if not product.is_divisible:
        s = int(step)
        q = int(ceil_units(target / s) * s)
        return q if q <= int(round(upper)) else None
    if step is None:
        return min(target, float(upper))
    q = float(ceil_units(target / step) * step)
    return q if q <= upper + EPS else None


def max_affordable_legal(
    budget_remaining: float,
    product,
    step: float | None,
    upper: float,
    strict_batch: bool = False,
) -> int | float:
    """Largest legal order quantity (either 0 or >= min_legal_lot) <= upper affordable within budget."""
    if upper <= 0 or budget_remaining <= EPS:
        return 0 if not product.is_divisible else 0.0
    if strict_batch:
        cost = product.purchase_cost * upper
        if cost <= budget_remaining + EPS:
            return int(round(upper)) if not product.is_divisible else float(upper)
        return 0 if not product.is_divisible else 0.0
    max_units = budget_remaining / product.purchase_cost
    q = floor_to_legal(max_units, product, step, upper)
    m_lot = min_legal_lot(product, step)
    if q < m_lot - EPS:
        return 0 if not product.is_divisible else 0.0
    # Guard against floating-point overshoot of budget
    while q > 0 and product.purchase_cost * q > budget_remaining + EPS:
        if not product.is_divisible:
            q -= int(step)
        elif step is not None:
            q = max(0.0, q - step)
        else:
            q = budget_remaining / product.purchase_cost
            break
    if q < m_lot - EPS:
        return 0 if not product.is_divisible else 0.0
    return int(q) if not product.is_divisible else float(q)


def is_strict_b1(policy_id: str, config: AllocationConfig) -> bool:
    return policy_id == "B1" and config.b1_mode == "strict"


def next_legal_increment(
    current: int | float,
    upper: int | float,
    product,
    step: float | None,
    strict_batch: bool = False,
) -> int | float | None:
    """Return smallest legal positive increment from current without exceeding upper."""
    if current >= upper - EPS:
        return None
    if strict_batch:
        return (int(round(upper)) if not product.is_divisible else float(upper)) if current == 0 else None
    if current == 0:
        lot = min_legal_lot(product, step)
        if lot <= upper + EPS:
            return lot
        return None
    if not product.is_divisible:
        s = int(step)
        return s if current + s <= int(round(upper)) else None
    if step is None:
        return float(upper - current)
    return float(step) if current + step <= upper + EPS else None


def validate_allocation_vector(
    quantities: dict[str, int | float],
    aligned_inputs,
    budget: float,
    policy_id: str,
    config: AllocationConfig,
    capacity_checker=None,
) -> None:
    """Independent strict feasibility checker (mirrors Phase 2 Engine.submit_orders + Task 2 rules)."""
    require(set(quantities) == {sku for _, sku, _, _ in aligned_inputs}, "SKU set mismatch")
    strict = is_strict_b1(policy_id, config)
    spend_terms = []
    for _, sku, prod, prop in aligned_inputs:
        x = quantities[sku]
        r = prop.proposed_quantity
        require(valid_number(x) and x >= 0, f"{sku}: negative or nonfinite allocation {x}")
        require(x <= r + EPS, f"{sku}: allocated {x} exceeds requested {r}")
        if r == 0:
            require(x == 0, f"{sku}: allocated {x} for zero request")
        if strict and r > 0:
            require(
                x == 0 or isclose(x, r, rel_tol=0, abs_tol=0 if not prod.is_divisible else EPS),
                f"{sku}: B1-Strict split batch {x} of {r}",
            )
        # Validate against Phase 2 Product.quantity(x, lot=True) when compatible
        step = effective_step(prod, prop)
        if x > 0:
            require(x >= prod.minimum_order_quantity - EPS, f"{sku}: below MOQ")
            if not prod.is_divisible:
                require(int(x) == x, f"{sku}: non-integer allocation")
                require(int(x) % int(prod.order_multiple) == 0, f"{sku}: pack multiple violation")
                # Exact Phase 2 check
                prod.quantity(int(x), lot=True)
            elif step is not None:
                n = x / step
                require(round(n) > 0 and abs(n - round(n)) <= EPS, f"{sku}: continuous step violation")
                prod.quantity(x, lot=True)
        spend_terms.append(prod.purchase_cost * x)

    total_spend = fsum(spend_terms)
    require(total_spend <= budget + EPS, f"budget exceeded: {total_spend} > {budget}")

    if config.enforce_projected_capacity and capacity_checker is not None:
        ok, waves = capacity_checker(quantities)
        require(ok, f"projected receiving capacity exceeded in waves: {waves}")
