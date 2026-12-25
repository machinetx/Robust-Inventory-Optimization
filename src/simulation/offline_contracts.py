"""Schema only. Never imported by the online policy or execution modules."""

from dataclasses import dataclass
from .state import scalar, check


@dataclass(frozen=True, slots=True)
class OracleContext:
    scenario_hash: str
    objective_hash: str
    initial_state_hash: str
    terminal_rule_hash: str
    sku_ids: tuple[str, ...]
    periods: tuple[int, ...]
    realized_demand_by_period: tuple[tuple, ...]
    revealed_prices_by_period: tuple[tuple, ...]


@dataclass(frozen=True, slots=True)
class SimplifiedLotSizing:
    """One SKU, zero lead time, zero boundary stocks, no shortage or resources."""

    demand: tuple[float, ...]
    purchase_cost: float
    fixed_order_cost: float
    holding_cost: float
    include_purchase: bool = True

    def __post_init__(self):
        check(type(self.demand) is tuple and self.demand, "empty demand")
        for x in self.demand:
            scalar(x, "demand")
        for k in ("purchase_cost", "fixed_order_cost", "holding_cost"):
            scalar(getattr(self, k), k)
        check(type(self.include_purchase) is bool, "invalid cost convention")
