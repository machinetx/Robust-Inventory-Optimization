"""Proposal API for the four classical policies."""

from ..decision_context import DecisionContext
from . import normal_base_stock, eoq_sq, periodic_ss, empirical_quantile
from .base import PolicyConfig, PolicyProposal, inputs, proposal

__all__ = ["PolicyConfig", "PolicyProposal", "propose"]


def propose(
    context: DecisionContext, config: PolicyConfig
) -> tuple[PolicyProposal, ...]:
    rule = {
        "B0": normal_base_stock.compute,
        "B1": eoq_sq.compute,
        "B2": periodic_ss.compute,
        "B3": empirical_quantile.compute,
    }[config.policy_id]
    return tuple(
        proposal(context, config, p, w, ip, step, rule(config, p, w, ip, step))
        for p, w, ip, step in inputs(context, config)
    )
