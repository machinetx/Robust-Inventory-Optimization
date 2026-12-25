"""Trusted coordinator. The policy receives neither engine nor demand provider."""

from .decision_context import build_context


def run_period(engine, period, history, propose, reveal):
    engine.begin_period(period)
    context = build_context(history, engine)
    plan = propose(context)
    engine.submit_orders(plan)
    demand = reveal(period)
    return engine.settle_period(demand)
