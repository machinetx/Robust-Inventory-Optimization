"""Rolling-horizon MILP policy adapter for Phase 2 `src.evaluation.run_period`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.decision_context import DecisionContext
from .contracts import MILPProblemInput, MILPSolution, OptimizationConfig
from .deterministic_milp import solve_deterministic_milp
from .forecast_inputs import build_milp_input_from_context
from .robust_milp import solve_robust_milp
from .validation import verify_order_legality


@dataclass(frozen=True, slots=True)
class RollingStepRecord:
    """Audit record stored per rolling decision period."""

    period: int
    exogenous_sha256: str
    problem_input: MILPProblemInput
    solution: MILPSolution
    submitted_plan: dict[str, int | float]


class MILPRollingPolicy:
    """Executable rolling-horizon policy wrapper for B4 (Deterministic) and B5 (Robust) MILP.

    Strictly receives only `DecisionContext`, solves the H-period MILP, validates legality
    of the period-0 order vector against Phase 2 rules, logs diagnostics, and returns the
    period-0 order mapping for `Engine.submit_orders`.
    """

    def __init__(self, config: OptimizationConfig) -> None:
        self.config = config
        self.history: list[RollingStepRecord] = []

    def __call__(self, ctx: DecisionContext) -> dict[str, int | float]:
        prob = build_milp_input_from_context(ctx, self.config)
        if self.config.policy_id == "B4":
            sol = solve_deterministic_milp(prob, self.config.solver)
        else:
            sol = solve_robust_milp(prob, self.config.gamma, self.config.solver)

        plan = dict(sol.first_period_orders)
        ok, reasons = verify_order_legality(ctx, plan)
        if not ok:
            raise ValueError(
                f"{self.config.policy_id}(gamma={self.config.gamma}) produced illegal plan at "
                f"period {ctx.period}: {reasons}"
            )
        self.history.append(
            RollingStepRecord(
                period=ctx.period,
                exogenous_sha256=ctx.exogenous_hash(),
                problem_input=prob,
                solution=sol,
                submitted_plan=plan,
            )
        )
        return plan


def make_milp_policy(config: OptimizationConfig) -> MILPRollingPolicy:
    """Factory returning a fresh `MILPRollingPolicy` instance."""
    return MILPRollingPolicy(config)


def run_rolling_horizon(
    engine,
    periods,
    history,
    config: OptimizationConfig,
    reveal_fn: Callable[[int], dict],
) -> tuple[MILPRollingPolicy, list]:
    """Run B4/B5 rolling horizon directly through Phase 2 `src.evaluation.run_period`."""
    from src.evaluation import run_period

    policy = make_milp_policy(config)
    period_results = []
    for t in periods:
        res = run_period(engine, int(t), history, policy, reveal_fn)
        period_results.append(res)
    return policy, period_results
