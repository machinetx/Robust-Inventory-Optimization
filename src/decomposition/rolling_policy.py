"""Rolling-horizon policy adapter for Lagrangian Decomposition (Phase 2 Engine compatible)."""

from __future__ import annotations

from dataclasses import dataclass

from src.decision_context import DecisionContext
from src.optimization.contracts import MILPProblemInput, OptimizationConfig
from src.optimization.forecast_inputs import build_milp_input_from_context
from src.optimization.validation import verify_order_legality
from .contracts import LagrangianConfig, LagrangianSolution
from .lagrangian import solve_lagrangian_decomposition


@dataclass(frozen=True, slots=True)
class LagrangianRollingStep:
    """Per-period audit record for rolling-horizon Lagrangian execution."""

    period: int
    exogenous_sha256: str
    problem_input: MILPProblemInput
    solution: LagrangianSolution
    submitted_plan: dict[str, int | float]


class LagrangianRollingPolicy:
    """Executable rolling-horizon policy matching Phase 4 `MILPRollingPolicy` contract.

    Receives ONLY `DecisionContext` ([t-24, t-1] closed history), constructs the identical
    `MILPProblemInput` via `build_milp_input_from_context`, solves via SKU-level Lagrangian
    Decomposition, validates period-0 order legality, and returns orders to `Engine.submit_orders`.
    """

    def __init__(
        self,
        opt_config: OptimizationConfig,
        lag_config: LagrangianConfig = LagrangianConfig(),
    ) -> None:
        self.opt_config = opt_config
        self.lag_config = lag_config
        self.history: list[LagrangianRollingStep] = []

    def __call__(self, ctx: DecisionContext) -> dict[str, int | float]:
        prob = build_milp_input_from_context(ctx, self.opt_config)
        sol = solve_lagrangian_decomposition(
            prob,
            gamma=self.opt_config.gamma,
            cfg=self.lag_config,
        )
        plan = dict(sol.first_period_orders)
        ok, reasons = verify_order_legality(ctx, plan)
        if not ok:
            raise ValueError(
                f"Lagrangian {self.opt_config.policy_id}(G={self.opt_config.gamma}) produced "
                f"illegal plan at period {ctx.period}: {reasons}"
            )
        self.history.append(
            LagrangianRollingStep(
                period=ctx.period,
                exogenous_sha256=ctx.exogenous_hash(),
                problem_input=prob,
                solution=sol,
                submitted_plan=plan,
            )
        )
        return plan


def make_lagrangian_policy(
    opt_config: OptimizationConfig,
    lag_config: LagrangianConfig = LagrangianConfig(),
) -> LagrangianRollingPolicy:
    """Factory returning a fresh `LagrangianRollingPolicy` instance."""
    return LagrangianRollingPolicy(opt_config, lag_config)
