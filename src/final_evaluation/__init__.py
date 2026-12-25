"""Phase 9 Final Out-of-Time 52-Week Testing Evaluation Package (Periods 226-277).

STRICT ONE-SHOT READ-ONLY UNSEALING CONTRACT:
- Never modifies any frozen Phase 0-8 artifacts, frozen `src/` modules, or `configs/`.
- Unseals Testing periods (226-277, 2015-05-23 to 2016-05-20) strictly in read-only memory.
- Evaluates only pre-registered Validation-locked policies without any post-hoc tuning.
"""

from .runner import (
    CLASSICAL_COMBOS_P9,
    TESTING_HORIZON,
    build_testing_value_decomposition,
    run_b6_testing_oracle,
    run_classical_testing_rollout,
    run_lagrangian_testing_rollout,
    run_milp_testing_rollout,
    run_testing_managerial_verification,
)
from .unseal import (
    TESTING_PERIODS,
    TestingHistory,
    UnsealedTestingBundle,
    build_testing_oracle_context,
    load_unsealed_testing_bundle,
)

__all__ = [
    "CLASSICAL_COMBOS_P9",
    "TESTING_HORIZON",
    "TESTING_PERIODS",
    "TestingHistory",
    "UnsealedTestingBundle",
    "build_testing_oracle_context",
    "build_testing_value_decomposition",
    "load_unsealed_testing_bundle",
    "run_b6_testing_oracle",
    "run_classical_testing_rollout",
    "run_lagrangian_testing_rollout",
    "run_milp_testing_rollout",
    "run_testing_managerial_verification",
]
