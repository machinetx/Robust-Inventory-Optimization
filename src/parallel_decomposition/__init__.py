"""Phase 7 Persistent Multi-Process Parallel Decomposition & Scalability Package.

Independent sibling package to `src.decomposition` (preserving all frozen Phase 0-6
files untouched) providing:
- Windows `spawn`-safe persistent multi-process Gurobi worker pool (`PersistentWorkerPool`)
- Parallel & timed-serial Lagrangian coordinators (`solve_lagrangian_parallel`)
- Scalable O(N log N + N H^2) pure-heuristic primal feasibility recovery
- Seed-controlled 12-1,000 SKU synthetic benchmark generator calibrated from CA_1 training data
- Fair isolated benchmarking harness, RSS profiler, and serial-vs-parallel equivalence verifier
"""

from .benchmark_runner import (
    BenchmarkCellSpec,
    RSSMemoryMonitor,
    measure_rss,
    run_benchmark_cell_isolated,
    verify_primal_constraints_exact,
    verify_serial_vs_parallel_equivalence,
)
from .fast_recovery import recover_feasible_solution_scalable
from .parallel_pool import (
    ParallelLagrangianConfig,
    ParallelLagrangianDiagnostics,
    ParallelLagrangianSolution,
    PersistentWorkerPool,
    solve_lagrangian_parallel,
)
from .scaling_generator import (
    SCALE_GRID,
    EmpiricalParentSKU,
    GeneratedScaleInstance,
    SyntheticScaleConfig,
    generate_scaled_instance,
    load_ca1_empirical_parent_pool,
    verify_instance_tightness,
)

__all__ = [
    "BenchmarkCellSpec",
    "EmpiricalParentSKU",
    "GeneratedScaleInstance",
    "ParallelLagrangianConfig",
    "ParallelLagrangianDiagnostics",
    "ParallelLagrangianSolution",
    "PersistentWorkerPool",
    "RSSMemoryMonitor",
    "SCALE_GRID",
    "SyntheticScaleConfig",
    "generate_scaled_instance",
    "load_ca1_empirical_parent_pool",
    "measure_rss",
    "recover_feasible_solution_scalable",
    "run_benchmark_cell_isolated",
    "solve_lagrangian_parallel",
    "verify_instance_tightness",
    "verify_primal_constraints_exact",
    "verify_serial_vs_parallel_equivalence",
]
