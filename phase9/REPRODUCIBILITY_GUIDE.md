# Reproducibility Guide — Multi-SKU Inventory Optimization under Demand Uncertainty (Phase 0–Phase 9)

> **Purpose**: Complete step-by-step manual to verify environment setup, reproduce all experiments across Phases 0–9, audit frozen data/code integrity via cryptographic SHA-256 manifests, and run the complete guarded unit test suite.
> **Security & Licensing Note**: This repository contains **zero** solver license keys, credentials, or raw proprietary Walmart financials. Gurobi (`gurobipy 13.0.3`) runs via your local academic or commercial license configured outside the repository.

---

## 1. Environment & Dependency Requirements

### Verified Reference Environment
- **OS**: Windows 11 (x86-64, PowerShell 5.1) — compatible with Linux/macOS (substitute `python3 -B` for `D:\anaconda\python.exe -B`).
- **Python**: `3.13.9` (Anaconda environment: `D:\anaconda\python.exe`)
- **Core Packages**:
  - `numpy == 2.4.6`
  - `pandas == 2.3.3`
  - `scipy == 1.16.3`
  - `pyarrow == 21.0.0`
  - `matplotlib == 3.10.6`
  - `gurobipy == 13.0.3` (local licensed installation, silent `OutputFlag=0`)
  - `psutil` (for Phase 7 process-tree RSS profiling)
  - `pytest == 8.4.2`, `ruff == 0.12.0`

### Required Raw Input Files (M5 Competition Public Dataset)
Place the official Walmart M5 Forecasting competition CSVs in the repository root (not redistributed in Git due to size/license):
- `calendar.csv`
- `sales_train_evaluation.csv`
- `sell_prices.csv`

Verify their SHA-256 digests automatically via `phase1/phase2_input_manifest.json` (`source_sha256`).

---

## 2. Quick Read-Only Integrity & Full Regression Verification

Before regenerating any experiment, verify that all frozen artifacts from Phase 0 through Phase 9 are 100% intact (takes ~30 seconds):

```powershell
# Chain-verify Phase 2 through Phase 9 manifests & SHA-256 hashes (strictly read-only)
D:\anaconda\python.exe -B -m phase9.delivery --verify
```

To verify individual intermediate phase boundaries:
```powershell
D:\anaconda\python.exe -B -m phase2.delivery --verify
D:\anaconda\python.exe -B -m phase3a.delivery --verify
D:\anaconda\python.exe -B -m phase3b.delivery --verify
D:\anaconda\python.exe -B -m phase3c.delivery --verify
D:\anaconda\python.exe -B -m phase4.delivery --verify
D:\anaconda\python.exe -B -m phase5.delivery --verify
D:\anaconda\python.exe -B -m phase6.delivery --verify
D:\anaconda\python.exe -B -m phase7.delivery --verify
D:\anaconda\python.exe -B -m phase8.delivery --verify
D:\anaconda\python.exe -B -m phase9.delivery --verify
```

Run the **complete Phase 1–9 automated test suite** (`130 PASS / 0 FAIL / 1 BLOCKED`, where `tests.test_phase1.Foundation.test_legacy` remains permanently `BLOCKED` by frozen anti-leakage protocol):
```powershell
D:\anaconda\python.exe -B -m phase9.checks
```

Run static code linting across all newly engineered packages:
```powershell
D:\anaconda\python.exe -B -m ruff check src\final_evaluation phase9 tests\test_phase9.py
```

---

## 3. Phase-by-Phase Experiment Reproduction Commands

> **Warning**: Frozen directories `phase0/` through `phase8/` are SHA-256 locked by downstream manifests. Run `--verify` for read-only verification; only invoke `study.py` / `figures.py` if intentionally reproducing outputs from scratch in a clean copy.

| Phase | Scope & Research Question | Primary Reproduction Command | Expected Wall Time | Key Outputs |
|---|---|---|---:|---|
| **Phase 1** | Data contract, M5 weekly aggregation, CA_1 12-SKU freeze, E-level parameter registry | `D:\anaconda\python.exe -B -m src.prepare` then `D:\anaconda\python.exe -B -m src.build` | ~15 s | `phase1/selected_sales.parquet`, `phase1/benchmark_product_master.csv`, `phase1/phase2_input_manifest.json` |
| **Phase 2** | Discrete-event `Engine`, FIFO hard-capacity receiving, dual-path accounting audit | `D:\anaconda\python.exe -B -m phase2.delivery --verify` | ~3 s | `src/simulation/`, `phase2/engine_specification.md` |
| **Phase 3A** | Classical policies (`B0`, `B1`, `B2`, `B3`) & Period 200 resource conflict diagnostics | `D:\anaconda\python.exe -B -m phase3a.study` | ~10 s | `src/policies/`, `phase3a/proposal_summary.csv` |
| **Phase 3B** | Shared-resource allocators (`R1` Proportional, `R2` Marginal Value) & rolling validation | `D:\anaconda\python.exe -B -m phase3b.study` | ~20 s | `src/allocation/`, `phase3b/rolling_integration.csv` |
| **Phase 3C** | Exact Wagner–Whitin $O(T^2)$ DP oracle & exhaustive enumeration verification | `D:\anaconda\python.exe -B -m phase3c.study` | ~15 s | `src/dp/`, `phase3c/m5_simplified_oracle_benchmarks.csv` |
| **Phase 4** | Deterministic MILP (`B4`) & Bertsimas–Sim Robust MILP (`B5`) exact reformulation | `D:\anaconda\python.exe -B -m phase4.study` | ~2 min | `src/optimization/`, `phase4/rolling_integration.csv` |
| **Phase 5** | **RQ1**: 26-week Validation panorama (`B0–B6`), $(\Gamma,\kappa)$ grid, Conservatism Gap, JOV/VOR/EVPI | `D:\anaconda\python.exe -B -m phase5.study` then `phase5.figures` | ~15 min | `src/robust_analysis/`, `phase5/validation_26w_summary.csv`, `phase5/figures/` |
| **Phase 6** | **RQ2 (Part 1)**: Serial Lagrangian Relaxation, SKU decomposition, Polyak subgradient, primal recovery | `D:\anaconda\python.exe -B -m phase6.study` then `phase6.figures` | ~5 min | `src/decomposition/`, `phase6/duality_and_convergence.csv`, `phase6/figures/` |
| **Phase 7** | **RQ2 (Part 2)**: Persistent multiprocessing pool (`W=1,2,4`) & 12–1,000 SKU scalability benchmark | `D:\anaconda\python.exe -B -m phase7.study` then `phase7.figures` | ~35 min | `src/parallel_decomposition/`, `phase7/scaling_benchmark_b4.csv`, `phase7/scaling_benchmark_b5.csv` |
| **Phase 8** | **RQ3**: Resource pricing (shadow price vs. FD), MOQ/Lead-Time breakeven premiums, Cost–Service frontier | `D:\anaconda\python.exe -B -m phase8.study` then `phase8.figures` | ~45 min | `src/decision_analysis/`, `phase8/supplier_premium_breakeven.csv`, `phase8/cost_service_frontier.csv` |
| **Phase 9** | **Final Testing**: One-shot read-only 52-week Testing (`Periods 226–277`), managerial check & final docs | `D:\anaconda\python.exe -B -m phase9.study` then `phase9.figures` | ~10 min | `src/final_evaluation/`, `phase9/testing_52w_summary.csv`, `phase9/FINAL_RESEARCH_REPORT.md` |

---

## 4. Anti-Leakage & Determinism Controls

1. **Temporal Split Enforcement**:
   - **Training (`Periods 1–199`, `2011-01-29` to `2014-11-21`)**: SKU selection, reference weekly demand, cost/price/budget/capacity parameter freezing, warm-start opening inventory.
   - **Validation (`Periods 200–225`, `2014-11-22` to `2015-05-22`, 26 weeks)**: All model development, $(\Gamma, \kappa)$ grid selection, decomposition validation, and Phase 8 managerial pricing.
   - **Testing (`Periods 226–277`, `2015-05-23` to `2016-05-20`, 52 weeks)**: Permanently excluded from `phase1/selected_sales.parquet` and blocked in `src/history.py`; accessed strictly once in Phase 9 via `src/final_evaluation/unseal.py` in read-only memory without modifying any frozen parameters or hyperparameters.
   - **Excluded (`Period 278`, 2 residual days)**: Never ingested in any split.
2. **Causal Decision Boundary**: Every online policy (`B0–B5`, `Lagrangian_B5`) receives solely `DecisionContext` containing closed window `[t-24, t-1]`. Exogenous SHA-256 context hashes are verified identical across all online policies at every week.
3. **Offline Oracle Isolation**: `B6` (`B6_Oracle`) is strictly isolated via `OracleContext` and labeled `is_online_implementable = False` in all summary tables.
4. **Deterministic Seeds**: All Gurobi MILP solves fix `Seed=42`, `Threads=4` (or `Threads=1` per worker in parallel decomposition), and Phase 7 synthetic scaling uses deterministic NumPy PCG64 seeds.

---

## 5. Adapting to Custom Enterprise Data

To run the optimization engine on your own retail/ERP dataset instead of M5:
1. Inspect the enterprise CSV template schema in `configs/custom_example.json` and `phase1/custom_templates/`.
2. Load via `src.parameters.custom(root, cfg)` and build a `Scenario` via `Scenario.from_snapshot(...)`.
3. Invoke any online policy (`src.policies`, `src.allocation`, `src.optimization.make_milp_policy`, `src.decomposition.make_lagrangian_policy`, or `src.parallel_decomposition.solve_lagrangian_parallel`) inside `src.simulation.engine.Engine`.
