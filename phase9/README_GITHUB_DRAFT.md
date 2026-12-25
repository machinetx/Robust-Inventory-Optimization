# Multi-SKU Inventory Optimization under Demand Uncertainty

### Robust Optimization, Parallel Lagrangian Decomposition & Managerial Resource Pricing

[![Python 3.13](https://img.shields.io/badge/Python-3.13.9-blue.svg)](https://www.python.org/)
[![Gurobi 13.0](https://img.shields.io/badge/Solver-Gurobi%2013.0.3-red.svg)](https://www.gurobi.com/)
[![Tests](https://img.shields.io/badge/Tests-130%20PASS%20%7C%200%20FAIL-brightgreen.svg)](#verification--reproducibility)
[![Audit](https://img.shields.io/badge/Audit-Zero%20Violations%20%7C%20SHA--256%20Verified-teal.svg)](#verification--reproducibility)

> **Executive Summary**: An end-to-end, fully auditable Operations Research & Supply Chain Optimization framework investigating **Decision Quality (RQ1)**, **Large-Scale Parallel Decomposition from 12 to 1,000 SKUs (RQ2)**, and **Managerial Resource Pricing & Supplier Negotiation Valuation (RQ3)** under shared weekly purchasing budgets, hard FIFO warehouse capacity, fixed ordering costs, MOQs, and non-stationary retail demand. Evaluated on **Walmart M5 (`CA_1`, 12 SKUs)** with strict temporal anti-leakage (`199` training → `26` validation → **one-shot sealed `52`-week out-of-time testing**) and calibrated synthetic scalability benchmarks up to **1,000 SKUs**.

---

## 1. Transparent Data & Modeling Disclaimer

- **Observed Demand vs. Uncensored Demand**: Weekly demand and selling prices are aggregated from public Walmart M5 competition files (`sales_train_evaluation.csv`, `sell_prices.csv`, `calendar.csv`). M5 sales are censored observations, not uncensored latent demand.
- **Research Assumptions (E-Level Parameters) vs. Proprietary Walmart Financials**: Gross margin (`25%`), annual holding rate (`25%`), normalized fixed ordering cost ($K_i = 0.10 c_i \bar{d}_i$), backorder delay fee (`$0.25/unit-week`), weekly budget (`$3,470.12`, 110% reference coverage), and warehouse capacity (`7,788.5` slots, 3-week coverage) are **transparent experimental assumptions frozen at the end of Training (`Period 199`)**—not internal Walmart financial parameters. Enterprise CSV adapters (`configs/custom_example.json`) are provided for real-world deployment.
- **Strict Out-of-Time Discipline**: All policy design, $(\Gamma, \kappa)$ selection, decomposition tuning, and economic experiments were performed strictly on Validation (`Periods 200–225`). The 52-week Testing split (`Periods 226–277`, `2015-05-23` to `2016-05-20`) was unsealed **once, read-only** in Phase 9 with zero post-hoc tuning.

---

## 2. Four-Layer System Architecture

```text
├── configs/                        # Frozen benchmark, scenario & enterprise custom schemas
├── src/
│   ├── simulation/                 # Layer 1: Discrete-event Engine, FIFO hard-capacity receiving,
│   │                               #          dual-path accounting & 24-invariant independent Audit
│   ├── policies/ & allocation/     # Layer 2: Classical baselines (B0-B3) + R1/R2 resource allocators
│   ├── dp/                         #          Exact O(T^2) Wagner-Whitin DP verification oracle
│   ├── optimization/               # Layer 3: Deterministic MILP (B4) & Bertsimas-Sim Robust MILP (B5)
│   ├── robust_analysis/            #          Offline Oracle (B6), Conservatism Gap adversarial MILP
│   ├── decomposition/              #          Serial SKU-level Lagrangian Relaxation + Polyak + Recovery
│   ├── parallel_decomposition/     #          Persistent multiprocessing pool (spawn-safe) + 12-1,000 SKU scale
│   ├── decision_analysis/          # Layer 4: Shadow price vs FD, MOQ/Lead-Time breakeven, Cost-Service frontier
│   └── final_evaluation/           #          One-shot read-only 52-week Testing unseal & evaluation suite
├── phase0/ ... phase9/             # Versioned reports, CSV datasets, SVG/PNG figures & SHA-256 manifests
└── tests/                          # 130 automated tests (Phase 1-9) + strict anti-leakage guards
```

---

## 3. Core Empirical Results

### 3.1 RQ1 — 52-Week Out-of-Time Testing Leaderboard (`CA_1`, Periods `226–277`, Zero Tuning)

Testing demand averaged `1,805.7 units/wk` (`-3.9%` vs. Validation) with **`+32.4%` higher weekly volatility** (`std = 385.2` vs. `290.9`, range `1,121–2,766`). All 20 policies passed Phase 2 `Engine` auditing with **zero balance, budget, capacity, or accounting violations**.

| Fulfillment Mode | Policy | 52w Economic Profit | % of B6 Oracle | Micro Fill Rate | Fixed Order Cost | FIFO Deferral Rate | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Lost Sales** | `B6_Oracle` *(Offline Upper Bound)* | **$37,472.92** | `100.00%` | `100.00%` | `$2,294.68` | `0.00%` | Hindsight reference (`0.63%` gap) |
| Lost Sales | **`B5 (Γ=5.0, κ=1.0)`** *(High-$\Gamma$ test)* | **$35,709.59** | **`95.29%`** | **`98.46%`** | `$3,498.92` | `3.65%` | Outperforms under `+32%` volatility |
| Lost Sales | **`B5 (Γ=1.0, κ=1.0)`** *(Val $\kappa=1$ winner)* | **$35,530.81** | **`94.82%`** | **`98.21%`** | `$3,554.59` | `3.60%` | `52/52 OPTIMAL`, `13.1 s` total |
| Lost Sales | **`B5 (Γ=7.0, κ=0.5)`** *(Val grid winner)* | **$35,505.33** | **`94.75%`** | `97.70%` | `$3,398.44` | `2.81%` | `52/52 OPTIMAL` |
| Lost Sales | `B4` *(Deterministic MILP)* | `$35,479.94` | `94.68%` | `97.59%` | `$3,266.02` | `2.88%` | `+$1,338.81` JOV vs `B1-Flex+R1` |
| Lost Sales | `B2+R1` *(Best Classical on Test)* | `$35,430.18` | `94.55%` | `97.91%` | `$3,281.65` | **`35.98%`** | Severe warehouse congestion |
| Lost Sales | **`Lagrangian_B5 (Γ=1.0, κ=1.0)`** | **$35,401.40** | **`94.47%`** | **`98.24%`** | `$3,655.67` | **`2.51%`** | Within `-0.36%` of monolithic; `0/52` dual violations |
| Lost Sales | `B1-Flexible+R1` *(Val Best Classical)* | `$34,141.13` | `91.11%` | `95.68%` | `$3,655.42` | **`39.98%`** | Mid-year stockouts & dock overload |
| Lost Sales | `B0+R1` / `B3+R1` | `$25,660` / `$25,519` | `68.5%` / `68.1%` | `98.2%` | `$14,490–$14,597` | `0.00%` | Crushed by weekly fixed costs |
| **Backorder** | `B6_Oracle` *(Offline)* | **$37,479.80** | `100.00%` | `99.91%` | `$2,281.79` | `0.00%` | `0.94%` gap |
| Backorder | **`B5 (Γ=1.0, κ=1.0)`** | **$35,940.90** | **`95.89%`** | **`98.32%`** | `$3,302.82` | **`0.85%`** | **`+$661.65` VOR over B4**, `0` ending BO |
| Backorder | `B4` *(Deterministic MILP)* | `$35,279.26` | `94.13%` | `96.15%` | `$2,905.16` | `3.83%` | `292` ending backorders |
| Backorder | `B1-Flexible+R1` | `$33,597.55` | `89.64%` | `95.19%` | `$4,060.08` | `38.70%` | `+$1,681.71` JOV for B4 |

![52-Week Testing Panorama](figures/01_testing_52w_panorama.png)

### 3.2 RQ2 — Parallel Lagrangian Decomposition & 12–1,000 SKU Scalability

- **Bit-Exact Parallel Equivalence**: Persistent multiprocessing pool (`W=2, 4`, Windows `spawn`-safe, `1` silent `gurobipy.Env` per worker, `3H` scalar multiplier IPC) matches serial Phase 6 Lagrangian to **`0.00e+00`** max absolute error on every iteration.
- **Fair Same-Thread Benchmark (`Threads=4` Monolithic vs. `W=4 × Threads=1` Parallel LR, `60 s` TimeLimit)**:
  - **Deterministic `B4`**: Monolithic Gurobi dominates across `12–500` SKUs (`1.6–26.0 s`, `<1%` gap); parallel LR delivers ultra-tight dual bounds (`0.20%–0.28%` from monolithic LB at `N=250–500`) but heuristic primal recovery holds a `4.2%–6.9%` gap.
  - **Robust `B5 (Γ=1.0, κ=1.0)`**: Clear crossover! Parallel LR runs **`1.65×` faster** at `N=100` (`23.1 s` vs. `38.0 s`) and at **`N=500` overtakes Monolithic Gurobi on BOTH dual lower bound (`+$2,274.3` / `+2.85%` tighter) and total optimality gap (`13.45%` vs. `13.79%`)** under the identical 60-second budget.
  - **Strong Scaling & Overhead**: **`3.32×–3.34×`** speedup at `N=500, W=4` (`83%` parallel efficiency); IPC accounts for only **`1.1%–2.1%`** of wall time.

### 3.3 RQ3 — Resource Pricing, Supplier Negotiation Premiums & Cost–Service Frontier

- **Capacity vs. Budget Expansion (Confirmed Out-of-Time on 52-Week Testing)**:
  - Below `1.00x`, budget relief yields up to `+$2.02/($·wk)` over 26 weeks. Above `1.00x`, weekly budget saturates (`69%–75%` utilization), whereas **`+20%` warehouse capacity still adds `+$359.16` (B4) and `+$540.85` (B5) over 52 Testing weeks** (vs. `+$24` and `-$127` for `+20%` budget) by eliminating downward-shock FIFO deferrals.
  - Under tight constraints, B5 Lagrangian shadow prices approximate exact monolithic MILP finite differences within **`5.7%–9.1%`**.
- **Supplier Negotiation Valuation (26-Week Validation, Exact Bisection)**:
  - **Lead-Time Compression (`L=2w -> 1w`)**: `+$423–$608` profit gain; maximum acceptable unit price premium **`+0.70%–0.75%`** (rising to **`+1.08%–1.62%`** for combined agile terms `L=2w, MOQ=50% -> L=1w, MOQ=10%`).
  - **MOQ Reduction Alone (`50% -> 10%`)**: Fixed ordering cost $K_i$ dominates lot sizing; never pay more than **`0.10%–0.25%`** unit premium for MOQ cuts alone.
- **Cost–Service Effective Frontier**: Robust `B5` breaks `B4`'s `98.68%` deterministic fill-rate ceiling and saves `-$4,638` in fixed+holding friction vs. `B3+R1` at higher service. Marginal non-COGS cost jumps **`9.1×`** above the `99.5%` inflection point in Validation (`$140 -> $1,280 / +1 pp`), shifting to `~98.2%–98.7%` (`$614–$703 / +1 pp`) under Testing's higher demand volatility.

![Project Executive Synthesis](figures/04_project_rq123_overview.png)

---

## 4. Verification & Reproducibility

See [`REPRODUCIBILITY_GUIDE.md`](REPRODUCIBILITY_GUIDE.md) for full phase-by-phase instructions. Quick verification (read-only):

```powershell
# Verify all frozen manifests & SHA-256 hashes (Phase 2 through Phase 9)
D:\anaconda\python.exe -B -m phase9.delivery --verify

# Run complete guarded regression suite (Phase 1-9: 130 PASS / 0 FAIL / 1 BLOCKED)
D:\anaconda\python.exe -B -m phase9.checks
```

---

## 5. Honest Limitations & Future Directions

1. **Out-of-Time Shift in Optimal $\Gamma^*$**: While `B5 (G=1.0)` dominated in Validation, Testing's looser budget utilization (`68.6%`) combined with `+32.4%` volatility eliminated crowding-out at `G=5.0`, making `B5 (G=5.0)` the top Lost Sales performer (`+$179` over `G=1.0`). Adaptive $\Gamma_t$ tied to live budget utilization and rolling CV is a promising next step.
2. **Primal Recovery Gap at 500–1,000 SKUs**: Pure heuristic recovery leaves a `10%–15%` gap on large-scale B5 despite superior dual bounds; coupling Lagrangian duals with localized MIP polishing on fractional boundary SKUs could close the remaining gap.
3. **Uniform Margin Assumption & Censored Sales**: Extending the frozen CA_1 master to heterogeneous multi-category gross margins and censored-demand reconstruction (e.g., Kaplan–Meier / censored Tobit) is supported natively by the `configs/custom_example.json` interface.
