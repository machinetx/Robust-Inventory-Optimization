# Robust Inventory Optimization

This project studies weekly replenishment for 12 SKUs at one Walmart store over 24 weeks. It compares a deterministic mixed-integer linear program (MILP) with a budgeted robust formulation that protects against upward demand deviations. Gurobi solves both formulations. The study evaluates fixed order plans using historical sales and two constructed stress scenarios, then examines how the uncertainty budget and procurement limits affect cost, shortages, and resource utilization.

## Project structure

| Path | Role |
| --- | --- |
| `数据.py` | Builds the weekly M5 subset and model inputs |
| `models.py` | Validates inputs, solves the MILPs and fixed-binary LPs, and checks dual solutions |
| `experiments.py` | Runs the uncertainty-budget sweep, backtests, and sensitivity analyses |
| `plots.py` | Generates study figures from experiment outputs |
| `results/` | Archived experiment summaries, diagnostics, and figures |
| `requirements.txt` | Python dependencies |

## Data and assumptions

Get the files from [Kaggle's M5 Forecasting – Accuracy data page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) after accepting the [competition rules](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules). Place `sales_train_validation.csv`, `calendar.csv`, and `sell_prices.csv` beside `数据.py`. Those are the only three downloads needed by the preparation script.

The script selects 12 high-volume SKUs from store `CA_1`, aggregates actual daily unit sales by week, and joins M5 selling prices. The first 16 weeks of the 24-week sample calibrate nominal demand and upward deviations. Historical backtests score weeks 17–24, alongside two constructed stress scenarios. The SKU selection uses volume over the source sales history.

Historical sales and selling prices come from M5. Procurement, holding, fixed-order, and shortage costs are experimental assumptions. The script also constructs minimum order quantities, lead times, unit volumes, warehouse capacity, and procurement limits. Costs and trade-offs are measured under these assumptions.

Redistribution permission could not be confirmed for the competition data and derived files with detailed inputs. The repository omits the original CSVs, `m5_subset_weekly.csv`, `model_input_data.json`, and the detailed backtest, order-plan, and SKU-scoring CSVs. The scripts generate those files locally.

## Run locally

Use Python 3 and a valid Gurobi license that supports the model size. Installing `gurobipy` supplies the Python interface. Configure the license separately using [Gurobi's licensing resources](https://www.gurobi.com/solutions/licensing/).

Run these commands from the repository root in a fresh checkout after placing the three M5 inputs there. The preparation step writes `m5_subset_weekly.csv` and `model_input_data.json` in the current directory and replaces those files if they already exist. The output option writes the new experiment files to `results-reproduced/` so the archived figures and tables remain available for comparison.

```bash
python -m pip install -r requirements.txt
python 数据.py
python experiments.py --time-limit 15 --output-dir results-reproduced
```

Use `python experiments.py --help` for options. `experiments.py` invokes the plot functions automatically.

## Archived results

Start with `results/scenario_summary.csv` and `results/test_performance.png` for the three-scenario comparison. `model_results.csv` reports solver status, objective bounds, and gaps. `marginal_analysis.csv` and `gamma_tradeoff.png` show the cost and shortage trade-offs across uncertainty budgets. The `resource_utilization*`, `shadow_prices.csv`, `shortage_breakdown.csv`, and `budget_sensitivity*` files cover resource usage, conditional shadow prices, backlog, and procurement budget sensitivity. `summary.json` records the settings and headline metrics.

In the archived run, raising Γ from 0 to 1 lowered the historical-scenario shortage rate from 86.5% to 69.1% and raised the modeled test cost from 157,748.10 to 159,586.21. Three of the ten main MILPs reached the time limit. See the solver status and gap columns when comparing plans.

## 多周期库存补货与预算鲁棒优化

- `models.py` 负责输入校验、确定性与鲁棒 MILP、固定开关 LP 和对偶校验。
- `experiments.py` 负责全局 Γ 扫描、三种需求回测、边际分析和 SKU 排序。
- `plots.py` 从实验结果生成 PNG。

在本目录使用具备 Gurobi 许可证的 Python 环境运行 `python experiments.py`。依赖为 `gurobipy` 和 `matplotlib`。可用 `--help` 查看参数。CSV 以 UTF-8 BOM 保存，便于 Excel 打开。输出写入 `results/`。

## 数学结构

初始库存为各 SKU 第 1 周的 d_bar，初始欠交与在途订单为零。订货量连续，开关为二元。确定性模型使用给定库存平衡，缺货结转，MOQ 与上界 M_i=B^bud/c_i，期末仓容及仅含变动采购支出的采购预算。目标保留固定、采购、持有与欠交成本。

固定全部 q、y 后，名义净库存 N_it=I_it−B_it 由库存平衡决定。累计需求冲击的支持函数为 H_it(Γ)=max{Σ_{s≤t} d_hat_is z_is : 0≤z≤1, Σ_{j,s}z_js≤Γ}。该行其余系数为零。强对偶给出 H_it(Γ)=min{Γ a_it+Σ_{s≤t} b_its : a_it+b_its≥d_hat_is, a_it,b_its≥0}。重复偏差值可共用 b，并按出现次数计入目标表达式。

鲁棒 MILP 将每个 SKU 周末的最坏欠交 R_it=max(0,H_it−N_it) 写为 R_it≥Γ a_it+Σ b_its−N_it，保留名义库存平衡、仓容、采购预算和 MOQ，以 p_i R_it 作为欠交成本。由于持有与欠交成本为正，同时增加 I 和 B 会有代价。向上需求冲击让实际库存逐项不超过名义库存，所以名义仓容约束也覆盖全不确定集。Γ=0 恢复确定性模型。

目标使用名义持有成本加逐项最坏欠交罚金之和，是同一全局不确定集下的保守成本上界。各项最坏值可由不同 z 达到。模型没有把上界之和当作同一个 z 下总成本的精确最大值。订货计划在冲击实现前固定。

## 实验协议

按输入中逐 SKU、逐周的 d_bar 与 d_hat 优化全 24 周。输入生成脚本使用前 16 周估计这两个量。回测用真实历史需求推进库存、欠交和在途订单，然后只评价第 17–24 周。三种后段需求为真实数据、隔周零或双倍偏差的高波动场景，以及第 19–20 周统一增加两倍偏差的突增场景。压力场景以 d_bar 为起点，允许超出校准不确定集。真实和构造需求均不参与求解。

回测成本按测试期下单周计采购和固定成本，按结算周计持有和欠交成本。缺货总量是各周新增未即时满足需求之和，满足率为其补数。欠交单位周独立统计，用于解释重复欠交罚金。历史存在的欠交优先由到货补足。固定开关 LP 的影子价格只解释局部边际价值。

默认扫描 0 到 288 的多个预算点。每对相邻 Γ 比较目标成本、在测试起点前的备货投入以及三场景等权平均缺货改善。拐点规则取首个边际单位目标成本改善效率低于此前正效率峰值一半的区间，其中目标增量必须为正。管理排序用各周可能影响欠交的偏差、缺货成本与对应下单周采购和期末仓容影子价格构造信号，供逐 SKU 上调服务力度时参考。

SKU 评分为测试周之和，每周分数为 `d_hat * shortage_cost / (unit_cost + unit_cost * (-Pi_budget) + unit_vol * (-Pi_warehouse))`。预算价格取提前期回推的下单周，仓容价格取对应的结算周。管理摘要使用拐点区间左端的方案，未检测到拐点时使用最大扫描点。

| 输出 | 内容 |
| --- | --- |
| `scenario_summary.csv`、`backtest_detail.csv` | 测试成本、即时服务、期末库存、欠交和逐周明细 |
| `model_results.csv`、`order_plan.csv` | MILP 状态、最优界、相对间隙、LP 校验和逐周订货 |
| `marginal_analysis.csv` | 相邻 Γ 的目标成本、测试前下单成本和三个场景的缺货差 |
| `shadow_prices.csv`、`sku_priority.csv` | 各周 Pi、松弛量和各 Γ 的 SKU 排序 |
| `summary.json` | 拐点、管理建议和汇总指标 |
| `test_performance.png`、`gamma_tradeoff.png`、`resource_priority.png` | 实验对比图 |

默认每个 MILP 最多运行 30 秒，目标相对间隙为 0.1%。达到时间上限时使用求解器当前最好可行解，并按该方案的开关求解 LP。相邻目标增量若小到可能被求解间隙覆盖，会在边际表标记。可用 `python experiments.py --time-limit 180 --mip-gap 0.0001` 延长求解并缩小相对间隙。

每个固定开关 LP 都检查目标的原始与对偶一致性、约束可行性、资源对偶符号及互补松弛。累计偏差支持值另外用系数降序核算，仅用于验证对偶证书和最终欠交值。由于每个 SKU 周末最多涉及 24 个冲击，Γ≥24 后每行已饱和。扫描仍保留全局上限 Γ=288，用于验证这一特征。

## 诊断与预算敏感性

- `resource_utilization.csv` 按 Γ 和周报告采购与仓容利用率、松弛量和固定开关 LP 的 Pi。采购支出使用与预算约束相同的变动采购成本。名义仓容用于解释约束对偶，实际仓容按各需求场景重放，前 16 周各场景使用同一真实历史。周利用率允许显示实际需求下的超限。
- `resource_utilization_summary.csv` 汇总全周期峰值、平均利用率、触及上限周数和正边际节省周数。触及上限按松弛量绝对值不超过 10⁻⁵ 判断，正边际节省按 −Pi 大于 10⁻⁸ 判断。
- `shortage_breakdown.csv` 按 SKU、场景和测试前／中／后段拆解 Γ=0 与 Γ=1。三个区间分别为第 17–19、20–22 和 23–24 周。每个区间核对「期初欠交 + 新增缺货 − 清偿旧欠交 = 期末欠交」，每个区间也有合计行。全期行直接用测试起止状态计算。
- `budget_sensitivity.csv` 报告每周采购预算上限取 0.9×、1.0×、1.2×、1.5× 时的场景成本、缺货率、期末欠交、求解间隙、资源统计和相对 1.0× 的变化。`budget_sensitivity_weekly.csv` 保留各预算倍数下的逐周利用率及 Pi。1.0× 复用主扫描的方案，其余预算倍数重新求解，只调整采购预算参数。`--gammas` 自定义扫描时也保留 Γ=0 和 Γ=1。
- `summary.json` 包含资源诊断、各区间欠交合计和敏感性汇总。`resource_utilization.png`、`shortage_structure.png` 和 `budget_sensitivity.png` 分别展示利用率与对偶、欠交结构和预算敏感性。

## 随附结果

随附文件由 `python experiments.py --time-limit 15` 生成，共扫描 10 个 Γ。三个 MILP 达到时间上限，所有方案的最终相对间隙均低于 0.171%。固定开关 LP 的最大原始—对偶目标差约为 1.2×10⁻⁹。

- 真实需求下，Γ=1 将缺货率从 86.5% 降至 69.1%，测试成本由 157,748.10 增至 159,586.21。在扫描点中，真实需求缺货率最低为 Γ=4 的 65.4%，两种构造场景的缺货率均在 Γ=8 时最低。
- Γ 从 0.5 升至 1 时，每增加 1,000 单位模型目标成本，三个场景平均少缺约 15.7 件。从 1 升至 2 时，这个数降至 4.5 件，触发拐点规则。同期测试前下单支出减少 480，名义测试期开场库存约增加 252 件。
- Γ=1 的条件影子价格显示仓容边际节省均为零，预算边际节省最高在第 1–3 周，分别为 64.73、61.78 和 58.76。可优先评估这些周的小幅预算扩张。SKU 评分前五位依次为 FOODS_3_090、FOODS_3_120、FOODS_3_252、FOODS_3_714 和 FOODS_3_587。
