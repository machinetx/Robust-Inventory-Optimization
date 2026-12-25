# 项目接管与完整性核查报告（Step A）

**项目名称**：Multi-SKU Inventory Optimization under Demand Uncertainty  
**副标题**：Robust Optimization, Lagrangian Decomposition and Resource Allocation  
**中文名称**：需求不确定性下的多商品库存优化——鲁棒优化、拉格朗日分解与资源配置  
**接管日期**：2026-12-23  
**接管范围**：Step A（项目接管、上下文恢复、只读完整性与兼容性核查），未启动 Phase 3B 代码开发  
**当前基线版本**：Phase 1 `v1.0.0` · Phase 2 `v2.0.0` · Phase 3A `v3A.1.0`  
**原始 Git 基线**：`9be586e`（`Publish robust inventory optimization study`，未执行任何 Git 提交或推送）

---

## 1. 现有项目整体结构

项目根目录为 `D:\pycharm文件\ml_project\01\多周期库存补货与安全缓冲优化`。全部预期审计文件均与本地真实文件逐一对应，未发现文件名差异或文件缺失。

| 目录 / 文件 | 角色与内容 | 状态 |
|---|---|---|
| 根目录课程脚本与原始数据 | `数据.py`、`models.py`、`experiments.py`、`plots.py`、`README.md`、`requirements.txt`、`.gitignore`、`m5_subset_weekly.csv`、`model_input_data.json`、M5 五表（`calendar.csv`、`sales_train_validation.csv`、`sales_train_evaluation.csv`、`sell_prices.csv`、`sample_submission.csv`）及 `results/`（19 个归档结果文件） | 冻结只读（原 233 文件保护集组成部分） |
| `external_data/` | 第三方参考数据：M5 三表（与根目录同名文件 SHA-256 相同）、`FreshRetailNet-50K/`（`train.parquet`、`eval.parquet`）、`MABIM/`（195 个第三方文件，静态参考，未执行） | 冻结只读 |
| `phase0/` | 原课程项目审计与独立复现档案（107 个文件）：总报告、数学模型还原、22 项审计发现、233 行参数登记、泄露审计、架构建议、两套隔离复现结果（`baseline_results/`）及 `original_manifest.csv` | 冻结只读 |
| `phase1/` | 标准化开发数据、参数与实验协议冻结档案（48 个文件）：`development_sales.parquet`、`selected_sales.parquet`、`benchmark_product_master.csv`、`resource_constraints.csv`、`initial_inventory.csv`、`initial_pipeline.csv`、`time_split_manifest.csv`、`sku_selection.csv`、`decision_inputs.csv`、`scenario_catalog.csv`、`parameter_registry.csv`、`custom_templates/`、`phase2_input_manifest.json` 及 `artifact_manifest.csv` | 冻结只读 |
| `phase2/` | 统一库存执行引擎验证与交接档案（37 个文件）：引擎规范、状态转移、信息协议、核算协议、目标等价、KPI 字典、后续求解器验算协议、`integration_results/`（6 张流水与 KPI 表）、手算/随机/性能验算、`delivery.py`、`checks.py`、`phase3_input_manifest.json` 及 `artifact_manifest.csv` | 冻结只读 |
| `phase3a/` | 经典库存策略（B0–B3）数学验证与截面研究档案（54 个产物含 `src/policies/` 与 `tests/test_phase3a.py`，`phase3a/` 目录内含报告、协议、CSV、图表 `figures/`、`analytical.py`、`study.py`、`checks.py`、`delivery.py`、`phase3b_input_manifest.json` 及 `artifact_manifest.csv`） | 冻结只读 |
| `src/` | 升级后的工程主代码库：Phase 1 数据契约/适配/历史/参数/初始化/冻结（13 个模块 + `__init__.py`）、Phase 2 决策上下文/运行器/仿真引擎（`src/decision_context.py`、`src/evaluation.py`、`src/simulation/` 8 个模块）、Phase 3A 经典策略与诊断（`src/policies/` 9 个模块） | 受对应阶段清单哈希保护 |
| `configs/` | 4 个 JSON 配置文件：`benchmark.json`、`legacy.json`、`scenarios.json`、`custom_example.json` | 受 Phase 1 清单保护 |
| `tests/` | 自动化单元测试：`test_phase1.py`（20 项，其中 19 项可运行、1 项 BLOCKED）、`test_phase2.py`（17 项）、`test_phase3a.py`（14 项）及 Phase 1 专用运行器 `run.py` | 受各阶段清单保护 |
| `phase3b/` | 本次 Step A 新建目录，仅存放交接文档 `project_takeover.md` 与 `PROJECT_CONTEXT.md` | 新建（Step A） |

---

## 2. 原始课程代码与升级代码的边界

| 维度 | 原始课程代码（Legacy，IEOR 240） | 升级后研究代码（Benchmark，Phase 1–3A） |
|---|---|---|
| 代码位置 | 根目录 `数据.py`、`models.py`、`experiments.py`、`plots.py` 及 `results/` | `src/`、`configs/`、`tests/` 及 `phase1/`–`phase3a/` |
| 数据源与时间轴 | M5 `sales_train_validation.csv` 末 24 个周标签（末周仅 2 天残周）；16 周校准 + 8 周评分，无独立验证集 | M5 `sales_train_evaluation.csv` 277 个完整零售周（周六至周五，排除第 278 周 2 天残周）；199 训练 / 26 验证 / 52 封存测试 |
| 防泄露控制 | 全历史 1913 天选 SKU、全 24 周求均价、校准期同时下单、用测试场景反馈选 Γ 拐点 | 严格 Point-in-Time：t=199 截止冻结 SKU 与参数，决策 t 仅读 `[t-24, t-1]` 已结算历史，价格仅单品前向延用，Testing（226–277）物理封存 |
| SKU 池（CA_1, 12 SKU） | 含 `FOODS_3_120`、`FOODS_3_741`（与新池重合 10/12） | 训练期合格 1603/3049 取前 12：新增 `FOODS_3_635`、`FOODS_3_318`，移出 `FOODS_3_120`（有价率 73.87%<80%）与 `FOODS_3_741`（训练排名 14） |
| 数量域与履约 | 连续小数下单、无包装倍数、仅欠交模式、无失销 | 整件不可分（`item`，`is_divisible=False`），同时支持连续量（`scaled_sales_unit`）用于 Fresh 扩展与随机测试；主模式 `lost_sales`，辅模式 `backorder` |
| 经营参数口径 | 进价 `0.6p`、固定费 `40`、周持有 `0.03c`（年化 ~156%）、欠交 `1.8p`、预算覆盖 90%（结构性采购不足）、仓容 0.85 周（期初超容）、无期初在途 | 毛利率 25%（`c=0.75p`）、年持有率 25%（`h=0.25c/52`）、归一化固定费 `0.10 c d`、延期罚 `0.25`/件周、预算覆盖 110%（`$3,470.121875`/周）、仓容 3 周（`7,788.5` 标准位）、暖启动（1 周现货 + 1 周在途） |
| 隔离规则 | 仅在 `configs/legacy.json`（`purpose="regression_only"`）与 `phase1/legacy_regression_only.csv` 中用于参数回归；`phase2_input_manifest.json` 明确 `legacy_allowed=false` | `src.parameters.build_parameters` 拒绝 legacy 配置；`tests.test_phase1.Foundation.test_legacy` 因触及封存期周表在 Phase 2/3A 中强制保持 `BLOCKED` |

---

## 3. 已实现的数学模型及策略

### 3.1 原始课程静态鲁棒 MILP（已审计还原，未在 `src/` 中重构）
- 位于根目录 `models.py`，作为 Phase 0 历史基线与后续 Phase 4–5 重构的对照参考：
  - 确定性/鲁棒一次性 24 期静态订货 MILP（连续 $q_{it}$、二元 $y_{it}$、延迟到货 $L_i\in\{1,2\}$、MOQ 联动、共享周变动采购预算与名义期末仓容）。
  - Bertsimas–Sim 单向预算不确定集 $\mathcal U_\Gamma=\{z\in[0,1]^{|\mathcal I|T}:\sum_{j,s}z_{js}\le\Gamma\}$，通过强对偶对每个 $(i,t)$ 构造累计偏差支持函数 $H_{it}(\Gamma)$ 并在目标中用逐行最坏欠交 $R_{it}\ge H_{it}(\Gamma)-N_{it}$ 替换名义欠交 $B_{it}$（保守上界，无双计，无二阶段补救）。
  - 固定二元开关 LP 提供局部条件影子价格与互补松弛校验。

### 3.2 Phase 3A 已实现的四种经典库存策略（`src/policies/`）
全部策略严格执行 **Stage A（理论计算）→ Stage B（单 SKU 合法化）→ Stage C（共享资源诊断）**，尚未执行 Stage D（共享资源分配）。统一参数：检查周期 $R=1$ 周、保护期 $P_i=R+L_i$（基准 12 SKU 均为 $L_i=1, P_i=2$）、滚动窗口 $W=24$ 周（`ddof=1`）、默认目标分位数 $\alpha=0.95$（$z_{0.95}\approx 1.644853627$）、库存位置 $IP_i=OH_i+\sum remaining_{io}-BO_i$。

| 策略 | 模块 | 核心数学公式 | 关键特性与退化规则 |
|---|---|---|---|
| **B0** 正态目标库存 | `src/policies/normal_base_stock.py` | $m=P\mu,\ u=\sqrt P\sigma,\ SS=z_\alpha u,\ S=m+SS,\ q_A=(S-IP)^+$ | 触发条件 $IP<S$；支持诊断变体 `normal_on_totals=True`（在重叠累计样本上拟合正态以分解聚合效应与分布效应） |
| **B1** EOQ + 周期 $(s,Q)$ | `src/policies/eoq_sq.py` | $s=P\mu+z_\alpha\sqrt P\sigma,\ Q^*=\sqrt{2K\mu/h},\ q_A=Q^*\mathbf{1}[IP\le s]$ | 先将单批合法化 $G(Q^*)$ 再决策；主版本单批（不足以跨过 $s$ 时标记 `single_batch_not_above_threshold`）；可选解析对照 `multi_batch=True` 取最小跨阈值批数 $n(B)=\lfloor(s-IP)/B\rfloor+1$ |
| **B2** 周期 $(s,S)$ | `src/policies/periodic_ss.py` | $s=P\mu+\lambda z_\alpha\sqrt P\sigma,\ S=s+\gamma_Q Q^*,\ q_A=(S-IP)\mathbf{1}[IP\le s]$ | $\lambda,\gamma_Q\ge 0$ 默认均为 1；默认参数下与 B1 同触发阈值，理论请求差恒为 $s-IP$（即 B0 理论量）；定位为启发式参数化，不宣称一般随机最优性 |
| **B3** 经验分位数目标库存 | `src/policies/empirical_quantile.py` | 连续 $P$ 周滚动累计 $Y_j=\sum_{a=0}^{P-1}d_{j+a}\ (n=W-P+1=23)$，最近秩 $k=\lceil\alpha n\rceil$，$S=Y_{(k)}$，$q_A=(S-IP)^+$ | 严格保序不插值（`Decimal` 向上取整）；不定义独立正态安全库存/EOQ；$\alpha=0.95$ 时 $k=22$（仅 1 个严格上尾样本），$\alpha\in\{0.975,0.99\}$ 均取样本最大值 |

- **共同退化规则**（`src/policies/statistics.py`）：$\mu=0$ 时 EOQ 留空、工作批量为 0，仅负 $IP$ 补缺；$\mu>0$ 且 $K=0$ 或 $h=0$ 时 EOQ 留空并显式退化为单检查期均量 $R\mu$。
- **统一合法化函数 $G(q_A)$**（`src/policies/rounding.py`）：非正请求直接归零；整件商品先按带浮点容差 `ceil_units` 向上取整，再 `max(i, MOQ)`，再按包装倍数向上对齐 $a\lceil m/a\rceil$，并逐项归因 `integer_uplift`、`moq_uplift`、`pack_uplift` 及额外采购支出。

### 3.3 Period 200 冻结基准核实结果
基准条件：CA_1 12 SKU，第 200 期收货清欠后 $IP=OH=5,204$ 件（管道 0、欠交 0），仓容 $7,788.5$ 标准位（剩余 $2,584.5$ 位），周变动采购预算 **`$3,470.121875`**。由于训练冻结 $K_i=0.10c_i\mu_i$、$h_i=0.25c_i/52$，首截面所有 12 SKU 精确满足 $Q_i^*/\mu_i=\sqrt{41.6}\approx 6.449806$。

| 策略 | 触发 SKU | 理论总量（件） | SKU 级合法量（件） | 变动采购额（USD） | 预算占比 | 预算缺口（USD） | 预算冲突 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| B0 | 12 | 2,045.7021 | **2,051** | **$2,351.895** | **67.78%** (`67.7756%`) | 0.000 | 否 |
| B1 | 12 | 16,744.7719 | **16,750** | **$20,352.285** | **586.50%** (`586.5006%`) | 16,882.163125 | **是** |
| B2 | 12 | 18,790.4740 | **18,796** | **$22,698.975** | **654.13%** (`654.1262%`) | 19,228.853125 | **是** |
| B3 | 12 | 2,244.0000 | **2,244** | **$2,511.435** | **72.37%** (`72.3731%`) | 0.000 | 否 |

---

## 4. 数据接口

1. **核心数据契约（`src/contracts.py`）**：
   - 5 类强校验契约表：`HistoricalSales`、`ProductMaster`、`ResourceConstraints`、`InventoryState`、`PipelineOrders`，封装为不可变 `Snapshot`（`.checked()` 执行主键、单位一致性、非负/整件/包装倍数及派生库存位置校验），违规抛出 `ContractError(ValueError)`。
   - 严格区分观测销量（`observed_sales`）与真实潜在需求；M5 的 `availability_flag`/`stockout_flag` 强制为可空 `NA`，严禁静默填 `False`。
2. **数据源适配器**：
   - **M5（`src/m5.py`）**：按 `calendar.csv` 校验 277 个完整零售周并排除残周；开发表仅聚合 1–225 期，绝不聚合封存测试期；`select_skus` 仅用训练期 `<=199` 选品并支持总量排名、随机种子抽样、白名单与扩容（已验证 12/50/100 SKU）。
   - **FreshRetailNet-50K（`src/fresh.py`）**：基于 PyArrow 流式分批适配，保留原始 24 小时数组与协变量，单位为 `scaled_sales_unit`（`is_divisible=True`），无售价，不虚构成本。
3. **时点安全历史接口（`src/history.py`）**：
   - `History` 类强制拦截 `t <= selection_period` 或 `t > last_allowed`（225）的查询，且仅返回 `period_id < t` 的已结算记录；价格仅单品内部前向延用（最大年龄 4 周，区分 `observed`/`carried`/`stale`/`missing`）。
4. **冻结交接入口（`src/freeze.py`）**：
   - `load_frozen(".")` 校验 `phase1/phase2_input_manifest.json` 全部 `input_sha256`、验证期范围（200–225）、开场仓容及非测试期约束，返回 `(Snapshot, History)`。

---

## 5. 库存执行引擎

位于 `src/simulation/`，采用不可变冻结 dataclass 与严格有限状态机设计：

- **状态模型（`state.py`）**：`Scenario.from_snapshot(snapshot)` 按 SKU 字典序投影 `Product`、`Resource`、`State`、`Order`；`alternative_opening(case, capacity)` 支持低仓容情景显式派生初态（逆字典序最小削减期初超容现货，不改冻结主数据）。
- **状态机流转（`engine.py`）**：`ready` → `begin_period(t)` → `decision` → `submit_orders(plan)` → `committed` → `settle_period(demand)` → `ready` → `finalize()` → `final`（`reset()` 显式重开）。顺序错误抛 `RuntimeError`，输入违规抛 `ValueError`，审计失败抛 `AuditError`。
- **14 步单期事件时序（`receiving.py` + `engine.py`）**：
  1. 识别所有 `arrival_period <= t` 的在途（含历史延期）；
  2. 按 `(arrival_period, order_period, sku_id, order_id)` 升序 FIFO 在硬仓容约束下接收（允许拆包，余位不足整件时跳探后续可装入单，未收余量保留原承诺延期至下期且不重复扣款）；
  3. 收货后立即检查硬仓容，再用现货清偿同 SKU 旧欠交；
  4. 形成决策态并接受外部采购计划，原子校验 SKU、整件/连续、MOQ、包装倍数及共享变动采购预算（固定费单列、预算不结转，整组要么全通过要么全拒绝，**引擎绝不自动缩量或分配**）；
  5. 新单按 `t + L_i`（$L_i\ge 1$）入队后，由外部运行器揭示当期需求；
  6. 履约结算（`lost_sales` 或 `backorder` 互斥），记账并独立审计，通过后推进至 `t+1`。
- **经济核算与终端估值（`accounting.py`）**：
  - 双路径恒等校验：$\pi_t = R_t - P_t - K_t - HCost_t - D_t - X_t + (A_t - A_{t-1}) = \sum_i(p_i-c_i)(f_{it}+b_{it}) - K_t - HCost_t - D_t - X_t$。
  - 终端 `Terminal` 默认现货与在途按 100% 进价结转，欠交按 $c_i+d_i^{BO}$ 计提应急准备并冲回开场准备；`finalize()` 幂等缓存。
- **独立审计与 KPI（`audit.py`、`metrics.py`）**：
  - `audit.verify` 独立重算全部 24 项守恒/余额/优先级/资源/双路径账务误差（整件容差 `0`，连续量 `1e-9`，金额 `1e-8`）。
  - `metrics.summarize` 输出 19 项核心经营 KPI（含 micro/macro 即时满足率、缺货率、失销/末欠、周转/库存天数、资源利用率、延期收货率、期间与终端调整经济利润等）。
- **离线契约隔离（`offline_contracts.py`）**：仅定义 `OracleContext`（B6 完美信息）与 `SimplifiedLotSizing`（Phase 3C Wagner–Whitin 验算），在线模块严禁导入。

---

## 6. 策略调用链

当前冻结的在线决策与运行调用链如下（Phase 3B 将在 `propose` 与 `submit_orders` 之间插入独立的共享资源分配器层 Stage D）：

```text
1. 冻结加载层：
   src.freeze.load_frozen(".")
     -> (Snapshot, History)

2. 仿真场景与引擎初始化：
   src.simulation.state.Scenario.from_snapshot(snapshot) -> case
   src.simulation.engine.Engine(case, mode="lost_sales", terminal=Terminal()) -> engine

3. 单期协调循环（src.evaluation.run_period）：
   engine.begin_period(t)                      # FIFO 收货 + 硬仓容校验 + 清旧欠 -> phase="decision"
     -> src.decision_context.build_context(history, engine)
          # 构造不可变 DecisionContext（仅含 [t-24, t-1] 已结算历史、冻结合同、本期资源、决策状态）
     -> 策略层：src.policies.propose(ctx, PolicyConfig(...))
          # Stage A（B0/B1/B2/B3 理论量）-> Stage B（rounding.legalize 单 SKU 合法化）
          # 返回不可变 tuple[PolicyProposal, ...]
     -> 诊断层（可选只读）：src.policies.diagnostics.diagnose(ctx, proposals)
          # Stage C：预算缺口 + 分到货期收货压力情景诊断（不截单）
     -> [Phase 3B 待接入] 分配层（Stage D：R1 / R2）：
          # 将 SKU 级合法提案映射为满足共享预算/资源约束的可执行订单 plan，保留分配前后差异与理由
     -> engine.submit_orders(plan)             # 原子校验 MOQ/倍数/预算并锁定新单 -> phase="committed"
     -> demand = reveal(t)                     # 仅在提交成功后由受信运行器揭示外生需求
     -> engine.settle_period(demand)           # 履约 + accounting.account + audit.verify -> PeriodResult

4. 轨迹汇总：
   engine.finalize() -> 19 项 KPI + 终端调整经济利润
```

---

## 7. 参数配置系统

配置目录 `configs/` 与生成器 `src/parameters.py`、`src/initial.py`、`src/validation.py` 构成四轨隔离的参数体系：

| 配置文件 | 模式 | 用途与校验规则 |
|---|---|---|
| `configs/benchmark.json` | `benchmark` | 主实验冻结基准（CA_1、12 SKU、199/26/52 切分、24 周窗口、25% 毛利、25% 年持有率、$\kappa=0.10$、$\beta=1.10$、3 周仓容、warm 启动） |
| `configs/scenarios.json` | `scenario` | 8 类单因素敏感性（42 个配置行，含毛利率的 `coverage`/`absolute` 双预算语义）；不展开笛卡尔积；1/1.5/2 周低仓容在 Phase 1 标记开场不可行，在 Phase 2 通过 `alternative_opening` 显式处理 |
| `configs/custom_example.json` | `custom` | 企业四表直接覆盖模式（当前示例 `synthetic=true`、`SYNTH_DEMO`）；无静默默认值，缺关键字段直接报 `ContractError` |
| `configs/legacy.json` | `legacy` | `purpose="regression_only"`，仅复算课程历史参数，严禁进入主实验 |

- **证据分级体系**（`phase1/parameter_registry.csv`，560 行）：`A`（直接观测 12 行）、`B`（历史统计 36 行）、`E`（研究假设/配置/合成 488 行）、`U`（旧模型未实现 24 行）；无 `C`/`D` 级实证企业费率，`CUSTOM` 保留给真实企业数据。

---

## 8. 测试框架

项目采用 Python 标准库 `unittest` 分层测试，并辅以独立复算与完整性校验脚本：

| 套件 / 检查 | 位置 | 用例 / 项数 | 覆盖范围 |
|---|---|---:|---|
| Phase 1 单元测试 | `tests/test_phase1.py` | 20（19 PASS + 1 BLOCKED） | 数据契约、日历切分、训练期原始还原、选品与扩容、4 组未来扰动、时钟守卫、价格前向延用、统计量、经营公式、42 情景、企业自定义、暖/冷启动、Fresh 审计、完整性；`test_legacy` 永久 `BLOCKED` |
| Phase 2 单元测试 | `tests/test_phase2.py` | 17 PASS | 信息窗口与未来扰动、外生哈希一致性与内生状态解耦、Oracle/可变性隔离、揭示闸门、低仓容初态、FIFO 收货与清欠顺序、连续量拆收、手算 A–E（96 项）、提交原子性、状态机时序、企业示例、独立审计故障注入、KPI、旧非需求参数回归 |
| Phase 3A 单元测试 | `tests/test_phase3a.py` | 14 PASS | 10 组手算（63 项）、EOQ 退化、非法输入、分位数数学、取整边界、连续量兼容标记、B1 先合法化单批/多批、B2 参数化、分波次容量诊断、多交期无截断、合成单品 6 期闭环、40 项销量/价格扰动、冻结截面不可变性、同样本分解对照 |
| 独立数学与交付验证 | `phase2/delivery.py`、`phase3a/delivery.py`、`phase2/hand.py`、`phase2/experiments.py`、`phase3a/analytical.py` | 455 保护哈希 + 47/54 交付产物 + 1000 随机轨迹 + 9600 性质检查 | 独立算法复算导出表、文件 SHA-256 哈希链与目录集合一致性校验 |

> **关键运行警示**：`tests/run.py` 会覆写 `phase1/test_results.md`，`phase3a/checks.py` 会覆写 `phase3a/*_unittest.log`、`unit_results.csv` 与 `integrity.csv`。后续任何阶段的只读回归检查**不得直接执行上述写盘入口**，必须使用 `--verify` 或在新阶段目录/系统临时目录中执行带只读 CSV 守卫的测试运行器。

---

## 9. 已冻结的实验协议

1. **时间切分与封存**：训练 `1–199`（2011-01-29 至 2014-11-21），验证 `200–225`（2014-11-22 至 2015-05-22，26 周），**测试 `226–277`（2015-05-23 至 2016-05-20，52 周，严格封存禁止访问）**，残周 `278`（2 天，永久排除）。
2. **信息公平性**：所有在线策略（B0–B5）仅接收冻结 `DecisionContext`（历史窗口 `[t-24, t-1]`，`allowed_future_information=()`），禁止访问全历史 DataFrame、`History`、`Engine`、需求回调或 `OracleContext`。
3. **执行与核算口径**：主模式 `lost_sales`，辅模式 `backorder`；固定参考售价与冻结进价；预算仅约束下单周变动采购支出（不结转），固定费单列计入损益；硬仓容约束在收货后（清欠前）与期末双检，超容收货 FIFO 延期不报废、不重复扣款；终端默认全成本回收与欠交准备 $c_i+d_i^{BO}$。
4. **策略编号统一**：`B0` 正态目标库存、`B1` EOQ+(s,Q)、`B2` 周期 (s,S)、`B3` 经验分位数目标库存、`B4` 确定性 MILP、`B5` 鲁棒 MILP、`B6` 完美信息理论基准（仅离线）；`R1` 比例分配、`R2` 边际经济价值分配。
5. **诚实声明与严禁方向**：实际销量受缺货截尾，不得声称为真实潜在需求；经营成本属 E 级研究假设，不得声称为 Walmart 真实财务数据；严禁引入前端 Dashboard、新 ML/RL 预测、复杂 ERP 规则、独立大规模随机 DP 或自研通用 MILP 求解器。

---

## 10. 尚未完成的研究内容（严格按冻结路线顺序）

| 阶段 | 研究内容 | 关键前置与边界 |
|---|---|---|
| **Phase 3B（下一轮）** | 共享资源分配算法（R1 比例分配 / R2 边际经济价值分配）与可执行经典策略封装 | 保持策略生成与分配器解耦；明确预算/仓容风险口径、MOQ/包装合法性、B1 整批语义、平局与零可行解规则；仅在验证期（200–225）开发与校验 |
| **Phase 3C** | Wagner–Whitin 动态规划单 SKU 精确验算器 | 基于 `SimplifiedLotSizing` 契约，小例枚举交叉验证，为 Phase 4 MILP 退化验算提供基准（误差容限 $10^{-8}+10^{-10}\max$） |
| **Phase 4** | 确定性 MILP（B4）与鲁棒 MILP（B5）数学重构及离线 B6 | 退化到 Wagner–Whitin 环境验算；接入统一引擎与 `DecisionContext` 滚动执行；明确保守上界 vs 联合最坏目标 |
| **Phase 5** | 保守性差距与鲁棒保护价值研究（深化 RQ1） | 量化 B0–B5（+R1/R2）与 B6 的决策质量差异、联合优化价值及额外保守性 |
| **Phase 6** | 拉格朗日松弛、SKU 级分解、次梯度更新与原始可行解恢复（RQ2） | 零乘子交叉验证；检验无投机条件；确认 B5 对偶可分离性后纳入；与单体 Gurobi 公平对照 |
| **Phase 7** | 12–1000 SKU 大规模并行扩展（RQ2） | 持久化工作进程复用 Gurobi 模型、拆分建模/更新/求解/通信/恢复耗时，不预设必然优于单体 Gurobi |
| **Phase 8** | 资源定价与管理经济学商业实验（RQ3） | 量化预算/仓容边际价值、提前期经济价值、MOQ 降低价值、报价溢价上限与 Cost–Service 权衡 |
| **Phase 9** | 52 周时间外测试集（Period 226–277）最终验证与研究交付 | 仅在全部方法与超参数冻结后一次性启封 Testing 数据 |

---

## 11. 从 Codex 切换至 Gemini 后的兼容性检查结果

### 11.1 Python 运行环境与依赖核查
- **关键发现（解释器路径差异）**：在当前 Windows 非登录 PowerShell 中，直接执行 `python` 会解析到 **`D:\python\python.exe`（Python 3.14.4，缺少 `pandas`、`pyarrow`、`gurobipy` 等核心依赖）**。
- **正确项目解释器**：必须显式调用 **`D:\anaconda\python.exe`**（或先激活 Anaconda 环境），版本与历史完全一致：

| 组件 | 当前实测版本（`D:\anaconda\python.exe`） | 历史基线版本（Phase 0–3A） | 兼容性 |
|---|---|---|---|
| Python | `3.13.9`（Anaconda, Win64） | `3.13.9` | 完全一致 |
| NumPy | `2.4.6` | `2.4.6` | 完全一致 |
| pandas | `2.3.3` | `2.3.3` | 完全一致 |
| SciPy | `1.16.3` | `1.16.3` | 完全一致 |
| PyArrow | `21.0.0` | `21.0.0` | 完全一致 |
| Matplotlib | `3.10.6` | `3.10.6` | 完全一致 |
| gurobipy | `13.0.3`（仅检查版本元数据，未调用求解或输出许可密钥） | `13.0.3` | 完全一致 |
| pytest / ruff / PyYAML | `8.4.2` / `0.12.0` / `6.0.3` | 已存在（Phase 1/3A 使用 ruff 检查） | 正常可用 |

### 11.2 只读完整性与回归测试实测结果
全部核查均在只读模式下执行（使用 `-B` 禁止生成 `.pyc`，临时文件重定向至系统临时目录，未修改任何冻结目录与历史文件）：

| 核查项目 | 执行方式 | 结果 |
|---|---|---|
| Phase 2 交付完整性 | `D:\anaconda\python.exe -B -m phase2.delivery --verify` | **PASS**（47 个交付文件 + 47 个上游/运行输入全部通过） |
| Phase 3A 交付完整性 | `D:\anaconda\python.exe -B -m phase3a.delivery --verify` | **PASS**（54 个 Phase 3A 产物与交接输入全部通过） |
| 受保护历史文件哈希 | 逐项核验 `phase3a/integrity.csv` 及 `phase0/`(107)、`phase1/`(48)、`phase2/`(37) 目录文件集 | **455 / 455 PASS**（0 差异，目录集合 100% 一致） |
| Phase 1 允许回归测试 | 带只读 CSV 守卫运行 `tests.test_phase1` | **19 PASS, 0 FAIL, 1 BLOCKED**（`test_legacy` 保持 BLOCKED） |
| Phase 2 自动化测试 | 运行 `tests.test_phase2` | **17 PASS, 0 FAIL** |
| Phase 3A 单元测试 | 运行 `tests.test_phase3a` | **14 PASS, 0 FAIL** |
| Period 200 冻结数值核对 | 重读 `order_proposals_period200.csv` 与 `proposal_summary.csv` 并核验 `EOQ/mu` | **全部精确吻合**（B0/B1/B2/B3 件数、金额、预算占比、`$3,470.121875` 预算及 $\sqrt{41.6}\approx 6.4498$ 无任何偏差） |
| Git 工作区基线 | 只读 `git -c safe.directory=... --no-optional-locks status --short` | 原始跟踪文件零改动；未跟踪目录仅为既有的 `configs/`、`external_data/`、`phase0/`、`phase1/`、`phase2/`、`phase3a/`、`src/`、`tests/` |

### 11.3 跨工具协作注意事项（Windows / PowerShell / 编码）
1. **命令执行规范**：所有脚本与测试命令须显式使用 `D:\anaconda\python.exe -B ...`；Windows PowerShell 5.1 不支持 `&&`/`||` 链式符，需使用 `;` 并检查 `$LASTEXITCODE`。
2. **UTF-8 与中文路径**：项目根目录包含中文路径，已有 `src/io.py` 统一使用 UTF-8 / UTF-8-SIG 读写，运行正常；Phase 3B 新增模块应沿用 `src/io.py` 规范。
3. **只读保护**：严禁在主目录直接运行会写盘的旧验收脚本（如 `tests.run`、`phase3a.checks`、`phase2.delivery` 无 `--verify` 参数）；Phase 3B 的回归检查器应把日志与临时文件限定在 `phase3b/` 内。
4. **结论**：从 OpenAI Codex 切换至 Gemini 后，代码、数据、数学定义、依赖版本及哈希保护链 **100% 兼容且完好无损**，未发现任何实质性数学错误或输入损坏，具备直接进入 Step B（Phase 3B 设计与开发）的全部条件。
