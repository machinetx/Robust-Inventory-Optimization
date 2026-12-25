# PROJECT_CONTEXT — Multi-SKU Inventory Optimization under Demand Uncertainty

> **用途**：供不同 AI 开发工具（Codex / Gemini / Claude 等）无缝接力使用的精炼项目上下文基准。  
> **当前进度**：Phase 0 ✅ → Phase 1 ✅ → Phase 2 ✅ → Phase 3A ✅ → **Phase 3B 待启动（Step A 接管已完成）**  
> **根目录**：`D:\pycharm文件\ml_project\01\多周期库存补货与安全缓冲优化`

---

## 1. 项目定位与三大研究问题

- **全称**：*Multi-SKU Inventory Optimization under Demand Uncertainty: Robust Optimization, Lagrangian Decomposition and Resource Allocation*
- **起源与定位**：起源于 UC Berkeley IEOR 240 Walmart M5 课程项目，现扩展为独立、可复现、支持大规模扩展（12–1000 SKU）的供应链运筹优化研究项目。支持更换门店、SKU、成本、经营参数、仓容与供应商条件。
- **三大正式 RQ**：
  - **RQ1（Decision Quality）**：不确定需求与共享资源下，经典策略（B0–B3 + R1/R2）、确定性 MILP（B4）、鲁棒 MILP（B5）与离线完美信息（B6）的决策质量差异、联合优化价值与保守性差距。
  - **RQ2（Computational Efficiency）**：12–1000 SKU 大规模多周期优化中，拉格朗日松弛 + SKU 级分解 + 次梯度 + 原始可行解恢复 + 并行求解与单体 Gurobi 的全面公平对比（不预设自研分解必胜）。
  - **RQ3（Economic Value）**：预算与仓容边际价值、提前期经济价值、MOQ 降低价值、报价溢价上限与 Cost–Service 权衡。
- **严禁引入方向**：Streamlit/Web 前端、新 ML/RL 需求预测、复杂 ERP 规则、独立大规模随机 DP、自研通用 MILP 求解器。

---

## 2. 环境与不可违背的红线

- **唯一正确 Python 解释器**：`D:\anaconda\python.exe`（Python `3.13.9`，含 `numpy 2.4.6`、`pandas 2.3.3`、`scipy 1.16.3`、`pyarrow 21.0.0`、`matplotlib 3.10.6`、`gurobipy 13.0.3`、`pytest 8.4.2`、`ruff 0.12.0`）。
  - 注意：默认非登录 PowerShell 的 `python` 指向 `D:\python\python.exe`（3.14.4，缺 `pandas`/`pyarrow`/`gurobipy`），**务必显式调用 `D:\anaconda\python.exe -B`**。
- **只读快速核验命令**：
  ```powershell
  D:\anaconda\python.exe -B -m phase2.delivery --verify
  D:\anaconda\python.exe -B -m phase3a.delivery --verify
  ```
- **绝对禁止事项**：
  1. 修改或覆盖 `phase0/`、`phase1/`、`phase2/`、`phase3a/`、原始课程脚本、原始 `results/`、`external_data/`、`README.md`、`requirements.txt` 或历史哈希清单。
  2. 访问、聚合或泄露 **封存测试集 Testing（Period 226–277，2015-05-23 至 2016-05-20）**。
  3. 解除 `tests.test_phase1.Foundation.test_legacy` 的 `BLOCKED` 状态或修改旧测试断言。
  4. 直接运行会覆写旧目录文件的脚本（如 `tests.run`、`phase3a.checks`、无 `--verify` 的 `delivery.py`）。
  5. 升级/降级/重装依赖、输出 Gurobi 许可密钥、执行 `git commit` / `git push` 或上传原始数据。

---

## 3. 已冻结的数据、协议与参数基线

| 维度 | 冻结基线 |
|---|---|
| 数据源与时间切分 | M5 `sales_train_evaluation.csv`（277 完整周，周六–周五；第 278 周 2 天残周排除）；Train `1–199` / Val `200–225`（26 周） / **Test `226–277`（52 周，封存）** |
| 主基准池 | Store `CA_1`，训练期冻结 12 SKU：`FOODS_2_197`, `FOODS_3_080`, `FOODS_3_090`, `FOODS_3_252`, `FOODS_3_318`, `FOODS_3_541`, `FOODS_3_555`, `FOODS_3_586`, `FOODS_3_587`, `FOODS_3_635`, `FOODS_3_714`, `FOODS_3_808` |
| 关键基准参数（E 级假设） | 参考窗口 `176–199`；毛利率 `25%`（`c=0.75p`）；年持有率 `25%`（`h=0.25c/52`）；固定费 `K=0.10 c d`；延期费 `0.25`/件周；额外失销罚 `0`；`L=1`、`MOQ=ceil(0.25d)`、倍数 `1`、单位体积 `1`；周预算 **`$3,470.121875`**（110% 覆盖）；仓容 **`7,788.5`** 标准位（3 周） |
| 基准初态（t=200） | 暖启动收货前：现货 `2,602` + 第 200 期应到预付在途 `2,602` + 欠交 `0`；收货后决策态：现货 `5,204`、在途 `0`、欠交 `0`、剩余仓容 `2,584.5`；初态指纹 `52cb7172...` |
| 执行与核算协议 | 主模式 `lost_sales`，辅模式 `backorder`；收货 FIFO 按 `(arrival_period, order_period, sku_id, order_id)` 硬仓容接收，未收延期不重扣款；收货→硬仓容→清旧欠→决策→原子提交（仅变动采购计入预算，无自动截单）→揭示需求→履约→双路径账务独立审计；终端默认 100% 进价回收，欠交准备 `c + d_BO` |
| 证据边界 | M5 销量为受截尾观测值（非潜在需求）；成本与资源为 E 级研究假设（非 Walmart 真实财务数据） |

---

## 4. 现有代码架构与核心入口

```text
src/
├── contracts.py, io.py, m5.py, fresh.py, history.py, parameters.py, initial.py, validation.py, prepare.py, build.py
├── freeze.py                # load_frozen(".") -> (Snapshot, History)（强哈希校验）
├── decision_context.py      # DecisionContext & build_context(history, engine)（唯一在线信息入口，窗口 [t-24, t-1]）
├── evaluation.py            # run_period(engine, period, history, propose, reveal)
├── simulation/
│   ├── state.py             # Scenario.from_snapshot, Product, Resource, State, Order, alternative_opening
│   ├── receiving.py         # 唯一 FIFO 硬仓容收货与延期
│   ├── engine.py            # Engine 状态机（ready -> decision -> committed -> ready -> final）
│   ├── accounting.py        # 期间利润 & Terminal 终值调整
│   ├── audit.py             # 独立 24 项守恒/资源/双路径账务审计（整件 tol=0, 连续 1e-9, 金额 1e-8）
│   ├── metrics.py           # 19 项核心 KPI 汇总
│   └── offline_contracts.py # 隔离离线契约：OracleContext（B6）、SimplifiedLotSizing（Phase 3C）
└── policies/
    ├── __init__.py, base.py # PolicyConfig, PolicyProposal, propose(ctx, cfg)
    ├── statistics.py        # 周均值/ddof=1 标准差、保护期累计样本、最近秩逆 CDF、EOQ 与退化
    ├── rounding.py          # 统一单 SKU 合法化 legalize（整件 -> MOQ -> 包装倍数）
    ├── normal_base_stock.py # B0（含 normal_on_totals 诊断变体）
    ├── eoq_sq.py            # B1（主版本单批，含 multi_batch 对照）
    ├── periodic_ss.py       # B2（独立 safety/gap 倍率参数化）
    ├── empirical_quantile.py# B3（重叠保护期样本最近秩分位数，不插值）
    └── diagnostics.py       # Stage C：预算缺口与分到货期容量压力诊断（不截单）
```

---

## 5. 策略编号、Period 200 基准与验证现状

- **冻结角色**：`B0` 正态目标库存、`B1` EOQ+(s,Q)、`B2` 周期 (s,S)、`B3` 经验分位数目标库存、`B4` 确定性 MILP、`B5` 鲁棒 MILP、`B6` 离线完美信息；`R1` 比例分配、`R2` 边际经济价值分配。
- **Phase 3A Period 200 冻结基准**（$\alpha=0.95,\ P=2,\ \text{预算}=\$3,470.121875,\ \text{EOQ}/\mu=\sqrt{41.6}\approx 6.4498$）：
  - **B0**：`2,051` 件 / `$2,351.895`（`67.78%` 预算，无冲突）
  - **B1**：`16,750` 件 / `$20,352.285`（`586.50%` 预算，**超预算 `$16,882.163125`**）
  - **B2**：`18,796` 件 / `$22,698.975`（`654.13%` 预算，**超预算 `$19,228.853125`**）
  - **B3**：`2,244` 件 / `$2,511.435`（`72.37%` 预算，无冲突）
- **当前已验证完整性**：
  - 受保护历史文件：**455 / 455 SHA-256 PASS**；Phase 2（47 项）与 Phase 3A（54 项）交付校验 **PASS**。
  - 自动化单测：**50 PASS / 0 FAIL / 1 BLOCKED**（Phase 1: 19 PASS + `test_legacy` BLOCKED；Phase 2: 17 PASS；Phase 3A: 14 PASS）。

---

## 6. 冻结路线与下一阶段接口契约（Phase 3B）

- **路线图**：`Phase 3B（R1/R2 共享资源分配 + 可执行经典策略）` → `Phase 3C（Wagner–Whitin DP 验算）` → `Phase 4（B4/B5 MILP 重构 + B6）` → `Phase 5（保守性差距 RQ1）` → `Phase 6（拉格朗日分解 RQ2）` → `Phase 7（12–1000 SKU 并行扩展 RQ2）` → `Phase 8（资源定价与管理经济学 RQ3）` → `Phase 9（52 周 Testing 最终评估与交付）`。
- **Phase 3B 交接清单**：`phase3a/phase3b_input_manifest.json`（含全部上游及 `src/policies/` 哈希）。
- **Phase 3B 核心设计约束**：
  1. 策略生成（`src/policies.propose`）与资源分配器（R1/R2）严格解耦，不修改 `src/simulation/engine.py` 无自动修复语义。
  2. 所有输出必须满足 `Engine.submit_orders` 的原子合法性（整件/MOQ/包装倍数/共享变动采购预算）。
  3. 明确区分并记录：原始理论量、SKU 级合法提案、分配后可执行量、削减/放弃原因、B1 整批语义处理及未来到货仓容风险（避免用当期剩余仓容机械截断未来订单）。
  4. 全部开发与回测严格限定在 Validation 期（Period `200–225`），严禁触碰 Testing（`226–277`）。
