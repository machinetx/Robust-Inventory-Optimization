# Phase 7 — 可扩展性基准协议、合成校准口径与硬件环境规范

> **对应代码**：[`src/parallel_decomposition/`](../src/parallel_decomposition/__init__.py)（`parallel_pool.py`, `fast_recovery.py`, `scaling_generator.py`, `benchmark_runner.py`）与 [`phase7/study.py`](study.py)。  
> **证据边界声明**：本阶段规模扩展实验（12–1,000 SKU）严格标注为**基于 CA_1 训练期冻结经验母本生成的合成规模扩展基准（Synthetic Scalability Benchmark）**，严禁宣称为真实 Walmart 门店数据；全部开发与测试严禁触碰已封存的正式 Testing 数据（Period `226–277`）。

---

## 1. 硬件与软件运行环境说明

| 项目 | 实测规格 |
|---|---|
| 操作系统 | Windows 11 (`AMD64`, `Windows-11-10.0.26300-SP0`) |
| 处理器 | AMD64 Family 25 Model 97 Stepping 2 (`24` 逻辑 CPU 线程) |
| Python 解释器 | `D:\anaconda\python.exe -B`（Python `3.13.9`） |
| 核心依赖版本 | `gurobipy 13.0.3`（本地静默许可，`OutputFlag=0`，无密钥输出）、`numpy 2.4.6`、`pandas 2.3.3`、`psutil`、`matplotlib 3.10.6` |
| 并行启动模式 | Windows `multiprocessing.get_context("spawn")` 持久化子进程工作池 + 双工 `Pipe` 通信 |
| 内存监测协议 | 每个对标单元在独立新启动子进程中执行，后台 `psutil` 线程以 `15 ms` 频率采样 `master + recursive children` 聚合 RSS，消除跨单元分配器高水位残留污染 |

---

## 2. 合成多规模基准生成器校准口径（Task 3）

### 2.1 母本提取与零泄露约束
母本池由 `load_ca1_empirical_parent_pool()` 从已冻结的 CA_1 12 SKU Period `200` 决策态提取（仅使用 Training 冻结窗口 `176–199` 的经验参数，不触碰任何 Validation 未来或 Testing 期观测）。母本经验范围：
- 参考售价 $p \in [\$1.00,\ \$3.28]$，毛利率 $25\%$，年持有率 $25\%$；
- 固定订货费率 $K / (c \bar{d}) = 0.10$，MOQ 比例 $\text{MOQ}/\bar{d} \approx 0.25$；
- 周需求均值 $\bar{d} \in [87.7,\ 556.4]$，需求变异系数 $\text{CV} \in [0.113,\ 0.922]$；
- CA_1 基准资源紧度：周预算覆盖率 `110%` 参考周采购额，仓容覆盖 `3.0` 周参考体积，暖启动后现货约 `2.0` 周。

### 2.2 固定种子分层有界扰动抽样（`seed = 202607`）
针对规模梯度 $N \in \{12, 50, 100, 250, 500, 1000\}$（规划期 $H = 8$ 周，Lost Sales 主模式，提前期 $L_i = 1$），采用按 12 母本轮转分层 + `np.random.default_rng(202607 + 1009 * N)` 确定性有界扰动：

| 参数 | 扰动规则与取值边界 | 设计目的 |
|---|---|---|
| 售价 $p_i$ | $\text{parent} \times U(0.85, 1.20)$ | 保持价格异质性，杜绝对称性化简 |
| 毛利率 $m_i/p_i$ | $\text{clip}(\text{parent} \times U(0.82, 1.24),\ 0.18,\ 0.34)$ | 构造差异化缺货边际损失，防止同质松弛 |
| 年持有率 $r_{h,i}$ | $\text{parent} \times U(0.82, 1.20)$ | 对应周持有费 $h_i = r_{h,i} c_i / 52$ |
| 固定订货费 $K_i$ | $\max(2.0,\ \text{parent\_ratio} \times U(0.85, 1.30) \cdot c_i \bar{d}_i)$ | 保证 100% SKU 拥有非退化 0-1 订货决策 $y_{i,\tau}$ |
| 包装倍数 $m^{\text{pack}}_i$ | 70% 取 `1`，20% 取 `2`，10% 取 `4` | 保留真实整箱/包装组合约束 |
| 最小起订量 $\text{MOQ}_i$ | $\lceil \text{parent\_ratio} \times U(0.85, 1.30) \cdot \bar{d}_i \rceil$ 向上对齐包装倍数 | 保持 100% SKU 的非零 MOQ 门槛 |
| 单件体积 $v_i$ | $U(0.75, 1.30)$ | 区分采购额权重与仓容体积权重 |
| 8 周名义需求 $\bar{d}_{i,\tau}$ | $\bar{d}_i \cdot (1 + A_i \sin(\phi_i + 0.8\tau))$，$A_i \in [0.03, 0.10]$ | 打破各周完全对称，防止 Gurobi Presolve 折叠周期 |
| 变异系数 $\text{CV}_i$ | $\text{clip}(\text{parent\_CV} \times U(0.85, 1.18),\ 0.08,\ 1.05)$ | 保留低 CV 刚需品与高 CV 波动品混合结构 |
| 初始现货 $H_{i,-1}$ | $\text{round}(\bar{d}_i \cdot U(0.95, 1.75))$ | 既保证零订货初始仓容可行（占用约 `49%–52%`），又迫使首周即启动补货竞争 |

### 2.3 耦合约束真实紧致性核验
每周变动采购预算按总参考采购额的 **`95%`** 缩放（严格落在 `85%–110%` 校准区间内），共享仓容按 **`2.60`** 周参考体积缩放。经 `verify_instance_tightness()` 在 $\lambda = 0$ 无耦合松弛解上逐一验证：

| 规模 $N$ | 活跃 0-1 变量数 $N(H-1)$ | 周预算（USD） | 共享仓容（槽位） | 初始仓容占用 | $\lambda=0$ 最大预算超载倍率 | $\lambda=0$ 最大峰值仓容超载倍率 | 紧致核验 |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| `12` | `84` | `$2,971.88` | `6,573.0` | `48.7%` | `5.69×` | `2.23×` | PASS |
| `50` | `350` | `$12,923.25` | `29,432.5` | `50.5%` | `7.04×` | `2.69×` | PASS |
| `100` | `700` | `$26,031.21` | `60,450.2` | `49.9%` | `7.07×` | `2.69×` | PASS |
| `250` | `1,750` | `$64,709.15` | `147,742.5` | `51.9%` | `7.00×` | `2.69×` | PASS |
| `500` | `3,500` | `$132,627.10` | `300,579.3` | `52.1%` | `7.00×` | `2.69×` | PASS |
| `1,000` | `7,000` | `$257,144.82` | `595,331.2` | `51.5%` | `7.00×` | `2.69×` | PASS |

---

## 3. 公平同线程对标协议（Task 4）

### 3.1 主规模扩展对标（12–1,000 SKU × B4 / B5 × 3 求解器 = 36 单元）
- **同总线程预算（4 线程公平原则）**：
  1. **单体 Gurobi (`Monolithic_Gurobi`)**：`Threads = 4`，`MIPGap = 1% (0.01)`，`TimeLimit = 60.0 s`，`Seed = 42`；
  2. **串行拉格朗日 (`Lagrangian_Serial`)**：单进程单线程 `Threads = 1`，目标 `target_gap = 1%`，`max_iterations = 40`，`TimeLimit = 60.0 s`，子问题 `MIPGap = 1e-4`、`Seed = 42`；
  3. **并行拉格朗日 (`Lagrangian_Parallel`)**：`W = 4` 个持久化工作进程 × 每进程 `Threads = 1`（总硬件线程预算严格等于单体 `4` 线程），相同 `target_gap = 1%`、`max_iterations = 40`、`TimeLimit = 60.0 s`、子问题 `MIPGap = 1e-4`、`Seed = 42`。
- **自适应修复频率**：$N < 200$ 时 `recovery_interval = 4`（$N = 12$ 使用 Phase 6 原始修复器，$N \ge 50$ 使用零单体 MILP 兜底的 $O(N \log N + NH)$ 可扩展纯启发式修复器）；$N \ge 200$ 时 `recovery_interval = 8` 并在最优乘子处执行最终精修。

### 3.2 强扩展加速比协议（Strong Scaling）
在代表性规模 `N = 100` 与 `N = 500`（B4 与 B5）上，对 $W \in \{1, 2, 4\}$ 强制运行完全相同的 `20` 轮次梯度迭代（`TimeLimit = 240 s`，无超时截断），同时汇报：
- **端到端强扩展加速比**：$S_{\text{wall}}(W) = T_{\text{wall}}(1) / T_{\text{wall}}(W)$ 与效率 $E_{\text{wall}}(W) = S_{\text{wall}}(W) / W$；
- **稳态强扩展加速比（扣除一次性 Windows `spawn` 进程启动）**：$S_{\text{steady}}(W) = T_{\text{steady}}(1) / T_{\text{steady}}(W)$。

### 3.3 浮点确定性与零漂移并行工程注记
在 Task 2 精确等价性核验开发过程中，实验发现：若工作进程先在各分片内部分 `fsum(shard_bounds)` 再由主进程二次 `fsum`，会引入 **`1 ULP`（`1.14e-13`）** 的 IEEE-754 舍入差异；在非光滑次梯度更新与 `MIPGap = 1e-4` 分支定界剪枝下，该 1-bit 差异会在第 10–15 轮被蝴蝶效应放大至整数解跳变。改为各工作进程回传紧凑一维 `float64` 界向量（每 SKU 仅 8 字节）并由主进程按规范 SKU 索引顺序 `0..N-1` 执行单次 `fsum` 后，B4 与 B5 在 $W = 2, 4$ 下全部 60 轮实现 **`0.00e+00` 比特级完全等价**。
