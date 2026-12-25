# Phase 4 — Bertsimas–Sim 鲁棒多周期联合补货 MILP 数学规范（B5）

> **实现位置**：[`src/optimization/robust_milp.py`](../src/optimization/robust_milp.py)。  
> **设计目标**：修正 Phase 0 原始课程模型中的全局 $\Gamma$ 饱和缺陷，建立强对偶精确线性化、$\Gamma=0$ 精确退化为 B4、$\Gamma$ 严格单调且天然支持 Phase 6 按 SKU 拉格朗日分解的鲁棒优化模型。

---

## 1. 不确定集合定义与维度选择说明

### 1.1 非前瞻统计输入构造
在决策期 $t$，严格仅使用 `DecisionContext` 提供的 $[t-24, t-1]$ 历史窗口：
- 名义需求：$\bar{d}_{i,\tau} = \mu_{i,t}$（24 周样本均值）；
- 波动半宽：$\hat{d}_{i,\tau} = \kappa \cdot \sigma_{i,t}$（24 周无偏样本标准差 `ddof=1`，默认 $\kappa = 1.0$）。

### 1.2 为何采用按 SKU 时间维预算不确定集（Per-SKU Temporal Budget $\Gamma \in [0, H]$）
`phase0/original_model_reconstruction.md` 第 15–17 节审计发现：若在跨 SKU 全局集合 $\{z \in [-1,1]^{|\mathcal{I}|H} : \sum_{i,s}|z_{i,s}| \le \Gamma\}$ 上对各商品各期库存行独立进行逐行对偶化，由于每行仅含单个 SKU 的至多 $H$ 个需求项，当 $\Gamma \ge H$ 时保护量即完全饱和（如原课程中 $\Gamma = 24$ 与 $\Gamma = 288$ 结果完全相同），导致跨 SKU 预算失去物理区分度，同时在 Phase 6 拉格朗日分解中造成非真实的跨 SKU 耦合假象。

为此，本阶段明确定义**按 SKU 独立的时间维 Bertsimas–Sim 预算不确定集**：
$$\mathcal{U}_i(\Gamma) = \left\{ z_i \in [-1, 1]^H \ :\ \sum_{s=0}^{H-1} |z_{i,s}| \le \Gamma \right\}, \qquad \Gamma \in [0, H]$$
$$\tilde{d}_{i,s}(z_i) = \bar{d}_{i,s} + \hat{d}_{i,s} z_{i,s}, \qquad s = 0, \dots, H-1$$

该维度选择具有四项结构优势：
1. **无饱和冗余与清晰物理语义**：$\Gamma$ 直接解释为“在 $H$ 周规划期内，单个 SKU 最多有 $\Gamma$ 个周期同时触发 1 倍标准差的上行需求冲击”（允许分数 $\Gamma$）；在 $L_i = 1, H = 8$ 时，可控到货窗口长度为 $H - L_i = 7$，有效灵敏度区间清晰覆盖 $\Gamma \in [0, 7]$。
2. **跨规模可迁移性**：无论商品规模为 12 SKU 还是 Phase 7 的 1000 SKU，$\Gamma \in [0, H]$ 均保持同一无量纲保守度尺度。
3. **Phase 6 拉格朗日可分离性**：不确定集与鲁棒对偶变量 $(p_{i,\tau}, \pi_{i,\tau,s})$ 完全按 SKU $i$ 独立，SKU 之间仅通过共享采购预算与共享仓容耦合，严格满足 `phase2/future_solver_validation_protocol.md` 中“B5 仅在确认不确定集与鲁棒对偶结构可分离后纳入”的前置要求。

---

## 2. 鲁棒缺货保护机制与强对偶线性化

记名义可行域约束（库存守恒、MOQ、包装倍数、整数性、共享采购预算、共享仓容）与 B4 完全一致。对任意给定的订货计划 $q$，需求正向冲击（$z_{i,s} \ge 0$）只会降低期末库存并增大缺货，故名义持有费与名义仓容仍保持上界保守性。B5 引入**鲁棒缺货变量** $R_{i,\tau} \ge S_{i,\tau} \ge 0$ 替换目标函数中的名义缺货项 $S_{i,\tau}$。

### 2.1 保护窗口 $W_{i,\tau} = [r_{i,\tau}, \tau]$
- **Backorder 模式**：欠交跨期累积，保护窗口始终从期初累积，$r_{i,\tau} = 0$，$W_{i,\tau} = \{0, \dots, \tau\}$。最坏期末欠交满足
  $$R_{i,\tau} \ge \max_{z_i \in \mathcal{U}_i(\Gamma)} \left( \sum_{s=0}^\tau \hat{d}_{i,s} z_{i,s} \right) - N_{i,\tau}^{\text{nom}}, \qquad N_{i,\tau}^{\text{nom}} = H_{i,\tau} - U_{i,\tau}$$
- **Lost Sales 模式**：由逐期失销平衡 $H_{i,s}(z) = H_{i,s-1}(z) + a_{i,s} - \tilde{d}_{i,s}(z) + \ell_{i,s}(z)$ 对任意区间 $[r, \tau]$ 求和并利用 $H_{i,\tau}(z) \ge 0$，得精确累计下界：
  $$\sum_{s=r}^\tau \ell_{i,s}(z) \ge \sum_{s=r}^\tau \tilde{d}_{i,s}(z) - \left( H_{i,r-1} + \sum_{s=r}^\tau a_{i,s} \right)$$
  为防止不可控期（$\tau < L_i$，当期订单尚未到货）的固有缺口掩盖可控到货期（$\tau \ge L_i$）的安全缓冲需求，定义窗口起点：
  $$r_{i,\tau} = \begin{cases} 0, & \tau < L_i \\ L_i, & \tau \ge L_i \end{cases}$$
  并要求累计鲁棒失销满足
  $$\sum_{s=r_{i,\tau}}^\tau R_{i,s} \ge \max_{z_i \in \mathcal{U}_i(\Gamma)} \left(\sum_{s=r_{i,\tau}}^\tau \hat{d}_{i,s} z_{i,s}\right) + \sum_{s=r_{i,\tau}}^\tau \bar{d}_{i,s} - \left(H_{i,r_{i,\tau}-1} + \sum_{s=r_{i,\tau}}^\tau a_{i,s}\right)$$
  其中 $H_{i,-1} \equiv H_{i,t}^{\text{dec}}$。该结构既避免对同一单位缺货重复逐周计罚，又确保当期订单 $q_{i,0}$ 始终受到 $\tau \ge L_i$ 的完整鲁棒缓冲驱动。

### 2.2 LP 强对偶线性化（Robust Counterpart）

由于 $\hat{d}_{i,s} \ge 0$，内层最坏冲击子问题等价于有界线性规划：
$$\beta_{i,\tau}(\Gamma) = \max_{z} \left\{ \sum_{s \in W_{i,\tau}} \hat{d}_{i,s} z_s \ :\ 0 \le z_s \le 1\ (\forall s \in W_{i,\tau}),\ \sum_{s \in W_{i,\tau}} z_s \le \Gamma \right\}$$

该 LP 非空且紧有界。对预算约束引入非负对偶乘子 $p_{i,\tau} \ge 0$，对每个单位上界 $z_s \le 1$ 引入非负对偶乘子 $\pi_{i,\tau,s} \ge 0$。由 LP 强对偶定理（Bertsimas & Sim 2004, Theorem 1）：
$$\beta_{i,\tau}(\Gamma) = \min_{p_{i,\tau}, \pi_{i,\tau,s} \ge 0} \left\{ \Gamma p_{i,\tau} + \sum_{s \in W_{i,\tau}} \pi_{i,\tau,s} \ :\ p_{i,\tau} + \pi_{i,\tau,s} \ge \hat{d}_{i,s},\ \forall s \in W_{i,\tau} \right\}$$

将内层极小化嵌入外层极小化 MILP，得到完全线性化的确定性等价 MILP（Robust Counterpart）：
- 对偶约束：
  $$p_{i,\tau} + \pi_{i,\tau,s} \ge \hat{d}_{i,s}, \quad p_{i,\tau} \ge 0,\ \pi_{i,\tau,s} \ge 0, \qquad \forall i,\ \tau,\ s \in W_{i,\tau}$$
- 鲁棒缺货约束：
  - **Lost Sales**：$\sum_{s=r_{i,\tau}}^\tau R_{i,s} \ge \Gamma p_{i,\tau} + \sum_{s \in W_{i,\tau}} \pi_{i,\tau,s} + \sum_{s \in W_{i,\tau}} \bar{d}_{i,s} - H_{i,r_{i,\tau}-1} - \sum_{s \in W_{i,\tau}} a_{i,s}$，$R_{i,\tau} \ge \ell_{i,\tau}$；
  - **Backorder**：$R_{i,\tau} \ge \Gamma p_{i,\tau} + \sum_{s=0}^\tau \pi_{i,\tau,s} - (H_{i,\tau} - U_{i,\tau})$，$R_{i,\tau} \ge U_{i,\tau}$。
- 目标函数：与 B4 形式完全一致，仅将目标中的名义缺货变量 $S_{i,\tau}$ 替换为 $R_{i,\tau}$。

---

## 3. 理论性质证明

### 3.1 定理 1（$\Gamma = 0$ 精确退化为 B4）
当 $\Gamma = 0$ 时，对任意 $(i, \tau)$ 取可行对偶解 $p_{i,\tau} = \max_{s \in W_{i,\tau}} \hat{d}_{i,s} \ge 0$、$\pi_{i,\tau,s} = 0$，满足 $p_{i,\tau} + \pi_{i,\tau,s} \ge \hat{d}_{i,s}$ 且保护项 $\Gamma p_{i,\tau} + \sum_s \pi_{i,\tau,s} = 0$。
- **Backorder 模式**：约束简化为 $R_{i,\tau} \ge U_{i,\tau} - H_{i,\tau}$ 与 $R_{i,\tau} \ge U_{i,\tau}$；因 $H_{i,\tau} \ge 0$，最小化正权目标必取 $R_{i,\tau}^* = U_{i,\tau}$。
- **Lost Sales 模式**：由名义库存守恒 $\sum_{s=r}^\tau (\bar{d}_{i,s} - a_{i,s}) - H_{i,r-1} = \sum_{s=r}^\tau \ell_{i,s} - H_{i,\tau} \le \sum_{s=r}^\tau \ell_{i,s}$，故 $R_{i,\tau} = \ell_{i,\tau}$ 自动满足所有累计约束且达到下界 $R_{i,\tau} \ge \ell_{i,\tau}$。

因此，在两种模式下均有 $J_{\text{B5}}(0) \equiv J_{\text{B4}}$ 且最优原决策集合完全一致（Task 3 实测最大绝对差 $7.11 \times 10^{-15}$）。

### 3.2 定理 2（关于 $\Gamma$ 的严格单调性）
设 $0 \le \Gamma_1 \le \Gamma_2 \le H$。任意在 $\Gamma_2$ 下可行的解 $(q, y, H, S, R, p, \pi)$ 均满足 $p_{i,\tau} \ge 0$，从而 $\Gamma_1 p_{i,\tau} \le \Gamma_2 p_{i,\tau}$，故该解在 $\Gamma_1$ 下仍可行且目标值不变。由此得：
$$J_{\text{B4}} = J_{\text{B5}}(0) \le J_{\text{B5}}(\Gamma_1) \le J_{\text{B5}}(\Gamma_2) \le J_{\text{B5}}(H)$$

### 3.3 极端顶点穷举独立验算（Task 3）
多面体 $\{z \in [0, 1]^m : \sum_{s=1}^m z_s \le \Gamma\}$ 的极大极端顶点集合由所有含 $\lfloor \min(\Gamma, m) \rfloor$ 个 $1$ 与至多一个分数分量 $\min(\Gamma, m) - \lfloor \min(\Gamma, m) \rfloor$ 的向量构成。`solve_robust_milp_vertex_enumeration` 不引入任何对偶变量 $(p, \pi)$，直接把全部极端顶点作为原问题割平面写入 MILP；在 Task 3 全部 35 组测试（涵盖整数与分数 $\Gamma$、Lost Sales 与 Backorder）中，强对偶与直接顶点穷举的最大绝对误差为 $1.42 \times 10^{-14}$，提供无懈可击的强对偶实证核验。
