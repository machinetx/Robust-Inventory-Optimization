# 经典库存策略定义与接口

版本 3A.1.0。配置来自 [protocol.json](protocol.json)，运行时入口为 [src/policies](../src/policies/)。接受 Phase 2 冻结的 DecisionContext 和不可变 PolicyConfig，按输入 SKU 顺序返回不可变的 PolicyProposal 元组，每种商品一行。策略代码不读取文件，不持有引擎、需求提供器或分配器。

```python
from src.freeze import load_frozen
from src.simulation.state import Scenario
from src.simulation.engine import Engine
from src.decision_context import build_context
from src.policies import PolicyConfig, propose
from src.policies.diagnostics import diagnose

snapshot, history = load_frozen(".")
case = Scenario.from_snapshot(snapshot)
engine = Engine(case)
engine.begin_period(case.initial.period)
ctx = build_context(history, engine)
rows = propose(ctx, PolicyConfig("B0", alpha=0.95))
summary, arrivals = diagnose(ctx, rows)
```

上述调用结束时引擎仍在 decision 阶段，没有下单或揭示本期需求。

## 1. 单位、历史与保护期

检查周期 $R=1$ 周，商品交期 $L_i\ge1$ 周，保护期 $P_i=R+L_i$。本周收货和清偿旧欠后、提交订单前，$IP_i=OH_i+\sum_o remaining_{io}-BO_i$。已延期的在途数量仍计入库存位置。对同一 SKU 在 $[t-24,t-1]$ 的观测销量 $d_j$ 计算

$$\mu=\frac1W\sum_{j=1}^Wd_j,\quad \sigma=\sqrt{\frac{\sum_{j=1}^W(d_j-\mu)^2}{W-1}},\quad W=24.$$

变异系数为 $\sigma/\mu$，零均值时留空。校验时间戳、周单位、窗口长度、库存位置、商品键和冻结统计一致性。只接受过去的成交记录，销量可能受到历史缺货截尾。程序在检查时点计算一次，R 若更改，调用方还需按新检查日历提供上下文。本阶段无非周度实盘执行。

目标分位数候选为 0.80、0.85、0.90、0.95、0.975、0.99。正式建议统一用 0.95。其余只作顺序统计量与分布对照。$z_\alpha$ 使用 Python NormalDist.inv_cdf，配置范围 $0.5\le\alpha<1$。本阶段的分位数、成本和初态均未按表现选择。

|概念|解释|
|---|---|
|目标分位数 $\alpha$|用于设定目标或阈值的分布概率输入|
|理论周期服务水平|给定补货机制和分布下，一个补货周期不缺货的概率。仅在相应假设成立时能用保护期覆盖概率刻画|
|实际即时满足率|本期新需求即时交付量之和除以新需求量之和，排除旧欠清偿|
|实际无缺货周期比例|按事先定义的周期统计未发生缺货的周期比例，需明确检查周或补货周期及零需求处理|

订单受包装、共享资源、收货延期和需求截尾等因素影响。$\alpha=0.95$ 无法保证实际 Fill Rate 达到 95%。本阶段没有用实际履约结果估算以上后两项。

## 2. Stage A 理论建议

### B0 正态近似目标库存

独立同分布周需求下，保护期均值与标准差分别为 $m=P\mu$、$u=\sqrt P\,\sigma$。正态近似给出

$$SS=z_\alpha u,\qquad S=m+SS,\qquad q_A=(S-IP)^+.$$

严格低于 S 才需要补货。开启 normal_on_totals 的对照版本以 B3 完全相同的重叠累计样本均值和样本标准差替代 $m,u$，仍使用正态分位数。至少需要两个累计样本。此版本只用于诊断。

### B1 周期检查固定批量

令 K 为每个商品每笔正订单的固定费，h 为每件每周持有费，$\mu$ 的单位为件/周。

$$Q^*=\sqrt{2K\mu/h},\qquad s=P\mu+z_\alpha\sqrt P\,\sigma.$$
$$q_A=Q^*1[IP\le s],\qquad q_B=G(Q^*)1[IP\le s].$$

默认每次检查最多一批。批量在同一估计窗口和成本下固定，下一决策周 $\mu$ 更新后允许变动。若触发且 $IP+G(Q^*)\le s$，登记 single_batch_not_above_threshold。single_batch_shortfall 记录距阈值的正缺口，恰好相等时缺口为零但仍有标志。

可选 multi_batch 仅作解析对照。若 $IP>s$ 则批次数为零，否则对正批量 B 取

$$n(B)=\lfloor(s-IP)/B\rfloor+1.$$

此为跨越 s 所需最小完整批次数，恰好落在 s 仍须多一批。先将单批合法化，再求合法批数。理论行用 $n(Q^*)Q^*$，合法行用 $n(G(Q^*))G(Q^*)$。两种批数可不同，batch_count_effect 单列批数变化引起的理论数量差。只生成一个商品级汇总请求，未模拟多张真实采购单。周期检查和资源约束下未主张连续 EOQ 的全局最优性。

### B2 周期检查双阈值

$$s=P\mu+\lambda z_\alpha\sqrt P\,\sigma,\qquad S=s+\gamma_Q Q^*,$$
$$q_A=(S-IP)1[IP\le s].$$

safety_stock_multiplier 对应 $\lambda$，order_gap_multiplier 对应 $\gamma_Q$，均为非负的 B2 参数，默认均为 1。$\gamma_Q$ 只调节阈值间距。$S\ge s$，IP 恰好等于 s 时仍触发。间距为零且恰好触发时可以产生零订单。$S=s+Q^*$ 是启发式参数化，未作一般随机库存最优性假设。

**B1、B2 共同退化规则。** 零周均量时 EOQ 留空，工作批量或间距为 0，只有负库存位置提出补缺请求，保留 $IP\le s$ 的触发记录。均量正而 K 或 h 为零时，EOQ 留空，明确标记对应原因，采用一个检查期均量 $R\mu$ 作为工作批量或参考间距。负值、非有限经营参数、非法交期和不一致量纲拒绝输入。均不产生无限订单。

### B3 经验分位数目标库存

保留每周先后次序，按步长一周构造

$$Y_j=\sum_{a=0}^{P-1}d_{j+a},\quad j=1,\ldots,n,\quad n=W-P+1.$$
$$k=\lceil\alpha n\rceil,\qquad S=Y_{(k)},\qquad q_A=(S-IP)^+.$$

秩从 1 开始，采用十进制概率与样本量相乘再上取整。只排序已构造的 Y，不对原始周序列打乱，不使用 Phase 2 单周插值分位数。$P>W$ 拒绝估计，$P=W$ 只得到一个样本，标准差留空并发出诊断。B3 不定义独立正态安全库存或 EOQ，相应字段为空。

tail_observation_count 为严格大于目标的实测个数，observations_above_rank 为 $n-k$，并列时可能不同。另记录唯一样本数、是否达到最大值、相邻窗口重叠以及产生同一库存目标的其他候选概率。

## 3. Stage B 商品级合法化

同一 G 函数作用于四种策略。整数商品取正订单

$$i=\lceil q_A\rceil,\quad m=\max(i,MOQ),\quad G(q_A)=a\lceil m/a\rceil.$$

非正请求直接为零，不被 MOQ 变成正订单。整件向上取整时，距正整数上界的正向浮点噪声在 $\min(10^{-9},\max(10^{-12},8\,ulp(x)))$ 内按该整数处理，真实微小正数不能当零。包装步骤对整数使用整数除法。

连续商品保留连续量，整数列为空。非 1 的显式商品步长按该粒度处理。冻结 Product 对连续商品也要求正步长，默认 1 是否确为采购限制存在歧义，因此连续量默认不把 1 当作粒度，只有显式 continuous_unit_pack=True 才按 1 对齐。无粒度且不符合原引擎单位步长的建议标记 phase2_unit_step_incompatible，不能直接提交给冻结引擎。本期真实数据均为不可分整件，无此冲突。

整数、MOQ、包装增量依次归因。额外采购支出为 $(q_B-q_A)c$，仅变动采购。overshoot_above_target 为 $(IP+q_B-S)^+$，order_induced_overshoot 再扣除原有超额。B1 没有 S，超额字段留空。多批次对照需同时看批数变化和每批取整。

## 4. Stage C 共享资源诊断

预算只计本期变动采购款，$F=\sum_i c_iq_{Bi}$，资金缺口 $(F-B_t)^+$。固定费用后续计入实际经济成本。零预算比例留空，正采购仍报告缺口。当前决策现货占用和剩余仓容仅供说明。当前现货超过容量及预算请求超过限额均单独标志，容差与 Phase 2 一致。没有把当前空位作为采购硬上限。

逐到期汇总现有未收量与新请求，已过期余量按下一检查期重试。只知道当前容量，未来暂按 $C_t$ 不变。用两条可复算的压力路径检查全量接收。第一条按 SKU 每周消耗当前窗口均量，按失销口径把售后余额下限设为零，在每次假定到货后计算总占用。第二条假设区间无消耗。另报仅当次到货量相对空仓的超额。计算不模拟新增欠货、FIFO 或部分收货，不将未执行的未来违规填为已发生。future_actual_violation 留空。同一时期多个到期行中的预算为同一决策总额，不可重复求和。

Stage D 资源分配尚未实现。没有自动截单、资金分配、容量预留、真实订单提交或经营绩效排名。
