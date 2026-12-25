# 核心经营指标字典

[metrics.py](../src/simulation/metrics.py) 使用已结算的 $T$ 期、$N$ 个商品，$S$ 表示跨商品跨期求和，$S_i$ 表示单商品跨期求和。$d,f,b,\ell$ 分别为需求、即时交付、旧欠清偿、失销。$H,I,U$ 为期末现货、在途、欠交。$r$ 为实收，$a$ 为本期应收余额（含重试），$w$ 为延期余额。$V_t^+$ 是收货后、清欠前的体积，$V_t^e$ 是期末体积。$G$ 为区间已交付商品成本，$\bar A=\sum_{it}c_i H_{it}/T$。总额用同一币种，量用一个共同数量单位。比率以 0 至 1 表示。空轨迹不可结算。除特别说明，分母为零返回 None（CSV 空），总量为零保留 0。

|序号与字段|定义及聚合|单位及经济意义|
|---|---|---|
|1 micro_immediate_fill_rate|$S(f)/S(d)$|需求量加权的即时满足比例，不计旧欠|
|2 macro_immediate_fill_rate|对 $S_i(d)>0$ 的商品等权平均 $S_i(f)/S_i(d)$|SKU 平均即时服务。macro_skus 记录有效商品数，全无需求返回空|
|3 sku_period_stockout_rate|$S(1[f<d])/(NT)$|发生新增未即时满足的商品周占比，零需求周入分母，不作周期服务水平解释|
|4 lost_sales_quantity、ending_backorders|$S(\ell)$ 与 $\sum_i U_{iT}$|件或缩放单位，区间失销流量与末欠存量分别报告，互斥模式另一项为 0|
|5 average_on_hand_inventory|$S(H)/T$|期末网络在手总量的时间均值，数量单位|
|6 days_of_inventory|$7T\bar A/G$，日周期用 $T\bar A/G$|天，按本区间实际交付的成本消耗计算。无消耗返回空|
|7 inventory_turnover、annualized_turnover|$G/\bar A$，周制再乘 $52/T$，日制乘 $365/T$|区间次数及年化次数。分子含旧欠交付成本，分母只含按相同进价计值的在手。零平均资产时留空|
|8 average_pipeline_inventory|$S(I)/T$|期末在途平均量，含延期未收|
|9 order_frequency|$S(1[q>0])/(NT)$|每商品每期出现正单的比例|
|10 budget_utilization|$\sum_t P_t/\sum_t B_t$|合计采购资金占比，不含固定费|
|11 capacity_utilization、closing_capacity_utilization|$\sum_t V_t^+/\sum_t C_t$ 和 $\sum_t V_t^e/\sum_t C_t$|收货峰值与期末容量占用，按资源加权。逐期硬检查另行执行|
|12 deferred_receipt_rate|$S(w)/S(a)$|按应收尝试数量加权，多期延期会多次出现。无到货尝试留空|
|13 sales_revenue|$S(p(f+b))$|金额，实际交付收入|
|14 procurement_spending|$S(cq)$|金额，下单周采购现金流出|
|15 fixed_order_cost|$S(K_i1[q>0])$|金额，逐 SKU 正订单固定支出|
|16 holding_cost|$S(h_iH)$|金额，现货期末持有负担|
|17 shortage_related_cost|$S(d_i^{BO}U+x_i\ell)$|金额，延期费与额外流失罚金，不含机会毛利及终端准备|
|18 economic_profit|$\sum_t \pi_t$|金额，期间经营利润，含资产变化|
|19 terminal_adjusted_economic_profit|$\sum_t\pi_t-\text{现货折减}-\text{在途折减}+Z_0-Z_T$|金额，截止责任和估值调整后利润|

未定义的周期单位不换算天数、年周转率。额外输出成本、已实现毛利、失销机会损失和终值分项见 [核算规则](accounting_protocol.md)。在 M5 集成中 $d$ 用观测销量，满足率是相对于该代理路径的即时满足，未恢复潜在需求。不能把延期期次相加解释为唯一延期商品件数。
