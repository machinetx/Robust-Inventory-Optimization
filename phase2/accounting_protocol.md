# 现金流、存货资产及经营利润

[核算实现](../src/simulation/accounting.py) 与 [独立复算](../src/simulation/audit.py) 均使用冻结单位购买成本 $c_i$、固定商品参考售价 $p_i$。M5 实验以 USD 记账。所有经营成本和回收规则均为研究假设，缺企业实际财务数据。引擎不接收任何优化器目标。

## 逐期

$H,I,U$ 表示期末现货、已支付在途、欠交。$q$ 为采购，$f$ 为即时交付，$b$ 为旧欠清偿，$\ell$ 为失销。

$$R_t=\sum_i p_i(f_{it}+b_{it}),\quad P_t=\sum_i c_iq_{it},\quad K_t=\sum_i K_i 1[q_{it}>0].$$
$$A_t=\sum_i c_i(H_{it}+I_{it}),\quad G_t=\sum_i c_i(f_{it}+b_{it}).$$
$$HCost_t=\sum_i h_i H_{it},\quad D_t=\sum_i d_i^{BO} U_{it},\quad X_t=\sum_i x_i\ell_{it}.$$
$$\pi_t=R_t-P_t-K_t-HCost_t-D_t-X_t+A_t-A_{t-1}.$$

- 采购现金支出 $P_t$ 在下单周全额确认，消耗采购预算。固定费另计。初始在途已付款，到货仅从在途转入现货；拆单延期不新增采购或固定费。
- 交付确认收入。若假设即付即收，直接收付净额为 $R-P-K$。没有模拟应收、税费、折旧、融资或企业支付日。持有及缺货费按经济负担列支，未假设都在当周实际付现。存货资产变化及准备计提为非现金项。这里的利润为研究用经济口径，不能据此推断法定会计利润。
- 持有费针对期末在手，不对管道重复计提。期末欠货每件每周罚一次；额外流失损失仅对本期失销量计一次，基准为零。未实现毛利只做诊断。旧欠清偿在交付周按同一固定参考价计收入，独立于即时服务指标。

## 终端结算

起点 $A_0$ 包括现货和未收承诺余额。期内资产按全成本记账。默认两项回收率均为 1。以成本无损结转是研究假设，不能保证现实无损变现。Terminal 接受 terminal_on_hand_recovery_rate 和 terminal_pipeline_recovery_rate，范围均为 [0,1]。terminal_backorder_reserve 为空时 $z_i=c_i+d_i^{BO}$，可显式改为统一非负金额/件。定义 $Z_t=\sum_i z_i U_{it}$。

$$\Pi^*=\sum_t\pi_t-(1-\rho_H)\sum_i c_i H_{iT}-(1-\rho_I)\sum_i c_i I_{iT}+Z_0-Z_T.$$

终端只调减未回收部分，不能再加一次全额资产。期末准备覆盖一次应急采购和**截止之后**一周延迟风险。末期常规延期费覆盖已过去的末周，两者对应不同时段。期初准备冲回保证左右边界可比。未发货不确认销售，准备不生成实际履约事件。末期不订货仍需承担未清责任，未到货订单继续列示。末期下单且尚未收到时资产上升抵消采购付款，固定费和估值折减仍降低利润。finalize 缓存一次结算并返回副本，不重复计费。

[逐周双路径复算](accounting_validation.csv) · [期末分项](integration_results/kpis.csv) · [手算 A–T](hand_calculation_cases.csv)
