# 外部资源、出处和可用性

## M5 与 FreshRetailNet

- [Walmart M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) 在本工作区满足指定四表。课程 README 第18–24行要求自行获取并指出分发限制未确认，保留本地读取方式。外部 M5 子目录缺 validation，根目录已有。业务缺口为真实需求、缺货、库存、进货价、履约成本和交易条件。不可从价格缺失推断确定的缺货事件。
- [Dingdong-Inc FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) 数据卡列 CC BY 4.0，原作者见 [Wang 等，2025](https://arxiv.org/abs/2505.16319)。两表规模和字段符合发布说明，按本地实测为 90+7 天。缺原计量换算、绝对价格和可验证的潜在销量。可用来验证截尾处理，不宜跨数据集移植毛利或与 M5 按件相加。详细结果见 data_audit.md。

## MABIM / ReplenishmentEnv

本地 external_data/MABIM 是展开目录，未见原始 ZIP、独立论文或可确认的上游版本号。参照本地 README、LICENSE、setup.py、ReplenishmentEnv（下称 RE）及 [VictorYXL 仓库](https://github.com/VictorYXL/ReplenishmentEnv)、[Xianliang Yang、Zhihao Liu、Wei Jiang、Chuheng Zhang、Li Zhao、Lei Song、Jiang Bian 的论文](https://arxiv.org/pdf/2306.07542)。软件 LICENSE 文件为 Apache 2.0，未见独立逐表商业数据授权说明。不把软件许可自动外推至其他来源。setup.py 自报 replenishment 1.0，要求 Python ≥3.8、gym、numpy、pyaml、pandas、pyecharts。Baseline 包含 OR 及 MARL、历史 W&B 文件。仅静态读代码、配置与数据，未导入或运行其环境。保留署名，不复制或移植源码。

### 数据与依据边界

- RE/data/sku2778 有 38 个 CSV。sku2778.demand.csv 的 Date 跨 2018-07-01 至 2021-10-30，1,218 天 × 2,778 SKU，需求范围 0–3,948。日期键不重复，解析后无空值。首行注释明确从含 NA 数据填补，指向 [原处理路径](https://github.com/zhangchuheng123/ReplenishmentEnv/blob/data_process/process_origin_data.py)，本地没有该处理脚本或补值前表。论文第5节前的实现说明记录了两千余 SKU 的真实需求来源，支持“含真实需求基础的处理数据”，不能验证每列原始真实性、企业身份、币种或填补期间的需求。
- demand.add_gap_1…6、add_noise_1…6 属实验扰动，结合论文中的鲁棒性设计，按合成情景处理。另有各层 selling_price、info、vlt、dynamic_vlt 与不同 SKU 清单。sku200.sku_list.csv 首行说明从 2307 个商品中按低相对标准差筛选，存在选择偏差。store1.info 全表 2,778 行，有 init_stock、vlt，后者为 1–10 天，其中 1 天有 1,740 行。store1.vlt 动态表 1–20，dynamic_vlt 1–30。不能据文件名认定为实际供应商履约记录。
- README 的 OR 示例选 sku200.single_store.standard。RE/config 有 52 个 yml，没有唯一强制业务默认。按 file、sku_list、static_data 三类字符串路径检测 350 处，348 处存在。sku200.single_store.increase_demand.yml 和 decrease_demand.yml 都指向不存在的 sku200.sku_list.decrease_demand，缺受支持扩展名。即便存在 sku200.decrease_demand.csv 和 sku200.increase_demant.csv，两者各有 500 行，不能直接推定替换。RE/utility/data_loader.py 第9–23行按扩展名分派。demo.yml 的 2011 示例期也早于当前需求表。能做机制参考，不能声明所有任务可运行。

### 示例配置和状态转移

以下均以 RE/config/sku200.single_store.standard.yml 为准，属于作者设定或代理。训练 2018-08-01 至 2021-06-30，验证 2021-07-01 至 08-31，测试 2021-09-01 至 10-30。训练随机截取 100 天，回看 21 天，按昨日需求预热，开启取整。store1 初始资金 0、上游 super_vendor、下游 consumer、容量 20,000，售价用 store1.selling_price，进价引用 store2.selling_price。该对应关系是仿真设定，未证实真实采购合同。

1. RE/env/replenishment_env.py 第290–310行按下单、销售、收货、结算推进。helper_function/convertors.py 的 demand_mean_continuous 把动作乘历史平均需求，replenish 第354–379行可向下取整。外部供应商按量排入到货和在途，内部订单转为上游需求。
2. sell 第312–330行销量为在库与需求之小者，扣库存，多级时按实际发货和下游 vlt 排期。receive_sku 第336–348行从在途中扣除到货，再接收、记录溢出。当天销售后才收货，不能直接套用课程同周先到后销的 L。未见把顾客未满足量结转至下一日的状态，backlog_cost 名称指当日缺口罚金，语义接近 lost sales。
3. helper_function/accept.py 按剩余空间除以到货件数统一比例接收。现存货用了体积，到货分母未乘体积，单位体积 1 时才可直接对应。不同体积须重新定义。动作和接收函数由配置动态选择，源码有 eval 调用，保留静态审阅边界。
4. helper_function/rewards.py 的 reward2 按销量计毛利，扣超量×进价×0.5、每正订单 10、每期 (0.001+0.002×体积)×库存，以及非负的单位毛利×未满足量×0.1。标准体积 1。另有 reward1 按采购发生计成本。容量、折损、订单费、持有率、罚金、层级、收货规则及预热全是基准配置，论文和代码可证明实验采用这些规则，不能证明其为 Walmart 经营参数。

### 后续资料需求

保留原始数据只读路径和哈希。若未来复用参考数据，先补上游版本、预处理与缺失标记、价格和 VLT 的单位及生成依据、修正后的上游场景清单。当前无需补装任何 RL 依赖。三来源均未见供应商合同、Walmart 经营成本或真实 M5 期初状态的独立证据。
