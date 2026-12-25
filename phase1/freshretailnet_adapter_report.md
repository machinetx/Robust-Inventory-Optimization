# FreshRetailNet-50K 适配验收

src/fresh.py 以 PyArrow 分批读取原 Parquet；audit 完整扫描两份文件，batches 要求传入统一训练原点及决策日序号，先按 period_id < as_of_period 过滤再返回，as_frame 将空布尔保留为 nullable boolean。原点是训练首日，不能在 eval 重置。代码保留原有19字段含所有小时信息、类别、气象、活动与折扣；门店编码转字符串，product_id 原值另映射 sku_id。小样见 fresh_train_sample.csv 与 fresh_eval_sample.csv，各20行仅作结构核对。完整序列直接从原始文件读取，不以 CSV 样例还原小时数组。

|项目|训练|评估|
|---|---:|---:|
|行数|4500000|350000|
|日期|2024-03-28 至 06-25|2024-06-26 至 07-02|
|店品组合|50000|50000|
|重复店品日|0|0|
|日时差超过 1e-6|0|0|
|缺货计数不符|0|0|

全量两列列表长度均为24，无内层空值，小时状态仅0/1，按 [6:22] 求和对应 stock_hour6_22_cnt。最大日时绝对差约7.11×10⁻¹⁵。组合日期连续，逐组合 train 结束到 eval 开始相差1天。测试还核实以第91日决策时点读 eval 得到零行。详见 fresh_checks.csv。

按 Phase 0 的外部来源审计与 [Dingdong-Inc 数据卡](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)，销量经过全局缩放。quantity_unit 固定 scaled_sales_unit，保留小数，不虚构售价、进价、美元成本。stockout_flag 表示营业窗口曾缺货，不能说明全天均无货。availability_flag 暂留空。观测量未恢复潜在需求。
