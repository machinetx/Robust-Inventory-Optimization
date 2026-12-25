# 决策时点接口与未来扰动验收

## 接口

项目根目录下使用现有 Anaconda 解释器。调用 src.freeze.load_frozen 会先检查已冻结输入的 SHA-256，并返回已校验快照与历史查询器。传给未来策略的对象应为查询结果，禁止将完整底层历史表或装有未来数据的对象直接传递给策略。

```python
from src.freeze import load_frozen
snapshot, history = load_frozen(".")
t = snapshot.as_of_period
sales = history.get_sales_history(t, 24)
full_mean = history.historical_mean(t)
params = history.estimate_demand_parameters(t, 24)
prices = history.get_reference_prices(t)
inputs = history.build_decision_inputs(t, 24)
```

对 t=200 可读取最晚期199，主窗176–199。售出量是观测代理。rolling_std 使用样本标准差 ddof=1，MAD 为到窗口均值的绝对离差均值，10%、50%、90% 分位使用线性插值，CV 为样本标准差除均值，均值零返回空，零销量率按窗口内观测零的比例报告。历史不足状态 insufficient_history，滚动估计留空，不补未来或虚构零值。历史全量均值另列。主包只允许200至225期调用，在第199期及以前、226及以后直接抛错。

各查询记录 as_of_period、latest_source_period、window_start、window_end、observation_count、estimation_method。决策输入合并时历史均值与价格带各自前缀。参考售价只在同一店品历史中向前寻找最新已结算价格。间隔为决策周序减原有价周序，间隔1为 observed，2–4为 carried，更早为 stale，完全无价为 missing，后两类不提供可使用的价格。按周标签计算，不推断实际发布时间。主池验证决策的312条价格审计行全部来自上一周。初始经营基准只使用第200期查询，后续查询不修改参数与资源。

## 实际验证

tests/test_phase1.py 中 test_future_shocks 按测试日期构造 52×3049 个合成记录，使用开发商品键，不使用真实测试期销量、价格或排名。对指定字段置为 10000000，对一个入选 SKU 置为 1，使扰动不对称。每组均重新筛选全店、重新计算快照，并用 assert_frame_equal 比较全表。

|扰动范围|字段|商品集和训练统计|均值、标准差、价格和决策表|主数据、资源和初态|
|---|---|---|---|---|
|合成测试期 ≥226|销量|PASS|PASS|PASS|
|合成测试期 ≥226|价格|PASS|PASS|PASS|
|含当前周 ≥200|销量|PASS|PASS|PASS|
|含当前周 ≥200|价格|PASS|PASS|PASS|

另测训练截止之后禁止重新选品，早期调用冻结商品集被拒，伪造晚期输入重建资源被拒，8、16、24、52周统计与 NumPy 独立计算一致。按商品模拟近期缺价、长期缺价、完全缺价，邻近商品价格不变。训练原始日列及周价键亦独立核验。Fresh 以训练原点建立日序，eval 在第91日决策前无可见行。

这些保证适用于已验证的数据契约和入口。源文件没有实际披露时间，周末可见是冻结假设。底层开发 Parquet 为批量存储，直接读取原表不具备时点隔离。Legacy 是历史回归例外，不得作为正式策略输入。
