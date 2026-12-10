import json
import os
import numpy as np
import pandas as pd

# 直接读取当前脚本所在文件夹下的 M5 CSV 文件
base_dir = os.path.dirname(os.path.abspath(__file__))
sales = pd.read_csv(os.path.join(base_dir, "sales_train_validation.csv"))
calendar = pd.read_csv(os.path.join(base_dir, "calendar.csv"))
prices = pd.read_csv(os.path.join(base_dir, "sell_prices.csv"))

# 2. 筛选门店与活跃 SKU（先精简，保证 Gurobi 跑得快、分析清晰）
target_store = "CA_1"
num_skus = 12
num_weeks = 24  # 取最近 24 个完整周

store_sales = sales[sales["store_id"] == target_store].copy()
d_cols = [c for c in store_sales.columns if c.startswith("d_")]

# 挑历史销量高且稳定的一批 SKU（避免大量零销量 SKU 干扰鲁棒区间）
store_sales["total_sales"] = store_sales[d_cols].sum(axis=1)
top_skus = store_sales.sort_values("total_sales", ascending=False).head(num_skus)["item_id"].tolist()
sub_sales = store_sales[store_sales["item_id"].isin(top_skus)].copy()

# 3. 长表化并按周（wm_yr_wk）聚合销量
long_df = sub_sales.melt(
    id_vars=["item_id", "store_id", "dept_id", "cat_id"],
    value_vars=d_cols,
    var_name="d",
    value_name="qty",
)
cal_sub = calendar[["d", "wm_yr_wk", "date"]].drop_duplicates()
long_df = long_df.merge(cal_sub, on="d", how="left")

# 只保留有价格记录的周，并取最近 num_weeks 个周
valid_weeks = sorted(long_df["wm_yr_wk"].dropna().unique())[-num_weeks:]
weekly_df = (
    long_df[long_df["wm_yr_wk"].isin(valid_weeks)]
    .groupby(["item_id", "store_id", "cat_id", "wm_yr_wk"], as_index=False)
    .agg(demand=("qty", "sum"), week_start=("date", "min"))
)

# 拼接周均售价
weekly_df = weekly_df.merge(
    prices[prices["store_id"] == target_store][["item_id", "wm_yr_wk", "sell_price"]],
    on=["item_id", "wm_yr_wk"],
    how="left",
)
weekly_df["sell_price"] = weekly_df.groupby("item_id")["sell_price"].ffill().bfill()

# 重新映射为连续周期索引 t = 1..T
week_map = {w: idx + 1 for idx, w in enumerate(sorted(weekly_df["wm_yr_wk"].unique()))}
weekly_df["t"] = weekly_df["wm_yr_wk"].map(week_map)
weekly_df = weekly_df.sort_values(["item_id", "t"]).reset_index(drop=True)

# 4. 计算基准需求 d_bar 和最大向上偏差 d_hat（用前 16 周做历史估计，后 8 周作测试）
train_weeks = 16
d_bar_map = {}
d_hat_map = {}

for item, grp in weekly_df.groupby("item_id"):
    hist = grp[grp["t"] <= train_weeks]["demand"].values
    base = float(np.mean(hist))
    # 向上偏差：取历史最大值与均值的差，并设一个合理下限防止为 0
    up_dev = float(max(np.max(hist) - base, 0.25 * base))
    d_bar_map[item] = round(base, 2)
    d_hat_map[item] = round(up_dev, 2)

weekly_df["d_bar"] = weekly_df["item_id"].map(d_bar_map)
weekly_df["d_hat"] = weekly_df["item_id"].map(d_hat_map)

# 5. 设定运营与约束参数（适度卡紧仓容和预算，方便后续看影子价格与优先级）
sku_params = {}
for idx, (item, grp) in enumerate(weekly_df.groupby("item_id")):
    avg_price = float(grp["sell_price"].mean())
    unit_cost = round(0.6 * avg_price, 2)       # 采购成本
    holding_cost = round(0.03 * unit_cost, 3) # 每周持仓成本
    shortage_cost = round(1.8 * avg_price, 2) # 缺货惩罚成本
    fixed_order_cost = 40.0                   # 固定下单成本
    moq = int(round(0.5 * d_bar_map[item]))   # 最小起订量 MOQ
    lead_time = 1 if idx % 2 == 0 else 2      # 提前期 1 或 2 周
    unit_vol = 1.0 + 0.5 * (idx % 3)          # 单位占用仓容
    sku_params[item] = {
        "unit_cost": unit_cost,
        "holding_cost": holding_cost,
        "shortage_cost": shortage_cost,
        "fixed_order_cost": fixed_order_cost,
        "moq": moq,
        "lead_time": lead_time,
        "unit_vol": unit_vol,
    }

# 仓容上限与单期采购预算上限（设为基准水平的 ~85%-90%，制造适度瓶颈）
total_base_vol = sum(sku_params[i]["unit_vol"] * d_bar_map[i] for i in top_skus)
total_base_spend = sum(sku_params[i]["unit_cost"] * d_bar_map[i] for i in top_skus)

capacity_limit = round(0.85 * total_base_vol, 2)
budget_limit = round(0.90 * total_base_spend, 2)

# 6. 保存干净的数据子集与模型输入文件
weekly_df.to_csv("m5_subset_weekly.csv", index=False)
bundle = {
    "store": target_store,
    "skus": top_skus,
    "num_weeks": int(num_weeks),
    "train_weeks": int(train_weeks),
    "capacity_limit": capacity_limit,
    "budget_limit": budget_limit,
    "sku_params": sku_params,
    "records": weekly_df[["item_id", "t", "demand", "d_bar", "d_hat", "sell_price"]].to_dict(orient="records"),
}
with open("model_input_data.json", "w", encoding="utf-8") as f:
    json.dump(bundle, f, indent=2)

print("Saved m5_subset_weekly.csv and model_input_data.json")
print(f"SKUs ({len(top_skus)}): {top_skus}")
print(f"Capacity limit: {capacity_limit}, Weekly budget limit: {budget_limit}")