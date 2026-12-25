"""Generate audit tables only, using saved experiment outputs."""
from pathlib import Path
import pandas as pd,numpy as np
o=Path('phase0');b=o/'baseline_results'
s=pd.read_csv(o/'reproduction_summary.csv')
lines=['# 逐次求解与回放对照','', '算例由预算倍数与 Γ 唯一确定。金额以美元计。状态 2 代表容差内最优，9 代表到时已有可行解。秒数、界、Gap 对应 MILP，目标为固定开关 LP，成本与即时满足率取后8个标签 actual。差值均为本次减存档。','']
for label,d in [('frozen',b/'frozen'),('rebuilt',b)]:
    x=s[s.input==label].sort_values(['multiplier','gamma'])
    lines+=['## '+label,'','|倍数|Γ|状态|秒|MILP 解|下界|Gap %|LP 目标|目标差|回放成本|成本差|即时满足 %|满足差 pp|','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in x.itertuples():
        lines.append(f'|{r.multiplier:g}|{r.gamma:g}|{r.milp_status:g}|{r.runtime:.3f}|{r.milp_objective:.2f}|{r.bound:.2f}|{100*r.gap:.4f}|{r.objective:.2f}|{r.delta_objective:+.2f}|{r.total_cost:.2f}|{r.delta_total_cost:+.2f}|{100*r.fill_rate:.3f}|{100*(r.fill_rate-r.fill_rate_old):+.3f}|')
    lines+=['','|倍数|Γ|24期采购|固定|持有|欠交/风险|首期采购量|测试期采购量|平均预算使用 %|名义峰仓 %|回放峰仓 %|','|---|---|---|---|---|---|---|---|---|---|---|']
    for r in x.itertuples():
        lines.append(f'|{r.multiplier:g}|{r.gamma:g}|{r.purchase_cost:.2f}|{r.fixed_cost:.2f}|{r.holding_cost:.2f}|{r.shortage_cost:.2f}|{r.q1:.2f}|{r.q_test:.2f}|{100*r.budget_mean:.2f}|{100*r.capacity_peak:.2f}|{100*r.peak_all:.2f}|')
    lines+=['']
    # Compare all 12 course CSV outputs by keys.
    stats=[]
    for path in sorted(Path('results').glob('*.csv')):
        old=pd.read_csv(path)
        new=pd.read_csv(d/'results'/path.name)
        k=[v for v in ['gamma','gamma_from','resource','week','budget_multiplier','sku','scenario','segment'] if v in old]
        old=old.set_index(k).sort_index();new=new.set_index(k).sort_index()
        assert old.index.is_unique and old.index.equals(new.index) and set(old)==set(new)
        for col in old:
            a=old[col];z=new[col]
            if pd.api.types.is_numeric_dtype(a) and a.dtype!=bool:
                err=(a-z).abs()
                cnt=(~np.isclose(a,z,rtol=0,atol=1e-5,equal_nan=True)).sum()
                mx=err.max()
            else:cnt=(a!=z).sum();mx=None
            stats.append(dict(table=path.name,key='+'.join(k),field=col,n=len(old),changed=cnt,max_abs=mx))
    pd.DataFrame(stats).to_csv(d/'field_comparison.csv',index=False,encoding='utf-8-sig')
(o/'experiment_tables.md').write_text('\n'.join(lines),encoding='utf8')
