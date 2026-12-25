"""Read-only against course tree. Run from root after data.py and both check_plans.py runs."""
from files import scan,write
from pathlib import Path
import pandas as pd, numpy as np,json,re,hashlib,csv
from collections import Counter
import pyarrow.parquet as pq
o=Path('phase0');b=o/'baseline_results';f=b/'frozen'
items=[]
def check(label,ok,note):
    state=ok if isinstance(ok,str) else ('PASS' if ok else 'FAIL')
    items.append((label,state,str(note)))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(d,n):return pd.read_csv(d/(n+'.csv'))
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
a=js('model_input_data.json');a2=js(b/'isolated/model_input_data.json')
w=pd.read_csv('m5_subset_weekly.csv')
inv=data(o,'data_inventory')
manifest=data(o,'original_manifest')
check('数据表可读性',len(inv)==62 and inv.rows.gt(0).all() and inv.sha256.notna().all() and all(pq.ParquetFile(r.path).metadata.num_rows==r.rows for r in inv.itertuples() if r.path.endswith('.parquet')),'全读统计见 data_inventory，含 38 张 MABIM CSV')
check('主键',inv.duplicates.eq(0).all() and w.groupby(['store_id','item_id']).t.nunique().eq(24).all(),'按清单 key 列验证，含两套销量、周价、日期和店品日')
s=inv[inv.path.str.startswith('sales_train')]
check('M5 时间范围',list(s.full_weeks)==[273,277] and list(s.end)==['2016-04-24','2016-05-22'] and s.start.eq('2011-01-29').all(),'原始天列与日期连续性另见 tests/data.py')
check('正销量周价格覆盖',s.positive_no_price.eq(0).all() and s.missing_prices.eq(1757059).all(),'无价格仍须单列')
fresh=inv[inv.path.str.endswith('parquet')]
check('Fresh 日时关系',list(fresh.rows)==[4500000,350000] and fresh.notes.str.contains('diff6:22 0, sumdiff 0').all() and fresh.pairs.eq(50000).all() and fresh.null_cells.eq(0).all(),'每个文件5万组合，小时和及缺货计数全量验证')
check('24 个完整周',data(o,'validation_weeks').days.tail(24).eq(7).all(),'最后一周仅2天')
m=Path('external_data/MABIM')
refs=[(p.name,v,(m/v).is_file()) for p in sorted((m/'ReplenishmentEnv/config').glob('*.yml')) for v in re.findall(r'(?:file|sku_list|static_data):\s*([^\s#]+)',p.read_text(encoding='utf8'))]
write('mabim_paths',['config','reference','exists'],refs)
check('MABIM 配置路径',len(refs)==350 and all(z[2] for z in refs),f'{sum(z[2] for z in refs)}/{len(refs)}，详见 mabim_paths.csv')
check('代码副本及冻结输入一致',all(digest(d/'isolated'/n)==digest(n) for d in [b,f] for n in ['models.py','plots.py','experiments.py']) and digest(b/'isolated/数据.py')==digest('数据.py') and all(digest(f/'isolated'/n)==digest(n) for n in ['model_input_data.json','m5_subset_weekly.csv']),'对比 SHA-256')
check('原始筛选与周表重建',a['skus']==a2['skus'] and digest('m5_subset_weekly.csv')==digest(b/'isolated/m5_subset_weekly.csv'),'12 SKU，288 行，原始销量独立周聚合见 data.py')
check('完整 JSON 逐值重建',a==a2,'不同字段 '+str([k for k in a if a[k]!=a2[k]]))
reg=data(o,'parameter_registry')
check('参数单位与证据',reg[['unit','time_unit','source_file','source_location']].notna().all().all() and reg.evidence_level.isin(list('ABCDEU')).all() and reg.query("parameter_name in ['backorder_cost','holding_cost']").unit.eq('USD/(件·周)').sum()==24,'只验证登记量纲，不认证商业真实性')
ok=[]
for j,(i,x) in enumerate(w.groupby('item_id')):
    h=x[x.t<=16].demand
    u=h.mean();P=float(x.sell_price.mean());c=round(.6*P,2)
    p=a['sku_params'][i]
    ok.append(p==dict(unit_cost=c,holding_cost=round(.03*c,3),shortage_cost=round(1.8*P,2),fixed_order_cost=40,moq=round(.5*round(float(u),2)),lead_time=1+j%2,unit_vol=1+.5*(j%3)) and x.d_bar.eq(round(float(u),2)).all() and x.d_hat.eq(round(float(max(h.max()-u,.25*u)),2)).all())
mu=w.groupby('item_id').d_bar.first()
params=pd.DataFrame(a['sku_params']).T
check('逐 SKU 参数复算',all(ok) and round(.9*(mu@params.unit_cost),2)==a['budget_limit'],'前16周均值与半径、24期均价、费率、MOQ、交期、体积及预算')
check('期初容量按硬上限解释',mu@params.unit_vol<=a['capacity_limit'],f'{mu@params.unit_vol:.2f} 对 {a["capacity_limit"]}，代码未约束期初')
runs=[]
for d,tag in [(f,'frozen'),(b,'rebuilt')]:
    fit=data(d,'summary_comparison')
    fit.insert(0,'input',tag);fit.insert(1,'capacity',js(d/'isolated/model_input_data.json')['capacity_limit'])
    runs.append(fit)
    c=data(d,'constraint_checks')
    r=data(d,'case_checks')
    cc=data(d,'scenario_comparison')
    def test(name,val,note):check(tag+' '+name,val,note)
    test('输出完整',len(fit)==16 and len(cc)==48 and len(data(d,'all_plans'))==4608 and len(list((d/'results').glob('*.png')))==6 and len(list((d/'results').glob('*.csv')))==12 and js(d/'results/summary.json')['time_limit_seconds']==15,'10主扫描+6增量求解，48个不重复情景')
    test('解与界',fit.milp_status.isin([2,9]).all() and (fit['bound']<=fit.objective+1e-5).all() and (fit.objective<=fit.milp_objective+1e-5).all(),f'时限解 {fit.milp_status.eq(9).sum()}/16，均有 incumbent')
    for name,cols in [('库存平衡与延迟到货',['balance','complement']),('预算仓容',['budget','capacity']),('MOQ 和上界',['moq','upper']),('非负与二元整数性',['negative','binary']),('累计风险',['risk']),('成本四项及对偶',['cost','dual','lower_bound'])]:
        e=c[cols].max().max()
        test(name,len(c)==26 and c[cols].notna().all().all() and e<1e-5,f'含10份存档计划，最大误差 {e:.3g}')
    z=r[(r.source=='rerun')|(r.multiplier==1)]
    test('回放和成本分解',len(z)==78 and z.max_error.lt(1e-5).all(),f'30存档+48复现情景，最大误差 {z.max_error.max():.3g}')
    test('回放全期不超仓',fit.over_all.eq(0).all(),f'actual 下 {fit.over_all.gt(0).sum()}/16 个方案超仓')
    test('24 与 288 饱和',abs(fit[fit.gamma.isin([24,288])].objective.diff().iloc[-1])<1e-5,'比较固定开关 LP 目标')
    test('全部历史目标与回放成本一致',fit.delta_objective.abs().lt(1e-5).all() and cc.delta_total_cost.abs().lt(1e-5).all(),f'目标相同 {fit.delta_objective.abs().lt(1e-5).sum()}/16，成本相同 {cc.delta_total_cost.abs().lt(1e-5).sum()}/48。此项为精确重现诊断')
    if tag=='frozen':
        test('同输入上下界区间相交',fit.overlap.all(),'16组。不能推断相同最优解')
        t=fit.query('multiplier==1 and gamma<=1')
        test('原输入关键基线',len(t)==3 and t[['delta_objective','delta_total_cost']].abs().max().max()<1e-5 and (t.fill_rate-t.fill_rate_old).abs().max()<1e-7,'Γ 0、0.5、1 目标、成本和即时满足率')
        test('额外预算情景复现',cc.query('multiplier!=1')[['delta_total_cost','delta_unmet','delta_fill_rate']].abs().max().max()<1e-5,'6额外预算组合×3场景')
        test('997 与 216 口径',round(t.iloc[0].unmet-t.iloc[1].unmet,2)==997.01 and round(t.iloc[1].total_cost-t.iloc[0].total_cost,2)==216.22 and t.iloc[1].q1<t.iloc[0].q1,'即时未满足量降幅与回放成本增幅')
pd.concat(runs).to_csv(o/'reproduction_summary.csv',index=False,encoding='utf-8-sig')
check('存档非基准预算的逐 SKU 计划核验','BLOCKED','原结果无6份额外订单明细，仅能比较汇总、资源表与本次捕获计划')
check('独立课程报告及 Notebook 交叉验证','BLOCKED','目录中没有这两类文件')
check('订单量整数约束','NOT APPLICABLE','原模型 q 连续，测试二元 y')
check('失销及滚动策略执行','NOT APPLICABLE','未在原项目实现')
actual=list(scan())
write('final_manifest',['path','bytes','sha256'],actual)
old=dict(zip(manifest.path,manifest.sha256));new={p:h for p,n,h in actual}
changes=[(p,old.get(p),new.get(p)) for p in sorted(old.keys()|new.keys()) if old.get(p)!=new.get(p)]
write('manifest_diff',['path','before','after'],changes)
check('原始 SHA-256 及路径集合',not changes and len(old)==len(new),f'开始 {len(old)}，结束 {len(new)}，差异 {len(changes)}')
counts=Counter(x[1] for x in items)
report=['# 最小独立审计验收', '', '共 '+str(len(items))+' 项。'+'，'.join(f'{k} {counts[k]}' for k in ['PASS','FAIL','BLOCKED','NOT APPLICABLE'])+'。','',
'基于当前已生成的两套结果。FAIL 记录实际数据、执行或精确复现未满足的条件，未把近优性当作数值相等。BLOCKED 表示原材料不足。测试不改动原项目。','',
'|检查|结果|证据|','|---|---|---|']+['|'+'|'.join(row)+'|' for row in items]
(o/'test_results.md').write_text('\n'.join(report)+'\n',encoding='utf8')
print(report[2]);print('\n'.join(x for x in report if '|FAIL|' in x))
