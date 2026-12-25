"""Independent recalculation from saved decisions. No solver or course imports."""
import pandas as pd,numpy as np,json
import sys
from pathlib import Path
out=Path('phase0')
b=out/'baseline_results'
if '--frozen' in sys.argv:b=b/'frozen'
base=json.load(open('model_input_data.json'))
pars=pd.DataFrame(base['sku_params']).T.rename_axis('sku')
demand=pd.read_csv('m5_subset_weekly.csv').rename(columns={'item_id':'sku','t':'week'}).set_index(['sku','week'])
def read(d,n):return pd.read_csv(d/(n+'.csv'))
def save(df,path):df.to_csv(path,index=False,encoding='utf-8-sig')
def only(df): assert len(df)==1;return df.iloc[0]
def absmax(z):return np.max(np.abs(np.asarray(z)))
cost=['purchase_cost','fixed_cost','holding_cost','shortage_cost']
fits=[];weeks=[];cases=[];diffs=[];checks=[]
for source,folder in [('archive',Path('results')),('rerun',b/'results')]:
    main=read(folder,'model_results').assign(multiplier=1.)
    plans=read(folder,'order_plan').assign(multiplier=1.)
    tests=read(folder,'scenario_summary').assign(multiplier=1.)
    sens=read(folder,'budget_sensitivity').rename(columns={'budget_multiplier':'multiplier'})
    tests=pd.concat([tests,sens[sens.multiplier!=1]],ignore_index=True)
    details=read(folder,'backtest_detail')
    resources=read(folder,'resource_utilization')
    b_res=read(folder,'budget_sensitivity_weekly')
    if source=='rerun':
        main=read(b,'all_fits')
        plans=read(b,'all_plans')
    for (m,g),p in plans.groupby(['multiplier','gamma']):
        fit=only(main[(main.multiplier==m)&(main.gamma==g)])
        tag=dict(source=source,multiplier=m,gamma=g)
        x=p.set_index(['sku','week']).sort_index().join(pars,on='sku').join(demand)
        assert x.index.equals(demand.sort_index().index) and not x.isna().any().any()
        n=x.index.get_level_values('week')
        limit=base['budget_limit']*m
        cap=base['capacity_limit'] if source=='archive' else json.load(open(b/'isolated/model_input_data.json'))['capacity_limit']
        x['arrival']=[x.at[(i,t-int(v)),'q'] if t>v else 0 for (i,t),v in x.lead_time.items()]
        x['purchase_cost']=x.q*x.unit_cost
        x['fixed_cost']=x.y*x.fixed_order_cost
        x['holding_cost']=x.inventory*x.holding_cost
        x['shortage_cost']=x.robust_backlog*x.shortage_cost
        x['volume']=x.inventory*x.unit_vol
        init=x.d_bar.groupby(level=0).transform('first')
        net=init+(x.arrival-x.d_bar).groupby(level=0).cumsum()
        # Constant positive deviations checked before using closed form.
        assert x.d_hat.groupby(level=0).nunique().max()==1
        risk=(x.d_hat*np.minimum(n.to_numpy(),g)-net).clip(lower=0)
        w=x[['q','arrival','inventory','backlog','robust_backlog','volume']+cost].groupby(level=1).sum()
        w['budget_utilization']=w.purchase_cost/limit
        w['capacity_utilization']=w.volume/cap
        weeks.append(w.reset_index().assign(**tag,capacity_limit=cap,budget_limit=limit))
        err=dict(balance=absmax(x.inventory-x.backlog-net),complement=absmax(np.minimum(x.inventory,x.backlog)),
            risk=absmax(x.robust_backlog-risk),negative=max(0,-x[['q','inventory','backlog','robust_backlog','y']].min().min()),
            binary=absmax(x.y-np.round(x.y).clip(0,1)),moq=max(0,(x.moq*x.y-x.q).max()),
            upper=max(0,(x.q-limit/x.unit_cost*x.y).max()),budget=max(0,w.purchase_cost.max()-limit),
            capacity=max(0,w.volume.max()-cap),cost=abs(w[cost].sum().sum()-fit.objective),
            lower_bound=max(0,fit['bound']-fit.objective),dual=abs(fit.lp_dual_objective-fit.objective))
        checks.append(dict(**tag,**err))
        row=fit.to_dict()
        row.update(pretest_investment=w.loc[:16,['purchase_cost','fixed_cost']].sum().sum(),test_opening_nominal_inventory=w.inventory[16])
        fits.append(dict(source=source,**row,**w[cost].sum().to_dict(),
            q1=w.q[1],q17=w.q[17],q24_total=w.q.sum(),q_test=w.q.loc[17:].sum(),budget_mean=w.budget_utilization.mean(),capacity_peak=w.capacity_utilization.max(),
            fractional_q=(abs(x.q-x.q.round())>1e-6).sum(),beyond_horizon_q=x.q[n+x.lead_time>24].sum(),max_error=max(err.values())))
        for s in ['actual','volatile','spike']:
            ref=only(tests[(tests.multiplier==m)&(tests.gamma==g)&(tests.scenario==s)])
            D=x.demand.copy().astype(float)
            if s!='actual':
                shock=(n%2==1) if s=='volatile' else n.isin([19,20])
                D=D.where(n<=16,x.d_bar+2*shock*x.d_hat)
            N=init+(x.arrival-D).groupby(level=0).cumsum()
            I=N.clip(lower=0);B=(-N).clip(lower=0)
            opening=B.groupby(level=0).shift(1,fill_value=0)
            unmet=B-np.maximum(0,opening-x.arrival)
            z=pd.DataFrame(dict(arrival=x.arrival,demand=D,order_quantity=x.q,inventory=I,backlog=B,unmet=unmet,opening_backlog=opening,
                cleared_backlog=opening.clip(upper=x.arrival),purchase_cost=x.purchase_cost,fixed_cost=x.fixed_cost,
                holding_cost=I*x.index.get_level_values(0).map(pars.holding_cost).to_numpy(),
                shortage_cost=B*x.index.get_level_values(0).map(pars.shortage_cost).to_numpy(),occupied_volume=I*x.unit_vol))
            use=z.occupied_volume.groupby(level=1).sum()/cap
            r=resources if m==1 else b_res
            r=r[(r.gamma==g)&(r.budget_multiplier==m)&(r.resource=='warehouse')].set_index('week').sort_index()
            e=absmax(use-r[s+'_utilization'])
            z=z[n>16]
            if m==1:
                saved=details[(details.gamma==g)&(details.scenario==s)].set_index(['sku','week']).sort_index()
                assert z.index.equals(saved.index)
                e=max(e,absmax(saved[z.columns]-z))
            a=z[cost+['unmet','demand','backlog']].sum().to_dict()
            a.update(total_cost=sum(a[k] for k in cost),fill_rate=1-a['unmet']/a['demand'],shortage_rate=a['unmet']/a['demand'],
                final_inventory=I[n==24].sum(),final_backlog=B[n==24].sum(),mean_week_end_inventory=z.inventory.sum()/8,peak_capacity_used=use.loc[17:].max()*cap)
            cases.append(dict(**tag,scenario=s,**a,opening_B=B[n==16].sum(),peak_all=use.max(),over_all=(use>1+1e-7).sum(),over_test=(use.loc[17:]>1+1e-7).sum(),
                max_error=max(e,max(abs(ref[k]-v) for k,v in a.items()))))
    if source=='archive':
        for _,v in sens.query('multiplier!=1 and scenario=="actual"').iterrows():
            fits.append(dict(source=source,multiplier=v.multiplier,gamma=v.gamma,objective=v.objective,bound=v.objective_bound,gap=v.mip_gap,milp_status=v.milp_status))
        for _,v in sens.query('multiplier!=1').iterrows():
            cases.append(dict(source=source,**{k:v[k] for k in ['multiplier','gamma','scenario','total_cost','unmet','fill_rate','final_backlog','demand','shortage_rate','backlog','mean_week_end_inventory','final_inventory','peak_capacity_used']+cost}))
F=pd.DataFrame(fits);C=pd.DataFrame(cases)
save(F,b/'fits_with_archive.csv')
save(C,b/'case_checks.csv')
save(pd.DataFrame(checks),b/'constraint_checks.csv')
save(pd.concat(weeks),b/'weekly.csv')
keys=['multiplier','gamma']
def comp(df):
    return df[df.source=='rerun'].merge(df[df.source=='archive'],on=keys+(['scenario'] if 'scenario' in df else []),suffixes=('','_old'),validate='1:1')
fc=comp(F);cc=comp(C)
for k in ['objective','q1','q17','q_test','q24_total']:fc['delta_'+k]=fc[k]-fc[k+'_old']
fc['overlap']=np.maximum(fc['bound'],fc.bound_old)<=np.minimum(fc.objective,fc.objective_old)+1e-6
for k in ['total_cost','unmet','fill_rate','final_backlog']+cost:cc['delta_'+k]=cc[k]-cc[k+'_old']
save(cc,b/'scenario_comparison.csv')
summary=fc.merge(cc.query('scenario=="actual"')[keys+['total_cost','total_cost_old','delta_total_cost','unmet','unmet_old','fill_rate','fill_rate_old','final_backlog','peak_all','over_all','over_test']+cost].rename(columns={k:'test_'+k for k in cost}),on=keys)
save(summary,b/'summary_comparison.csv')
old=read(Path('results'),'order_plan');new=read(b/'results','order_plan')
p=old.merge(new,on=['gamma','sku','week'],suffixes=('_old',''),validate='1:1')
for k in ['q','y','inventory','backlog','robust_backlog']:p['delta_'+k]=p[k]-p[k+'_old']
save(p,b/'order_comparison.csv')
print(summary[['multiplier','gamma','delta_objective','delta_total_cost','overlap','over_all','over_test','fractional_q','q_test','q_test_old','q24_total','q24_total_old']].round(4).to_string(index=False))
print(C.groupby('source').max_error.max(),F.max_error.max())
print(C.query('gamma<=1 and scenario=="actual" and multiplier==1')[['source','gamma','unmet','total_cost','opening_B','final_backlog']])
print('change',p.delta_y.abs().groupby(p.gamma).sum())
