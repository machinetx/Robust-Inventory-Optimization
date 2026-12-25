from pathlib import Path
import pandas as pd,numpy as np,json,re
import pyarrow.parquet as pq
out=Path('phase0')
inv=pd.read_csv(out/'project_inventory.csv')
rows=[]
def log(p,df,k,**extras):
    rows.append(dict(path=str(p).replace('\\','/'),rows=len(df),cols=len(df.columns),key='+'.join(k),duplicates=int(df.duplicated(k).sum()),null_cells=int(df.isna().sum().sum()),**extras))
c=pd.read_csv('calendar.csv')
assert c.d.tolist()==['d_'+str(i+1) for i in range(len(c))] and pd.to_datetime(c.date).diff().dropna().eq(pd.Timedelta(days=1)).all()
log('calendar.csv',c,['d'],start=c.date.min(),end=c.date.max(),notes=str(c.isna().sum()[lambda x:x>0].to_dict()))
p=pd.read_csv('sell_prices.csv',dtype={'store_id':'category','item_id':'category'})
keys=['store_id','item_id']
log('sell_prices.csv',p,keys+['wm_yr_wk'],start=p.wm_yr_wk.min(),end=p.wm_yr_wk.max(),low=p.sell_price.min(),high=p.sell_price.max(),stores=p.store_id.nunique(),items=p.item_id.nunique())
week=c.wm_yr_wk.unique()
pcode=pd.Index(week).get_indexer(p.wm_yr_wk)
pc=p.store_id.cat.codes.to_numpy(dtype=int)*len(p.item_id.cat.categories)+p.item_id.cat.codes.to_numpy(dtype=int)
assert pcode.min()>=0 and pc.min()>=0
priced=np.zeros((len(p.store_id.cat.categories)*len(p.item_id.cat.categories),len(week)),bool)
priced[pc,pcode]=True
print('price combos',priced.any(axis=1).sum())
subset=pd.read_csv('m5_subset_weekly.csv')
log('m5_subset_weekly.csv',subset,keys+['t'],start=subset.week_start.min(),end=subset.week_start.max(),items=subset.item_id.nunique(),stores=1,zero_ratio=(subset.demand==0).mean())
log('model_input_data.json',pd.DataFrame(json.load(open('model_input_data.json'))['records']),['item_id','t'])
for name in ['validation','evaluation']:
    fn='sales_train_'+name+'.csv'
    s=pd.read_csv(fn)
    v=s.iloc[:,6:].to_numpy()
    assert list(s.columns[6:])==c.d[:v.shape[1]].tolist() and s.id.is_unique and v.min()>=0
    d=c.iloc[:v.shape[1]]
    w=d.groupby('wm_yr_wk').agg(start=('date','min'),end=('date','max'),days=('date','size'))
    w.to_csv(out/(name+'_weeks.csv'))
    a=p.store_id.cat.categories.get_indexer(s.store_id)
    b=p.item_id.cat.categories.get_indexer(s.item_id)
    assert a.min()>=0 and b.min()>=0
    ac=a*len(p.item_id.cat.categories)+b
    ok=priced[ac,:len(w)]
    wk=np.add.reduceat(v,np.r_[0,w.days.cumsum().values[:-1]],axis=1)
    log(fn,s,keys,start=d.date.iloc[0],end=d.date.iloc[-1],stores=s.store_id.nunique(),items=s.item_id.nunique(),low=v.min(),high=v.max(),zero_ratio=(v==0).mean(),weeks=len(w),full_weeks=(w.days==7).sum(),missing_prices=(~ok).sum(),positive_no_price=((wk>0)&~ok).sum(),notes=f'{v.size} cells, {int((v==0).sum())} zeros, positive weeks {(wk>0).sum()}')
    if name=='validation':
        prefix=v.astype(np.int16)
        pairs=s[keys].copy()
        start=w.start.iloc[-24]
        z=s.loc[s.store_id.eq('CA_1')].set_index('item_id').iloc[:,5:]
        for limit in (start,w.start.iloc[-8]):
            rank=z.loc[:,c.loc[c.date<limit,'d']].sum(axis=1).sort_values(ascending=False).head(12)
            print('asof before',limit,set(subset.item_id)-set(rank.index),set(rank.index)-set(subset.item_id))
        selected=np.where(s.store_id.eq('CA_1')&s.item_id.isin(subset.item_id))[0]
        print('missing subset',(~ok[selected,-24:]).sum(),'full history priced',ok[selected].sum(axis=1))
        assert np.array_equal(pd.DataFrame(wk[selected,-24:],index=s.item_id.iloc[selected]).sort_index().values,subset.pivot(index='item_id',columns='t',values='demand').values)
    else:
        assert pairs.equals(s[keys]) and np.array_equal(prefix,v[:,:prefix.shape[1]])
    print(rows[-1])
    del s,v
log('sample_submission.csv',pd.read_csv('sample_submission.csv'),['id'])
for r in rows.copy():
    if Path('external_data/M5',r['path']).exists():
        assert inv[inv.path.isin([r['path'],'external_data/M5/'+r['path']])].sha256.nunique()==1
        rows.append(dict(r,path='external_data/M5/'+r['path']))
pd.DataFrame(rows).to_csv(out/'data_inventory.csv',index=False,encoding='utf-8-sig')
sets=[]
for split in ['train','eval']:
    f=Path('external_data/FreshRetailNet-50K',split+'.parquet')
    pf=pq.ParquetFile(f)
    frames=[]
    bad=bad22=diff=events=holes=inner=0
    status=set()
    for batch in pf.iter_batches(40000):
        x=batch.column('hours_sale');y=batch.column('hours_stock_status')
        assert (x.value_lengths().to_numpy()==24).all() and (y.value_lengths().to_numpy()==24).all()
        inner+=x.flatten().null_count+y.flatten().null_count
        h=x.flatten().to_numpy().reshape(-1,24); k=y.flatten().to_numpy().reshape(-1,24)
        status.update(np.unique(k))
        cnt=batch.column('stock_hour6_22_cnt').to_numpy()
        bad+=(cnt!=k[:,6:23].sum(axis=1)).sum()
        bad22+=(cnt!=k[:,6:22].sum(axis=1)).sum()
        diff+=(abs(h.sum(axis=1)-batch.column('sale_amount').to_numpy())>1e-6).sum()
        events+=(cnt>0).sum()
        holes+=sum(batch.column(i).null_count for i in range(batch.num_columns))
        frames.append(batch.select(['city_id','store_id','product_id','dt','sale_amount','discount','activity_flag','stock_hour6_22_cnt']).to_pandas())
    df=pd.concat(frames,ignore_index=True)
    by=df.groupby(['store_id','product_id']).dt.agg(['size','min','max'])
    sets.append(by)
    print(split,by.value_counts().head(10),df.dt.nunique(),df.stock_hour6_22_cnt.max())
    log(f,df,['store_id','product_id','dt'],cities=df.city_id.nunique(),stores=df.store_id.nunique(),items=df.product_id.nunique(),pairs=len(by),start=df.dt.min(),end=df.dt.max(),low=df.sale_amount.min(),high=df.sale_amount.max(),zero_ratio=df.sale_amount.eq(0).mean(),notes=f'cnt>0 {events}, status {status}, diff6:23 {bad}, diff6:22 {bad22}, sumdiff {diff}, discount {df.discount.min()}..{df.discount.max()}, activity {df.activity_flag.value_counts().to_dict()}, innernull {inner}, fractional {df.sale_amount.mod(1).ne(0).sum()}')
    rows[-1].update(cols=pf.metadata.num_columns,null_cells=holes)
    print(rows[-1])
    del df,frames
print('matching',sets[0].index.equals(sets[1].index),'overlap',(sets[0]['max']>=sets[1]['min']).sum(),(pd.to_datetime(sets[1]['min'])-pd.to_datetime(sets[0]['max'])).value_counts())
m=Path('external_data/MABIM')
for f in sorted(m.rglob('*.csv')):
    df=pd.read_csv(f,comment='#')
    info={}
    if 'Date' in df:
        v=df.iloc[:,1:].to_numpy()
        dates=pd.to_datetime(df.Date)
        info=dict(start=dates.min().date(),end=dates.max().date(),low=np.nanmin(v),high=np.nanmax(v),items=df.shape[1]-1)
    elif 'vlt' in df:info=dict(notes=str(df.vlt.value_counts().to_dict()))
    log(f,df,[df.columns[0]],**info)
for f in sorted((m/'ReplenishmentEnv/config').glob('*.yml')):
    for v in re.findall(r'ReplenishmentEnv/data/[^ \n\r#]+\.csv',f.read_text(encoding='utf8')):
        if not (m/v).exists(): print('missing',f.name,v)
for f in sorted(Path('results').glob('*.csv')):
    df=pd.read_csv(f)
    cols=[k for k in ['gamma','sku','scenario','week','budget_multiplier','resource','segment','gamma_from'] if k in df]
    log(f,df,cols)
pd.DataFrame(rows).merge(inv[['path','bytes','sha256','role']],on='path',how='left').to_csv(out/'data_inventory.csv',index=False,encoding='utf-8-sig')
