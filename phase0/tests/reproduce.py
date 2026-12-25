"""Run from project root. Original course code from local checkout by machinetx, unedited."""
from pathlib import Path
import os,shutil,sys,csv,subprocess,importlib.metadata as md
root=Path.cwd()
dst=root/'phase0/baseline_results'
frozen='--frozen' in sys.argv
if frozen:dst=dst/'frozen'
work=dst/'isolated'
work.mkdir(parents=True)
inputs=['model_input_data.json','m5_subset_weekly.csv'] if frozen else ['数据.py','sales_train_validation.csv','sell_prices.csv','calendar.csv']
for f in ['models.py','plots.py','experiments.py']+inputs:
    shutil.copyfile(root/f,work/f)
os.chdir(work)
os.environ['MPLCONFIGDIR']=str(dst/'mpl')
with (dst/'packages.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['package','version']);w.writerows(sorted((d.name,d.version) for d in md.distributions() if d.name))
if not frozen:subprocess.run([sys.executable,'-B','数据.py'],check=True)
sys.path.insert(0,str(work))
import experiments as exp
orig=exp.solve
base=exp.load_data(work)['budget_limit']
def capture(data,gamma,*args,**kwargs):
    fit,plan,prices=orig(data,gamma,*args,**kwargs)
    m=data['budget_limit']/base
    for name,rows in [('all_fits',[dict(multiplier=m,**fit)]),('all_plans',[dict(multiplier=m,gamma=gamma,sku=i,week=t,**r) for (i,t),r in plan.items()])]:
        with (dst/(name+'.csv')).open('a',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            if not f.tell():w.writeheader()
            w.writerows(rows)
    return fit,plan,prices
exp.solve=capture
sys.argv=['experiments.py','--time-limit','15','--output-dir',str(dst/'results')]
exp.main()
