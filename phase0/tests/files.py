import os,hashlib,csv,sys,importlib.metadata as md
from pathlib import Path
def scan():
    for here,dirs,files in os.walk('.'):
        dirs[:]=sorted(d for d in dirs if d not in {'.git','__pycache__','.venv','venv','envs','.pytest_cache','.ipynb_checkpoints','phase0','.mypy_cache'} and not (Path(here)/d/'pyvenv.cfg').exists())
        for f in sorted(files):
            p=Path(here)/f
            if p.suffix in ('.pyc','.pyo'):continue
            with p.open('rb') as fp: yield p.as_posix(),p.stat().st_size,hashlib.file_digest(fp,'sha256').hexdigest()
def write(name,head,rows):
    with open('phase0/'+name+'.csv','w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp); w.writerow(head);w.writerows(rows)
def classify(p):
    if p.startswith('results/'):return '历史图表' if p.endswith('.png') else '历史结果'
    if 'MABIM/' in p:
        return '参考数据' if '/data/' in p else '参考配置' if '/config/' in p else '参考源码' if p.endswith('.py') else '参考文档/其他'
    return {'models.py':'MILP/Gurobi接口','experiments.py':'实验/回放','plots.py':'绘图','数据.py':'预处理','model_input_data.json':'模型输入','m5_subset_weekly.csv':'中间数据','README.md':'项目说明','requirements.txt':'依赖','.gitignore':'Git配置','sample_submission.csv':'提交模板'}.get(p,'外部数据')
if __name__=='__main__':
    assert not Path('phase0/original_manifest.csv').exists()
    rows=list(scan())
    write('original_manifest',['path','bytes','sha256'],rows)
    files=[(p,n,Path(p).suffix,classify(p),p.split('/')[1] if p.startswith('external_data/') else '课程目录',h) for p,n,h in rows]
    write('project_inventory',['path','bytes','extension','role','source','sha256'],files)
    write('installed_packages',['distribution','version'],sorted((d.name,d.version) for d in md.distributions() if d.name))
    print(len(rows),sum(n for p,n,h in rows),sys.version,sys.executable)
