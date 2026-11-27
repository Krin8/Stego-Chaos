import json,time,statistics
import numpy as np
import select_stageb as orig
# Importing the selector twice would register the archive guard twice.
import ast
p=orig.OUT/'select_parallel.py'
ns=dict(orig.__dict__)
from concurrent.futures import ThreadPoolExecutor
ns.update(CPU_POOL=None,ThreadPoolExecutor=ThreadPoolExecutor)
for node in ast.parse(p.read_text()).body:
    if isinstance(node,ast.FunctionDef) and node.name in ('configure_cpu_pool','count_case_config'):
        exec(compile(ast.Module([node],[]),str(p),'exec'),ns)
case=sorted(orig.DEV-set(orig.FOLDS['1']))[0]
times={}
for arm in orig.ARMS:
    hard,soft,_=orig.get_config(case,1,arm,0,16)
    meta=json.loads(((orig.base.B if arm=='W' else orig.base.R)/(case+'.json')).read_text())
    n=min(12,len(hard))
    indexes=np.linspace(0,len(hard)-1,n,dtype=int)
    windows=np.load(orig.SBASE/'windowed_everythird'/f'{case}.npy',mmap_mode='r')[indexes]
    key='boxes' if arm=='W' else 'rectangles'
    meta={key:[meta[key][int(i)] for i in indexes],'z_indices':list(range(n))}
    lab=np.zeros((n,512,512),np.uint8);lab[:,100:250,200:280]=6;lab[:,220:290,300:400]=1
    args=(case,1,arm,0,16,lab,meta,windows,hard[indexes],soft[indexes])
    t=time.monotonic();expected=orig.count_case_config(*args);times.setdefault('serial',[]).append(time.monotonic()-t)
    for workers in (2,4,6,8,10,12,14):
        ns['configure_cpu_pool'](workers)
        t=time.monotonic();out=ns['count_case_config'](*args);t=time.monotonic()-t
        assert out==expected,(arm,workers)
        times.setdefault(str(workers),[]).append(t)
        print(arm,workers,t,flush=True)
ns['CPU_POOL'].shutdown()
best=min((k for k in times if k!='serial'),key=lambda k:sum(times[k]))
result={'workers':int(best),'parity':True,'seconds':times,'speedup':sum(times['serial'])/sum(times[best]),'case':case,'slices_per_arm':n,'real_label_opens':0}
(orig.OUT/'CPU_BENCHMARK.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
