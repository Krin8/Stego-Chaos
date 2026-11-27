import sanity as s
import json,numpy as np
from scipy import ndimage as nd
real=s.spsolve
result={}
def inspected(L,b):
    x=real(L,b)
    finite=x[np.isfinite(x)]
    result[tag].update(nodes=len(x),nonfinite=int(len(x)-len(finite)),minimum=float(finite.min()) if finite.size else None,maximum=float(finite.max()) if finite.size else None,below=int((x < -1e-6).sum()),above=int((x>1+1e-6).sum()))
    return x
s.spsolve=inspected
records=json.loads(s.track('audit/naming/image_records.json').read_text());rec=records[0]
im=s.image(rec['image']);hu=im.astype(float)*400-150
path=s.track('audit/eagle_gate1h/train_predictions/0000.npz')
with np.load(path) as a:v=s.inverse(a['original_field'],rec['box'])
from pathlib import Path
import ast
src=s.track('audit/eagle_r1/predict.py');fn=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='semantic')
ns=dict(vars(s),records=records,tokens=np.load(s.track('audit/improve/B2_448_features.npy'),mmap_mode='r'),grid=s.g)
exec(compile(ast.Module([fn],[]),str(src),'exec'),ns);s.sem_r1=ns['semantic']
sem,_=s.semantic(0);w=s.affinity(hu)
for arm in ['W1','W2','W3']:
    if arm=='W2':w*=s.affinity(np.hypot(*np.gradient(hu)))*s.affinity(np.sqrt(np.maximum(0,nd.uniform_filter(hu**2,3)-nd.uniform_filter(hu,3)**2)))
    if arm=='W3':w*=sem
    G=s.graph(w)
    for r in [6,10,16]:
        tag=f'{arm}_{r}';result[tag]={}
        try:s.walker(G,v,r)
        except AssertionError as e:result[tag]['error']=str(e)
s.dump('solver_detail.json',result)
print(result)
