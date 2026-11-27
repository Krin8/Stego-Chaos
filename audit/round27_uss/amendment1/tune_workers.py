"""Time the scoring implementation's channel function with identical synthetic inputs."""
import ast, hashlib, json, os, statistics, time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from common import out, gate, save
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage as ndi
torch.set_num_threads(1)
def get_function(src, name, env):
    node = next(n for n in ast.walk(ast.parse(src.read_text())) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.fix_missing_locations(ast.Module([node], [])),str(src),'exec'),env)
    return env[name]
src = out.parents[2]/'audit/final_pipeline_n3/segment_ct.py'
env = globals()
rendering = SimpleNamespace(**{key:get_function(src,key,env) for key in ('guided','inverse_grid')})
channel = get_function(out/'scoring.py','channel',env)
rng = np.random.default_rng(20261112)
im = rng.random((512,512),dtype=np.float32)
geom={'box':(18,22,460),'shape':(512,512)}
mi=ndi.uniform_filter(im,size=17,mode='reflect')
denom=ndi.uniform_filter(im*im,size=17,mode='reflect')-mi*mi+.01
i=0
grids={k:rng.integers(0,k,(28,28)) for k in (16,32,48)}
workers=sorted(set([4,8,os.cpu_count() or 8, min(16,(os.cpu_count() or 8)+2)]))
times={w:[] for w in workers};reference={}
for rep in range(6):
    for w in rng.permutation(workers).tolist():
        gate('synthetic CPU benchmark')
        with ThreadPoolExecutor(w) as pool:
            start=time.perf_counter()
            for k,ids in grids.items():
                best=np.zeros(im.shape,np.float32);arg=np.zeros(im.shape,np.uint8)
                for j,y in pool.map(channel,range(k)):
                    take=y>best;np.copyto(best,y,where=take);arg[take]=j
                digest=hashlib.sha256(arg.tobytes()).hexdigest()
                assert reference.setdefault(k,digest)==digest
            times[w].append(time.perf_counter()-start)
med={w:statistics.median(v[1:]) for w,v in times.items()}
save(out/'CPU_WORKERS.json',dict(workers=min(med,key=med.get),seconds=times,median_seconds=med,id_hashes=reference,logical_cpus=os.cpu_count(),source='synthetic K16+32+48 scoring kernel during fitting'))
