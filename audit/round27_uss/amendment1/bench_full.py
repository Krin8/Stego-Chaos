import ast,time,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from scipy import ndimage as ndi
p=Path(__file__).resolve().parent;src=p.parents[2]/'audit/final_pipeline_n3/segment_ct.py'
for n in ast.parse(src.read_text()).body:
 if isinstance(n,ast.FunctionDef) and n.name in ('guided','inverse_grid'):exec(compile(ast.Module([n],[]),str(src),'exec'))
rng=np.random.default_rng(0);timings={}
torch.set_num_threads(1)
for workers in [4,8]:
 assert shutil.disk_usage(Path.home()/'stego_scratch/round27').free>=15*2**30
 with ThreadPoolExecutor(workers) as pool:
  for k in (16,32,48):
   times=[]
   for i in range(6):
    im=rng.random((512,512),dtype=np.float32);hard=rng.integers(0,k,(28,28));target=rng.integers(0,16,(512,512),dtype=np.int32)
    def channel(j):return guided(im,inverse_grid((hard==j).astype(np.float32),{'box':(18,22,460),'shape':(512,512)},mode='bilinear',outside=0))
    start=time.perf_counter()
    vals=list(pool.map(channel,range(k)));best=vals[0];ids=np.zeros(im.shape,np.uint8)
    for j in range(1,k):
     take=vals[j]>best;np.copyto(best,vals[j],where=take);ids[take]=j
    np.bincount((ids.astype(np.int32)*16+target).ravel(),minlength=k*16)
    times.append(time.perf_counter()-start)
   timings[f'{workers}_{k}']=times[1:]
print(timings);(p/'FULL_TIMING.json').write_text(json.dumps(timings))
