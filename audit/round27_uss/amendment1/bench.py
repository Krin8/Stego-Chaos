from pathlib import Path
import ast,time,json,shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import ndimage as ndi
p=Path(__file__).resolve().parent;root=p.parents[2];scratch=Path.home()/'stego_scratch/round27'
src=root/'audit/final_pipeline_n3/segment_ct.py'
node=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='guided');exec(compile(ast.Module([node],[]),str(src),'exec'))
rng=np.random.default_rng(20261112);im=rng.random((512,512),dtype=np.float32);ids=rng.integers(0,32,size=im.shape,dtype=np.uint8)
def evaluate(k):return guided(im,(ids==k).astype(np.float32)).sum()
times={}
for workers in (1,2,4,6,8):
 assert shutil.disk_usage(scratch).free>=15*2**30
 with ThreadPoolExecutor(workers) as pool:
  list(pool.map(evaluate,range(8)));t=time.monotonic();list(pool.map(evaluate,list(range(32))*4));times[workers]=(time.monotonic()-t)/128
print(json.dumps(times));(p/'SYNTHETIC_TIMING.json').write_text(json.dumps(times))
