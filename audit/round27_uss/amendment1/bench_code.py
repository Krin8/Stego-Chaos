import torch,numpy as np,time,json,shutil
from pathlib import Path
p=Path(__file__).resolve().parent
assert shutil.disk_usage(Path.home()/'stego_scratch/round27').free>=15*2**30
torch.set_num_threads(2)
# Synthetic throughput proxy for applying the three residual readouts to shared extracted keys.
rng=np.random.default_rng(0);rs=torch.nn.Sequential(torch.nn.Conv2d(2304,768,1),torch.nn.ReLU(),torch.nn.Conv2d(768,768,1)).eval()
from torch.nn import functional as F
dev='mps' if torch.backends.mps.is_available() else 'cpu'
rs=rs.to(dev);key=torch.randn(8,2304,28,28,device=dev);t=torch.randn(8,768,28,28,device=dev)
with torch.inference_mode():
 arr=F.normalize(t+rs(key),dim=1).permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768)
 centers=[rng.normal(size=(k,768)).astype('f') for k in (16,32,48)]
 tm=time.monotonic()
 for _ in range(8):
  arr=F.normalize(t+rs(key),dim=1).permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768)
  for ct in centers:
   dist=np.maximum(0,(arr*arr).sum(axis=1)[:,None]+(ct*ct).sum(axis=1)-2*(arr@ct.T));ids=dist.argmin(axis=1)
 sec=(time.monotonic()-tm)/64
(p/'CODE_TIMING.json').write_text(json.dumps(dict(device=dev,seconds_per_slice_all_three_K=sec)));print(sec)
