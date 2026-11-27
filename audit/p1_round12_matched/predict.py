from common import *
from functools import lru_cache
from types import SimpleNamespace
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from src2.utils import load_config
from src2.data import FeatureStore
from src2.modules import load_head
from src2.clustering import embed, distances as code_distances
import textwrap,gc
rd=ROOT/'audit/round12/prototype_rerun';name=ROOT/'audit/naming'
access=guard(False)
assert sha(OUT/'PROTOCOL.md')==(OUT/'PROTOCOL.sha256').read_text().split()[0]
verify=read(name/'stageA_manifest.json')
assert sha(name/'stageA_manifest.json')==(name/'stageA_manifest.sha256').read_text().split()[0]
def named(file):
 p=name/file; assert sha(p)==verify['output_sha256'][file];return p
rr=read(named('image_records.json'));geom=np.load(named('body_patch_geometry.npy'),mmap_mode='r');xy=np.load(named('patch_centres_xy.npy'),mmap_mode='r')
texts=torch.from_numpy(np.load(named('text_embeddings.npy')))
cfg=load_config(ROOT/'src2/configs/pipeline.yaml');store=FeatureStore(cfg);head,ck=load_head(cfg)
assert [r['sample_id'] for r in rr]==[r['sample_id'] for r in store.records]
assert sha(store.path)==read(ROOT/'audit/round12/partial_b12_manifest.json')['inputs']['audit/improve/B2_448_features.npy']
assert len(rr)==2341
@lru_cache(maxsize=16)
def plane(i):
 with Image.open(rr[i]['image']) as im:return np.array(im,np.float32)/65535.
codes=np.empty((len(rr),784,70),np.float32)
for i in range(0,len(rr),16):
 ids=list(range(i,min(i+16,len(rr))));codes[ids]=embed(head,store.batch(ids)).reshape(len(ids),784,70)
print('P1 forward complete',now(),flush=True)
work=codes.reshape(-1,70).copy()
with threadpool_limits(limits=4):
 km=KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',copy_x=False).fit(work)
 gaps=[]
 for i in range(0,len(work),32768):
  d=km.transform(work[i:i+32768])**2;v=np.partition(d,1,axis=1)[:,:2];gaps.append(v[:,1]-v[:,0])
temp=max(1e-6,float(np.median(np.concatenate(gaps)))/float(np.log(4)));centers=km.cluster_centers_;del work,gaps;gc.collect()
print('K8 fit complete',now(),temp,flush=True)
seven=ROOT/'audit/round7/stage_a.py';source=seven.read_text()
begin=source.index('  sums=np.zeros((8,4)');end=source.index('  arr=np.lib.format.open_memmap',begin)
import wandb
from modules import BiomedCLIPFeaturizer
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False)
env=dict(globals(),n=len(rr)*784,fit=list(range(len(rr))),test=[],feat=codes,distances=code_distances,embed={},res=448,seed=0,folder=OUT)
exec(compile(textwrap.dedent(source[begin:end]),str(seven),'exec'),env)
fit=read(OUT/'fit.json');k=fit['N3']
print('N1/N2/N3',fit['N1'],fit['N2'],k,now(),flush=True)
thresholds=[.5,.4,.3,.25,.2,.15]
dest=OUT/'predictions';dest.mkdir()
# The same Round 12 functions are used by the B12 arm; only the feature dimension differs.
for i,r in enumerate(rr):
 if k is None:bits=np.zeros((6,512,64),np.uint8)
 else:
  ds=code_distances(codes[i],centers);w=np.exp(-(ds-ds.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True)
  field=guided(plane(i),inverse_grid(w[:,k].reshape(28,28),r,'bilinear',0))
  masks=[finish(largest(field>=t,np.ones((3,3),int))) for t in thresholds]
  bits=np.packbits(np.stack(masks),axis=-1)
 np.savez_compressed(dest/f'{i:04}.npz',bits=bits)
 if i%500==0:print('predicted',i,now(),flush=True)
assert not any(a['label'] for a in access)
dump(OUT/'STAGE_A_SEAL.json',dict(utc=now(),checkpoint=ck,seed=0,thresholds=thresholds,samples=[r['sample_id'] for r in rr],labels_opened=0,N3=k,files={str(p.relative_to(OUT)):sha(p) for p in [*sorted(dest.glob('*.npz')),OUT/'predict.py',OUT/'common.py',OUT/'fit.json',OUT/'centers.npy',OUT/'PROTOCOL.md']}))
print('SEALED',sha(OUT/'STAGE_A_SEAL.json'),flush=True)
