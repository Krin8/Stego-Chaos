from common import *
from pathlib import Path
import sys,time,ast
from types import SimpleNamespace
from sklearn.cluster import KMeans
run=sys.argv[1];D=OUT/'control'/run;D.mkdir()
R=guard(labels=False);started=now()
# Import the real installed dependency while tempdir is under round5.
import wandb
sys.path.insert(0,str(OUT/'control/source'))
from model import StegoHead
rt=SimpleNamespace(BASE=ROOT/'audit/naming',OLD=ROOT/'audit/improve')
# Reuse pure source functions, without its original directory-bound audit hooks.
reuse(OUT/'control/source/runtime.py',['records','load_image','seed_all','frozen_backbone'])
# Functions execute in common's namespace, as does its AST reuse helper.
import common
common.BASE=rt.BASE
# The saved runtime generalized the unchanged distance expression to head dimension70.
node=next(n for n in ast.parse((OUT/'control/source/segment_ct.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='distances')
expr=ast.unparse(node);assert expr.count('reshape(-1, 768)')==1
exec(compile(expr.replace('reshape(-1, 768)','reshape(-1, centers.shape[1])'),str(OUT/'control/source/segment_ct.py'),'exec'),common.__dict__)
reuse(OUT/'control/source/run_untrained.py',['largest','guided','score_fields_local'])
records=common.records;load_image=common.load_image;seed_all=common.seed_all;frozen_backbone=common.frozen_backbone;distances=common.distances;score_fields_local=common.score_fields_local
common.SimpleNamespace=SimpleNamespace
rr=records();train_ids=[i for i,r in enumerate(rr) if r['split']=='train'];val_ids=[i for i,r in enumerate(rr) if r['split']=='val']
features=np.load(rt.OLD/'B2_448_features.npy',mmap_mode='r');texts=np.load(rt.BASE/'text_embeddings.npy')
net=frozen_backbone();full=net.full_model;seed=0
seed_all(seed)
model = StegoHead().eval().requires_grad_(False)

def embedding(i):
    f = torch.from_numpy(np.array(features[i])).reshape(28,28,768).permute(2,0,1)[None]
    with torch.no_grad():
        z = model.embed(f)[0].permute(1,2,0).contiguous().numpy()
    return z
    
print("  Fitting K-Means...")
sample = np.zeros((len(train_ids)*784, 70), dtype=np.float32)
for j, i in enumerate(train_ids):
    sample[j*784:(j+1)*784] = embedding(i).reshape(784, 70)
    
km = KMeans(n_clusters=8, random_state=seed, n_init=3, max_iter=100, tol=1e-4, algorithm='lloyd').fit(sample)
centers = km.cluster_centers_
d = distances(sample, centers)
two = np.partition(d, 1, axis=1)[:, :2]
temp = max(float(np.median(two[:,1]-two[:,0])/np.log(4)), 1e-6)

print("  Naming...")
sums = np.zeros((8,4), np.float64)
nearest = [[] for _ in range(8)]
fallback_count = 0
yy,xx = np.mgrid[-5:6,-5:6]; disk = xx*xx+yy*yy<=25
G = 28

for n, i in enumerate(train_ids):
    r = rr[i]
    ds = pydicom.dcmread(r['dicom'])
    hu = ds.pixel_array.astype(np.float32)*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0))
    body = ndi.binary_fill_holes(largest(ndi.binary_opening(hu>-500,structure=disk),np.ones((3,3),int)))
    ys,xs = np.where(body)
    y0,x0,side = r['box']
    gy,gx = np.mgrid[:G,:G]; cy=y0+(gy.ravel()+.5)*side/G-.5; cx=x0+(gx.ravel()+.5)*side/G-.5
    iy=np.floor(cy+.5).astype(int); ix=np.floor(cx+.5).astype(int)
    eligible=(iy>=0)&(ix>=0)&(iy<512)&(ix<512); valid=np.flatnonzero(eligible); eligible[valid]=body[iy[valid],ix[valid]]; use=np.flatnonzero(eligible)
    ya=np.clip(np.ceil(y0+gy.ravel()*side/G-.5).astype(int),0,512); yb=np.clip(np.ceil(y0+(gy.ravel()+1)*side/G-.5).astype(int),0,512)
    xa=np.clip(np.ceil(x0+gx.ravel()*side/G-.5).astype(int),0,512); xb=np.clip(np.ceil(x0+(gx.ravel()+1)*side/G-.5).astype(int),0,512)
    def rectsum(a):
        integral=np.pad(a,((1,0),(1,0))).cumsum(0,dtype=np.float64).cumsum(1,dtype=np.float64); return integral[yb,xb]-integral[ya,xb]-integral[yb,xa]+integral[ya,xa]
    count=rectsum(body); total=rectsum(hu*body)
    means=np.divide(total,count,out=np.zeros_like(total),where=count>0); empty=use[count[use]==0]
    means[empty]=hu[iy[empty],ix[empty]]; fallback_count+=len(empty)
    
    z = embedding(i).reshape(-1,70); d_dist = distances(z, centers); assignment = d_dist.argmin(1)
    nx = (cx-xs.min())/max(1,xs.max()-xs.min()); ny = (cy-ys.min())/max(1,ys.max()-ys.min())
    for cluster in range(8):
        u = use[assignment[use]==cluster]
        sums[cluster,0] += len(u)
        sums[cluster,1:] += [nx[u].sum(), ny[u].sum(), means[u].sum()]
        v = d_dist[use,cluster]
        cut = np.partition(v, min(199,len(v)-1))[min(199,len(v)-1)]
        pool = use[v<=cut]
        order = pool[np.lexsort((pool, d_dist[pool,cluster]))][:200]
        candidates = [(float(d_dist[t,cluster]), i, int(t), float(cx[t]), float(cy[t])) for t in order]
        nearest[cluster] = sorted(nearest[cluster]+candidates)[:200]
        
stats = []
for k in range(8):
    count = sums[k,0]
    x,y,h = sums[k,1:]/count if count else [float(1),float(1),float(0)]
    stats.append(dict(cluster=k, body_patches=int(count), area=float(count/max(1,sums[:,0].sum())), centroid_x=float(x), centroid_y=float(y), mean_HU=float(h), candidate=bool(count and x<.5 and y<.6 and 40<=h<=180)))
possible = [x for x in stats if x['candidate']]
n2 = max(possible, key=lambda x:x['area'])['cluster'] if possible else None

keys=sorted(set((i,t,x,y) for nn in nearest for _,i,t,x,y in nn))
emb=np.empty((len(keys),512),np.float32)
for s in range(0,len(keys),16):
    inp=[]
    for i,t,x,y in keys[s:s+16]:
        inp.append(image_tensor(crop_image(load_image(rr[i]),[int(np.floor(y+.5))-56,int(np.floor(x+.5))-56,112]),224))
    with torch.no_grad():
        emb[s:s+len(inp)]=full.encode_image(torch.stack(inp),normalize=True).numpy()
        
lookup={k:i for i,k in enumerate(keys)}
avg=np.stack([emb[[lookup[(i,t,x,y)] for _,i,t,x,y in nn]].mean(0) for nn in nearest])
avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12)
sim=avg@texts.T
std=sim.std(0,keepdims=True)
zz=np.divide(sim-sim.mean(0,keepdims=True),std,out=np.zeros_like(sim),where=std>0)
n1=int(zz[:,0].argmax())
selected=dict(N1=n1, N2=n2, N3=n1 if n1==n2 else None)


print('SAVING PREDICTIONS',selected,flush=True)
np.save(D/'centers.npy',centers)
packed=np.lib.format.open_memmap(D/'predictions_packed.npy',mode='w+',dtype=np.uint8,shape=(len(val_ids),3,2,32768))
for j,i in enumerate(val_ids):
 z=embedding(i);im=load_image(rr[i]);assignment,native_pred,res_masks=score_fields_local(z,im,rr[i],centers,selected,temp)
 for ri,rule in enumerate(['N1','N2','N3']):
  for ki in range(2):packed[j,ri,ki]=np.packbits(res_masks[rule][ki].ravel())
packed.flush();del packed
dump(D/'fit.json',dict(seed=seed,selected=selected,temperature=temp,stats=stats,indices=val_ids,patients=[str(rr[i]['patient']) for i in val_ids],fallback_count=fallback_count))
dump(D/'stageA_ledger.json',R)
dump(D/'stageA_manifest.json',dict(started=started,sealed=now(),labels_read=False,source_identity='current-source replay; historical identity UNVERIFIED',source_sha256=sha(OUT/'control/source/run_untrained.py'),wrapper_sha256=sha(__file__),outputs={n:sha(D/n) for n in ['centers.npy','predictions_packed.npy','fit.json','stageA_ledger.json']},declaration_sha256=sha(OUT/'DECLARED.md')))
print('SEALED',run,sha(D/'stageA_manifest.json'),flush=True)
