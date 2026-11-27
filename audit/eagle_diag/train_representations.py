"""Fixed matched K8 train200 diagnostics; no validation labels or selection."""
from common import *
import time
from sklearn.cluster import KMeans
from src_eagle.utils import load_config,setup
from src_eagle.modules import EagleHead
from src_eagle.backbone import KeyExtractor
from src2.preprocessing import inverse_grid
from src2.metrics import aggregate,scores

start=time.monotonic();plan=read(OUT/'feature_plan.json');ids=plan['anchors'];lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
cfg=load_config(ROOT/'src_eagle/configs/ct_seed0_full.json');records=read('audit/naming/image_records.json')
assert len(ids)==200 and all(records[i]['split']=='train' for i in ids)
keys=array(OUT/'sample_keys.npy');tokens=array('audit/improve/B2_448_features.npy');codes=array(OUT/'sample_codes.npy')
target=array('audit/improve/scoring_masks_native.npy')
refscore=reuse('audit/scratch/forensics/common.py',['scores'])['scores']
def score_grids(grids):
    cs=[]
    for i,g in zip(ids,grids):
        raw=inverse_grid(g,records[i],mode='nearest',outside=8).astype(np.int64);y=target[i]==1
        cs.append(np.bincount(raw.ravel()*2+y.ravel(),minlength=18).reshape(9,2))
    total=sum(cs);options=[refscore(total,[k for k in range(8) if b>>k&1]) for b in range(256)]
    optimum=max(options,key=lambda x:x['iou']);majority=np.flatnonzero(total[:8,1]>total[:8,0]).tolist()
    result=dict(train_confusion=total.tolist(),optimal=optimum,majority=refscore(total,majority),per_patient={})
    for name,subset in [('optimal',optimum['clusters']),('majority',majority)]:
        rr=[]
        for i,c in zip(ids,cs):
            s=refscore(c,subset);tn=int(c[:,0].sum())-s['fp'];rr.append(dict(index=i,patient=records[i]['patient'],**scores([s['tp'],s['fp'],s['fn'],tn])))
        result['per_patient'][name]=aggregate(rr)
    return result

def fit(name,x):
    begin=time.monotonic();x=np.ascontiguousarray(x,dtype=np.float32).reshape(len(ids)*784,-1)
    km=KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit(x)
    grids=km.labels_.reshape(len(ids),28,28).astype(np.uint8)
    np.save(OUT/f'train200_{name}_centers.npy',km.cluster_centers_,allow_pickle=False)
    np.save(OUT/f'train200_{name}_grids.npy',grids,allow_pickle=False)
    result=score_grids(grids);result.update(seconds=time.monotonic()-begin,dim=x.shape[1],samples=len(ids),patches=len(x),
        iterations=km.n_iter_,centers_sha256=sha(OUT/f'train200_{name}_centers.npy'))
    dump(f'train200_{name}.json',result)
    print(name,'train optimal pooled IoU',result['optimal']['iou'],'patient mean',result['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean'],'seconds',round(time.monotonic()-begin,1),flush=True)
    return result

results={}
results['final_tokens']=fit('final_tokens',np.stack([tokens[i] for i in ids]))
keyrows=np.stack([keys[lookup[i]] for i in ids])
results['raw_keys']=fit('raw_keys',keyrows)
results['normalized_keys']=fit('normalized_keys',keyrows/np.maximum(np.linalg.norm(keyrows,axis=-1,keepdims=True),1e-12))
results['trained_head']=fit('trained_head',np.stack([codes[lookup[i]] for i in ids]))

# Reproduce original initialization order (the local backbone constructor consumes CPU RNG).
setup(cfg);extractor=KeyExtractor(cfg,'cpu');initial=EagleHead(cfg).eval().requires_grad_(False);extractor.close();del extractor
zz=[]
with torch.no_grad():
    for st in range(0,len(ids),8):
        k=torch.from_numpy(keyrows[st:st+8]).reshape(-1,28,28,2304).permute(0,3,1,2)
        zz.append(initial.embed(k).permute(0,2,3,1).reshape(-1,784,512).numpy())
results['initial_head']=fit('initial_head',np.concatenate(zz))
dump('train_representations.json',dict(producer='train_representations.py',labels='Train16 labels only for diagnostics; same-sample mappings and scores are optimistic.',
    parameter_declaration='TRAIN_DIAGNOSTICS.md',results=results,seconds=time.monotonic()-start))
