from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]))
from audit.p1_cosine_n1 import run as n
p,p1=n.p,n.p1
cases=n.cases
assert len(cases)==128 and set(cases)==set((n.ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
cent=n.centres[32]
old=p.read(n.OUT/'seal.json')
assert p1.head_hash==old['checkpoint'] and old['centres']['32']==n.seal['centres']['32']
temp=old['temperatures']['32']
def dump(name,obj):p.write(out/name,obj)
def gate():assert shutil.disk_usage(out).free>=15*2**30
def target(c,zs,role):
    q=p.S/'round18/stageB/targets'/f'{c}.npz';rec=p.read(q.with_suffix('.json'))
    assert rec['case']==c and rec['z_indices']==zs
    with (out/'label_reads.jsonl').open('a') as f:print(json.dumps(dict(case=c,role=role,heldout_fold=p.cases[c],path=str(q))),file=f)
    p.check(q,rec['cache_sha256'])
    with np.load(q) as a:return a['bits']
def meta(c):return p.read((n.geoms/f'{c}.json'))
def inverse(ids,box):return p1.inverse_grid(ids,dict(box=box,shape=[512,512]),mode='nearest',outside=32).astype(np.uint8)
def sims(c):
    f=n.geoms/f'{c}.npy';p.check(f,p1.manifest[str(f)])
    tok=np.load(f,mmap_mode='r')
    for x in tok:
        t=torch.from_numpy(x.astype('float32')).reshape(1,28,28,768).permute(0,3,1,2).contiguous()
        yield (n.cc.normalize(p1.embed(p1.head,t).reshape(-1,70))@cent.T).reshape(28,28,32)
def main():
    for d in ('maps','predictions'):(out/d).mkdir(exist_ok=True)
    hashes={}
    for c in cases:
        gate();q=out/'maps'/f'{c}.npy'
        np.save(q,np.stack([s.argmax(-1).astype('uint8') for s in sims(c)]));hashes[c]=p.sha(q)
    dump('maps_seal.json',hashes)
    counts={}
    for c in cases:
        gate();m=meta(c);q=out/'maps'/f'{c}.npy';p.check(q,hashes[c]);ids=np.load(q)
        y=np.unpackbits(target(c,m['z_indices'],'fold-training confusion cache only; exclude own fold'),axis=-1)
        cm=np.zeros((32,3),np.int64)
        for i,box in enumerate(m['boxes']):
            native=inverse(ids[i],box)
            gt=y[0,i]+2*y[1,i];assert gt.max()<=2
            cm+=np.bincount((native.astype(np.int32)*3+gt).ravel(),minlength=99).reshape(33,3)[:32]
        counts[c]=cm
    mapping={}
    for fold in range(5):
        fit=sorted(c for c in cases if p.cases[c]!=fold)
        cm=sum(counts[c] for c in fit);r,k=linear_sum_assignment(cm,maximize=True)
        mapping[fold]=dict(training=fit,confusion=cm.tolist(),ids=r[np.argsort(k)].tolist())
    dump('mappings.json',mapping)
    mh=p.sha(out/'mappings.json');(out/'mappings.sha256').write_text(mh+'\n')
    print('Mappings sealed',[(f,m['ids']) for f,m in mapping.items()],flush=True)
    preds={}
    for c in cases:
        gate();assert p.sha(out/'mappings.json')==mh
        m=meta(c);ids=np.load(out/'maps'/f'{c}.npy')
        winners=mapping[p.cases[c]]['ids'][1:]
        w=n.windows/f'{c}.npy'
        windows=np.load(w,mmap_mode='r')
        masks=np.empty((3,2,len(ids),512,64),np.uint8)
        for i,(s,box) in enumerate(zip(sims(c),m['boxes'],strict=True)):
            assert np.array_equal(s.argmax(-1),ids[i])
            prob=np.exp((s-s.max(-1,keepdims=True))/temp);prob/=prob.sum(-1,keepdims=True)
            native=inverse(ids[i],box)
            for oi,k in enumerate(winners):
                masks[0,oi,i]=np.packbits(native==k,axis=-1)
                masks[1,oi,i]=np.packbits(p1.refine(prob[:,:,k],windows[i].astype('float32')/65535,dict(box=box,shape=[512,512]),p1.cfg),axis=-1)
        for oi in range(2):masks[2,oi]=p1.largest_volume(masks[1,oi])
        masks[:,1]&=~masks[:,0]
        q=out/'predictions'/f'{c}.npz';np.savez_compressed(q,masks=masks);preds[c]=p.sha(q)
    dump('prediction_seal.json',dict(cases=preds,mapping=mh,code=p.sha(__file__),decl=p.sha(out/'DECLARED.md')))
    rows=[]
    for c in cases:
        gate();q=out/'predictions'/f'{c}.npz';p.check(q,preds[c])
        y=target(c,meta(c)['z_indices'],'heldout scoring after prediction seal')
        with np.load(q) as ar:mask=ar['masks']
        for i,method in enumerate(['hard','F1','F1+3D']):
            for j,o in enumerate(['liver','spleen']):
                a=mask[i,j];b=y[j];tp=int(np.bitwise_count(a&b).sum());u=int(np.bitwise_count(a|b).sum())
                rows.append(dict(case=c,fold=p.cases[c],method=method,organ=o,tp=tp,union=u,iou=100*tp/u if u else 100))
    dump('per_case.json',rows)
    res={m:{o:np.mean([r['iou'] for r in rows if r['method']==m and r['organ']==o]) for o in ['liver','spleen']} for m in ['hard','F1','F1+3D']};dump('results.json',res);print(res,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode(),threadpool_limits(limits=2):main()
