"""Boundary-only cross-slice consistency using unchanged P1 features."""
import sys
import json
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from audit.p1_spleen_prompt import run as p1
p=p1.prompt
methods=('direct','agreement','B12','P1')
labels=('liver','spleen')
prior=p.read(p.O/'MANIFEST.json')
for name in ('predictions_seal.json','cleanup_seal.json','per_case.json'):
    p.check(p.O/name,prior[name])
pre=p.read(p.O/'predictions_seal.json')
post=p.read(p.O/'cleanup_seal.json')
assert set(pre)==set(post)==set(p.cases) and len(pre)==128
ids=np.arange(784,dtype=np.float32).reshape(28,28)
yy,xx=np.indices((28,28)).reshape(2,-1)
def space():
    if shutil.disk_usage(OUT).free<15*2**30:raise RuntimeError('Scratch below 15 GiB')
def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(n==0) or not np.isfinite(n).all():raise ValueError('Undefined feature direction')
    return x/n

def pair(z,j,boxes,body,features):
    y,x,s=boxes[z]; yj,xj,sj=boxes[j]
    cy=y+np.floor((yy+.5)*s/28).astype(int)
    cx=x+np.floor((xx+.5)*s/28).astype(int)
    row=(cy-yj)*28//sj; col=(cx-xj)*28//sj
    targets=np.clip(row*28+col,0,783)
    valid=body[z] & body[j,targets] & (row>=0)&(row<28)&(col>=0)&(col<28)&(cy>=0)&(cy<512)&(cx>=0)&(cx<512)
    gates=[valid]
    for f in features:
        g=np.zeros(784,bool)
        if valid.any():
            sim=np.einsum('ij,ij->i',f[z,valid],f[j,targets[valid]])
            g[valid]=sim>=np.median(sim)
        gates.append(g)
    return np.stack(gates)

@torch.inference_mode()
def predict(c):
    space()
    src=p.out/f'{c}.npz';p.check(src,pre[c])
    native=p.out/f'{c}_3d.npz';p.check(native,post[c])
    with np.load(src) as ar:raw=ar['bits'][0]
    base=p1.features/f'{c}.npy'; bp=p1.features/f'{c}_body.npy'
    for path in (base,bp):p.check(path,p1.manifest[str(path)])
    meta=p.read(base.with_suffix('.json'))
    assert meta['z_indices']==p.read(src.with_suffix('.json'))['z']
    assert np.all(np.diff(meta['z_indices'])==3)
    x=np.load(base,mmap_mode='r')
    body=np.load(bp)
    codes=[]
    for start in range(0,len(x),8):
        t=torch.from_numpy(x[start:start+8].astype(np.float32)).reshape(-1,28,28,768).permute(0,3,1,2).contiguous()
        codes.append(p1.embed(p1.head,t).reshape(-1,784,70))
    features=(unit(x.astype(np.float32)),unit(np.concatenate(codes)))
    boxes=meta['boxes']
    masks=np.repeat(raw[None],4,axis=0)
    changes=np.zeros((4,2),np.int64)
    for z in range(1,len(x)-1):
        if not raw[:,z].any():continue
        agree=pair(z,z-1,boxes,body,features) & pair(z,z+1,boxes,body,features)
        lookup=np.pad(agree,((0,0),(0,1)))
        grid=p1.inverse_grid(ids,dict(box=boxes[z],shape=[512,512]),mode='nearest',outside=784).astype(int)
        for oi in range(2):
            prev,cur,nxt=np.unpackbits(raw[oi,z-1:z+2],axis=-1)
            conflict=(cur!=prev)&(prev==nxt)
            if not cur.any() or not conflict.any():continue
            band=maximum_filter(cur,size=9)!=minimum_filter(cur,size=9)
            pixels=np.nonzero(conflict & band)
            for arm,g in enumerate(lookup,1):
                change=g[grid[pixels]]
                output=cur.copy()
                output[pixels]^=change
                masks[arm,oi,z]=np.packbits(output,axis=-1)
                changes[arm,oi]+=int(change.sum())
    for arm in range(4):
        for oi in range(2):masks[arm,oi]=p1.largest_volume(masks[arm,oi])
    with np.load(native) as ar:assert np.array_equal(ar['bits'][0],masks[0])
    dest=OUT/'predictions'/f'{c}.npz';np.savez_compressed(dest,masks=masks)
    return c,dict(sha256=p.sha(dest),z=meta['z_indices'],changed_before_cleanup=changes.tolist())

def score():
    ref={(r['case'],r['organ']):r for r in p.read(p.O/'per_case.json') if r['arm']=='direct_3d'}
    rows=[]
    for c,r in sorted(p.read(OUT/'seal.json')['cases'].items()):
        space()
        pred=OUT/'predictions'/f'{c}.npz';p.check(pred,r['sha256'])
        target=p.S/'round18/stageB/targets'/f'{c}.npz'
        meta=p.read(target.with_suffix('.json'))
        assert c in p.cases and meta['case']==c and meta['z_indices']==r['z']
        with (OUT/'label_reads.jsonl').open('a') as f:
            print(json.dumps(dict(case=c,path=str(target),purpose='DEV integrity verification and scoring')),file=f)
        p.check(target,meta['cache_sha256'])
        with np.load(target) as ar,np.load(pred) as pr:
            gt=ar['bits']; masks=pr['masks']
            for ai,name in enumerate(methods):
                for oi,organ in enumerate(labels):
                    m=masks[ai,oi]; y=gt[oi]
                    tp=int(np.bitwise_count(m&y).sum())
                    fp=int(np.bitwise_count(m&~y).sum()); fn=int(np.bitwise_count(y&~m).sum())
                    if ai==0:assert [tp,fp,fn]==[ref[c,organ][v] for v in ('tp','fp','fn')]
                    rows.append(dict(case=c,method=name,organ=organ,tp=tp,fp=fp,fn=fn,iou=100*tp/(tp+fp+fn) if tp+fp+fn else 100.))
    p.write(OUT/'per_case.json',rows)
    draws=np.random.default_rng(20261124).integers(0,128,(10000,128))
    summary={}
    for organ in labels:
        vals={n:np.array([r['iou'] for r in rows if r['organ']==organ and r['method']==n]) for n in methods}
        summary[organ]=dict(iou={n:v.mean() for n,v in vals.items()},contrasts={})
        for name in methods[:-1]:
            d=vals['P1']-vals[name]
            summary[organ]['contrasts'][name]=dict(delta=d.mean(),ci=np.quantile(d[draws].mean(1),[.005,.995]).tolist(),improved=int((d>0).sum()))
    p.write(OUT/'results.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        cases={}
        for c,r in pool.map(predict,sorted(p.cases)):
            cases[c]=r
            if len(cases)%32==0:print('predicted',len(cases),flush=True)
    p.write(OUT/'seal.json',dict(cases=cases,p1_sha256=p1.head_hash,code=p.sha(Path(__file__)),declaration=p.sha(OUT/'DECLARED.md')))
    score()
