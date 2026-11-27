import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import torch
import numpy as np

from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT))
from audit.p1_spleen_majority import run as vote
p1, p = vote.p1, vote.p
ks = (8,24,32,64,128,256,512,1024)
organs = ('liver','spleen')
prior_run = p.read(vote.OUT/'seal.json')
centres = {}
def space():
    if shutil.disk_usage(OUT).free < 15*2**30:
        raise RuntimeError('Free space below 15 GiB')

@torch.inference_mode()
def training_codes():
    xfile = ROOT/'audit/improve/B2_448_features.npy'
    p.check(xfile,p1.fit['feature_cache_sha256'])
    records = p.read(ROOT/'audit/naming/image_records.json')
    train = [i for i,r in enumerate(records) if r['split']=='train']
    assert len(train)==1869 and set(records[i]['patient'] for i in train)==set(p1.fit['train_patients'])
    features = np.load(xfile,mmap_mode='r')
    assert features.shape==(len(records),784,768)
    rng=np.random.default_rng(20261124)
    picks=[rng.choice(784,64,replace=False) for _ in train]
    parts=[]
    for start in range(0,len(train),32):
        batch=np.stack([features[i,idx] for i,idx in zip(train[start:start+32],picks[start:start+32])])
        encoded=p1.embed(p1.head,torch.from_numpy(batch).reshape(-1,8,8,768).permute(0,3,1,2).contiguous())
        parts.append(encoded.reshape(-1,70))
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)

def normalize(rows):
    norms=np.linalg.norm(rows,axis=1,keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms==0):
        raise ValueError('Undefined direction')
    return rows/norms

def assign(x,c):
    if metric=='cosine':
        return (x @ c.T).argmax(axis=1)
    return p1.distances(x,c).argmin(1)

def fit(codes):
    x=normalize(codes) if metric=='cosine' else codes
    for k in ks:
        space()
        rng=np.random.default_rng(0)
        c=x[rng.choice(len(x),k,replace=False)].copy()
        sums=np.zeros_like(c,dtype=np.float64)
        counts=np.zeros(k,dtype=np.int64)
        for epoch in range(8):
            order=rng.permutation(len(x))
            for start in range(0,len(order),4096):
                batch=x[order[start:start+4096]]
                ids=assign(batch,c)
                np.add.at(sums,ids,batch)
                counts+=np.bincount(ids,minlength=k)
                occupied=counts>0
                mean=sums[occupied]/counts[occupied,None]
                c[occupied]=normalize(mean) if metric=='cosine' else mean
        if metric=='cosine':
            assert np.max(abs(np.linalg.norm(c,axis=1)-1))<1e-5
        centres[k]=c
        np.save(OUT/f'centres_{k}.npy',c)
        print(metric,'centres',k,flush=True)

@torch.inference_mode()
def predict(case):
    space()
    rawfile=p.out/f'{case}.npz'
    p.check(rawfile,vote.raw_seal[case])
    with np.load(rawfile) as ar:
        direct=ar['bits'][0]
    n=direct.shape[1]
    base=p1.features/f'{case}.npy'
    p.check(base,p1.manifest[str(base)])
    meta=p.read(base.with_suffix('.json'))
    assert meta['z_indices']==prior_run['cases'][case]['z'] and n==len(meta['boxes'])
    tokens=np.load(base,mmap_mode='r')
    packed=np.zeros((len(ks),2,n,512,64),np.uint8)
    for z,box in enumerate(meta['boxes']):
        labelbits=direct[:,z]
        if not labelbits.any():continue
        codes=p1.embed(p1.head,torch.from_numpy(tokens[z].astype('float32')).reshape(1,28,28,768).permute(0,3,1,2).contiguous())
        codes=codes.reshape(-1,70)
        if metric=="cosine": codes=normalize(codes)
        native=p1.inverse_grid(vote.patch_numbers,dict(box=box,shape=[512,512]),mode='nearest',outside=-1).astype(np.int32)
        valid=native>=0
        pix=native[valid]
        areas=np.bincount(pix,minlength=784)
        visible=areas>0
        yes=[]
        for bits in labelbits:
            yes.append(2*np.bincount(native[valid & np.unpackbits(bits,axis=-1).astype(bool)],minlength=784)>areas)
        for j,k in enumerate(ks):
            ids=assign(codes,centres[k])
            total=np.bincount(ids[visible],minlength=k)
            for oi,y in enumerate(yes):
                winners=2*np.bincount(ids[y],minlength=k)>total
                if winners.any():
                    # Last lookup element corresponds to the outside-crop sentinel -1.
                    lookup=np.append(winners[ids],False)
                    packed[j,oi,z]=np.packbits(lookup[native],axis=-1)
    for j in range(len(ks)):
        for o in range(2):
            packed[j,o]=p1.largest_volume(packed[j,o])
    dest=OUT/'predictions'/f'{case}.npz'
    np.savez_compressed(dest,masks=packed)
    return case,p.sha(dest)

def evaluate():
    seal=p.read(OUT/'seal.json')
    rows=[]
    old={(r['case'],r['organ']):r for r in p.read(p.O/'per_case.json') if r['arm']=='direct_3d'}
    for case,h in sorted(seal['cases'].items()):
        space()
        pred=OUT/'predictions'/f'{case}.npz'
        p.check(pred,h)
        clean=p.out/f'{case}_3d.npz'
        p.check(clean,vote.clean_seal[case])
        target=p.S/'round18/stageB/targets'/f'{case}.npz'
        meta=p.read(target.with_suffix('.json'))
        assert meta['z_indices']==prior_run['cases'][case]['z'] and meta['case']==case and case in p.cases
        with (OUT/'label_reads.jsonl').open('a') as f:
            print(json.dumps(dict(case=case,path=str(target),purpose='DEV selection and scoring; derived cache integrity')),file=f)
        p.check(target,meta['cache_sha256'])
        with np.load(target) as gt,np.load(pred) as ar,np.load(clean) as orig:
            truth=gt['bits']
            masks=ar['masks']
            inputs=[orig['bits'][0],*masks]
            for ki,(k,candidates) in enumerate(zip((0,*ks),inputs)):
                for oi,organ in enumerate(organs):
                    y=truth[oi]; mask=candidates[oi]
                    tp=int(np.bitwise_count(mask & y).sum())
                    union=int(np.bitwise_count(mask | y).sum())
                    iou=100*tp/union if union else 100.
                    if k==0:assert abs(iou-old[case,organ]['iou'])<1e-9
                    rows.append(dict(case=case,fold=p.cases[case],k=k,organ=organ,iou=iou))
    p.write(OUT/'per_case.json',rows)
    order=sorted(p.cases)
    values=np.array([r['iou'] for r in rows]).reshape(len(order),1+len(ks),2)
    folds=np.array([p.cases[c] for c in order])
    selected={}; primary=np.empty((len(order),2)); secondary=primary.copy()
    for f in range(5):
        train=values[folds!=f]
        gains=(train[:,1:]-train[:,:1]).mean(axis=0)
        j=gains.min(axis=1).argmax(); jo=gains.argmax(axis=0)
        selected[f]=dict(shared=ks[j],organ_specific=[ks[v] for v in jo])
        primary[folds==f]=values[folds==f,j+1]
        for oi in range(2):secondary[folds==f,oi]=values[folds==f,jo[oi]+1,oi]
    boot=np.random.default_rng(20261124).integers(0,len(order),(10000,len(order)))
    results=dict(fixed={k:list(values[:,i].mean(axis=0)) for i,k in enumerate((0,*ks))},selected=selected)
    for key,v in [('shared',primary),('organ_specific',secondary)]:
        delta=v-values[:,0]
        results[key]=dict(iou=v.mean(axis=0).tolist(),delta=delta.mean(axis=0).tolist(),
                          ci=np.quantile(delta[boot].mean(axis=1),[.005,.995],axis=0).T.tolist(),
                          improved=(delta>0).sum(axis=0).tolist())
    p.write(OUT/'results.json',results)
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    folder=OUT
    with threadpool_limits(limits=2):
        codes=training_codes()
        for metric in ['euclidean','cosine']:
            OUT=folder/metric
            fit(codes)
            with ThreadPoolExecutor(3) as pool:
                records={}
                for case,h in pool.map(predict,sorted(p.cases)):
                    records[case]=h
                    if len(records)%32==0:print(metric,'predicted',len(records),flush=True)
            p.write(OUT/'seal.json',dict(cases=records,metric=metric,centres={k:p.sha(OUT/f'centres_{k}.npy') for k in ks},checkpoint=p1.head_hash,code=p.sha(Path(__file__)),declaration=p.sha(folder/'DECLARED.md')))
        p.write(folder/'predictions_seal.json',{m:p.sha(folder/m/'seal.json') for m in ['euclidean','cosine']})
        for metric in ['euclidean','cosine']:
            OUT=folder/metric
            evaluate()
