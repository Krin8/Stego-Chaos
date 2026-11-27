from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import shutil
import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from audit.p1_cosine_comparison import run as cc
from audit.round24.build_n1_image_embeddings import frozen_image_ops, base
p1,p=cc.p1,cc.p
ks=(8,32)
cases=sorted(p.cases)
geoms=p1.features
windows=p.S/'round24/windowed_everythird'
folder=ROOT/'audit/p1_cosine_comparison/cosine'
seal=p.read(folder/'seal.json')
p.check(folder/'seal.json',p.read(folder.parent/'predictions_seal.json')['cosine'])
centres={}
for k in ks:
    path=folder/f'centres_{k}.npy'
    p.check(path,seal['centres'][str(k)])
    centres[k]=np.load(path)

def prepare():
    codes=cc.normalize(cc.training_codes())
    temps={}
    for k in ks:
        s=codes@centres[k].T
        top=np.partition(s,-2,axis=1)[:,-2:]
        temps[k]=max(float(np.median(top[:,1]-top[:,0])/np.log(4)),1e-6)
    return temps

def top(scores,ids):
    # Include ties at cutoff and sort with the global ID as a secondary key.
    eligible=np.arange(len(ids))
    if len(ids)>200:
        eligible=eligible[scores>=np.partition(scores,-200)[-200]]
    order=np.lexsort((ids[eligible],-scores[eligible]))[:200]
    ix=eligible[order]
    return scores[ix],ids[ix]

def get_candidates():
    folds={}; offsets={}; rows=[]
    candidates={k:[[] for _ in range(k)] for k in ks}
    for ci,case in enumerate(cases):
        b=geoms/f'{case}.npy'; mask=geoms/f'{case}_body.npy'
        for path in (b,mask):p.check(path,p1.manifest[str(path)])
        feat=np.load(b,mmap_mode='r'); body=np.load(mask)
        meta=p.read(b.with_suffix('.json'))
        offsets[case]=len(rows)
        rows.extend((case,z,box) for z,box in enumerate(meta['boxes']))
        codes=[]
        for start in range(0,len(feat),8):
            x=torch.from_numpy(feat[start:start+8].astype(np.float32)).reshape(-1,28,28,768).permute(0,3,1,2).contiguous()
            codes.append(p1.embed(p1.head,x).reshape(-1,70))
        visible=np.flatnonzero(body.ravel()); gids=visible+offsets[case]*784
        x=cc.normalize(np.concatenate(codes)[visible])
        for k in ks:
            s=x@centres[k].T
            for c in range(k):
                v,idx=top(s[:,c],gids)
                candidates[k][c].append((v,idx))
    for fold in range(5):
        train=[i for i,c in enumerate(cases) if p.cases[c]!=fold]
        for k in ks:
            nearest=[]
            for cluster in candidates[k]:
                vals,idx=zip(*(cluster[i] for i in train))
                _,ids=top(np.concatenate(vals),np.concatenate(idx))
                assert len(ids)==200 and all(p.cases[rows[v//784][0]]!=fold for v in ids)
                nearest.append(ids)
            folds[fold,k]=np.stack(nearest)
    np.savez_compressed(OUT/'nearest.npz',**{f'f{f}_k{k}':v for (f,k),v in folds.items()})
    return folds,rows

def crop_names(folds,rows):
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(4)
    modeldir=next((p.S/'round16').glob('BiomedCLIP*'))
    contract=p.read(ROOT/'audit/round16/stageA_sealed/naming/prompt_contract.json')
    p.check(modeldir/'open_clip_pytorch_model.bin',contract['weight_sha256'])
    model=base.load_local_visual({'paths':{'backbone_folder':str(modeldir)}}).visual.to(device).eval()
    crop,tensor,_=frozen_image_ops()
    keys=np.unique(np.concatenate([v.ravel() for v in folds.values()]))
    vecs=np.empty((len(keys),512),np.float32)
    print('crops',len(keys),'device',device,flush=True)
    cached={}
    for start in range(0,len(keys),16):
        block=keys[start:start+16]; inputs=[]
        for key in block:
            g,patch=divmod(int(key),784)
            case,z,(y,x,s)=rows[g]
            if case not in cached:cached[case]=np.load(windows/f'{case}.npy',mmap_mode='r')
            a,b=divmod(patch,28)
            iy=int(np.floor(y+(a+.5)*s/28));ix=int(np.floor(x+(b+.5)*s/28))
            # Windowed CT cache uses the frozen quantized intensities.
            im=crop(cached[case][z],[iy-56,ix-56,112]).astype(np.float32)/65535.
            inputs.append(tensor(im,224))
        with torch.inference_mode():
            v=model(torch.stack(inputs).to(device))
            vecs[start:start+len(block)]=torch.nn.functional.normalize(v.float(),dim=-1).cpu().numpy()
        if start%512==0:print('encoded',start+len(block),flush=True)
    np.savez_compressed(OUT/'crop_vectors.npz',ids=keys,embeddings=vecs)
    txt=ROOT/'audit/round24/N1_TEXT_VECTORS.npy'
    p.check(txt,'d53aace13ebd3cf68fd11e5649b55fc67a60fd9d09307c0633277f17c2f9f35a')
    text=np.load(txt)
    names={}
    for (f,k),idx in folds.items():
        means=cc.normalize(vecs[np.searchsorted(keys,idx)].mean(axis=1))
        s=means@text.T
        sd=s.std(axis=0)
        z=np.divide(s-s.mean(axis=0),sd,out=np.zeros_like(s),where=sd>0)
        names[f,k]=z[:,[0,15]].argmax(axis=0).tolist()
        np.save(OUT/f'N1_z_f{f}_k{k}.npy',z)
    return names

def predict(case):
    assert shutil.disk_usage(OUT).free>=15*2**30
    b=geoms/f'{case}.npy'
    tok=np.load(b,mmap_mode='r')
    meta=p.read(b.with_suffix('.json'))
    window=np.load(windows/f'{case}.npy',mmap_mode='r')
    mask=np.zeros((2,3,2,len(tok),512,64),np.uint8)
    for z,box in enumerate(meta['boxes']):
        x=torch.from_numpy(tok[z].astype(np.float32)).reshape(1,28,28,768).permute(0,3,1,2).contiguous()
        codes=cc.normalize(p1.embed(p1.head,x).reshape(-1,70))
        im=window[z].astype('float32')/65535; rec=dict(box=box,shape=[512,512])
        for j,k in enumerate(ks):
            s=codes@centres[k].T; ids=s.argmax(1)
            soft=np.exp((s-s.max(axis=1,keepdims=True))/temps[k]);soft/=soft.sum(axis=1,keepdims=True)
            native=p1.inverse_grid(ids.reshape(28,28),rec,mode='nearest',outside=-1)
            for oi,c in enumerate(names[p.cases[case],k]):
                mask[j,0,oi,z]=np.packbits(native==c,axis=-1)
                mask[j,1,oi,z]=np.packbits(p1.refine(soft[:,c].reshape(28,28),im,rec,p1.cfg),axis=-1)
    for j in range(2):
        for oi in range(2):mask[j,2,oi]=p1.largest_volume(mask[j,1,oi])
    dest=OUT/'predictions'/f'{case}.npz'
    np.savez_compressed(dest,masks=mask)
    return case,dict(sha256=p.sha(dest),z=meta['z_indices'])

def score():
    seal=p.read(OUT/'seal.json'); results=[]
    for case,rec in sorted(seal['cases'].items()):
        dest=OUT/'predictions'/f'{case}.npz';p.check(dest,rec['sha256'])
        target=p.S/'round18/stageB/targets'/f'{case}.npz'
        meta=p.read(target.with_suffix('.json'))
        assert case in p.cases and meta['case']==case and meta['z_indices']==rec['z']
        with (OUT/'label_reads.jsonl').open('a') as log:print(json.dumps({'case':case,'path':str(target),'purpose':'DEV scoring and integrity'}),file=log)
        p.check(target,meta['cache_sha256'])
        with np.load(target) as gt,np.load(dest) as pr:
            ys=gt['bits']; masks=pr['masks']
            for j,k in enumerate(ks):
                for ai,arm in enumerate(['hard','F1','F1+3D']):
                    for oi,organ in enumerate(['liver','spleen']):
                        y=ys[oi];m=masks[j,ai,oi];tp=int(np.bitwise_count(m&y).sum());u=int(np.bitwise_count(m|y).sum())
                        results.append(dict(case=case,k=k,arm=arm,organ=organ,iou=100*tp/u if u else 100.))
    p.write(OUT/'per_case.json',results)
    summary={f'{k} {arm}':{organ:float(np.mean([a['iou'] for a in results if a['k']==k and a['arm']==arm and a['organ']==organ])) for organ in ['liver','spleen']} for k in ks for arm in ['hard','F1','F1+3D']}
    p.write(OUT/'results.json',summary);print(summary,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):
        temps=prepare()
        folds,rows=get_candidates()
        names=crop_names(folds,rows)
        p.write(OUT/'naming.json',{f'f{f}_K{k}':v for (f,k),v in names.items()})
        torch.set_num_threads(1)
        with ThreadPoolExecutor(4) as pool:records=dict(pool.map(predict,cases))
        p.write(OUT/'seal.json',dict(cases=records,temperatures=temps,checkpoint=p1.head_hash,centres={k:seal['centres'][str(k)] for k in ks},naming=p.sha(OUT/'naming.json'),code=p.sha(Path(__file__)),declaration=p.sha(OUT/'DECLARED.md')))
        score()
