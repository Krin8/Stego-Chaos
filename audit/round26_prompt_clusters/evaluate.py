import sys, json, hashlib, shutil, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
O=Path(__file__).resolve().parent
A=O.parent
S=Path.home()/'stego_scratch'
sys.path.insert(0,str(A/'round18'))
import rendering
torch.set_num_threads(1)
def read(p): return json.loads(p.read_text())
def sha(p):
    if p.stat().st_flags & 0x40000000: raise RuntimeError(f'Offline file required {p}')
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj): p.write_text(json.dumps(obj,indent=2)+'\n')
def check(p,h):
    if sha(p)!=h: raise RuntimeError(str(p))
D=S/'round18/dense_v2'
V=S/'round18/v12_features'
vm=read(V/'MANIFEST.json')
dm=read(A/'round18/DENSE_V2_MANIFEST.json')
folds=read(S/'round16_v2/fold_membership.json')['folds']
cases={c:int(f) for f,cs in folds.items() for c in cs}
assert set(cases)==set((A/'round15/DEVELOPMENT.txt').read_text().split()) and len(cases)==128
selected=[read(A/f'round18/selections/fold_{i}.json') for i in range(5)]
for f,v in enumerate(selected): assert set(v['heldout_cases'])==set(folds[str(f)])
out=O/'predictions'
out.mkdir(exist_ok=True)
arms=['direct','frozen_hard','trained_hard','frozen_blend','trained_blend']
def initialize():
    global proj,text
    p=next((S/'round16').glob('Biomed*/open_clip_pytorch_model.bin'))
    check(p,'52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be')
    proj=torch.load(p,weights_only=True,mmap=True)['visual.head.proj.weight']
    p=D/'CT_ensemble_embeddings.npy'
    check(p,dm['embeddings_sha256'])
    text=torch.from_numpy(np.load(p))
def predict(c):
    if shutil.disk_usage(O).free<15*2**30: raise RuntimeError('Space floor')
    f=cases[c]; receipt=D/'receipts'/f'{c}.json'
    check(receipt,dm['receipts'][receipt.name]); meta=read(receipt)
    n=len(meta['z_indices']); path=out/f'{c}.npz'
    rec=path.with_suffix('.json')
    if rec.exists():
        check(path,read(rec)['sha256']);return
    key=f'whole/{c}.npy'
    check(V/key,vm['files'][key]);check(D/key,meta['files'][key])
    feats=np.load(V/key,mmap_mode='r')
    dense=np.load(D/key,mmap_mode='r')[0]
    win=np.load(S/'round24/windowed_everythird'/f'{c}.npy',mmap_mode='r')
    assert win.dtype==np.uint16 and len(win)==n
    th=[selected[f]['selected']['D1-shift']['organs'][o] for o in ['liver','spleen']]
    assert all(v['scale']==.5 for v in th)
    ids=[]; hashes={}
    for batch in [0,1000]:
        p=S/f'round24/candidate_cluster_maps_v2/fold_{f}/W/{c}/batch{batch:04d}_K32.npy'
        rp=p.with_suffix('.json');check(rp,rp.with_suffix('.json.sha256').read_text().split()[0])
        rr=read(rp);check(p,rr['new_map_sha256']);assert (rr['fold'],rr['case'],rr['batch'],rr['K'])==(f,c,batch,32)
        ids.append(np.load(p));hashes[str(batch)]=rr['new_map_sha256']
    packed=np.zeros((len(arms),2,n,512,64),np.uint8)
    err=0.
    with torch.inference_mode():
        for z,box in enumerate(meta['whole_boxes']):
            x=torch.from_numpy(feats[z].astype('float32'))
            prob=(F.normalize(F.linear(x,proj),dim=-1)@text.T*(dm['clip_logit_scale']*.5)).softmax(-1).numpy()
            d=dense[z];err=max(err,float(abs(prob[:,:2]-d[::2,::2].reshape(-1,2)).max()))
            # Numerical check for raw V12 projection and patch registration.
            assert err<1e-4,(c,z,err)
            image=win[z].astype('float32')/65535
            fields=[d]
            for j,grid in enumerate(ids):
                q=grid[z].ravel()
                sums=np.zeros((32,15));np.add.at(sums,q,prob)
                avg=sums/np.maximum(np.bincount(q,minlength=32),1)[:,None]
                words=avg.argmax(1)
                labels=words[q].reshape(28,28)
                native=rendering.inverse_grid(labels.astype('float32'),{'box':box,'shape':[512,512]},mode='nearest',outside=14)
                for oi in range(2):packed[j+1,oi,z]=np.packbits(native==oi,axis=-1)
                conf=(avg[:,:2]*(words[:,None]==np.arange(2)))[q].reshape(28,28,2).astype('float32')
                fields.append(.8*d+.2*conf.repeat(2,0).repeat(2,1))
            for ai,field in zip([0,3,4],fields):
                for oi in range(2):
                    g=rendering.field(field[:,:,oi],image,box,'whole',True)
                    thr=th[oi]['threshold']
                    if g.max()>=thr:
                        packed[ai,oi,z]=np.packbits(rendering.post_guided(g,thr),axis=-1)
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as stream: np.savez_compressed(stream,bits=packed)
    tmp.replace(path)
    write(rec,dict(case=c,fold=f,z=meta['z_indices'],map_hashes=hashes,max_prompt_error=err,sha256=sha(path),arms=arms))
    print('predicted',c,flush=True)
def cleanup(c):
    path=out/f'{c}.npz'; check(path,read(path.with_suffix('.json'))['sha256'])
    with np.load(path) as ar:bits=ar['bits'][[0,3,4]]
    for ai in range(3):
        for oi in range(2):
            packed=bits[ai,oi]
            nonempty=np.nonzero(packed.any(axis=(1,2)))[0]
            if not len(nonempty):continue
            ys=np.nonzero(packed.any(axis=(0,2)))[0]
            xs=np.nonzero(packed.any(axis=(0,1)))[0]
            box=tuple(slice(int(v[0]),int(v[-1])+1) for v in (nonempty,ys,xs))
            crop=np.unpackbits(packed[box],axis=-1)
            lab,n=ndimage.label(crop,np.ones((3,3,3),bool))
            sizes=np.bincount(lab.ravel());sizes[0]=0
            packed[box]=np.packbits(lab==sizes.argmax(),axis=-1)
    target=out/f'{c}_3d.npz'
    with target.open('wb') as stream:np.savez_compressed(stream,bits=bits)
    return c,sha(target)

def score():
    seal=read(O/'predictions_seal.json');clean_hash=read(O/'cleanup_seal.json')
    r18=read(A/'round18/RESULTS_SAMPLED.json')
    ref={(r['case'],r['organ']):r for r in r18['per_case'] if r['arm']=='D1-shift'}
    rows=[];names=arms+[a+'_3d' for a in [arms[i] for i in [0,3,4]]]
    for c,f in sorted(cases.items()):
        pp=out/f'{c}.npz';check(pp,seal[c]);meta=read(pp.with_suffix('.json'))
        g=S/'round18/stageB/targets'/f'{c}.npz'; gr=read(g.with_suffix('.json'))
        assert gr['case']==c and gr['z_indices']==meta['z']
        with (O/'label_reads.jsonl').open('a') as log:print(json.dumps({'case':c,'fold':f,'purpose':'held-out scoring and cache integrity','path':str(g),'z':meta['z']}),file=log)
        check(g,gr['cache_sha256'])
        with np.load(g) as ar:y=ar['bits']
        clean_path=out/f'{c}_3d.npz';check(clean_path,clean_hash[c])
        with np.load(pp) as ar:bits=ar['bits']
        with np.load(clean_path) as ar:clean=ar['bits']
        for ai,method in enumerate(names):
            for oi,organ in enumerate(['liver','spleen']):
                mask=bits[ai,oi] if ai<5 else clean[ai-5,oi]; gt=y[oi]
                tp=int(np.bitwise_count(mask & gt).sum());fp=int(np.bitwise_count(mask).sum())-tp;fn=int(np.bitwise_count(gt).sum())-tp
                if method=='direct':assert [tp,fp,fn]==ref[c,organ]['counts'][:3],(c,organ,tp,fp,fn,ref[c,organ]['counts'])
                rows.append(dict(case=c,arm=method,organ=organ,fold=f,tp=tp,fp=fp,fn=fn,iou=100*tp/(tp+fp+fn) if tp+fp+fn else 100))
    write(O/'per_case.json',rows)
    rng=np.random.default_rng(20261124);boot=rng.integers(0,128,(10000,128));summary={}
    for name in names:
        summary[name]={}
        for organ in ['liver','spleen']:
            def vals(arm):return np.array([r['iou'] for r in rows if r['organ']==organ and r['arm']==arm])
            v=vals(name);controls={'vs_direct':'direct'}
            if 'trained' in name:controls['vs_frozen']=name.replace('trained','frozen')
            if '_3d' in name:controls['vs_direct_3d']='direct_3d'
            item={'mean_iou':v.mean()}
            for contrast,control in controls.items():
                diff=v-vals(control);item[contrast]=[diff.mean(),*np.quantile(diff[boot].mean(1),[.005,.995])]
            summary[name][organ]=item
    write(O/'results.json',summary);print(json.dumps(summary,indent=1))
if __name__=='__main__':
    if sys.argv[1]=='predict':
        initialize()
        with ThreadPoolExecutor(4) as pool:list(pool.map(predict,sorted(cases)))
        write(O/'predictions_seal.json',{c:sha(out/f'{c}.npz') for c in cases})
    elif sys.argv[1]=='cleanup':
        with ThreadPoolExecutor(3) as pool:write(O/'cleanup_seal.json',dict(pool.map(cleanup,sorted(cases))))
    else:score()
