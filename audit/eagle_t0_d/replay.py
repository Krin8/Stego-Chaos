from readout import *
from src_eagle.modules import EagleHead
from src_eagle.utils import load_config
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

old=ROOT/'audit/eagle_t0'
for source in ['common.py','readout.py']:
    assert sha(track(old/source))==sha(track(OUT/source))
for source in ['snapshot_readout.py','../eagle_fix/baseline_spread.py']:
    track(old/source)
for source in read(old/'implementation_seal.json')['files']:
    track(source)
plan,records,target,score=context()
ids=plan['anchors']
keys=array('audit/eagle_diag/sample_keys.npy')
lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
needed=sorted(set(ids+plan['randoms']))
assert len(set(ids))==200 and all(records[i]['split']=='train' for i in needed)
cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'))
def codes(run,b,record):
    path=track(old/run/f'batch{b:04d}.pt')
    assert sha(path)==record['checkpoint_sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['batch']==b
    m=EagleHead(cfg).eval().requires_grad_(False)
    m.load_state_dict(state['state_dict'],strict=True)
    anchors={i:j for j,i in enumerate(ids)}
    x=np.empty((200,784,512),np.float32)
    with torch.no_grad():
        for st in range(0,len(needed),4):
            batch=needed[st:st+4]
            k=torch.from_numpy(np.stack([keys[lookup[i]] for i in batch])).reshape(-1,28,28,2304).permute(0,3,1,2)
            z=m.embed(k).permute(0,2,3,1).reshape(-1,784,512).numpy()
            for i,v in zip(batch,z):
                if i in anchors:x[anchors[i]]=v
    return x
cases=[('T-C_seed0',250),('T-C_seed0',300),('T-C_seed1',300),('T-C_seed1',500),('T-B_seed0',250),('T-B_seed0',300),('frozen',0)]
results={}; grids={}
def metric(r):return 100*r['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']
for run,b in cases:
    name=f'{run}_{b}'
    orig=read(old/run/f'batch{b:04d}_readout.json' if run!='frozen' else ROOT/'audit/eagle_fix/baseline_seed0.json')
    if run=='frozen':
        tokens=array('audit/improve/B2_448_features.npy')
        x=np.stack([tokens[i] for i in ids])
    else:x=codes(run,b,orig)
    r=fit_readout(x,0,score,name);del x
    g=np.load(OUT/(name+'_grids.npy'));grids[name]=g
    c=np.array(r['train_confusion']); bg,lv=c.T
    stats=[]
    for k in range(9):
        stats.append(dict(k=k,patches=int((g==k).sum()),bg=bg[k],liver=lv[k],precision=lv[k]/max(1,c[k].sum()),recall=lv[k]/lv.sum(),iou=lv[k]/(lv.sum()+bg[k])))
    results[name]=dict(original=metric(orig),replay=metric(r),identical_grid=r['grids_sha256']==orig['grids_sha256'],subset=r['optimal']['clusters'],clusters=stats,best=int(np.argmax([s['iou'] for s in stats[:8]])))
    dump('results.json',results);print(name,metric(orig),metric(r),flush=True)
    if abs(metric(r)-metric(orig))>0.1:raise SystemExit('UNVERIFIED: reproduction tolerance exceeded')
pairs={}
for i,j in [(0,1),(2,3),(4,5)]:
    a,b=[list(results)[n] for n in [i,j]]
    left,right=grids[a],grids[b]
    joint=np.bincount((8*left+right).ravel(),minlength=64).reshape(8,8)
    _,perm=linear_sum_assignment(-joint)
    k=results[a]['best'];h=results[b]['best']
    oldc=results[a]['clusters'][k];newc=results[b]['clusters'][perm[k]]
    changed=perm[k]!=h or max(abs(oldc[m]-newc[m]) for m in ['precision','recall'])>=.05
    ari=adjusted_rand_score(left.ravel(),right.ravel())
    pairs[a+' to '+b]=dict(ari=ari,mapping=perm,changed=bool(changed),decision='partition-driven' if ari<.7 and changed else 'head-driven',overlap=joint)
dump('pairs.json',pairs)
