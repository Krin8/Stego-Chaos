import json,sys,time,statistics,shutil
from pathlib import Path
import torch,numpy as np
from torch.nn import functional as F
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'round24/stageb_v3'))
from infer_heldout import base,sel,maps,features_and_keys
assert torch.backends.mps.is_available()
assert shutil.disk_usage(sel.SBASE).free>15*2**30
fold=2
case=sorted(sel.DEV-set(sel.FOLDS[str(fold)]))[0]
seal=json.loads((sel.AUD/'RUN24_TRAINING_SEAL.json').read_text())
cfg=json.loads((sel.ROOT/'src_eagle/configs/ct_seed0_full.json').read_text())
cfg['_root']=str(sel.ROOT)
cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
windows=np.load(sel.SBASE/'windowed_everythird'/f'{case}.npy',mmap_mode='r')
idx=np.linspace(0,len(windows)-1,8,dtype=int)
results={}
with torch.inference_mode():
 for arm in ('W','R'):
    meta,_=base.load_case(arm,case,verify_hash=True)
    images=[]
    for i in idx:
        w=windows[i].astype(np.float32)/65535.
        if arm=='W':crop=base.crop(w,meta['boxes'][i])
        else:
            y,x,b,r=meta['rectangles'][i];crop=w[y:b,x:r]
        images.append(base.img_tensor(crop))
    batch=torch.stack(images);centers,infos=maps.load_centers(arm,fold)
    data={};times={}
    for device in ('cpu','mps'):
        extractor=base.KeyExtractor(cfg,device)
        heads,_=maps.load_heads(arm,fold,seal,device)
        def run():
            t,key=features_and_keys(extractor,batch.to(device))
            return {b:(F.normalize(t,dim=1) if b==0 else heads[b](t,key)).permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768) for b in sel.SNAPS}
        run()
        times[device]=[]
        for rep in range(3):
            start=time.perf_counter();data[device]=run()
            if device=='mps':torch.mps.synchronize()
            times[device].append(time.perf_counter()-start)
        extractor.close();del extractor,heads
    rows=[]
    for b in sel.SNAPS:
        for k in sel.KS:
            ids=[];scores=[]
            for device in ('cpu','mps'):
                a,d=maps.kmeans_assign(data[device][b],centers[b,k],return_distances=True)
                ids.append(a);logits=-d/infos[b,k]['temperature'];logits-=logits.max(1,keepdims=True)
                p=np.exp(logits);p/=p.sum(1,keepdims=True)
                naming=sel.NAMING_LOOKUP[fold,arm,b,k]['N_dense']
                scores.append(p[:,[naming[o] for o in sel.ORGS]].astype(np.float16))
            rows.append(dict(batch=b,K=k,ids=int((ids[0]!=ids[1]).sum()),patches=len(ids[0]),soft_differences=int((scores[0]!=scores[1]).sum())))
    results[arm]=dict(seconds=times,rows=rows,ratio=statistics.median(times['cpu'])/statistics.median(times['mps']))
    print(arm, times, 'hard mismatches',sum(r['ids'] for r in rows),flush=True)
(out/'RESULTS.json').write_text(json.dumps(dict(case=case,fold=fold,z=[meta['z_indices'][i] for i in idx],results=results,label_opens=0,scope='feature extraction plus six head outputs including transfer to CPU; warm runs',torch=str(torch.__version__)),indent=2)+'\n')
