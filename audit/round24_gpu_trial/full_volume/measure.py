import hashlib,json,sys,time,zipfile,shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'round24/stageb_v3'))
from infer_heldout import base,sel,maps,features_and_keys,roi,checked
fold=2
selection=checked(sel.OUT/'selections/fold_2.json')
cases=sorted(selection['training_cases'])[:3]
assert set(cases)<=sel.DEV and not set(cases)&(sel.TEST|set(sel.FOLDS['2']))
seal=json.loads((sel.AUD/'RUN24_TRAINING_SEAL.json').read_text())
cfg=json.loads((sel.ROOT/'src_eagle/configs/ct_seed0_full.json').read_text());cfg['_root']=str(sel.ROOT)
cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
scratch=sel.SBASE/'gpu_trial_full_volumes';scratch.mkdir(exist_ok=True)
sel.OUT=out  # Route actual archive-open receipts into this separate diagnostic.
assert torch.backends.mps.is_available()
def gate():assert shutil.disk_usage(scratch).free>15*2**30
def write(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
receipt={};timings={};configs={}
for arm in sel.ARMS:
    pick=selection['selected'][arm]
    configs[arm]=[(pick['snapshot'],pick['K']),(200,16) if arm=='W' else (1000,48)]
with torch.inference_mode(),zipfile.ZipFile(sel.ARCH) as z:
 for case in cases:
    gate()
    meta=sel.HEADER[case];raw=sel.gzip.decompress(z.read(sel.IMAGE_MEMBER[case]))
    assert hashlib.sha256(raw[:348]).hexdigest()==meta['header_sha256']
    vol=base.to_canonical(sel.nib.Nifti1Image.from_bytes(raw).get_fdata(dtype=np.float32),meta['rule']);del raw
    win=np.rint(np.clip((vol+150)/400,0,1)*65535).astype(np.uint16);n=len(win)
    for arm in sel.ARMS:
        boxes=[base.body_box(im.astype(np.float32)/65535) for im in win] if arm=='W' else [roi(hu) for hu in vol]
        centers,info=maps.load_centers(arm,fold)
        for dev in ['cpu','mps']:
            gate();ext=base.KeyExtractor(cfg,dev);heads,_=maps.load_heads(arm,fold,seal,dev)
            fields={c:np.empty((n,28,28,2),np.float16) for c in configs[arm]}
            start=time.monotonic()
            for i in range(0,n,8):
                images=[]
                for j in range(i,min(i+8,n)):
                    im=win[j].astype(np.float32)/65535
                    if arm=='W':crop=base.crop(im,boxes[j])
                    else:
                        y,x,b,r=boxes[j];crop=im[y:b,x:r]
                    images.append(base.img_tensor(crop))
                t,key=features_and_keys(ext,torch.stack(images).to(dev))
                for c in fields:
                    b,k=c; code=F.normalize(t,dim=1) if b==0 else heads[b](t,key)
                    code=code.permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768)
                    _,dist=maps.kmeans_assign(code,centers[c],return_distances=True)
                    logits=-dist/info[c]['temperature'];logits-=logits.max(1,keepdims=True)
                    prob=np.exp(logits);prob/=prob.sum(1,keepdims=True)
                    names=sel.NAMING_LOOKUP[fold,arm,b,k]['N_dense']
                    fields[c][i:i+8]=prob[:,[names[o] for o in sel.ORGS]].reshape(-1,28,28,2)
            ext.close();del ext,heads
            for (b,k),soft in fields.items():
                target=scratch/f'{case}_{arm}_{b}_{k}_{dev}.npz';outputs={}
                for ch,o in enumerate(sel.ORGS):
                    thr=selection['configs'][f'{arm}_b{b}_K{k}']['L1'][o]['threshold_selected']
                    pred=np.empty(win.shape,bool)
                    for i in range(n):
                        f=sel.rendering.field(soft[i,:,:,ch].astype(np.float32),win[i].astype(np.float32)/65535,boxes[i],family='whole' if arm=='W' else 'roi')
                        pred[i]=sel.rendering.post_guided(f,thr)
                    outputs[o]=np.packbits(sel.lcc3(pred),axis=-1)
                np.savez_compressed(target,**outputs);receipt[str(target)]=sel.sha(target)
            timings[f'{case}_{arm}_{dev}']=time.monotonic()-start
            print(case,arm,dev,n,'complete',flush=True)
write(out/'PREDICTION_SEAL.json',receipt)
rows=[]
with zipfile.ZipFile(sel.ARCH) as z:
 for case in cases:
    gate();sel.ACTIVE_LABEL,sel.ACTIVE_FOLD=sel.LABEL_MEMBER[case],fold
    try:blob=z.read(sel.ACTIVE_LABEL)
    finally:sel.ACTIVE_LABEL=sel.ACTIVE_FOLD=None
    label=sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob));header=sel.HEADER[case]
    assert tuple(label.shape)==tuple(header['rule']['shape']) and np.allclose(label.affine,header['rule']['affine_ras'],atol=1e-4,rtol=0)
    gt=base.to_canonical(np.asarray(label.dataobj),header['rule'])
    for arm,cc in configs.items():
        for b,k in cc:
            masks={}
            for dev in ['cpu','mps']:
                p=scratch/f'{case}_{arm}_{b}_{k}_{dev}.npz';assert sel.sha(p)==receipt[str(p)]
                with np.load(p) as d:masks[dev]={o:np.unpackbits(d[o],axis=-1).astype(bool) for o in sel.ORGS}
            for o in sel.ORGS:
                truth=gt==sel.IDS[o];r=dict(case=case,slices=len(gt),arm=arm,b=b,K=k,organ=o,changed=int(np.count_nonzero(masks['cpu'][o]!=masks['mps'][o])))
                for dev in masks:
                    m=masks[dev][o];u=np.count_nonzero(m|truth);r[dev]=100*np.count_nonzero(m&truth)/u if u else 100.
                rows.append(r)
write(out/'RESULTS.json',{'cases':cases,'rows':rows,'timings_seconds_two_configs':timings,'label_opens':len(cases),'predictions_sha256':sel.sha(out/'PREDICTION_SEAL.json')})
