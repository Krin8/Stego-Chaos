"""Image-only all-slice readout after five verified selections. No label reader."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage as ndi

sys.path.insert(0,str(Path(__file__).resolve().parent))
import select_stageb as sel
from audit.round24 import cluster_map_readout as maps
base=sel.base
out=sel.OUT
data=sel.SCR/'all_slice'
organs=sel.ORGS

def require(ok,reason):
    if not ok:raise RuntimeError(str(reason))

def save_json(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
    os.replace(tmp,path)
    h=sel.sha(path)
    path.with_suffix('.json.sha256').write_text(h+'  '+path.name+'\n')
    return h

def checked(path):
    require(sel.sha(path)==path.with_suffix('.json.sha256').read_text().split()[0],path)
    return json.loads(path.read_text())

def roi(hu):
    yy,xx=np.ogrid[-5:6,-5:6]
    body=ndi.binary_fill_holes(sel.rendering.largest(ndi.binary_opening(hu>-500,structure=yy**2+xx**2<=25),ndi.generate_binary_structure(2,1)))
    y,x=np.nonzero(body)
    if not len(y):return [0,0,*hu.shape]
    b,r=int(y.max()+1),int(x.max()+1)
    return [int(np.floor(y.min()+.30*(b-y.min()))),int(np.floor(x.min()+.45*(r-x.min()))),b,r]

def features_and_keys(extractor,batch):
    extractor.captured.clear()
    t=extractor.model.visual.trunk.get_intermediate_layers(batch,n=1,reshape=True,norm=True)[0]
    keys=torch.cat([extractor.captured[i] for i in (9,10,11)],dim=-1).transpose(1,2).reshape(-1,2304,28,28).contiguous()
    # Cached tokens were serialized at fp16 before entering the residual head.
    return F.normalize(t,dim=1).to(torch.float16).float(),keys

def render(cfg,hard,soft,windows,boxes,arm,fold,case,selection,directory):
    snap,k=cfg
    sel.gate(f'render {fold}/{case}/{arm}/b{snap}/K{k}')
    assert case in sel.FOLDS[str(fold)]
    n=len(windows); family='whole' if arm=='W' else 'roi'
    block=selection['configs'][f'{arm}_b{snap}_K{k}']
    chosen=selection['selected'][arm]; selected=chosen['snapshot']==snap and chosen['K']==k
    arrays={'cluster_ids':hard}
    for ch,org in enumerate(organs):
        thr=block['L1'][org]['threshold_selected']
        raw=np.empty((n,512,512),bool)
        fixed=np.empty_like(raw) if selected and thr!=.30 else None
        for i in range(n):
            image=windows[i].astype(np.float32)/65535.
            field=sel.rendering.field(soft[i,:,:,ch].astype(np.float32),image,boxes[i],family=family)
            raw[i]=sel.rendering.post_guided(field,thr)
            if fixed is not None:fixed[i]=sel.rendering.post_guided(field,.30)
        packed=np.packbits(sel.lcc3(raw),axis=-1)
        arrays[org]=packed
        if selected:
            arrays[org+'_fixed030']=packed if fixed is None else np.packbits(sel.lcc3(fixed),axis=-1)
            arrays[org+'_soft']=soft[...,ch]
    p=directory/f'{arm}_b{snap}_K{k}.npz';tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(tmp,p)
    return {'path':str(p),'sha256':sel.sha(p),'selected_teacher':selected,'arm':arm,'batch':snap,'K':k}

def run_case(zf,case,fold,selection,extractor,heads,centers,infos):
    to=data/f'fold_{fold}'/case
    to.mkdir(parents=True,exist_ok=True)
    ix=out/'all_slice_cases'/f'{case}.json';ix.parent.mkdir(exist_ok=True)
    if ix.exists():
        r=checked(ix)
        require(len(r['outputs'])==36 and all(sel.sha(i['path'])==i['sha256'] for i in r['outputs']),ix)
        return r
    assert case in sel.DEV and case not in sel.TEST and case in sel.FOLDS[str(fold)]
    member=sel.IMAGE_MEMBER[case]
    blob=zf.read(member)
    source=hashlib.sha256(blob).hexdigest()
    raw=sel.gzip.decompress(blob); del blob
    header=sel.HEADER[case]
    require(hashlib.sha256(raw[:348]).hexdigest()==header['header_sha256'],case)
    nii=sel.nib.Nifti1Image.from_bytes(raw)
    vol=base.to_canonical(nii.get_fdata(dtype=np.float32),header['rule'])
    del nii,raw
    n=len(vol);require(tuple(vol.shape)==tuple(header['canonical_shape']),case)
    win=np.rint(np.clip((vol+150.)/400.,0,1)*65535.).astype(np.uint16)
    rows=list(range(0,n,3));unsampled=[i for i in range(n) if i%3]
    box_by_arm={};outputs=[]
    for arm in sel.ARMS:
        meta,_=base.load_case(arm,case,verify_hash=True)
        require(source==meta.get('image_member_sha256',meta.get('image_sha256')),case+' image hash')
        boxes=[base.body_box(x.astype(np.float32)/65535.) for x in win] if arm=='W' else [roi(x) for x in vol]
        require(meta['z_indices']==rows and [boxes[i] for i in rows]==meta['boxes' if arm=='W' else 'rectangles'],case+' geometry')
        box_by_arm[arm]=boxes
        configs=[(b,k) for b in sel.SNAPS for k in sel.KS]
        hard={cfg:np.empty((n,28,28),np.uint8) for cfg in configs}
        soft={cfg:np.empty((n,28,28,2),np.float16) for cfg in configs}
        for cfg in configs:
            h,s,_=sel.get_config(case,fold,arm,*cfg)
            hard[cfg][rows]=h.reshape(-1,28,28);soft[cfg][rows]=s
        for j in range(0,len(unsampled),8):
            sel.gate(f'features {fold}/{case}/{arm}/{j}')
            zz=unsampled[j:j+8]; ims=[]
            for i in zz:
                image=win[i].astype(np.float32)/65535.
                if arm=='W':crop=base.crop(image,boxes[i])
                else:
                    y,x,b,r=boxes[i];crop=image[y:b,x:r]
                ims.append(base.img_tensor(crop))
            t,key=features_and_keys(extractor,torch.stack(ims).to('mps'))
            for b in sel.SNAPS:
                z=(F.normalize(t,dim=1) if b==0 else heads[arm][b](t,key))
                code=z.permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768)
                for k in sel.KS:
                    cfg=b,k
                    ids,dist=maps.kmeans_assign(code,centers[arm][cfg],return_distances=True)
                    names=sel.NAMING_LOOKUP[(fold,arm,b,k)]['N_dense']
                    logits=-dist/float(infos[arm][cfg]['temperature']);logits-=logits.max(axis=1,keepdims=True)
                    prob=np.exp(logits,dtype=np.float32);prob/=prob.sum(axis=1,keepdims=True,dtype=np.float32)
                    hard[cfg][zz]=ids.reshape(-1,28,28)
                    soft[cfg][zz]=prob[:,[names[o] for o in organs]].reshape(-1,28,28,2).astype(np.float16)
        # Bound RAM for 512x512 connected components to two configurations at once.
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(render,c,hard[c],soft[c],win,boxes,arm,fold,case,selection,to) for c in configs]
            outputs.extend(job.result() for job in jobs)
        del hard,soft
    r={'fold':fold,'case':case,'scope':'all slices','slices':n,'boxes':box_by_arm,'image_sha256':source,'stageA_seal_sha256':sel.SEAL_SHA,'selection_sha256':sel.sha(out/'selections'/f'fold_{fold}.json'),'readout_code_sha256':sel.sha(__file__),'helper_sha256':sel.sha(sel.AUD/'cluster_map_readout.py'),'device':'mps','cached_every_third':'sealed CPU maps','assignment_and_render_device':'cpu','gpu_amendment_sha256':sel.sha(out/'DECLARED_GPU_HANDOFF.md'),'code_dtype':'float32','soft_dtype':'float16','numpy':np.__version__,'torch':str(torch.__version__),'outputs':outputs,'heldout_labels_opened':0}
    save_json(ix,r)
    print('HELDOUT_PREDICTIONS',fold,case,n,flush=True)
    return r

def main():
    sel.gate('all-slice preflight')
    sel.verify_static()
    bound=checked(sel.STAGE_A/'STAGEA_V3_SEAL.json')
    for p,h in bound['sha256'].items():require(sel.sha(p)==h,p)
    choices=[checked(out/'selections'/f'fold_{f}.json') for f in range(5)]
    seal=json.loads((sel.AUD/'RUN24_TRAINING_SEAL.json').read_text())
    cfg=json.loads((sel.ROOT/'src_eagle/configs/ct_seed0_full.json').read_text())
    cfg['_root']=str(sel.ROOT);cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    require(torch.backends.mps.is_available(),'Apple MPS unavailable')
    amendment=out/'DECLARED_GPU_HANDOFF.md'
    require(sel.sha(amendment)==amendment.with_suffix('.md.sha256').read_text().split()[0],amendment)
    extractor=base.KeyExtractor(cfg,'mps')
    print('ALL_SLICE_DEVICE mps backbone and head; CPU clustering and rendering',flush=True)
    cases={};teachers={}
    assert not sel.ARCH.stat().st_flags & 0x40000000
    try:
        with torch.inference_mode(),zipfile.ZipFile(sel.ARCH) as zf:
            for fold,selection in enumerate(choices):
                heads={};centers={};infos={}
                for arm in sel.ARMS:
                    heads[arm],_=maps.load_heads(arm,fold,seal,'mps')
                    centers[arm],infos[arm]=maps.load_centers(arm,fold)
                for case in sorted(sel.FOLDS[str(fold)]):
                    sel.gate('heldout inference '+case)
                    r=run_case(zf,case,fold,selection,extractor,heads,centers,infos)
                    cases[case]=sel.sha(out/'all_slice_cases'/f'{case}.json')
                    teachers[case]=[v for v in r['outputs'] if v['selected_teacher']]
                    require(len(teachers[case])==2,case)
    finally:extractor.close()
    require(set(cases)==sel.DEV,'incomplete global coverage')
    for c in cases:
        r=checked(out/'all_slice_cases'/f'{c}.json')
        require(all(sel.sha(x['path'])==x['sha256'] for x in r['outputs']),c)
    h=save_json(out/'HELDOUT_GLOBAL_SEAL.json',{'stageA_sha256':sel.SEAL_SHA,'cases':cases,'teachers':teachers,'selection_hashes':[sel.sha(out/'selections'/f'fold_{f}.json') for f in range(5)],'heldout_label_opens':0,'test_and_mri_label_opens':0})
    print('SEALED_ALL_SLICE',h,flush=True)
if __name__=='__main__':main()
