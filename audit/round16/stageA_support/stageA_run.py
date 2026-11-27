#!/usr/bin/env python3
"""Round16 Stage A only: label-free fits, names and every-third candidate scores."""
import os, sys, json, hashlib, shutil, time, zipfile, gzip, argparse, datetime, pathlib, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT=Path('/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO')
SCR=Path.home()/'stego_scratch/round16'; CACHE=SCR/'features_third'; OUT=SCR/'stageA'
ARCH=ROOT/'external_data/amos22/amos22.zip'; MIN_FREE=15.0; SAMPLE_N=1_000_000; KS=(8,12,16); ORGS=('liver','spleen'); THRS=(.50,.30,.10)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
torch.set_num_threads(2); torch.set_grad_enabled(False)
sys.path[:0]=[str(ROOT/'src'),str(SCR),str(ROOT/'audit/round13'),str(ROOT/'audit/final_pipeline_n3')]
from chaos_preprocessing import normalize_pixels, MEAN, STD
from geometry import to_canonical
from segment_ct import body_box, crop_image, image_tensor, inverse_grid, guided, largest
from PIL import Image


def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def free_gib(): return shutil.disk_usage(SCR).free/(1024**3)
def gate(unit):
    v=free_gib(); log=SCR/'timing/free_space.jsonl'
    with log.open('a') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'unit':unit,'free_GiB':v})+'\n')
    if v<MIN_FREE: raise RuntimeError(f'STOP: free space {v:.3f} GiB below 15 GiB before {unit}')
    return v
def atomic_json(p,obj):
    gate('write '+str(p)); p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.partial')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); os.replace(tmp,p)
def atomic_npy(p,a):
    gate('write '+str(p)); p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:np.save(f,a,allow_pickle=False)
    os.replace(tmp,p)
def atomic_npz(p,**arrays):
    gate('write '+str(p)); p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:np.savez(f,**arrays)
    os.replace(tmp,p)
def load_inputs():
    dev=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
    test=set((ROOT/'audit/round15/TEST.txt').read_text().split())
    assert len(dev)==128 and len(test)==80 and not dev&test
    census=json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records']
    rows=sorted([r for r in census if r['case_id'] in dev and r.get('eligible_header') and r.get('modality_from_readme')=='CT'],key=lambda r:r['case_id'])
    assert len(rows)==128 and {r['case_id'] for r in rows}==dev
    fold=json.loads((SCR/'fold_membership.json').read_text())['folds']
    assert set(fold)=={'0','1','2','3','4'}
    assert set(sum((list(v) for v in fold.values()),[]))==dev
    for f,ids in fold.items():
        assert len(ids)==len(set(ids)) and not set(ids)&test
    # Affine-derived canonical frame: row axis LPS anterior, column axis LPS left for every DEV case.
    orient=[]
    for r in rows:
        a=np.asarray(r['rule']['canonical_affine_lps'],float); row=a[:3,1]; col=a[:3,2]
        ok=bool(row[1]>0 and col[0]>0 and abs(row[1])>=abs(row).max()*.999 and abs(col[0])>=abs(col).max()*.999)
        orient.append((r['case_id'],ok))
    if not all(v for _,v in orient):raise RuntimeError('STOP: spleen patient-left/anterior orientation ambiguous in '+repr([x for x in orient if not x[1]]))
    return rows,fold,test

def validate_cache(rows):
    mp=CACHE/'ALL_DEV_CASES.json';m=json.loads(mp.read_text());assert len(m['cases'])==128 and m['labels_opened']==0
    bad=[];ns=0;body_n=0
    for r in rows:
        c=r['case_id'];e=m['cases'][c]
        for suffix,key in [('.npy','features_sha256'),('_body.npy','body_sha256'),('.json','metadata_sha256'),('_patchmeta.npy','patchmeta_sha256')]:
            p=CACHE/(c+suffix)
            if not p.is_file() or sha_file(p)!=e[key]:bad.append(str(p))
        x=np.load(CACHE/(c+'.npy'),mmap_mode='r');b=np.load(CACHE/(c+'_body.npy'),mmap_mode='r');g=np.load(CACHE/(c+'_patchmeta.npy'),mmap_mode='r')
        if x.dtype!=np.float16 or x.shape[1:]!=(784,768) or b.shape!=(x.shape[0],784) or g.shape!=(x.shape[0],784,3):bad.append(c+' shape')
        ns+=x.shape[0];body_n+=int(b.sum())
    if bad:raise RuntimeError('STOP: cache integrity failure '+repr(bad[:8]))
    return {'manifest_path':str(mp),'manifest_sha256':sha_file(mp),'cases':len(rows),'sampled_slices':ns,'body_patches':body_n,'all_case_hashes_verified':True,'labels_opened':0}

def load_archive_vol(z,r):
    member=r['source_zip_member']
    if not (member.startswith('amos22/imagesTr/') or member.startswith('amos22/imagesVa/')):raise RuntimeError('non-development image member blocked: '+member)
    blob=z.read(member);h=sha_bytes(blob);raw=gzip.decompress(blob)
    if sha_bytes(raw[:348])!=r['header_sha256']:raise RuntimeError('NIfTI header hash mismatch '+r['case_id'])
    nii=nib.Nifti1Image.from_bytes(raw);vol=to_canonical(nii.get_fdata(dtype=np.float32),r['rule'])
    if tuple(vol.shape)!=tuple(r['canonical_shape']):raise RuntimeError('shape changed '+r['case_id'])
    return vol,h

def sample_fold(rows,train_ids,fold_id):
    # Global flat patch IDs are ordered by sorted case, sampled uniformly w/o replacement using the declared PCG64 seed.
    seed=20261111+1000*int(fold_id);sizes=[];allids=[];off=0
    for r in rows:
        if r['case_id'] not in train_ids:continue
        body=np.load(CACHE/(r['case_id']+'_body.npy'),mmap_mode='r'); total=body.size
        inds=np.flatnonzero(body.reshape(-1)).astype(np.int64)+off
        sizes.append((r['case_id'],int(body.shape[0]),int(len(inds)),int(off),int(total)));allids.append(inds);off+=total
    allids=np.concatenate(allids)
    if len(allids)<SAMPLE_N:raise RuntimeError(f'STOP: fold {fold_id} has only {len(allids)} body patches, below exact 1,000,000')
    chosen=np.sort(np.random.Generator(np.random.PCG64(seed)).choice(allids,size=SAMPLE_N,replace=False))
    return seed,chosen,sizes,off

def extract_sample(rows,train_ids,chosen,total_tokens):
    sample=np.empty((SAMPLE_N,768),np.float32);pos=0;off=0
    for r in rows:
        if r['case_id'] not in train_ids:continue
        case=r['case_id'];feat=np.load(CACHE/(case+'.npy'),mmap_mode='r');total=feat.shape[0]*784
        lo=np.searchsorted(chosen,off,'left');hi=np.searchsorted(chosen,off+total,'left');sel=chosen[lo:hi]-off
        if len(sel):sample[pos:pos+len(sel)]=feat.reshape(-1,768)[sel].astype(np.float32);pos+=len(sel)
        off+=total
    if pos!=SAMPLE_N or off!=total_tokens:raise RuntimeError(f'sample extraction mismatch {pos} {off} {total_tokens}')
    return sample

def dist_matrix(x,c):
    return np.maximum(0.0,(x*x).sum(1,keepdims=True)+(c*c).sum(1)[None,:]-2.0*x@c.T)

def fit_phase(rows,folds):
    OUT.mkdir(parents=True,exist_ok=True);summary=[];t0=time.monotonic()
    timing=json.loads((SCR/'timing/first_fit_timing.json').read_text())
    for fid in range(5):
        gate(f'fold {fid} KMeans sample/fits')
        held=set(folds[str(fid)]);train=set(r['case_id'] for r in rows)-held;seed,chosen,sizes,total=sample_fold(rows,train,fid)
        fold_dir=OUT/'fits'/f'fold_{fid}';fold_dir.mkdir(parents=True,exist_ok=True)
        sp=fold_dir/'sample_flat_patch_ids.npy'
        if sp.exists():
            if sha_file(sp)!=sha_bytes(np.lib.format.header_data_from_array_1_0(np.asarray(chosen)).__repr__().encode()) and not np.array_equal(np.load(sp,mmap_mode='r'),chosen):raise RuntimeError('sample IDs mismatch')
        else:atomic_npy(sp,chosen)
        sample=extract_sample(rows,train,chosen,total)
        sample_path=SCR/'timing'/'first_fold_sample_1m.npy'
        sample_temp=SCR/'timing'/f'fold_{fid}_sample_temp.npy'
        if not sample_temp.exists():atomic_npy(sample_temp,sample)
        sample_sha=sha_file(sample_temp)
        if fid==0 and (sample_sha!=timing['sample_sha256']):raise RuntimeError('Fold0 1M sample differs from previously timed declared sample; stopping')
        temps=[]
        for k in KS:
            kp=fold_dir/f'K{k}_centers.npy';fp=fold_dir/f'K{k}_fit.json'
            if kp.exists() and fp.exists():
                rec=json.loads(fp.read_text())
                if rec.get('sample_sha256')!=sample_sha or rec.get('seed')!=seed or sha_file(kp)!=rec['centers_sha256']:raise RuntimeError('existing fit artifact mismatch '+str(kp))
                centers=np.load(kp,allow_pickle=False)
            else:
                if fid==0 and k==8:
                    if sha_file(sample_path)!=timing['sample_sha256'] or sha_file(SCR/'timing/first_fold_k8_centers.npy')!=timing['center_sha256']:raise RuntimeError('timed fit receipt mismatch')
                    centers=np.load(SCR/'timing/first_fold_k8_centers.npy',allow_pickle=False)
                    km_sec=timing['fit_seconds'];iters=timing['iterations'];reused=True
                else:
                    gate(f'fit fold {fid} K{k}');ts=time.monotonic()
                    with threadpool_limits(limits=2):km=KMeans(n_clusters=k,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',init='k-means++',random_state=seed,copy_x=False).fit(sample)
                    centers=km.cluster_centers_.astype(np.float32);km_sec=time.monotonic()-ts;iters=int(km.n_iter_);reused=False
                if centers.shape!=(k,768):raise RuntimeError('centre shape mismatch')
                atomic_npy(kp,centers)
                # Temperature is the median squared-distance gap of nearest and second nearest centre / log(4).
                gaps=np.empty(SAMPLE_N,np.float32)
                for st in range(0,SAMPLE_N,50000):
                    d=dist_matrix(sample[st:st+50000],centers);two=np.partition(d,1,axis=1)[:,:2];gaps[st:st+len(d)]=two[:,1]-two[:,0]
                temp=max(float(np.median(gaps))/math.log(4),1e-6)
                rec={'fold':fid,'K':k,'train_case_count':len(train),'heldout_case_count':len(held),'seed':seed,'sample_seed':seed,'sample_rule':'uniform without replacement from sorted train-case every-third-slice body patches; global token IDs ascending','sample_patches':SAMPLE_N,'sample_sha256':sample_sha,'sample_ids_sha256':sha_file(sp),'kmeans':{'n_init':3,'max_iter':100,'tol':1e-4,'algorithm':'lloyd','init':'k-means++','random_state':seed,'copy_x':False},'fit_seconds':km_sec,'iterations':iters,'reused_timed_fit':bool(fid==0 and k==8),'centers_sha256':sha_file(kp),'temperature_rule':'median (d_second_nearest_squared - d_nearest_squared) over same 1M fit sample / log(4), floor 1e-6','temperature':temp,'labels_opened':0,'train_ids_sha256':sha_bytes(('\n'.join(sorted(train))+'\n').encode()),'heldout_ids_sha256':sha_bytes(('\n'.join(sorted(held))+'\n').encode())}
                atomic_json(fp,rec)
            rec=json.loads(fp.read_text());temps.append(rec)
            print('FIT_DONE',fid,k,rec['fit_seconds'],rec['temperature'],rec['centers_sha256'],flush=True)
        summary.append({'fold':fid,'train_ids':sorted(train),'heldout_ids':sorted(held),'sample_seed':seed,'sample_ids_path':str(sp),'sample_ids_sha256':sha_file(sp),'fits':temps})
        atomic_json(OUT/'fold_membership_and_fits.json',{'folds':summary,'elapsed_seconds':time.monotonic()-t0,'labels_opened':0})
        del sample,chosen
    print('FIT_PHASE_COMPLETE',json.dumps({'folds':5,'fits':15,'seconds':time.monotonic()-t0,'free_GiB':free_gib()}),flush=True)

def load_model():
    import open_clip
    weight=SCR/'BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin'
    expected='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'
    if sha_file(weight)!=expected:raise RuntimeError('local BiomedCLIP weight digest mismatch')
    orig=open_clip.create_model_and_transforms
    open_clip.create_model_and_transforms=lambda *a,**kw:orig(*a,**{**kw,'pretrained':str(weight)})
    from modules import BiomedCLIPFeaturizer
    from types import SimpleNamespace
    net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False)
    model=net.full_model
    cfg=json.loads((ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json').read_text())
    from open_clip.tokenizer import HFTokenizer
    tok=HFTokenizer(cfg['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
    words=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air']
    liver_prompts=['an axial abdominal CT image showing the '+w for w in words]
    spleen_prompts=list(liver_prompts);spleen_prompts[1]='an axial CT image of the abdomen showing the spleen'
    with torch.inference_mode():
        t1=model.encode_text(tok(liver_prompts),normalize=True).cpu().numpy().astype(np.float32)
        t2=model.encode_text(tok(spleen_prompts),normalize=True).cpu().numpy().astype(np.float32)
    return model,{'words':words,'liver_prompts':liver_prompts,'spleen_prompts':spleen_prompts,'liver':t1[0],'spleen':t2[1]},sha_file(weight)

def read_fit(fold,k):return np.load(OUT/'fits'/f'fold_{fold}'/f'K{k}_centers.npy',allow_pickle=False),json.loads((OUT/'fits'/f'fold_{fold}'/f'K{k}_fit.json').read_text())
def naming_phase(rows,folds):
    model,text,weight_sha=load_model();by={r['case_id']:r for r in rows};allnames=[];t0=time.monotonic()
    for fid in range(5):
        train=set(by)-set(folds[str(fid)])
        for k in KS:
            gate(f'naming fold {fid} K{k}');dpath=OUT/'naming'/f'fold_{fid}'/f'K{k}';dpath.mkdir(parents=True,exist_ok=True)
            final=dpath/'naming.json'
            if final.exists():
                obj=json.loads(final.read_text());assert obj['centers_sha256']==sha_file(OUT/'fits'/f'fold_{fid}'/f'K{k}_centers.npy');allnames.append(obj);continue
            centers,fitrec=read_fit(fid,k);counts=np.zeros(k,np.int64);sx=np.zeros(k,np.float64);sy=np.zeros(k,np.float64);shu=np.zeros(k,np.float64)
            best=[[] for _ in range(k)];global_slice=0;all_body=0
            for case in sorted(train):
                feat=np.load(CACHE/(case+'.npy'),mmap_mode='r');body=np.load(CACHE/(case+'_body.npy'),mmap_mode='r');pm=np.load(CACHE/(case+'_patchmeta.npy'),mmap_mode='r')
                for si in range(feat.shape[0]):
                    bidx=np.flatnonzero(body[si]);
                    if len(bidx):
                        x=feat[si,bidx].astype(np.float32);d=dist_matrix(x,centers);asgn=d.argmin(1);m=pm[si,bidx].astype(np.float64)
                        bc=np.bincount(asgn,minlength=k);counts+=bc;all_body+=len(bidx)
                        for col,acc in [(0,sx),(1,sy),(2,shu)]:acc+=np.bincount(asgn,weights=m[:,col],minlength=k)
                        for c in range(k):
                            loc=np.flatnonzero(asgn==c)
                            if not len(loc):continue
                            ds=d[loc,c];q=min(200,len(loc));take=np.argpartition(ds,q-1)[:q]
                            cand=[(float(ds[j]),global_slice,int(bidx[loc[j]])) for j in take]
                            merged=best[c]+cand;merged.sort(key=lambda a:(a[0],a[1],a[2]));best[c]=merged[:200]
                    global_slice+=1
            if np.any(counts==0) or any(len(v)<200 for v in best):raise RuntimeError(f'empty cluster/insufficient N1 crops fold{fid} K{k}')
            means=np.stack([np.array([sx[c]/counts[c],sy[c]/counts[c],shu[c]/counts[c]]) for c in range(k)])
            areas=counts/counts.sum()
            liver_cands=[c for c in range(k) if means[c,0]<.5 and means[c,1]<.6 and 40<=means[c,2]<=180]
            n2_liver=min(liver_cands,key=lambda c:(-areas[c],c)) if liver_cands else None
            n2_spleen=None
            nearest_records=[];crop_emb=np.empty((k,200,512),np.float32);cluster_crop_keys=[]
            # global_slice indexes sorted training-case sampled slices; map it back to case and slice row.
            slice_map=[]
            for case in sorted(train):
                n=len(json.loads((CACHE/(case+'.json')).read_text())['z_indices']);slice_map.extend([(case,si) for si in range(n)])
            # Materialize the fixed nearest-200 patch identifiers and record exact tie order.
            for c in range(k):
                if len(best[c])<200:raise RuntimeError('N1 nearest list short')
                rowkeys=[]
                for rank,(dist,gs,patch) in enumerate(best[c]):
                    case,si=slice_map[gs];rowkeys.append({'rank':rank,'distance':dist,'global_slice_index':gs,'case_id':case,'slice_row':si,'patch_index':patch})
                nearest_records.append(rowkeys)
            atomic_json(dpath/'nearest200.json',{'fold':fid,'K':k,'rule':'nearest200 body-centre patches by squared Euclidean distance; ties distance, sorted training slice index, row-major patch','clusters':nearest_records})
            # Exact image tower crops, encoded per case to bound RAM.
            crop_items=[(c,r['rank'],r['case_id'],r['slice_row'],r['patch_index']) for c,rr in enumerate(nearest_records) for r in rr]
            by_case={}
            for item in crop_items:by_case.setdefault(item[2],[]).append(item)
            with zipfile.ZipFile(ARCH) as z:
                for case in sorted(by_case):
                    gate(f'N1 image-crop extraction {case} fold{fid} K{k}')
                    r=by[case];vol,_=load_archive_vol(z,r);meta=json.loads((CACHE/(case+'.json')).read_text());boxes=meta['boxes']
                    tensors=[];slots=[]
                    for c,rank,_,si,patch in by_case[case]:
                        row,col=divmod(patch,28);y0,x0,side=boxes[si];cy=y0+(row+.5)*side/28-.5;cx=x0+(col+.5)*side/28-.5
                        cyi=int(np.floor(cy+.5));cxi=int(np.floor(cx+.5));box=[cyi-56,cxi-56,112]
                        zi=meta['z_indices'][si];window=np.rint(normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
                        tensors.append(image_tensor(crop_image(window,box),224));slots.append((c,rank))
                        if len(tensors)==16:
                            with torch.inference_mode():emb=model.encode_image(torch.stack(tensors),normalize=True).cpu().numpy().astype(np.float32)
                            for slot,val in zip(slots,emb):crop_emb[slot[0],slot[1]]=val
                            tensors=[];slots=[]
                    if tensors:
                        with torch.inference_mode():emb=model.encode_image(torch.stack(tensors),normalize=True).cpu().numpy().astype(np.float32)
                        for slot,val in zip(slots,emb):crop_emb[slot[0],slot[1]]=val
                    del vol,tensors,slots
            averages=crop_emb.mean(1);averages/=np.maximum(np.linalg.norm(averages,axis=1,keepdims=True),1e-12)
            sims={};zvals={};n1={}
            for organ in ORGS:
                target=text[organ];sim=averages@target;sd=float(sim.std(ddof=0));z=(sim-sim.mean())/sd if sd>0 else np.zeros_like(sim)
                # Stable argmax; lower cluster ID wins exact ties.
                pick=int(np.flatnonzero(z==z.max())[0]);n1[organ]=pick;sims[organ]=sim.tolist();zvals[organ]=z.tolist()
            # Spleen N2 excludes the accepted N3 liver cluster, if liver was named.
            # If liver N3 abstains, no cluster has yet been named liver.
            n3_liver=n2_liver if n2_liver is not None and n1['liver']==n2_liver else None
            spl_cands=[c for c in range(k) if c!=n3_liver and means[c,0]>.5 and means[c,1]>.5 and 30<=means[c,2]<=200]
            n2_spleen=min(spl_cands,key=lambda c:(-areas[c],c)) if spl_cands else None
            n3={o:(n1[o] if n1[o]==({'liver':n2_liver,'spleen':n2_spleen}[o]) else None) for o in ORGS}
            reason={}
            for o in ORGS:
                n2v={'liver':n2_liver,'spleen':n2_spleen}[o]
                reason[o]='N2_no_candidate' if n2v is None else ('accepted_N1_equals_N2' if n3[o] is not None else 'abstained_N1_differs_from_N2')
            names={'fold':fid,'K':k,'train_ids':sorted(train),'heldout_ids':sorted(set(folds[str(fid)])),'centers_sha256':sha_file(OUT/'fits'/f'fold_{fid}'/f'K{k}_centers.npy'),'temperature':fitrec['temperature'],'N1':n1,'N2':{'liver':n2_liver,'spleen':n2_spleen},'N3':n3,'spleen_excluded_liver_cluster':n3_liver,'abstention_reason':reason,'N2_cluster_stats':[{'cluster':c,'body_patch_count':int(counts[c]),'area_fraction':float(areas[c]),'centroid_x':float(means[c,0]),'centroid_y':float(means[c,1]),'mean_patch_HU':float(means[c,2]),'liver_candidate':bool(means[c,0]<.5 and means[c,1]<.6 and 40<=means[c,2]<=180),'spleen_candidate_before_liver_exclusion':bool(means[c,0]>.5 and means[c,1]>.5 and 30<=means[c,2]<=200)} for c in range(k)],'text_cosine_by_cluster':sims,'text_z_by_cluster':zvals,'prompts':{'liver':'an axial abdominal CT image showing the liver','spleen':'an axial CT image of the abdomen showing the spleen','competing_words':['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air']},'nearest200_sha256':sha_file(dpath/'nearest200.json'),'mean_image_embeddings_sha256':None,'labels_opened':0}
            atomic_npy(dpath/'mean_image_embeddings.npy',averages.astype(np.float32));names['mean_image_embeddings_sha256']=sha_file(dpath/'mean_image_embeddings.npy')
            atomic_json(final,names);allnames.append(names)
            print('NAMING_DONE',fid,k,n1,{'liver':n2_liver,'spleen':n2_spleen},n3,flush=True)
    # sealed text vectors are constant; store once
    atomic_json(OUT/'naming'/'prompt_contract.json',{'words':text['words'],'liver_prompts':['an axial abdominal CT image showing the '+w for w in text['words']],'spleen_prompt_override':'an axial CT image of the abdomen showing the spleen','weight_sha256':weight_sha,'normalization':'image/text embeddings L2 normalized; average 200 image embeddings then L2 normalize; population z across K','crop':'112x112 native windowed; nearest integer centre; zero pad; resize224 bilinear antialias and BiomedCLIP mean/std once'})
    print('NAMING_PHASE_COMPLETE',len(allnames),'seconds',time.monotonic()-t0,flush=True)

def scores_phase(rows,folds):
    index=[];t0=time.monotonic()
    for fid in range(5):
      for k in KS:
        centers,fitrec=read_fit(fid,k);names=json.loads((OUT/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json').read_text());temp=float(fitrec['temperature'])
        for r in rows:
            c=r['case_id'];unit=OUT/'scores'/f'fold_{fid}'/f'K{k}'/f'{c}.npz';meta=unit.with_suffix('.json')
            if unit.exists() and meta.exists():
                info=json.loads(meta.read_text())
                if sha_file(unit)==info['sha256'] and info['centers_sha256']==sha_file(OUT/'fits'/f'fold_{fid}'/f'K{k}_centers.npy') and info['naming_sha256']==sha_file(OUT/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json'):
                    index.append(info);continue
                raise RuntimeError('existing score artifact hash mismatch: '+str(unit))
            gate(f'score/output case {c} fold{fid} K{k}')
            feat=np.load(CACHE/(c+'.npy'),mmap_mode='r');n=feat.shape[0];clusters=np.empty((n,784),np.uint8);ls=np.zeros((n,784),np.float16);ss=np.zeros((n,784),np.float16)
            for st in range(0,n,32):
                nb=min(32,n-st);x=feat[st:st+nb].reshape(-1,768).astype(np.float32);d=dist_matrix(x,centers);a=d.argmin(1).astype(np.uint8);w=np.exp(-(d-d.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True)
                clusters[st:st+nb]=a.reshape(nb,784)
                for organ,target in [('liver',ls),('spleen',ss)]:
                    cl=names['N3'][organ]
                    if cl is not None:target[st:st+nb]=w[:,int(cl)].reshape(nb,784).astype(np.float16)
            gate(f'write scores case {c} fold{fid} K{k}')
            atomic_npz(unit,cluster_ids=clusters.reshape(n,28,28),liver_soft=ls.reshape(n,28,28),spleen_soft=ss.reshape(n,28,28))
            info={'case_id':c,'fold':fid,'K':k,'slice_count':n,'z_indices':json.loads((CACHE/(c+'.json').read_text())['z_indices'],'') if False else None,'centers_sha256':sha_file(OUT/'fits'/f'fold_{fid}'/f'K{k}_centers.npy'),'naming_sha256':sha_file(OUT/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json'),'sha256':sha_file(unit),'dtype_soft':'float16','shape':[n,28,28],'labels_opened':0}
            # z_indices are metadata only and recorded for joining to all-slice inference later.
            info['z_indices']=json.loads((CACHE/(c+'.json')).read_text())['z_indices']
            atomic_json(meta,info);index.append(info)
            print('SCORED_IMAGE_ONLY',fid,k,c,n,flush=True)
    atomic_json(OUT/'scores'/'index.json',{'count':len(index),'records':index,'labels_opened':0,'seconds':time.monotonic()-t0})
    print('SCORE_PHASE_COMPLETE',len(index),'seconds',time.monotonic()-t0,flush=True)

def render_f1(soft,window,box,thr):
    rec={'box':box,'shape':[512,512]};softnative=inverse_grid(soft.astype(np.float32),rec,mode='bilinear',outside=0)
    pred=largest(guided(window,softnative)>=thr,np.ones((3,3),int));pred=ndi.binary_fill_holes(pred)
    yy,xx=np.mgrid[-3:4,-3:4];pred=ndi.binary_closing(np.pad(pred,3),structure=xx*xx+yy*yy<=9)[3:-3,3:-3]
    return pred.astype(np.uint8)

def regression_phase(rows,folds):
    by={r['case_id']:r for r in rows};samples=[];t0=time.monotonic();out=OUT/'regression'
    with zipfile.ZipFile(ARCH) as z:
      for fid in range(5):
        case=sorted(folds[str(fid)])[0];meta=json.loads((CACHE/(case+'.json')).read_text());si=len(meta['z_indices'])//2;zi=meta['z_indices'][si]
        samples.append({'fold':fid,'case_id':case,'slice_row':si,'z_index':zi,'selection_rule':'lexicographically first held-out case; middle every-third-slice row'})
        gate(f'regression source image {case} fold{fid}');vol,_=load_archive_vol(z,by[case]);window=np.rint(normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.;box=meta['boxes'][si]
        for k in KS:
          p=OUT/'scores'/f'fold_{fid}'/f'K{k}'/f'{case}.npz'
          with np.load(p,allow_pickle=False) as ar:
            for org,key in [('liver','liver_soft'),('spleen','spleen_soft')]:
              grid=ar[key][si]
              for thr in THRS:
                op=out/f'fold_{fid}_{case}_z{zi}_K{k}_{org}_thr{thr:.2f}.npy'
                if not op.exists():atomic_npy(op,render_f1(grid,window,box,thr))
        print('REGRESSION_DONE',fid,case,si,zi,flush=True)
    atomic_json(out/'sample_list.json',{'samples':samples,'K':KS,'thresholds':THRS,'organs':ORGS,'mask_shape':[512,512],'labels_opened':0,'selection_rule':'predeclared deterministic metadata-only sample'})
    print('REGRESSION_PHASE_COMPLETE','samples',len(samples),'seconds',time.monotonic()-t0,flush=True)

def seal_phase(rows,folds,cache_summary):
    # Verify every candidate score unit, centre, naming record and regression sample.
    outputs={};bad=[]
    for p in sorted(OUT.rglob('*')):
        if not p.is_file() or p.name in ('stageA_manifest.json','stageA_manifest.sha256'):continue
        rel=str(p.relative_to(OUT));outputs[rel]=sha_file(p)
    scoreidx=json.loads((OUT/'scores'/'index.json').read_text());expected=5*3*len(rows);assert scoreidx['count']==expected,(scoreidx['count'],expected)
    fits=json.loads((OUT/'fold_membership_and_fits.json').read_text());assert sum(len(x['fits']) for x in fits['folds'])==15
    nams=list((OUT/'naming').glob('fold_*/K*/naming.json'));assert len(nams)==15
    regs=list((OUT/'regression').glob('fold_*_K*_*.npy'));assert len(regs)==90
    for p in sorted((OUT/'scores').glob('fold_*/K*/*.npz')):
        mp=p.with_suffix('.json');info=json.loads(mp.read_text())
        if sha_file(p)!=info['sha256']:bad.append(str(p))
    if bad:raise RuntimeError('seal validation failed '+repr(bad[:5]))
    source_files=[ROOT/'audit/final_pipeline_n3/segment_ct.py',ROOT/'audit/final_pipeline_n3/name_clusters.py',ROOT/'audit/naming/stage_a.py',ROOT/'audit/improve/postprocess.py',ROOT/'audit/round13/geometry.py',ROOT/'audit/round13/legacy_geometry.py',ROOT/'src/modules.py',ROOT/'src/chaos_preprocessing.py',ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json']
    source_hashes={str(p.relative_to(ROOT)):sha_file(p) for p in source_files}
    declaration_hashes={str(p.relative_to(ROOT)):sha_file(p) for p in [ROOT/'audit/round16/DECLARED.md',ROOT/'audit/round16/DECLARED_AMENDMENT.md',ROOT/'audit/round16/EXECUTION_CLARIFICATION.md',ROOT/'audit/round15/SPLIT_MANIFEST.json',ROOT/'audit/round15/DECLARED.md',ROOT/'audit/round15/DECLARED_AMENDMENT_2.md']}
    source_hashes[str((SCR/'stageA_run.py'))]=sha_file(SCR/'stageA_run.py')
    input_image_hashes={r['case_id']:json.loads((CACHE/(r['case_id']+'.json')).read_text())['image_member_sha256'] for r in rows}
    manifest={'schema_version':1,'stage':'A image-only candidate seal; selection/all-slice pass pending separate Stage B approval','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'declaration_sha256':declaration_hashes,'source_sha256':source_hashes,'backbone_weight_sha256':'52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be','feature_cache_manifest_sha256':cache_summary['manifest_sha256'],'feature_cache_integrity':cache_summary,'input_image_archive_member_sha256':input_image_hashes,'feature_reproduction_check_sha256':sha_file(SCR/'timing/check_cached_features_quantized.json'),'fold_manifest_sha256':sha_file(SCR/'fold_membership.json'),'development_case_count':len(rows),'development_case_ids':[r['case_id'] for r in rows],'test_case_ids_used':[],'folds':folds,'K_values':KS,'thresholds_for_regression_only':THRS,'sample':{'patch_count':SAMPLE_N,'seed_by_fold':'20261111 + 1000*fold','rule':'uniform without replacement among body-eligible patch token IDs from training cases, every-third slices; sampled flat patch IDs saved per fold'},'naming':'N1/N2/N3 as declared; N1 uses 200 nearest body patches per centre; spleen N2 excludes the N3-accepted liver cluster (if any) per “already named liver”; N3 agreement else zero score','outputs_sha256':outputs,'output_count':len(outputs),'score_unit_count':scoreidx['count'],'fit_count':15,'naming_count':len(nams),'regression_mask_count':len(regs),'labels_opened':0,'stage_b_started':False,'all_slice_inference_started':False,'test_cases_accessed':False,'free_space_GiB_at_seal':free_gib(),'declared_test_case_access_not_performed':True,'preseal_implementation_stops':['N1 image allowlist initially omitted imagesVa; stopped before opening that member, corrected allowlist to imagesTr/imagesVa.','First score attempt used flattened patch-row count as slice batch end; stopped before writing a score unit, corrected and reran from sealed fits/names.']}
    atomic_json(OUT/'stageA_manifest.json',manifest);digest=sha_file(OUT/'stageA_manifest.json')
    gate('write global Stage A seal sidecar');(OUT/'stageA_manifest.sha256').write_text(digest+'  stageA_manifest.json\n')
    # Verify all manifest digests one final time.
    for rel,h in outputs.items():
        if sha_file(OUT/rel)!=h:raise RuntimeError('post-seal output hash mismatch '+rel)
    print('STAGE_A_SEALED',digest,'outputs',len(outputs),'scores',scoreidx['count'],'fits',15,'names',15,'regression_masks',90,'free_GiB',free_gib(),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['fit','name','scores','regression','seal']);a=ap.parse_args()
    gate('start phase '+a.phase);rows,folds,test=load_inputs();cache_summary=validate_cache(rows)
    if a.phase=='fit':fit_phase(rows,folds)
    elif a.phase=='name':naming_phase(rows,folds)
    elif a.phase=='scores':scores_phase(rows,folds)
    elif a.phase=='regression':regression_phase(rows,folds)
    elif a.phase=='seal':seal_phase(rows,{k:sorted(v) for k,v in folds.items()},cache_summary)
if __name__=='__main__':main()
