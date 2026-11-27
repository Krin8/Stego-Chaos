"""Round 12 amended image-only inference. A native slice is the checkpoint unit."""
import time
from functools import lru_cache
from sklearn.cluster import KMeans
from v31_amended import *

access=guard(False)
assert read(OUT/'STAGE_A_RESUME_AUTHORIZATION.json')['stage_a_nonlabel_inputs_resident']
for n in ('DECLARED','DECLARED_AMENDMENT'):
    assert sha(OUT/(n+'.md'))==(OUT/(n+'.sha256')).read_text().split()[0]
assert not (OUT/'DENSE_STAGE_A_SEAL.json').exists()
dest=OUT/'predictions';dest.mkdir(exist_ok=True)
audit=ROOT/'audit';nine=audit/'round9';seven=audit/'round7';naming=audit/'naming'
sm=read(nine/'STAGE_A_SEAL_AMENDED.json')
nm=read(naming/'stageA_manifest.json')
assert sha(naming/'stageA_manifest.json')==(naming/'stageA_manifest.sha256').read_text().split()[0]
auth={}
def verify(path,expected):
    actual=sha(path)
    assert actual==expected,(path,actual,expected)
    auth[str(path)]=actual
    return path
def old9(rel):
    return verify(nine/rel,sm['files'][rel])
def named(rel):return verify(naming/rel,nm['output_sha256'][rel])
def feature_path(seq):
    rel={'CT':'V12_features.npy','T1DUAL':'mri/T1DUAL/original/V12_features.npy','T2SPIR':'mri/T2SPIR/repaired/V12_features.npy'}[seq]
    p=audit/'round5/phaseB'/rel
    expected=next(v for k,v in sm['reused'].items() if Path(k).resolve()==p.resolve())
    return verify(p,expected)
weights=ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin'
verify(weights,'52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be')
for f in ['common.py','v31_amended.py']:verify(OUT/'reference_code'/('audit__round12__'+f),sm['files'][f])
model=Model()
groups={};input_images={};parity={};orgs=['liver','right_kidney','left_kidney','spleen']
ct_ts=[.50,.40,.30,.25,.20,.15]
def image_for(r,seq):
    path=Path(r['image'] if seq=='CT' else r['dicom'])
    if str(path) not in input_images:input_images[str(path)]=sha(path)
    if seq=='CT':
        with Image.open(path) as im:return np.array(im,np.float32)/65535.
    return (normalize if seq=='T1DUAL' else normalize_repaired)(path)[0]
def ct_fit(rr,feat):
    folder=dest/'v12_fit';folder.mkdir(exist_ok=True)
    geom=np.load(named('body_patch_geometry.npy'),mmap_mode='r')
    xy=np.load(named('patch_centres_xy.npy'),mmap_mode='r')
    previous=read(seven/'FINAL_MANIFEST.json')
    texts=torch.from_numpy(np.load(verify(seven/'text_embeddings.npy',previous['files']['text_embeddings.npy'])))
    @lru_cache(maxsize=16)
    def plane(i):return image_for(rr[i],'CT')
    # Execute the original fitting / naming block, up to (not including) its prediction writer.
    if not (folder/'k8_s0/fit.json').exists():
        p=seven/'stage_a.py'
        code=p.read_text()
        start=code.index('  t0=time.monotonic();folder=d/')
        end=code.index('  arr=np.lib.format.open_memmap',start)
        import textwrap
        env=dict(globals(),d=folder,fit=list(range(len(rr))),test=list(range(len(rr))),seed=0,res=448,rr=rr,
                 feat=feat,geom=geom,xy=xy,net=model.net,texts=texts,embed={},plane=plane)
        exec(compile(textwrap.dedent(code[start:end]),str(p),'exec'),env)
    v=read(folder/'k8_s0/fit.json')
    assert len(v['fit_patient_ids'])==20
    b=read(named('transductive_s0_naming.json'))
    assert len(b['fit_patient_ids'])==20
    bc=np.load(verify(audit/'final_pipeline_n3/all20_seed0_centers.npy',b['centers_source_sha256']))
    fs=audit/'improve/B2_448_features.npy'
    verify(fs,read(ROOT/'audit/round12/partial_b12_manifest.json')['inputs']['audit/improve/B2_448_features.npy'])
    return {'B12':(np.load(fs,mmap_mode='r'),bc,b['temperature'],b['N3']['selected_cluster']),
            'V12':(feat,np.load(folder/'k8_s0/centers.npy'),v['temperature'],v['N3'])}
def finalize(mask):
    return finish(largest(mask,np.ones((3,3),int)))
def dense_field(prob,im,r,res,shift):
    inv=(lambda x:inverse_shift(x,r,res,'bilinear')) if shift else (lambda x:inverse_grid(x,r,'bilinear',0))
    return [guided(im,inv(prob[:,:,wi])) for wi in ([0] if len(prob.shape)==3 and r.get('modality','CT')=='CT' else [0,2,1])]
def binary(fields,r,t,seq):
    if r.get('flags',{}).get('constant') or r.get('flags',{}).get('empty_body'):
        return np.zeros((1 if seq=='CT' else 4,*r['shape']),bool)
    liver=finalize(fields[0]>=t)
    if seq=='CT':return liver[None]
    rk,lk=side_components(fields[1]>=t,r['body_bbox'],True)
    return np.stack([liver,finish(rk),finish(lk),finalize(fields[2]>=t)])
for seq in ['CT','T1DUAL','T2SPIR']:
    base='amended/'+seq+'_448/'
    rr=read(old9(base+'records.json')); feat=np.load(feature_path(seq),mmap_mode='r')
    saved_text=np.load(old9(base+'ensemble_text.npy'))
    # Reuse authenticated ensemble vectors exactly rather than re-encoding text.
    model.texts[(seq,'base')]=torch.from_numpy(saved_text)
    sub=dest/seq;sub.mkdir(exist_ok=True);thresholds=ct_ts if seq=='CT' else [.3,.4,.5,.6]
    sc=[1.] if seq=='CT' else [.25,.5,1.,2.]
    cells=[(f'{mode}_s{s:g}_t{t:g}',mode,s,t) for mode in (['base','shift','B12','V12'] if seq=='CT' else ['base']) for s in sc for t in thresholds]
    pid=lambda r:str(r.get('patient_id',r.get('patient')))
    patients=sorted({pid(r) for r in rr},key=int)
    assert len(patients)==20 and len(feat)==len(rr)
    groups[seq]=dict(records=str(nine/(base+'records.json')),cells=cells,patients=patients,organs=orgs[:1] if seq=='CT' else orgs,slices=len(rr))
    if seq=='CT':
        fits=ct_fit(rr,feat);groups[seq]['N3']={a:dict(cluster=k,fit_abstentions=int(k is None),abstained_patients=len(patients)*int(k is None),abstained_slices=len(rr)*int(k is None)) for a,(_,_,_,k) in fits.items()}
    parity[seq]=[]
    for start in range(0,len(rr),8):
        ids=list(range(start,min(start+8,len(rr))))
        # Recompute chunks on retry only if incomplete; masks are atomically installed per slice.
        if all((sub/f'{i:04}.npz').exists() for i in ids) and start!=0:continue
        ims=[image_for(rr[i],seq) for i in ids]
        f=np.asarray(feat[ids],np.float32)
        ps={s:model.probability(f,seq,scale_factor=s).reshape(len(ids),28,28,15) for s in sc}
        if seq=='CT':
            inp=torch.stack([image_tensor(crop_image(im,rr[i]['box']),448) for im,i in zip(ims,ids)])
            shifted=model.shifted_grid(inp,ps,seq)[1.]
        for j,i in enumerate(ids):
            r=rr[i];im=ims[j];fields={}
            for s in sc:
                for mode,prob in [('base',ps[s][j])]+([('shift',shifted[j])] if seq=='CT' else []):
                    fields[mode,s]=dense_field(prob,im,r,448,mode=='shift')
            if seq=='CT':
                for mode,(ff,cc,temp,k) in fits.items():
                    if k is None:fields[mode,1.]=[np.zeros(im.shape,np.float32)];continue
                    ds=distances(ff[i] if mode=='B12' else np.asarray(ff[i],np.float32),cc)
                    w=np.exp(-(ds-ds.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True)
                    fields[mode,1.]=[guided(im,inverse_grid(w[:,k].reshape(28,28),r,'bilinear',0))]
            masks=np.stack([binary(fields[mode,s],r,t,seq) for _,mode,s,t in cells])
            if i==0:
                for mode,prob in [('base',ps[1.][j])]+([('shift',shifted[j])] if seq=='CT' else []):
                    idx=next(k for k,(_,m,s,t) in enumerate(cells) if (m,s,t)==(mode,1.,.5))
                    ref=predict(prob,im,r,seq,448,mode=='shift',.5)[1,:masks.shape[1]]
                    assert np.array_equal(ref,masks[idx]),(seq,mode)
                    parity[seq].append(mode)
            target=sub/f'{i:04}.npz'
            if not target.exists():
                tmp=target.with_suffix('.tmp')
                with tmp.open('wb') as handle:np.savez_compressed(handle,bits=np.packbits(masks,axis=-1))
                os.replace(tmp,target)
        if start%80==0:print(seq,start+len(ids),'/',len(rr),now(),flush=True)
    print('Finished',seq,flush=True)
dump(dest/'groups.json',groups)
dump(dest/'access.json',dict(stage='A',raw_labels=0,reads=access,expected_inputs=auth,images=input_images,parity=parity))
paths=[p for p in dest.rglob('*') if p.is_file()]
for p in [OUT/'DECLARED.md',OUT/'DECLARED_AMENDMENT.md',OUT/'dense_stage_a.py',OUT/'prototype_stage_a.py',OUT/'calibration.py',OUT/'common.py',OUT/'v31_amended.py']:paths.append(p)
dump(OUT/'DENSE_STAGE_A_SEAL.json',dict(sealed=now(),declaration=sha(OUT/'DECLARED.md'),amendment=sha(OUT/'DECLARED_AMENDMENT.md'),files={str(p.relative_to(OUT)):sha(p) for p in paths},raw_label_opens=0))
print('SEALED',sha(OUT/'DENSE_STAGE_A_SEAL.json'),flush=True)
