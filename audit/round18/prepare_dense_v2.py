"""Correct ROI extraction and prepare all declared dense candidates, no labels."""
from runtime import *
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--timing-only',action='store_true');args=ap.parse_args()
OUT=SCR/'dense_v2';OUT.mkdir(exist_ok=True)
for sub in ['roi_features','whole','roi','receipts']: (OUT/sub).mkdir(exist_ok=True)
def save_array(p,a):
    gate('save '+str(p)); tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f: np.save(f,a,allow_pickle=False)
    os.replace(tmp,p);return sha(p)
r17manifest=json.loads((ROOT/'audit/round17/ROI_EXTRACTION_MANIFEST.json').read_text())
oldmanifest=json.loads((OLD/'MANIFEST.json').read_text())
assert sha(OLD/'MANIFEST.json')=='135521d120f699ff8bd97998daf77e0b6a33f8aaaeeb507ed755d1b1df57dcb3'
assert sha(AUDIT/'DECLARED.md')=='0e560516d3f1075afb1b7c7dda7cd6c4bb162d4a8654352df982eeb7a35f540e'
def metadata(case):
    assert sha(ROI/(case+'.json'))==r17manifest['receipts'][case+'.json']
    assert sha(OLD/(case+'.json'))==oldmanifest['receipts'][case+'.json']
    r=json.loads((ROI/(case+'.json')).read_text());o=json.loads((OLD/(case+'.json')).read_text())
    b=json.loads((B12/(case+'.json')).read_text())
    assert r['z_indices']==o['z_indices']==b['z_indices']
    assert r['image_sha256']==o['image_member_sha256']==b['image_member_sha256']
    assert o['whole_box']==b['boxes']
    return r,o
def inputs(volume,zs,boxes,rects):
    whole=[];roi=[]
    for z,box,rect in zip(zs,boxes,rects):
        im=np.rint(normalize_pixels(volume[z],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
        assert body_box(im)[0]==box
        whole.append(image_tensor(crop_image(im,box),448))
        y0,x0,y1,x1=rect;roi.append(image_tensor(im[y0:y1,x0:x1],448))
    return torch.stack(whole),torch.stack(roi)
model=make_model()
texts=model.text('CT');assert texts.shape==(15,512) and torch.isfinite(texts).all()
def probs(feat):
    return np.stack([model.probability(feat,'CT',scale_factor=s)[...,:2] for s in [.5,1.,2.]],axis=0)
def views(inp,base=None):
    f=model.extract(inp) if base is None else base
    p=np.empty((3,len(inp),56,56,2),np.float32)
    p[:,:,::2,::2]=probs(f).reshape(3,len(inp),28,28,2)
    padded=F.pad(inp,(0,8,0,8),mode='reflect')
    for dy,dx in [(0,8),(8,0),(8,8)]:
        feat=model.extract(padded[:,:,dy:dy+448,dx:dx+448])
        p[:,:,dy//8::2,dx//8::2]=probs(feat).reshape(3,len(inp),28,28,2)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    return f,p
timing=OUT/'TIMING.json'
if not timing.exists():
    row=rows[0];case=row['case_id'];rm,om=metadata(case);gate('timing image load')
    with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z: volume,ih=load_archive_vol(z,row)
    assert ih==rm['image_sha256'];assert len(rm['z_indices'])>=20
    source=OLD/'whole'/(case+'.npy');assert sha(source)==om['whole_sha256']
    old=np.load(source,mmap_mode='r');beg=time.monotonic();parity_max=0.;parity_count=0
    for start in range(0,20,8):
        gate('timing20 '+str(start));stop=min(start+8,20)
        w,r=inputs(volume,rm['z_indices'][start:stop],om['whole_box'][start:stop],rm['rectangles'][start:stop])
        f,p=views(w);rf,rp=views(r)
        if stop-start==8:
            parity_max=max(parity_max,float(np.max(np.abs(f.astype(np.float32)-old[start:stop].astype(np.float32)))))
            parity_count+=stop-start
    seconds=time.monotonic()-beg;projected=seconds/20*6768/3600
    result=dict(slices=20,seconds=seconds,seconds_per_slice_both_frames_all_four_views=seconds/20,
        projected_hours=projected,whole_cache_parity_slices=parity_count,whole_cache_max_abs=parity_max,
        parity_pass=parity_max==0,scope='whole+exact Round17 ROI, all four shifted views, all three scales',
        source_hashes=SOURCES,script_sha256=sha(Path(__file__)),runtime_sha256=sha(AUDIT/'runtime.py'),labels_opened=0)
    write_json(timing,result);write_json(AUDIT/'DENSE_V2_TIMING.json',result)
    print('TIMING',json.dumps(result),flush=True)
else:
    result=json.loads(timing.read_text())
    assert result['script_sha256']==sha(Path(__file__)) and result['runtime_sha256']==sha(AUDIT/'runtime.py')
assert result['parity_pass'],'STOP: whole feature cache does not reproduce exactly'
assert result['projected_hours']<=6,'STOP: extraction projection exceeds six hours'
if args.timing_only:
    write_json(OUT/'TIMING_READS.json',audit_receipt());sys.exit(0)
required=(6768*784*768*2 + 2*3*6768*56*56*2*4)/2**30
free=gate('capacity before dense candidates')
already=sum(p.stat().st_size for folder in ['roi_features','whole','roi'] for p in (OUT/folder).glob('*.npy'))/2**30
assert required-already<=free-15,('STOP: planned outputs exceed available minus15',required,already,free)
text_hash=save_array(OUT/'CT_ensemble_embeddings.npy',texts.cpu().numpy())
with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z:
    for number,row in enumerate(rows,1):
        case=row['case_id'];gate('case '+case);receipt=OUT/'receipts'/(case+'.json')
        if receipt.exists():
            saved=json.loads(receipt.read_text());assert saved['script_sha256']==sha(Path(__file__))
            assert all(sha(OUT/name)==h for name,h in saved['files'].items());print('SKIP',case,flush=True);continue
        rm,om=metadata(case);source=OLD/'whole'/(case+'.npy');assert sha(source)==om['whole_sha256']
        old=np.load(source,mmap_mode='r');volume,ih=load_archive_vol(z,row);assert ih==rm['image_sha256']
        start_time=time.monotonic();whole_probs=[];roi_probs=[];roi_features=[]
        for start in range(0,len(rm['z_indices']),8):
            gate(case+' batch '+str(start));stop=start+8
            w,r=inputs(volume,rm['z_indices'][start:stop],om['whole_box'][start:stop],rm['rectangles'][start:stop])
            _,wp=views(w,old[start:stop]);rf,rp=views(r)
            whole_probs.append(wp);roi_probs.append(rp);roi_features.append(rf)
        arrays={'whole/'+case+'.npy':np.concatenate(whole_probs,axis=1),
                'roi/'+case+'.npy':np.concatenate(roi_probs,axis=1),
                'roi_features/'+case+'.npy':np.concatenate(roi_features,axis=0)}
        files={name:save_array(OUT/name,value) for name,value in arrays.items()}
        rec=dict(case=case,z_indices=rm['z_indices'],roi_rectangles=rm['rectangles'],whole_boxes=om['whole_box'],
                 image_sha256=ih,whole_feature_sha256=om['whole_sha256'],files=files,scales=[.5,1.,2.],
                 channels=['liver','spleen'],unshifted='array[:,:,::2,::2,:]',
                 script_sha256=sha(Path(__file__)),runtime_sha256=sha(AUDIT/'runtime.py'),
                 seconds=time.monotonic()-start_time,labels_opened=0)
        write_json(receipt,rec);print('DONE',number,128,case,'seconds',rec['seconds'],flush=True)
manifest=audit_receipt();manifest.update(stage='Round18 dense candidates ONLY; not global Stage A seal',
    cases=128,slices=6768,embeddings_sha256=text_hash,clip_logit_scale=model.scale,
    receipts={p.name:sha(p) for p in sorted((OUT/'receipts').glob('*.json'))},
    script_sha256=sha(Path(__file__)),runtime_sha256=sha(AUDIT/'runtime.py'))
h=write_json(OUT/'MANIFEST.json',manifest);write_json(AUDIT/'DENSE_V2_MANIFEST.json',manifest)
print('DENSE_CANDIDATES_SEALED',h,flush=True)
