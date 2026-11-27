"""Conditional all-slice OOF spleen teachers; no label access or fitting."""
from runtime import *
import rendering
RESULT=json.loads((AUDIT/'RESULTS_SAMPLED.json').read_text())
assert RESULT['part_c']['all_slice_required'],'Part C gate not met; do not run inference'
M=json.loads((SCR/'STAGE_A_MANIFEST.json').read_text());mh=sha(SCR/'STAGE_A_MANIFEST.json')
assert mh==(SCR/'STAGE_A_MANIFEST.sha256').read_text().split()[0]
assert sha(AUDIT/'rendering.py')==M['files'][str(AUDIT/'rendering.py')]
OUT=SCR/'spleen_teachers';OUT.mkdir(exist_ok=True)
choices={};arm_order=['global-selected','roi-selected','D1','D1-shift','D2','D2-shift'];selections={}
for fid in range(5):
    p=AUDIT/'selections'/f'fold_{fid}.json';assert sha(p)==p.with_suffix('.sha256').read_text().strip();s=json.loads(p.read_text());selections[str(p)]=sha(p)
    arm=min(arm_order,key=lambda a:(-s['selected'][a]['objective'],arm_order.index(a)))
    choices[str(fid)]=dict(arm=arm,configuration=s['selected'][arm],training_cases=s['training_cases'],heldout_cases=s['heldout_cases'],selection_sha256=sha(p))
cp=OUT/'CHOICES.json'
contract=dict(choices=choices,selection_hashes=selections,stageA_sha256=mh,gate_result_sha256=sha(AUDIT/'RESULTS_SAMPLED.json'),
              selection='outer-training equal-organ objective only; heldout OOF eligibility gate controls whether Part C runs, not its per-case arm or settings',labels_opened_here=0)
if cp.exists():assert json.loads(cp.read_text())==contract
else:write_json(cp,contract)
ch=sha(cp);(OUT/'CHOICES.sha256').write_text(ch+'  CHOICES.json\n');write_json(AUDIT/'TEACHER_CHOICES.json',contract)
model=make_model();model.text('CT');by={r['case_id']:r for r in rows}
def window(hu):return np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
def roi_rect(hu):
    yy,xx=np.mgrid[-5:6,-5:6];body=ndi.binary_fill_holes(largest(ndi.binary_opening(hu>-500,structure=xx*xx+yy*yy<=25),ndi.generate_binary_structure(2,1)))
    if not body.any():return [0,0,hu.shape[0],hu.shape[1]]
    yy,xx=np.where(body);y0,y1=int(yy.min()),int(yy.max()+1);x0,x1=int(xx.min()),int(xx.max()+1)
    return [int(np.floor(y0+.30*(y1-y0))),int(np.floor(x0+.45*(x1-x0))),y1,x1]
def save(p,a,compressed=False):
    gate('save '+str(p));tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:
        if compressed:np.savez_compressed(f,bits=a)
        else:np.save(f,a,allow_pickle=False)
    os.replace(tmp,p);return sha(p)
units={}
with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z:
    for index,c in enumerate(sorted(dev),1):
        gate('teacher case '+c);fid=next(f for f,ids in M['folds'].items() if c in ids);sel=choices[fid];assert c not in sel['training_cases']
        directory=OUT/c;directory.mkdir(exist_ok=True);receipt=directory/'UNIT_SEAL.json'
        if receipt.exists():
            rec=json.loads(receipt.read_text());assert rec['choices_sha256']==ch and all(sha(directory/n)==h for n,h in rec['files'].items());units[c]=sha(receipt);print('SKIP_TEACHER',c,flush=True);continue
        volume,ih=load_archive_vol(z,by[c]);old=json.loads((B12/(c+'.json')).read_text());assert ih==old['image_member_sha256']
        co=sel['configuration']['organs']['spleen'];candidate=co['candidate'];family='roi' if candidate.startswith(('roi-','D2')) else 'whole';shifted='shift' in candidate
        dense=candidate.startswith('D');threshold=co['threshold'];maps=[];masks=[];geometries=[];started=time.monotonic()
        if not dense:
            kmfamily,ks=candidate.split('-K');fd=SCR/'kmeans_v2'/kmfamily/'fits'/f'fold_{fid}';centpath=fd/f'K{ks}_centers.npy'
            assert sha(centpath)==M['files'][str(centpath)];cent=np.load(centpath)
            fit=json.loads((fd/f'K{ks}_fit.json').read_text());npth=SCR/'kmeans_v2'/kmfamily/'naming'/f'fold_{fid}'/f'K{ks}'/'naming.json';assert sha(npth)==M['files'][str(npth)]
            name=json.loads(npth.read_text())['N3']['spleen'];temperature=fit['temperature']
        for zi,hu in enumerate(volume):
            gate(c+' all-slice '+str(zi));im=window(hu)
            if family=='whole':box,empty=body_box(im);crop=crop_image(im,box)
            else:
                box=roi_rect(hu);y,x,b,r=box;crop=im[y:b,x:r]
            inp=image_tensor(crop,448)[None]
            if dense:
                feat=model.extract(inp);p=model.probability(feat,'CT',scale_factor=co['scale'])[0,:,1].reshape(28,28)
                if shifted:
                    fine=np.empty((56,56),np.float32);fine[::2,::2]=p;pad=F.pad(inp,(0,8,0,8),mode='reflect')
                    for dy,dx in [(0,8),(8,0),(8,8)]:fine[dy//8::2,dx//8::2]=model.probability(model.extract(pad[:,:,dy:dy+448,dx:dx+448]),'CT',scale_factor=co['scale'])[0,:,1].reshape(28,28)
                    p=fine
            else:
                feat=model.extract(inp,source='B12')[0].astype(np.float32)
                if zi%3==0:
                    source=(B12 if family=='whole' else ROI)/(c+'.npy');reference=np.load(source,mmap_mode='r')[zi//3]
                    # Both paths apply the model's final norm and L2 once;
                    # stop if the declared frozen cache does not reproduce.
                    assert np.array_equal(feat.astype(np.float16),reference),(c,zi,'B12 parity')
                if name is None:p=np.zeros((28,28),np.float32)
                else:
                    d=np.maximum(0.,(feat*feat).sum(1,keepdims=True)+(cent*cent).sum(1)[None,:]-2.*feat@cent.T)
                    w=np.exp(-(d-d.min(1,keepdims=True))/temperature);w/=w.sum(1,keepdims=True);p=w[:,name].astype(np.float16).astype(np.float32).reshape(28,28)
            # Match the sealed sampled dense maps before creating new all-slice outputs.
            if dense and zi%3==0:
                source=SCR/'dense_v2'/family/(c+'.npy');reference=np.load(source,mmap_mode='r')
                scidx=[.5,1.,2.].index(co['scale']);ref=reference[scidx,zi//3,...,1]
                if not shifted:ref=ref[::2,::2]
                # Different batch size can alter fp32 dot-products slightly;
                # report the difference and use saved sampled maps exactly.
                delta=float(np.max(np.abs(p-ref)))
                if delta>1e-5:raise RuntimeError((c,zi,'dense recomputation exceeds1e-5',delta))
                p=np.array(ref,copy=True)
            field=rendering.field(p,im,box,family,shifted);pred=rendering.post_guided(field,threshold)
            maps.append(p);masks.append(np.packbits(pred,axis=-1));geometries.append(box)
        files={'soft_scores.npy':save(directory/'soft_scores.npy',np.stack(maps).astype(np.float32)),
               'teacher_masks.npz':save(directory/'teacher_masks.npz',np.stack(masks),True)}
        rec=dict(case=c,fold=int(fid),configuration=sel,choices_sha256=ch,files=files,image_sha256=ih,slices=len(volume),geometry=geometries,soft_dtype='float32',mask_encoding='np.packbits on final axis, native512',seconds=time.monotonic()-started,labels_opened_here=0,configuration_label_assisted_on_other_cases=True)
        write_json(receipt,rec);units[c]=sha(receipt);print('TEACHER',index,128,c,'seconds',rec['seconds'],flush=True)
teacher_manifest=dict(choices_sha256=ch,units=units,case_count=len(units),stageA_sha256=mh,script_sha256=sha(Path(__file__)),rendering_sha256=sha(AUDIT/'rendering.py'),label_opens_here=0,TEST=0,MRI=0)
assert len(units)==128
h=write_json(OUT/'TEACHER_MANIFEST.json',teacher_manifest)
for c,hs in units.items():
    assert sha(OUT/c/'UNIT_SEAL.json')==hs
    for name,value in json.loads((OUT/c/'UNIT_SEAL.json').read_text())['files'].items():assert sha(OUT/c/name)==value
write_json(AUDIT/'TEACHER_MANIFEST.json',teacher_manifest);(AUDIT/'TEACHER_MANIFEST.sha256').write_text(h+'  TEACHER_MANIFEST.json\n')
print('ALL_SLICE_SPLEEN_TEACHERS_SEALED',h,flush=True)
