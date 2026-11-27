"""Fixed D1-shift both-organ all-slice teachers; no label access."""
from runtime import *
import rendering
M=json.loads((AUDIT/'CANDIDATE_MANIFEST_V2.json').read_text());assert sha(AUDIT/'CANDIDATE_MANIFEST_V2.json')==(AUDIT/'CANDIDATE_MANIFEST_V2.sha256').read_text().strip()
OUT=SCR/'teachers';OUT.mkdir(exist_ok=True);choices={}
for fid in range(5):
    p=AUDIT/'selections'/f'fold_{fid}.json';assert sha(p)==p.with_suffix('.sha256').read_text().strip();s=json.loads(p.read_text());choices[str(fid)]=dict(configuration=s['selected']['D1-shift'],training_cases=s['training_cases'],heldout_cases=s['heldout_cases'],selection_sha256=sha(p))
contract=dict(choices=choices,arm='D1-shift',labels_opened_here=0,candidate_manifest_sha256=sha(AUDIT/'CANDIDATE_MANIFEST_V2.json'))
cp=OUT/'CHOICES.json'
if cp.exists():assert json.loads(cp.read_text())==contract
else:write_json(cp,contract)
ch=sha(cp);write_json(AUDIT/'TEACHER_CHOICES.json',contract)
model=make_model();model.text('CT');units={};by={r['case_id']:r for r in rows}
def save(p,arr,compressed=False):
    gate('save '+str(p));tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:
        if compressed:np.savez_compressed(f,bits=arr,organs=np.array(['liver','spleen']))
        else:np.save(f,arr,allow_pickle=False)
    os.replace(tmp,p);return sha(p)
with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z:
 for index,c in enumerate(sorted(dev),1):
    gate(c);fid=next(f for f,v in M['folds'].items() if c in v);sel=choices[fid];assert c not in sel['training_cases'];co=sel['configuration'];sc=co['scale']
    d=OUT/c;d.mkdir(exist_ok=True);receipt=d/'UNIT_SEAL.json'
    if receipt.exists():
        u=json.loads(receipt.read_text());assert u['choices_sha256']==ch
        for n,h in u['files'].items():assert sha(d/n)==h
        units[c]=sha(receipt);continue
    v,ih=load_archive_vol(z,by[c]);rp=SCR/'candidates_v2'/(c+'.json');assert sha(rp)==M['units'][c];meta=json.loads(rp.read_text());assert ih==meta['image_sha256'];assert sha(rp.with_suffix('.npy'))==meta['sha256'];sample=np.load(rp.with_suffix('.npy'),mmap_mode='r');sci=meta['scales'].index(sc)
    maps=[];masks=[];boxes=[];start=time.monotonic();delta_max=0.
    for zi,hu in enumerate(v):
        gate(c+' all-slice '+str(zi));im=np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.;box,_=body_box(im);inp=image_tensor(crop_image(im,box),448)[None];pad=F.pad(inp,(0,8,0,8),mode='reflect');p=np.empty((56,56,2),np.float32)
        for dy,dx in [(0,0),(0,8),(8,0),(8,8)]:p[dy//8::2,dx//8::2]=model.probability(model.extract(pad[:,:,dy:dy+448,dx:dx+448]),'CT',scale_factor=sc)[0,:,:2].reshape(28,28,2)
        if zi%3==0:
            ref=sample[sci,zi//3];delta=float(np.max(np.abs(p-ref)));delta_max=max(delta_max,delta);assert delta<=1e-5,(c,zi,delta);p=np.array(ref,copy=True)
        out=[]
        for oi,organ in enumerate(['liver','spleen']):out.append(np.packbits(rendering.post_guided(rendering.field(p[...,oi],im,box,'whole',True),co['organs'][organ]['threshold']),axis=-1))
        maps.append(p);masks.append(out);boxes.append(box)
    files={'soft_scores.npy':save(d/'soft_scores.npy',np.stack(maps)),'teacher_masks.npz':save(d/'teacher_masks.npz',np.stack(masks).transpose(1,0,2,3),True)}
    units[c]=write_json(receipt,dict(case=c,fold=int(fid),configuration=sel,choices_sha256=ch,files=files,image_sha256=ih,slices=len(v),geometry=boxes,sampled_parity_max_abs=delta_max,seconds=time.monotonic()-start,label_opens_here=0,mask_encoding='organs,slices,height,packed-width; native512'))
    print('TEACHER',index,128,c,flush=True)
assert len(units)==128
h=write_json(AUDIT/'TEACHER_MANIFEST.json',dict(units=units,choices_sha256=ch,case_count=128,label_opens_here=0,TEST=0,MRI=0,script_sha256=sha(Path(__file__)),rendering_sha256=sha(AUDIT/'rendering.py')))
(AUDIT/'TEACHER_MANIFEST.sha256').write_text(h+'\n');print('TEACHERS_SEALED',h,flush=True)
write_json(AUDIT/'SUPERSESSION.json',dict(round18_teacher_manifest_sha256='44961a7a969e2c2ebc8205cc83d2dfdc062a5778b893e35b99d1e04ce842d003',superseded_by_round19=h,earlier_artifacts_unchanged=True))
