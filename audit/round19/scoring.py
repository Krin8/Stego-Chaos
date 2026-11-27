"""Sealed-prediction scoring only. No fitting, feature extraction or training."""
import os,sys,json,hashlib,shutil,datetime,zipfile,gzip,ast,argparse,time
from pathlib import Path
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[2];A=R/'audit/round19';S=Path.home()/'stego_scratch/round19';O=S/'stageB_v2'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(S/'tmp'))
def sha(p):
    p=Path(p)
    if p.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def gate(unit):
    f=shutil.disk_usage(S).free/2**30
    with (S/'free_space_stageB.jsonl').open('a') as out:out.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,free_GiB=f))+'\n')
    if f<15:raise RuntimeError('STOP below15GiB')
def dump(p,x):
    p=Path(p);gate('write '+str(p));p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n');os.replace(t,p);return sha(p)
def ledger(**d):
    with (A/'STAGE_B_LABEL_ACCESS.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**d))+'\n')
manifest=A/'CANDIDATE_MANIFEST_V2.json'
assert manifest.exists(),'STOP: no global Stage A seal'
mh=sha(manifest);assert mh==(A/'CANDIDATE_MANIFEST_V2.sha256').read_text().split()[0]
M=json.loads(manifest.read_text());assert M['labels_opened']==0 and len(M['units'])==128
DEV=set(M['units']);FOLDS=M['folds'];TEST=set((R/'audit/round15/TEST.txt').read_text().split());assert not DEV&TEST
ACTIVE_LABEL=None;ACTIVE_CONTEXT=None;ARCH=R/'external_data/amos22/amos22.zip'
RECS={r['case_id']:r for r in json.loads((R/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV}
IMAGES={r['source_zip_member'] for r in RECS.values()}
def guard(event,args):
    if event=='socket.connect':raise PermissionError('network forbidden')
    if event=='open' and not isinstance(args[0],int):
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        wr=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if wr:
            if not(p.is_relative_to(A) or p.is_relative_to(S) or str(p)=='/dev/null'):raise PermissionError('write outside Round19')
        else:
            if p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
            if any(t in str(p).lower() for t in ['/labelstr/','/labelsva/','scoring_masks','/ground/']):raise PermissionError('direct label path forbidden')
sys.addaudithook(guard)
original_zip_open=zipfile.ZipFile.open
def zipguard(self,name,mode='r',*args,**kw):
    member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
    if Path(self.filename).resolve()==ARCH.resolve():
        if member not in IMAGES and member!=ACTIVE_LABEL:raise PermissionError('forbidden member '+member)
        if member==ACTIVE_LABEL:ledger(action='label_member_open',member=member,**ACTIVE_CONTEXT)
    return original_zip_open(self,name,mode,*args,**kw)
zipfile.ZipFile.open=zipguard
import numpy as np,torch,nibabel as nib
torch.set_num_threads(2);torch.set_grad_enabled(False)
import rendering
sys.path.insert(0,str(R/'src'))
from chaos_preprocessing import normalize_pixels
def reuse(path,names):
    for n in ast.parse(Path(path).read_text()).body:
        if isinstance(n,ast.FunctionDef) and n.name in names:exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),globals())
reuse(R/'audit/round13/geometry.py',['to_canonical'])
reuse(R/'audit/round16/stageA_support/stageA_run.py',['load_archive_vol']);sha_bytes=lambda b:hashlib.sha256(b).hexdigest()
reuse(R/'audit/round13/stage_b_ct/scorers.py',['counts_canonical','metrics_a','metrics_b'])
THRS=[.50,.40,.30,.25,.20,.15,.10];SCALES=[.25,.35,.5,.70,1.];ORGS=['liver','spleen'];IDS=[6,1]
BASE=Path.home()/'stego_scratch/round16_v2/features_third'
ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['verify','train','select','heldout']);ap.add_argument('--fold',type=int);args=ap.parse_args()
def preflight():
    assert sha(A/'DECLARED.md')==M['declaration_sha256']
    assert sha(A/'rendering.py')==M['rendering_sha256']
    dictionary=json.loads((R/'audit/round15/LABEL_DICTIONARY.json').read_text());assert dictionary['1']=='spleen' and dictionary['6']=='liver'
    verify=O/'SEAL_VERIFIED.json'
    if args.phase=='verify':
        for c,h in M['units'].items():
            gate('verify '+c);p=S/'candidates_v2'/(c+'.json');assert sha(p)==h
            assert sha(p.with_suffix('.npy'))==json.loads(p.read_text())['sha256']
        dump(verify,dict(stageA_sha256=mh,units=128,labels_opened=0,scorer_sha256=sha(Path(__file__))))
    else:
        proof=json.loads(verify.read_text());assert proof['stageA_sha256']==mh and proof['scorer_sha256']==sha(Path(__file__))
def truth(z,c,fid,role,zs):
    global ACTIVE_LABEL,ACTIVE_CONTEXT
    assert c in DEV and c not in TEST
    held=c in FOLDS[str(fid)]
    assert held==(role=='heldout')
    if held:
        p=A/'selections'/f'fold_{fid}.json';assert p.exists() and sha(p)==p.with_suffix('.sha256').read_text().strip()
    context=dict(case=c,fold=fid,role=role,purpose='threshold selection' if role=='training' else 'heldout scoring',z_indices=zs,TEST=False,MRI=False)
    receipt=O/'targets'/(c+'.json');cache=receipt.with_suffix('.npz')
    if not receipt.exists():
        gate('decode DEV '+c);r=RECS[c];member=r['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/')
        ACTIVE_LABEL=member;ACTIVE_CONTEXT=context
        try:blob=z.read(member)
        finally:ACTIVE_LABEL=None
        nii=nib.Nifti1Image.from_bytes(gzip.decompress(blob));assert np.allclose(nii.affine,r['rule']['affine_ras'],rtol=0,atol=1e-4)
        labels=to_canonical(np.asarray(nii.dataobj),r['rule']);assert tuple(labels.shape)==tuple(r['canonical_shape'])
        gt=np.stack([labels[zs]==oid for oid in IDS]);cache.parent.mkdir(parents=True,exist_ok=True)
        tmp=cache.with_name(cache.name+'.partial')
        with tmp.open('wb') as f:np.savez_compressed(f,bits=np.packbits(gt,axis=-1))
        os.replace(tmp,cache)
        dump(receipt,dict(case=c,z_indices=zs,cache_sha256=sha(cache),source_member=member,label_sha256=sha_bytes(blob)))
        ledger(action='label_decoded',member=member,label_sha256=sha_bytes(blob),physical_scope='full compressed DEV volume; calculations use every-third slices',**context)
    rr=json.loads(receipt.read_text());assert rr['z_indices']==zs and sha(cache)==rr['cache_sha256']
    ledger(action='derived_label_read',path=str(cache),**context)
    with np.load(cache) as ar:return np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
def evaluate(grids,windows,boxes,gt,family,shifted=False):
    # grids [N,H,W,2]. Seven thresholds share the exact same guided field.
    counts=np.zeros((2,7,4),np.int64);fp=np.zeros((2,7),np.int64);fps=fp.copy();empty=fp.copy();emptygt=np.zeros(2,np.int64)
    for si,(im,box) in enumerate(zip(windows,boxes)):
        for oi in range(2):
            target=gt[oi,si];n=int(target.sum());emptygt[oi]+=n==0
            grid=np.asarray(grids[si,...,oi],np.float32)
            f=rendering.field(grid,im,box,family,shifted) if np.any(grid) else np.zeros((512,512),np.float32)
            maxf=float(f.max())
            for ti,t in enumerate(THRS):
                if maxf<t:
                    counts[oi,ti,2]+=n;counts[oi,ti,3]+=target.size-n;empty[oi,ti]+=1;continue
                pred=rendering.post_guided(f,t).astype(bool);cnt=counts_canonical(pred[None],target[None])[0];counts[oi,ti]+=cnt
                empty[oi,ti]+=not pred.any()
                if not n:fp[oi,ti]+=int(pred.sum());fps[oi,ti]+=pred.any()
    return dict(counts=counts.tolist(),empty_gt_fp_pixels=fp.tolist(),empty_gt_fp_slices=fps.tolist(),empty_prediction_slices=empty.tolist(),empty_gt_slices=emptygt.tolist())
def baseline(c,zs,gt):
    p=Path.home()/'stego_scratch/round16/stageB_v2/all_slices'/c/'teacher_masks.npz'
    unit=json.loads((p.parent/'UNIT_SEAL.json').read_text());assert sha(p)==unit['output_sha256'][p.name]
    with np.load(p) as ar:
        orgs=list(ar['organs']);pred=np.unpackbits(ar['bits'][:,zs],axis=-1)[...,:512].astype(bool)
    result={}
    for oi,org in enumerate(ORGS):
        pp=pred[orgs.index(org)];cc=counts_canonical(pp,gt[oi]);eg=~gt[oi].reshape(len(zs),-1).any(1)
        result[org]=dict(**metrics_a(cc),counts=cc.sum(0).tolist(),empty_gt_slices=int(eg.sum()),empty_gt_fp_pixels=int(pp[eg].sum()),empty_gt_fp_slices=int(pp[eg].reshape(int(eg.sum()),512*512).any(1).sum()) if eg.any() else 0,empty_prediction_slices=int((~pp.reshape(len(zs),-1).any(1)).sum()),abstained=unit['naming'][str(unit['configuration']['K'])]['N3'][org] is None)
    return result
def score_case(z,c,fid,role):
    out=O/'counts'/f'fold_{fid}'/(c+'.json')
    if out.exists():assert sha(out)==out.with_suffix('.sha256').read_text().strip();return json.loads(out.read_text())
    gate('score '+str(fid)+' '+c);started=time.monotonic()
    rp=S/'candidates_v2'/(c+'.json');assert sha(rp)==M['units'][c];mm=json.loads(rp.read_text());zs=mm['z_indices']
    gt=truth(z,c,fid,role,zs)
    cached=O/'dense_counts'/(c+'.json')
    if cached.exists():
        assert sha(cached)==cached.with_suffix('.sha256').read_text().strip();results=json.loads(cached.read_text())['candidates']
        ledger(action='derived_counts_read',case=c,fold=fid,role=role,path=str(cached),purpose='fixed dense grid; current fold only',TEST=False,MRI=False)
    else:
        vol,ih=load_archive_vol(z,RECS[c]);assert ih==mm['image_sha256'];windows=[np.rint(normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535. for zi in zs];del vol
        p=rp.with_suffix('.npy');assert sha(p)==mm['sha256'];a=np.load(p,mmap_mode='r');results={}
        for shifted in [False,True]:
            for sci,sc in enumerate(SCALES):
                grids=a[sci] if shifted else a[sci,:,::2,::2]
                key=f'D1{"-shift" if shifted else ""}@{sc}'
                results[key]=evaluate(grids,windows,mm['boxes'],gt,'whole',shifted)
        h=dump(cached,dict(case=c,candidates=results,stageA_sha256=mh));cached.with_suffix('.sha256').write_text(h+'\n')
    result=dict(case=c,fold=fid,role=role,z_indices=zs,candidates=results,seconds=time.monotonic()-started,stageA_sha256=mh,scorer_sha256=sha(Path(__file__)))
    h=dump(out,result);out.with_suffix('.sha256').write_text(h+'\n');print('SCORED',fid,role,c,'seconds',result['seconds'],flush=True);return result
def metrics_a(counts):
    tp,fp,fn,_=np.asarray(counts).sum(axis=0).tolist()
    return dict(iou=tp/(tp+fp+fn) if tp+fp+fn else 0.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
def iou(x,oi,ti):return metrics_a(np.asarray(x['counts'][oi][ti])[None])['iou']
def choose(fid,units):
    selected={};tables={}
    keys=sorted(units[0]['candidates'])
    means={key:np.mean([[[iou(u['candidates'][key],oi,ti) for ti in range(7)] for oi in range(2)] for u in units],axis=0) for key in keys}
    def threshold(key,oi):return min(range(7),key=lambda ti:(-means[key][oi,ti],abs(THRS[ti]-.3),-THRS[ti]))
    for arm in ['D1','D1-shift']:
        options=[]
        for sc in SCALES:
            key=f'{arm}@{sc}';tt=[threshold(key,oi) for oi in range(2)]
            org={o:dict(candidate=key,scale=sc,threshold=THRS[tt[oi]],threshold_index=tt[oi],training_iou=float(means[key][oi,tt[oi]]),edge=dict(scale=sc in [min(SCALES),max(SCALES)],threshold=THRS[tt[oi]] in [min(THRS),max(THRS)])) for oi,o in enumerate(ORGS)}
            options.append(dict(scale=sc,organs=org,objective=float(np.mean([v['training_iou'] for v in org.values()]))))
        selected[arm]=min(options,key=lambda v:(-v['objective'],abs(v['scale']-1),sum(abs(o['threshold']-.3) for o in v['organs'].values()),-v['scale'],-v['organs']['liver']['threshold'],-v['organs']['spleen']['threshold']))
    result=dict(fold=fid,training_cases=sorted(DEV-set(FOLDS[str(fid)])),heldout_cases=FOLDS[str(fid)],selected=selected,grid_training_means={k:v.tolist() for k,v in means.items()},thresholds=THRS,scales=SCALES,selection_scope='outer-training every-third-slice patient means; equal organs for shared scale',stageA_sha256=mh,scorer_sha256=sha(Path(__file__)),unit_hashes={u['case']:sha(O/'counts'/f'fold_{fid}'/(u['case']+'.json')) for u in units},heldout_labels_used_for_this_selection=False)
    p=A/'selections'/f'fold_{fid}.json';assert not p.exists();h=dump(p,result);p.with_suffix('.sha256').write_text(h+'\n');print('SELECTION_SEALED',fid,h,flush=True)
preflight()
if args.phase!='verify':
    fid=args.fold;assert fid in range(5);held=set(FOLDS[str(fid)]);train=DEV-held
    if args.phase=='select':
        units=[json.loads((O/'counts'/f'fold_{fid}'/(c+'.json')).read_text()) for c in sorted(train)]
        for u in units:
            p=O/'counts'/f'fold_{fid}'/(u['case']+'.json');assert sha(p)==p.with_suffix('.sha256').read_text().strip()
        choose(fid,units)
    else:
        role='training' if args.phase=='train' else 'heldout'
        if role=='heldout':
            p=A/'selections'/f'fold_{fid}.json';assert sha(p)==p.with_suffix('.sha256').read_text().strip()
        with zipfile.ZipFile(ARCH) as z:
            for c in sorted(train if role=='training' else held):score_case(z,c,fid,role)
