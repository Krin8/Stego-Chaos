#!/usr/bin/env python3
"""Supplementary class-wise scoring for the sealed Round 25 spleen tests."""
from __future__ import annotations
import ast, datetime as dt, gzip, hashlib, importlib.util, json, os, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'audit/round25_classwise'
R25=ROOT/'audit/round25'
R18=ROOT/'audit/round18'
SCR18=Path.home()/'stego_scratch/round18'
SCR16=Path.home()/'stego_scratch/round16_v2'
FEAT=SCR16/'features_third'
TARGETS=SCR18/'stageB/targets'
ZIP=ROOT/'external_data/amos22/amos22.zip'
ONLINE_ONLY=0x40000000
KS=(24,32)
ARMS=('hungarian','n1','n2')
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True

def sha(p):
    p=Path(p)
    if p.stat().st_flags & ONLINE_ONLY: raise RuntimeError(f'ONLINE_ONLY {p}')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def dump(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial'); tmp.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n'); os.replace(tmp,p)
    return sha(p)

def verify_tree_manifest(root, manifest_path):
    m=json.loads(Path(manifest_path).read_text())
    entries=m.get('files_sha256',{})
    bad=[]
    for rel,expected in entries.items():
        p=Path(root)/rel
        if not p.is_file() or sha(p)!=expected: bad.append(str(p))
    if bad: raise RuntimeError(f'manifest file mismatch: {bad[:5]}')
    return m

def iou_stats(pred,gt):
    tp=int(np.count_nonzero(pred & gt)); fp=int(np.count_nonzero(pred & ~gt)); fn=int(np.count_nonzero(~pred & gt))
    u=tp+fp+fn; d=2*tp+fp+fn
    return {'tp':tp,'fp':fp,'fn':fn,'iou':tp/u if u else 1.0,'dice':2*tp/d if d else 1.0}

def load_function(path,name,ns):
    tree=ast.parse(Path(path).read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    return ns[name]

def main():
    free=shutil.disk_usage(OUT).free/(1<<30)
    if free<15: raise RuntimeError(f'free space below 15 GiB: {free:.2f}')
    protocol=OUT/'PROTOCOL.md'; protocol_hash=sha(protocol)
    if protocol_hash!=(OUT/'PROTOCOL.sha256').read_text().split()[0]: raise RuntimeError('protocol hash mismatch')

    # Verify the original, sealed Round 25 results and all files in its manifest.
    r25m=json.loads((R25/'MANIFEST.json').read_text())
    if sha(R25/'MANIFEST.json')!=(R25/'MANIFEST.sha256').read_text().split()[0]: raise RuntimeError('Round 25 manifest hash mismatch')
    for p,expected in r25m['files_sha256'].items():
        if sha(p)!=expected: raise RuntimeError(f'Round 25 sealed input mismatch: {p}')
    r25results=json.loads((R25/'RESULTS.json').read_text())
    stage=json.loads((R18/'STAGE_A_MANIFEST.json').read_text())
    if sha(R18/'STAGE_A_MANIFEST.json')!=(R18/'STAGE_A_MANIFEST.sha256').read_text().split()[0]: raise RuntimeError('Round 18 Stage A seal mismatch')
    result_manifest=json.loads((R18/'RESULT_MANIFEST.json').read_text())
    if sha(R18/'RESULT_MANIFEST.json')!=(R18/'RESULT_MANIFEST.sha256').read_text().split()[0]: raise RuntimeError('Round 18 result manifest mismatch')
    dev=sorted(stage['DEV_cases']); folds=stage['folds'];
    if len(dev)!=128 or dev!=sorted({x['case_id'] for x in r25results['case_rows']}): raise RuntimeError('DEV case set mismatch')
    if ZIP.stat().st_flags & ONLINE_ONLY: raise RuntimeError('AMOS archive online-only')
    census=json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())
    records={x['case_id']:x for x in census['records'] if x['case_id'] in set(dev)}
    image_members={x['source_zip_member'] for x in records.values()}

    # Verify relevant Round 18 fold selections and soft-score inputs.
    selections={}; score_paths={}; meta_paths={}
    for fold in range(5):
        sp=R18/f'selections/fold_{fold}.json'
        sidecar=R18/f'selections/fold_{fold}.sha256'
        if sha(sp)!=sidecar.read_text().split()[0]: raise RuntimeError(f'Round 18 fold selection hash mismatch: {fold}')
        selections[fold]=json.loads(sp.read_text())
        for k in KS:
            base=SCR18/'kmeans_v2/global'
            for p in (base/'fits'/f'fold_{fold}'/f'K{k}_centers.npy',base/'fits'/f'fold_{fold}'/f'K{k}_fit.json',base/'naming'/f'fold_{fold}'/f'K{k}'/'naming.json'):
                key=str(p)
                if key not in stage['files'] or sha(p)!=stage['files'][key]: raise RuntimeError(f'Round 18 Stage A input mismatch: {p}')
            for case in dev:
                p=base/'scores'/f'fold_{fold}'/f'K{k}'/f'{case}.npz'
                key=str(p)
                if key not in stage['files'] or sha(p)!=stage['files'][key]: raise RuntimeError(f'Round 18 soft score mismatch: {p}')
                score_paths[(fold,k,case)]=p

    # Load the exact frozen image loader and renderer, restricting ZIP reads to DEV images.
    from scipy import ndimage  # noqa: F401
    import nibabel as nib
    spec=importlib.util.spec_from_file_location('r18_rendering',R18/'rendering.py')
    rendering=importlib.util.module_from_spec(spec); sys.modules[spec.name]=rendering; spec.loader.exec_module(rendering)
    sys.path.insert(0,str(ROOT/'audit/round13')); sys.path.insert(0,str(ROOT/'src'))
    from geometry import to_canonical
    from chaos_preprocessing import normalize_pixels
    ns={'np':np,'hashlib':hashlib,'gzip':gzip,'nib':nib,'to_canonical':to_canonical,'sha_bytes':lambda b:hashlib.sha256(b).hexdigest()}
    load_archive_vol=load_function(ROOT/'audit/round16/stageA_support/stageA_run.py','load_archive_vol',ns)
    orig_open=zipfile.ZipFile.open
    def guarded_open(zf,name,mode='r',*args,**kwargs):
        member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
        if Path(zf.filename).resolve()==ZIP.resolve() and member not in image_members:
            raise PermissionError(f'blocked AMOS archive member: {member}')
        return orig_open(zf,name,mode,*args,**kwargs)
    zipfile.ZipFile.open=guarded_open

    # Stage A: render the selected Round 18 liver K-means masks and form all six
    # mutually exclusive 3-class outputs. No target cache is opened here.
    stageA=[]; t0=time.monotonic()
    renderer_hash=sha(R18/'rendering.py')
    runner_hash=sha(Path(__file__))
    with zipfile.ZipFile(ZIP,'r') as z:
        for fold in range(5):
            for case in sorted(folds[str(fold)]):
                if shutil.disk_usage(OUT).free/(1<<30)<15: raise RuntimeError('free space below 15 GiB during Stage A')
                meta=json.loads((FEAT/f'{case}.json').read_text())
                vol,image_hash=load_archive_vol(z,records[case])
                if image_hash!=meta['image_member_sha256']: raise RuntimeError(f'image hash mismatch: {case}')
                windows=[np.rint(normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.0 for zi in meta['z_indices']]
                del vol
                pred_path=R25/'results/predictions'/f'fold_{fold}'/f'{case}.npz'
                with np.load(pred_path,allow_pickle=False) as r25p:
                    spleen_raw={f'K{k}_{arm}':np.unpackbits(r25p[f'K{k}_{arm}'],axis=-1)[...,:512].astype(bool) for k in KS for arm in ARMS}
                packed={}; overlaps={}
                for k in KS:
                    s=score_paths[(fold,k,case)]
                    with np.load(s,allow_pickle=False) as ar: liver_grid=ar['liver_soft']
                    threshold=float(selections[fold]['selected'][f'global-K{k}']['organs']['liver']['threshold'])
                    boxes=meta['boxes']
                    liver_native=np.zeros((len(windows),512,512),dtype=bool)
                    for row,(grid,guide,box) in enumerate(zip(liver_grid,windows,boxes,strict=True)):
                        liver_native[row]=rendering.render_f1(grid,guide,box,threshold)
                    packed[f'K{k}_liver']=np.packbits(liver_native,axis=-1)
                    for arm in ARMS:
                        spleen=spleen_raw[f'K{k}_{arm}']
                        overlaps[f'K{k}_{arm}']=int(np.count_nonzero(spleen & liver_native))
                        spleen_exclusive=spleen & ~liver_native
                        packed[f'K{k}_{arm}_spleen']=np.packbits(spleen_exclusive,axis=-1)
                out=OUT/'stageA/predictions'/f'fold_{fold}'/f'{case}.npz'; out.parent.mkdir(parents=True,exist_ok=True)
                tmp=out.with_name(out.name+'.partial')
                with tmp.open('wb') as f: np.savez_compressed(f,**packed)
                os.replace(tmp,out)
                stageA.append({'fold':fold,'case_id':case,'prediction':str(out.relative_to(OUT)),'sha256':sha(out),'source_round25_prediction_sha256':sha(pred_path),'round18_soft_score_sha256':{str(k):sha(score_paths[(fold,k,case)]) for k in KS},'round18_selection_sha256':sha(R18/f'selections/fold_{fold}.json'),'feature_metadata_sha256':sha(FEAT/f'{case}.json'),'image_member_sha256':image_hash,'renderer_sha256':renderer_hash,'runner_sha256':runner_hash,'liver_thresholds':{str(k):float(selections[fold]['selected'][f'global-K{k}']['organs']['liver']['threshold']) for k in KS},'overlap_pixels_before_priority':overlaps})
                del windows,spleen_raw,packed
    seal={'stage':'A','protocol_sha256':protocol_hash,'round25_manifest_sha256':sha(R25/'MANIFEST.json'),'round18_stageA_sha256':sha(R18/'STAGE_A_MANIFEST.json'),'round18_result_manifest_sha256':sha(R18/'RESULT_MANIFEST.json'),'renderer_sha256':renderer_hash,'runner_sha256':runner_hash,'n_cases':len(stageA),'outputs':stageA,'elapsed_seconds':time.monotonic()-t0}
    seal_hash=dump(OUT/'STAGE_A_SEAL.json',seal); (OUT/'STAGE_A_SEAL.sha256').write_text(seal_hash+'\n')
    # Verify the just-written prediction seal before any Stage B target access.
    if sha(OUT/'STAGE_A_SEAL.json')!=seal_hash: raise RuntimeError('Stage A seal verification failed')
    for rec in stageA:
        if sha(OUT/rec['prediction'])!=rec['sha256']: raise RuntimeError(f"Stage A output mismatch {rec['case_id']}")

    # Stage B: log then open each DEV derived target cache once for scoring.
    ledger=[]; case_rows=[]
    for rec in stageA:
        case=rec['case_id']; fold=rec['fold']; z_indices=json.loads((FEAT/f'{case}.json').read_text())['z_indices']
        receipt=json.loads((TARGETS/f'{case}.json').read_text()); target_path=TARGETS/f'{case}.npz'
        if receipt['z_indices']!=z_indices or sha(target_path)!=receipt['cache_sha256']: raise RuntimeError(f'target cache mismatch: {case}')
        event={'case_id':case,'fold':fold,'role':'heldout scoring','purpose':'liver/spleen/background classwise scoring','rows':z_indices,'derived_target_cache_sha256':receipt['cache_sha256'],'archive_label_member_opened':False,'utc':dt.datetime.now(dt.timezone.utc).isoformat()}
        ledger.append(event)
        lp=OUT/'LABEL_USE_LEDGER.jsonl'; lp.parent.mkdir(parents=True,exist_ok=True)
        with lp.open('a') as f: f.write(json.dumps(event,sort_keys=True)+'\n'); f.flush(); os.fsync(f.fileno())
        with np.load(target_path,allow_pickle=False) as ar:
            bits=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
            gt_liver,gt_spleen=bits[0],bits[1]
        gt_bg=~(gt_liver|gt_spleen)
        with np.load(OUT/rec['prediction'],allow_pickle=False) as ar:
            for k in KS:
                pl=np.unpackbits(ar[f'K{k}_liver'],axis=-1)[...,:512].astype(bool)
                for arm in ARMS:
                    ps=np.unpackbits(ar[f'K{k}_{arm}_spleen'],axis=-1)[...,:512].astype(bool)
                    pb=~(pl|ps)
                    class_stats={'liver':iou_stats(pl,gt_liver),'spleen':iou_stats(ps,gt_spleen),'background':iou_stats(pb,gt_bg)}
                    case_rows.append({'case_id':case,'fold':fold,'K':k,'spleen_method':arm,'rows':len(z_indices),'class_stats':class_stats,'liver_spleen_pred_overlap_pixels_before_priority':rec['overlap_pixels_before_priority'][f'K{k}_{arm}']})
    all_summaries={}
    for k in KS:
        for arm in ARMS:
            key=f'K{k}_{arm}'; sub=[r for r in case_rows if r['K']==k and r['spleen_method']==arm]
            classes={}
            for organ in ('liver','spleen','background'):
                vals=[r['class_stats'][organ]['iou'] for r in sub]
                dice=[r['class_stats'][organ]['dice'] for r in sub]
                sums=[sum(r['class_stats'][organ][q] for r in sub) for q in ('tp','fp','fn')]
                tp,fp,fn=sums; union=tp+fp+fn; denom=2*tp+fp+fn
                classes[organ]={'mean_case_iou':float(np.mean(vals)),'sample_sd_case_iou':float(np.std(vals,ddof=1)),'mean_case_dice':float(np.mean(dice)),'sample_sd_case_dice':float(np.std(dice,ddof=1)),'micro_iou':tp/union if union else 1.0,'micro_dice':2*tp/denom if denom else 1.0,'n_cases':len(vals)}
            all_summaries[key]=classes
    results={'protocol_sha256':protocol_hash,'stageA_seal_sha256':seal_hash,'scope':'AMOS DEV 128 cases; every-third slices; native 512x512; OOF','class_definition':'liver = Round18 global K-means liver prediction at per-fold selected threshold; spleen = Round25 tested spleen mask after removing overlap with predicted liver; background = all pixels predicted neither and GT neither liver nor spleen (other AMOS organs collapsed into background)','summaries':all_summaries,'per_case':case_rows,'label_use_ledger_sha256':sha(OUT/'LABEL_USE_LEDGER.jsonl'),'raw_archive_label_members_opened':0,'test_mri_opened':0}
    result_hash=dump(OUT/'RESULTS.json',results); (OUT/'RESULTS.sha256').write_text(result_hash+'\n')
    lines=['# Round 25 class-wise results','',f"Scope: {results['scope']}.",'','The prior report used “mean ± SD” to show the mean of 128 per-case pooled IoUs followed by their sample standard deviation. These are not confidence intervals. Here mean and SD are in separate columns; all per-case values and confusion counts are in `RESULTS.json`.','',"Classes: liver = the existing Round 18 fold/K liver output; spleen = the tested Round 25 spleen output after removing overlap with liver; background = every pixel that is neither liver nor spleen, with all other AMOS labels collapsed into background. Liver has priority on overlap.",'','| K | Spleen method | Class | Mean case IoU (%) | Sample SD (percentage points) | Micro IoU (%) | n |','|---:|---|---|---:|---:|---:|---:|']
    for k in KS:
        for arm in ARMS:
            for cls in ('liver','spleen','background'):
                s=all_summaries[f'K{k}_{arm}'][cls]
                lines.append(f"| {k} | {arm} | {cls} | {100*s['mean_case_iou']:.10f} | {100*s['sample_sd_case_iou']:.10f} | {100*s['micro_iou']:.10f} | {s['n_cases']} |")
    lines += ['',f"Stage A seal SHA-256: `{seal_hash}`.",f"Label-use ledger rows: {len(ledger)} derived target-cache reads; raw AMOS archive labels opened: 0; TEST/MRI opened: 0.",'']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    files={}
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.name not in ('MANIFEST.json','MANIFEST.sha256'):
            files[str(p.relative_to(OUT))]=sha(p)
    manifest={'protocol_sha256':protocol_hash,'stageA_seal_sha256':seal_hash,'results_sha256':result_hash,'files_sha256':files,'label_use_ledger_sha256':results['label_use_ledger_sha256'],'archive_label_members_opened':0,'test_mri_opened':0}
    mh=dump(OUT/'MANIFEST.json',manifest); (OUT/'MANIFEST.sha256').write_text(mh+'\n')
    print(json.dumps({'stageA_seal_sha256':seal_hash,'results_sha256':result_hash,'manifest_sha256':mh,'summaries':all_summaries,'label_use_rows':len(ledger)},indent=2))

if __name__=='__main__': main()
