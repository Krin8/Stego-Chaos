from pathlib import Path
import json, hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
folds=json.loads((ROOT/'audit/round9/AMENDED_FOLDS.json').read_text())['CT']
records=json.loads((ROOT/'audit/naming/image_records.json').read_text())
meta=json.loads((ROOT/'audit/improve/metadata.json').read_text())
assert len(records)==len(meta['records'])==2341
assert [r['sample_id'] for r in records]==[r['sample_id'] for r in meta['records']]
assert len(folds)==5
base=json.loads((ROOT/'src2/configs/pipeline.yaml').read_text())
train=json.loads((ROOT/'src2/configs/train_config.yaml').read_text())
train.pop('base')
base.update(train)
# Keep the true P1 setting: adjacent-slice co-located positive pairs.
base['training']['partner_mode']='colocated'
for spec in folds:
    n=spec['fold']; folder=OUT/f'fold{n}'
    folder.mkdir(exist_ok=False)
    tr=set(spec['train']); te=set(spec['test'])
    assert len(tr)==16 and len(te)==4 and not tr&te and tr|te=={r['patient'] for r in records}
    rr=[]; mm=[]
    for r,m in zip(records,meta['records']):
        if r['patient'] not in tr|te: continue
        split='train' if r['patient'] in tr else 'val'
        r2=dict(r,split=split);m2=dict(m,split=split)
        rr.append(r2);mm.append(m2)
    assert len(rr)==2341
    (folder/'records.json').write_text(json.dumps(rr,separators=(',',':')))
    mdata=dict(meta);mdata['records']=mm
    (folder/'feature_metadata.json').write_text(json.dumps(mdata,separators=(',',':')))
    (folder/'split.json').write_text(json.dumps({'patients':{'CT':{'train':sorted(tr,key=int),'val':sorted(te,key=int)}}},indent=2)+'\n')
    # Geometry contains only fields used by the P1 partner sampler. All CT patients
    # have one CHAOS CT series; physical position is copied from the frozen records.
    geom=[{'sample_id':r['sample_id'],'patient_id':r['patient'],'series_uid':'CHAOS_CT_'+r['patient'],'physical_position':r['physical_position']} for r in rr if r['patient'] in tr]
    (folder/'train_geometry.json').write_text(json.dumps(geom,separators=(',',':')))
    cfg=dict(base)
    cfg['paths']=dict(base['paths'])
    for key,file in [('records','records.json'),('feature_metadata','feature_metadata.json'),('split_manifest','split.json'),('train_geometry','train_geometry.json')]:
        cfg['paths'][key]=str((folder/file).relative_to(ROOT))
    cfg['paths']['checkpoint']=str((folder/'training'/'final.pt').relative_to(ROOT))
    cfg['training']=dict(base['training'])
    cfg['training']['batches']=500
    cfg['training']['seed']=0
    cfg['training']['clean_teacher']=True
    # All fold configs are complete JSON/YAML; only clean_teacher differs from the ordinary P1 OOF config.
    cfg['seed']=0
    cfg['_root']=str(ROOT)
    (folder/'train_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (folder/'patients.json').write_text(json.dumps({'fold':n,'train':sorted(tr,key=int),'test':sorted(te,key=int)},indent=2)+'\n')
# Hash code/config/source identities; never hash or open any mask content here.
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
files=[ROOT/'audit/round9/AMENDED_FOLDS.json',ROOT/'audit/naming/image_records.json',ROOT/'audit/improve/metadata.json',ROOT/'audit/improve/B2_448_features.npy',ROOT/'src2/checkpoints/p1_seed0.pt',ROOT/'src2/configs/pipeline.yaml',ROOT/'src2/configs/train_config.yaml']
manifest={'protocol_sha256':sha(OUT/'PROTOCOL.md'),'stage':'prepared; no annotations read','inputs':{str(p.relative_to(ROOT)):sha(p) for p in files},'folds':folds,'prepared_files':{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.glob('fold*/**')) if p.is_file()}}
(OUT/'PREPARED.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'folds':len(folds),'ordered_slices':len(records),'train_patients_each':16,'test_patients_each':4,'prepared_manifest':sha(OUT/'PREPARED.json')},indent=2))
