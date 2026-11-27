"""Prepared external evaluator. NOT run on external data in Round9.
Full mode launches separate image-only and scoring processes, with a hash seal between.
"""
import argparse,json,sys,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--images',type=Path,required=True);p.add_argument('--labels',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--dry-run',action='store_true');p.add_argument('--phase',choices=['full','predict','score'],default='full');a=p.parse_args()
if not a.output.resolve().is_relative_to(P):raise ValueError('Outputs must remain under audit/round9/')
if a.dry_run:
 # Deliberately do not open --labels or any pixel file, and do not load the model.
 doc=json.loads(a.images.read_text());assert doc['schema']==1
 frozen=json.loads((P/'FROZEN_V31.json').read_text());assert set(frozen['settings'])=={'CT','T1DUAL','T2SPIR'}
 assert all('mask' not in r and 'label' not in r for r in doc['images'])
 a.output.mkdir(parents=True,exist_ok=False)
 (a.output/'DRY_RUN.json').write_text(json.dumps(dict(status='schema/command dry run only; no image inference',opened=[str(a.images),str(P/'FROZEN_V31.json')],label_files_opened=[],input_count=len(doc['images']),configuration=frozen['settings'],method='V3.1-base448; normalized M1/P1/P2/P3 ensemble;15words;F1',wording='label-free inference with label-assisted development choices',unverified=['DICOM-only input','orientation conversion','cohort','licence','slice policy','minimum sample size','external performance','end-to-end external inference'],external_data_run=False),indent=2))
 sys.exit(0)
if a.phase=='full':
 if a.labels is None:raise ValueError('Full evaluation requires a separate labels index')
 base=[sys.executable,str(Path(__file__).resolve()),'--images',str(a.images),'--output',str(a.output)]
 subprocess.run(base+['--phase','predict'],check=True)
 subprocess.run(base+['--phase','score','--labels',str(a.labels)],check=True);sys.exit(0)
from v31_amended import *
if a.phase=='predict':
 R=guard(labels=False);started=now();doc=read(a.images);assert doc['schema']==1
 assert doc['orientation_confirmed_patient_right_image_left'] is True
 assert doc['native_geometry_verified'] is True
 assert doc['licence_permission_confirmed'] is True
 a.output.mkdir(parents=True,exist_ok=False);model=Model();records=[];frozen=read(P/'FROZEN_V31.json')
 assert sha(P/'v31_amended.py')==frozen['inference_source_sha256'];assert sha(P/'common.py')==frozen['common_source_sha256']
 assert sha(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')==frozen['weights_sha256']
 for i,r in enumerate(doc['images']):
  assert not any(k in r for k in ['mask','label']);seq=r['sequence'];path=Path(r['dicom'])
  if seq=='CT':im=load_plane(path);box,empty=body_box(im);rec=dict(box=box,shape=list(im.shape),flags=dict(empty_body=empty,constant=bool(im.max()==im.min())))
  else:
   if seq not in ['T1DUAL','T2SPIR']:raise ValueError(seq)
   im,body,box,flags=(normalize if seq=='T1DUAL' else normalize_repaired)(path)
   if seq=='T2SPIR':box=[0,0,max(im.shape)]
   _,_,bbox=geometry(body,box);rec=dict(box=box,shape=list(im.shape),body_bbox=bbox,flags=flags)
  f=model.extract(image_tensor(crop_image(im,rec['box']),448)[None]);setting=frozen['settings'][seq];prob=model.probability(f,seq,scale_factor=setting['scale_multiplier']).reshape(28,28,15);pred=predict(prob,im,rec,seq,threshold=setting['threshold'])[1]
  name=f'{i:06d}.npy';np.save(a.output/name,pred);records.append(dict(sample_id=r['sample_id'],patient=r['patient'],sequence=seq,prediction=name,geometry=rec))
 dump(a.output/'records.json',records);dump(a.output/'stageA_ledger.json',dict(started=started,finished=now(),labels_read=False,reads=R))
 dump(a.output/'STAGE_A_SEAL.json',dict(timestamp=now(),frozen_sha256=sha(P/'FROZEN_V31.md'),frozen_json_sha256=sha(P/'FROZEN_V31.json'),files={str(f.relative_to(a.output)):sha(f) for f in a.output.iterdir() if f.is_file()}))
else:
 R=guard(labels=True);seal=read(a.output/'STAGE_A_SEAL.json');assert all(sha(a.output/n)==h for n,h in seal['files'].items());assert seal['frozen_sha256']==sha(P/'FROZEN_V31.md');assert seal['frozen_json_sha256']==sha(P/'FROZEN_V31.json')
 labels=read(a.labels);records=read(a.output/'records.json');counts={};slice_metrics={}
 for r in records:
  lr=labels[r['sample_id']];y=np.array(Image.open(lr['mask']));pred=np.load(a.output/r['prediction']);assert y.shape==pred.shape[1:]
  for j,organ in enumerate(['liver'] if r['sequence']=='CT' else ORGANS):
   code=lr['organ_codes'][organ];gt=y==code;pr=pred[j].astype(bool);key=(r['sequence'],r['patient'],organ);counts.setdefault(key,np.zeros(3,np.int64));c=np.array([(pr&gt).sum(),(pr&~gt).sum(),(~pr&gt).sum()]);counts[key]+=c;tp,fp,fn=map(int,c);slice_metrics.setdefault(key,[]).append([tp/(tp+fp+fn) if tp+fp+fn else 1.,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.])
 rows=[]
 for (seq,pid,o),(tp,fp,fn) in counts.items():rows.append(dict(sequence=seq,patient=pid,organ=o,IoU=float(tp/max(1,tp+fp+fn)),Dice=float(2*tp/max(1,2*tp+fp+fn)),mean_slice_IoU=float(np.mean(slice_metrics[seq,pid,o],axis=0)[0]),mean_slice_Dice=float(np.mean(slice_metrics[seq,pid,o],axis=0)[1])))
 summary=[]
 for seq,o in sorted({(r['sequence'],r['organ']) for r in rows}):
  subset=[r for r in rows if r['sequence']==seq and r['organ']==o];values={}
  for k in ['IoU','Dice','mean_slice_IoU','mean_slice_Dice']:
   v=np.array([r[k] for r in subset]);values[k]=dict(mean=float(v.mean()),sample_sd=float(v.std(ddof=1)) if len(v)>1 else None,min=float(v.min()),max=float(v.max()))
  summary.append(dict(sequence=seq,organ=o,patients=len(subset),metrics=values))
 dump(a.output/'scores.json',dict(per_patient=rows,summary=summary));dump(a.output/'stageB_ledger.json',dict(reads=R,seal_sha256=sha(a.output/'STAGE_A_SEAL.json'),label_use='scoring only'))
