"""Round10 image-only real-inference dry run. External execution remains locked."""
import argparse,json,sys,types
from pathlib import Path
from runtime import OUT,ROOT,install,sha,stamp
p=argparse.ArgumentParser(__doc__)
p.add_argument('--images',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--development-check',action='store_true',help='CHAOS-only inference parity check; never scores labels')
a=p.parse_args()
if not a.development_check:raise SystemExit('External execution locked: complete USER fields and obtain execution authorization. Only --development-check is enabled.')
if not a.output.resolve().is_relative_to(OUT):raise ValueError('Outputs must remain under audit/round10')
doc=json.loads(a.images.read_text());fixture=json.loads((OUT/'CHAOS_DRY_RUN_IMAGES.json').read_text())
if doc!=fixture or doc['scope']!='CHAOS_DEVELOPMENT_ONLY':raise ValueError('Dry run accepts only frozen local CHAOS fixtures')
reads=install('inference',[r['dicom'] for r in doc['images']]);start=stamp()
from v31_amended import *
from geometry_labels import orientation,canonical,native,sequence_from_metadata
from types import SimpleNamespace
frozen=read(ROOT/'audit/round9/FROZEN_V31.json');ids=read(OUT/'SOURCE_IDENTITIES.json')
for path,h in ids['files'].items():assert sha(path)==h,path
assert sha(OUT/'v31_amended.py')==frozen['inference_source_sha256']
assert sha(OUT/'common.py')==frozen['common_source_sha256']
assert sha(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')==frozen['weights_sha256']
prereg=read(OUT/'PREREG_HASH.json');assert sha(OUT/'EXTERNAL_PREREG.md')==prereg['sha256']
a.output.mkdir(parents=True,exist_ok=False)
model=Model();assert not model.net.training and all(not q.requires_grad for q in model.net.full_model.parameters())
assert abs(model.scale-frozen['logit_scale'])<1e-6
for seq in frozen['settings']:
 for variant in ['base','P1','P2','P3']:assert prompts(seq,variant)==frozen['prompts'][seq][variant]
records=[]
for i,r in enumerate(doc['images']):
 path=Path(r['dicom']);ds=pydicom.dcmread(path)
 seq=sequence_from_metadata(ds,doc['sequence_rules']);assert seq==r['sequence']
 tr=orientation(list(ds.ImageOrientationPatient));pixels=canonical(ds.pixel_array,tr)
 if seq=='CT':
  if 'RescaleSlope' not in ds or 'RescaleIntercept' not in ds:raise ValueError('CT rescale metadata missing')
  im=canonical(load_plane(path),tr);box,empty=body_box(im)
  rec=dict(box=box,shape=list(im.shape),flags=dict(empty_body=empty,constant=bool(im.max()==im.min())))
 else:
  # Execute the frozen normalizer on canonically permuted stored pixels;
  # its calculations and intensity policy remain byte-for-byte unchanged.
  fn=normalize if seq=='T1DUAL' else normalize_repaired
  ns=dict(fn.__globals__);ns['pydicom']=SimpleNamespace(dcmread=lambda *args,**kw:SimpleNamespace(Modality='MR',pixel_array=pixels))
  normalized=types.FunctionType(fn.__code__,ns,fn.__name__,fn.__defaults__)
  im,body,box,flags=normalized(path)
  if seq=='T2SPIR':box=[0,0,max(im.shape)]
  _,_,bbox=geometry(body,box);rec=dict(box=box,shape=list(im.shape),body_bbox=bbox,flags=flags)
 setting=frozen['settings'][seq];inp=image_tensor(crop_image(im,rec['box']),448)[None]
 f=model.extract(inp);prob=model.probability(f,seq,scale_factor=setting['scale_multiplier']).reshape(28,28,15)
 unit=model.probability(f,seq,scale_factor=1.).reshape(28,28,15)
 shifts=model.shifted_grid(inp,{setting['scale_multiplier']:prob[None]},seq)[setting['scale_multiplier']][0]
 outputs={}
 for arm,grid in [('base',prob),('shift',shifts)]:
  pred=predict(grid,im,rec,seq,res=448,shifted=arm=='shift',threshold=setting['threshold'])
  name=f'{i:03d}_{arm}.npy';np.save(a.output/name,native(pred,tr),allow_pickle=False);outputs[arm]=name
 np.save(a.output/f'{i:03d}_probability_unit.npy',unit,allow_pickle=False)
 np.save(a.output/f'{i:03d}_features.npy',f,allow_pickle=False)
 records.append(dict(**r,orientation=tr,geometry=rec,input_sha256=sha(path),outputs=outputs,probability_unit=f'{i:03d}_probability_unit.npy',setting=setting))
 print('PREDICTED',seq,r['sample_id'],'shape',list(im.shape),flush=True)
dump(a.output/'records.json',records)
dump(a.output/'stageA_ledger.json',dict(started=start,finished=now(),labels_opened=0,external_images_opened=0,source='local CHAOS dry-run fixtures only',read_paths=list(reads)))
dump(a.output/'STAGE_A_SEAL.json',dict(timestamp=now(),prereg_sha256=sha(OUT/'EXTERNAL_PREREG.md'),frozen_json_sha256=sha(ROOT/'audit/round9/FROZEN_V31.json'),source_sha256={x.name:sha(x) for x in OUT.glob('*.py')},files={x.name:sha(x) for x in a.output.iterdir() if x.is_file()},stageB_run=False))
print('SEALED',a.output/'STAGE_A_SEAL.json',flush=True)
