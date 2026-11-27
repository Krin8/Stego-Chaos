"""Frozen V3.1 DICOM/NIfTI Stage A. External execution stays locked in this round."""
import argparse,json,sys,types
from pathlib import Path
from runtime import OUT,ROOT,install,sha,stamp
p=argparse.ArgumentParser(__doc__);p.add_argument('--images',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--development-check',action='store_true');a=p.parse_args()
if not a.development_check:raise SystemExit('External execution locked: complete USER fields, freeze case/documentation list and obtain execution authorization.')
if not a.output.resolve().is_relative_to(OUT):raise ValueError('Round11 outputs only')
fixture=json.loads((OUT/'CHAOS_CONVERTED_IMAGES.json').read_text());doc=json.loads(a.images.read_text())
if fixture!=doc or doc['scope']!='CHAOS_DEVELOPMENT_ONLY':raise ValueError('Only frozen CHAOS conversion fixtures permitted')
reads=install('inference',[r['path'] for r in doc['images']]);started=stamp()
from v31_amended import *
from geometry import orientation,canonical,native,load_nifti,to_native,save_native_prediction,sequence_from_metadata
from chaos_preprocessing import normalize_pixels
from types import SimpleNamespace
frozen=read(ROOT/'audit/round9/FROZEN_V31.json');ids=read(OUT/'SOURCE_IDENTITIES.json')
for path,h in ids['files'].items():assert sha(path)==h,path
assert sha(OUT/'common.py')==frozen['common_source_sha256'];assert sha(OUT/'v31_amended.py')==frozen['inference_source_sha256']
assert sha(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')==frozen['weights_sha256']
assert sha(OUT/'EXTERNAL_PREREG.md')==read(OUT/'PREREG_HASH.json')['sha256']
for r in doc['images']:assert sha(r['path'])==r['sha256']
a.output.mkdir(exist_ok=False)
model=Model();assert not model.net.training and all(not q.requires_grad for q in model.net.full_model.parameters())
assert abs(model.scale-frozen['logit_scale'])<1e-6
for seq in frozen['settings']:
 for variant in ['base','P1','P2','P3']:assert prompts(seq,variant)==frozen['prompts'][seq][variant]

def prepare(values,seq,dicom_path=None,tr=None):
 if seq=='CT':
  if dicom_path is not None:im=canonical(load_plane(dicom_path),tr)
  else:
   # HU has already been applied; invoke the original window with identity rescale.
   im=np.rint(normalize_pixels(values,'CT',1,0)*65535).astype(np.uint16).astype(np.float32)/65535.
  if im.shape!=(512,512):raise ValueError('Frozen CT native frame is 512x512')
  box,empty=body_box(im);return im,dict(box=box,shape=list(im.shape),flags=dict(empty_body=empty,constant=bool(im.max()==im.min())))
 fn=normalize if seq=='T1DUAL' else normalize_repaired
 ns=dict(fn.__globals__);ns['pydicom']=SimpleNamespace(dcmread=lambda *args,**kw:SimpleNamespace(Modality='MR',pixel_array=values))
 normalized=types.FunctionType(fn.__code__,ns,fn.__name__,fn.__defaults__)
 im,body,box,flags=normalized('documented_'+seq)
 if seq=='T2SPIR':box=[0,0,max(im.shape)]
 _,_,bbox=geometry(body,box)
 return im,dict(box=box,shape=list(im.shape),body_bbox=bbox,flags=flags)
records=[]
for i,r in enumerate(doc['images']):
 path=Path(r['path']);seq=r['sequence'];setting=frozen['settings'][seq]
 if r['kind']=='nifti':volume,tr=load_nifti(path,r['documentation'])
 else:
  ds=pydicom.dcmread(path);assert sequence_from_metadata(ds,doc['sequence_rules'])==seq
  tr=orientation(list(ds.ImageOrientationPatient));volume=canonical(ds.pixel_array,tr)[None]
  if seq=='CT' and ('RescaleSlope' not in ds or 'RescaleIntercept' not in ds):raise ValueError('Missing CT rescale')
 stacks={arm:[] for arm in ['base','shift']};probabilities=[];processed=[];geometries=[]
 for z,values in enumerate(volume):
  im,rec=prepare(values,seq,path if r['kind']=='dicom' else None,tr)
  inp=image_tensor(crop_image(im,rec['box']),448)[None];features=model.extract(inp)
  prob=model.probability(features,seq,scale_factor=setting['scale_multiplier']).reshape(28,28,15)
  shifted=model.shifted_grid(inp,{setting['scale_multiplier']:prob[None]},seq)[setting['scale_multiplier']][0]
  for arm,grid in [('base',prob),('shift',shifted)]:stacks[arm].append(predict(grid,im,rec,seq,448,arm=='shift',setting['threshold']))
  probabilities.append(prob);processed.append(im);geometries.append(rec)
  print('PREDICTED',r['kind'],seq,z+1,'/',len(volume),flush=True)
 outputs={}
 for arm,parts in stacks.items():
  can=np.stack(parts,axis=2) # hard/F1, organ, superior-slice, row, col
  restored=to_native(can,tr) if r['kind']=='nifti' else native(can[:,:,0],tr)
  name=f'{i:03d}_{arm}_native.npy';np.save(a.output/name,restored,allow_pickle=False);outputs[arm]=name
  np.save(a.output/f'{i:03d}_{arm}_canonical.npy',can,allow_pickle=False)
  if r['kind']=='nifti':
   for method in range(2):
    for organ,nameorg in enumerate(ORGANS):save_native_prediction(a.output/f'{i:03d}_{arm}_{method}_{nameorg}.nii.gz',can[method,organ],tr)
 np.save(a.output/f'{i:03d}_probabilities.npy',np.stack(probabilities),allow_pickle=False)
 np.save(a.output/f'{i:03d}_preprocessed.npy',np.stack(processed),allow_pickle=False)
 records.append(dict(**r,orientation=tr,geometry=geometries,outputs=outputs,setting=setting))
dump(a.output/'records.json',records)
dump(a.output/'stageA_ledger.json',dict(started=started,finished=stamp(),labels_opened=0,external_images_opened=0,read_paths=list(reads)))
dump(a.output/'STAGE_A_SEAL.json',dict(timestamp=stamp(),prereg_sha256=sha(OUT/'EXTERNAL_PREREG.md'),frozen_json_sha256=sha(ROOT/'audit/round9/FROZEN_V31.json'),source_sha256={x.name:sha(x) for x in OUT.glob('*.py')},files={x.name:sha(x) for x in a.output.iterdir() if x.is_file()},stageB_run=False))
print('SEALED',a.output,flush=True)
