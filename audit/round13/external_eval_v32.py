"""Round13 shared prediction entry point. External evaluation deliberately locked."""
from pathlib import Path
import json,time,types
from runtime import OUT,ROOT,sha,stamp

def prepare(values,seq):
 from v31_amended import np,body_box,normalize,normalize_repaired,geometry
 from chaos_preprocessing import normalize_pixels
 from types import SimpleNamespace
 if seq=='CT':
  im=np.rint(normalize_pixels(values,'CT',1,0)*65535).astype(np.uint16).astype(np.float32)/65535.
  if im.shape!=(512,512):raise ValueError('Frozen CT native shape must be512x512')
  box,empty=body_box(im)
  return im,dict(box=box,shape=list(im.shape),flags=dict(empty_body=empty,constant=bool(im.max()==im.min())))
 if seq not in ['T1DUAL','T2SPIR']:raise ValueError('Declare T1/T2 route explicitly; never infer sequence')
 fn=normalize if seq=='T1DUAL' else normalize_repaired
 ns=dict(fn.__globals__);ns['pydicom']=SimpleNamespace(dcmread=lambda *a,**kw:SimpleNamespace(Modality='MR',pixel_array=values))
 f=types.FunctionType(fn.__code__,ns,fn.__name__,fn.__defaults__)
 im,body,box,flags=f('documented_'+seq)
 if seq=='T2SPIR':box=[0,0,max(im.shape)]
 _,_,bbox=geometry(body,box)
 return im,dict(box=box,shape=list(im.shape),body_bbox=bbox,flags=flags)

class Runner:
 def __init__(self,ct_assets=True):
  import v31_amended as v
  self.v=v;start=time.monotonic();f=json.loads((OUT/'FROZEN_V32_SOURCE.json').read_text())
  for n,h in json.loads((OUT/'DECLARATION_AMENDED_MANIFEST.json').read_text())['files'].items():assert sha(OUT/n)==h,n
  assert sha(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')==f['weights_sha256']
  self.model=v.Model();assert not self.model.net.full_model.training and all(not p.requires_grad for p in self.model.net.full_model.parameters())
  assert abs(self.model.scale-f['logit_scale'])<1e-6
  for seq in ['CT','T1DUAL','T2SPIR']:
   for var in ['base','P1','P2','P3']:assert v.prompts(seq,var)==f['prompts'][seq][var]
   self.model.text(seq)
  self.assets=None
  if ct_assets:
   d=OUT/'chaos_all20';seal=json.loads((d/'ASSET_SEAL.json').read_text())
   for name,h in seal['files'].items():assert sha(d/name)==h,name
   self.assets=json.loads((d/'prototype_fit.json').read_text());self.centers=v.np.load(d/'k8_s0/centers.npy',allow_pickle=False);self.prototypes=v.np.load(d/'prototypes.npy',allow_pickle=False)
  self.load_seconds=time.monotonic()-start
 def run_slice(self,values,seq):
  v=self.v;start=time.monotonic();im,rec=prepare(values,seq);inp=v.image_tensor(v.crop_image(im,rec['box']),448)[None]
  # Same full forward populates both hooks. V12 preserves frozen fp16 storage roundtrip.
  ft=self.model.extract(inp,'V12',True)
  with v.torch.inference_mode():b12=v.F.normalize(self.model.trunk.norm(self.model.capture['B12'])[:,1:],dim=-1)[0].cpu().numpy()
  common=time.monotonic()-start;pred={};soft={};timings={};components={'preprocess_and_base_forward':common}
  if seq=='CT':
   if self.assets is None:raise RuntimeError('Missing all20 CHAOS assets')
   import prototype_helpers as ph,refinement_helpers as rh
   for arm in ['A1','A4']:
    t=time.monotonic();a=self.assets
    if a['N3'] is None or (arm=='A1' and a['liver_index'] is None):field=v.np.zeros(im.shape,v.np.float32)
    elif arm=='A1':
     # Exact E0 channel-normalization + float64 negative squared-distance softmax.
     x=v.F.normalize(v.torch.from_numpy(b12.copy()).reshape(28,28,768).permute(2,0,1)[None],dim=1)[0].permute(1,2,0).reshape(784,768).numpy()
     ph.temp=a['temperature'];prob=ph.soft(x,self.prototypes)[:,a['liver_index']].reshape(28,28);field=rh.guided(im,rh.inverse(prob,rec['box']))
    else:
     ds=v.distances(b12,self.centers);w=v.np.exp(-(ds-ds.min(1,keepdims=True))/a['temperature']);w/=w.sum(1,keepdims=True);prob=w[:,a['N3']].reshape(28,28)
     field=rh.guided(im,rh.inverse(prob,rec['box']))
    pred[arm]=rh.finish(field>=(.20 if arm=='A1' else .30))[None];soft[arm]=field;timings[arm]=time.monotonic()-t
   t=time.monotonic();base=self.model.probability(ft,seq,scale_factor=1.).reshape(28,28,15);p=v.predict(base,im,rec,seq,448,False,.40);pred['A2']=p[1,:1];soft['A2']=base;timings['A2']=time.monotonic()-t
   t=time.monotonic();shift=self.model.shifted_grid(inp,{1.:base[None]},seq)[1.][0];shift_seconds=time.monotonic()-t;components['additional_three_shift_forwards']=shift_seconds
   for arm,thr in [('A3',.40),('A5',.30)]:
    t=time.monotonic();pred[arm]=v.predict(shift,im,rec,seq,448,True,thr)[1,:1];soft[arm]=shift;timings[arm]=time.monotonic()-t
  else:
   scale=.5;thr=.30 if seq=='T1DUAL' else .40;t=time.monotonic();base=self.model.probability(ft,seq,scale_factor=scale).reshape(28,28,15);pred['B1']=v.predict(base,im,rec,seq,448,False,thr)[1];soft['B1']=base;timings['B1']=time.monotonic()-t
   t=time.monotonic();shift=self.model.shifted_grid(inp,{scale:base[None]},seq)[scale][0];components['additional_three_shift_forwards']=time.monotonic()-t
   t=time.monotonic();pred['B2']=v.predict(shift,im,rec,seq,448,True,thr)[1];soft['B2']=shift;timings['B2']=time.monotonic()-t
   t=time.monotonic();default=self.model.probability(ft,seq,scale_factor=1.).reshape(28,28,15);pred['B3']=v.predict(default,im,rec,seq,448,False,.5)[1];soft['B3']=default;timings['B3']=time.monotonic()-t
  total=time.monotonic()-start
  # Shared base time divided over arms; shift time divided only between shifted arms.
  count=len(pred);shiftarms=['A3','A5'] if seq=='CT' else ['B2'];amortized={arm:timings[arm]+common/count+(components['additional_three_shift_forwards']/len(shiftarms) if arm in shiftarms else 0) for arm in pred}
  return pred,soft,im,rec,dict(total_seconds=total,exclusive_arm_seconds=timings,amortized_arm_seconds=amortized,shared_components_seconds=components)

def main():
 import argparse
 p=argparse.ArgumentParser(__doc__);p.add_argument('--development-check',action='store_true');p.add_argument('--sequence',choices=['CT','T1DUAL','T2SPIR'],required=True);a=p.parse_args()
 if not a.development_check:raise SystemExit('External evaluation locked: ask user after completed readiness; no external prediction executed.')
 # Full-patient timing uses this exact entry, frozen fixture list, all applicable arms.
 from runtime import install
 doc=json.loads((OUT/'CHAOS_TIMING_FIXTURES.json').read_text());groups=[r for r in doc if r['sequence']==a.sequence];paths=[r['dicom'] for group in groups for r in group['slices']]
 for name in paths:
  q=Path(name)
  if not q.exists() or q.stat().st_flags&0x40000000:raise SystemExit('STOP unavailable development input '+name)
 access=install('timing_'+a.sequence,paths)
 import numpy as np,pydicom
 from geometry import orientation,canonical
 dest=OUT/'timing'/a.sequence;dest.mkdir(parents=True,exist_ok=False)
 runner=Runner(ct_assets=a.sequence=='CT');results=[]
 for group in groups:
  start=time.monotonic();records=[];summed={};hashes={};folder=dest/group['patient'];folder.mkdir()
  for j,r in enumerate(group['slices']):
   path=Path(r['dicom']);hashes[str(path)]=sha(path);ds=pydicom.dcmread(path);tr=orientation(list(ds.ImageOrientationPatient));raw=ds.pixel_array.astype(np.float64)
   if a.sequence=='CT':raw=raw*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
   raw=canonical(raw,tr);pred,soft,im,rec,tm=runner.run_slice(raw,a.sequence)
   for arm,m in pred.items():
    np.savez_compressed(folder/f'{j:04d}_{arm}.npz',bits=np.packbits(m,axis=-1),shape=np.asarray(m.shape));summed[arm]=summed.get(arm,0)+tm['amortized_arm_seconds'][arm]
   records.append(dict(index=j,sample_id=r['sample_id'],input_sha256=hashes[str(path)],geometry=rec,orientation=tr,timing=tm))
   if j%10==0:print('TIMING',a.sequence,group['patient'],j,len(group['slices']),stamp(),flush=True)
  row=dict(patient=group['patient'],sequence=a.sequence,slices=len(records),elapsed_seconds=time.monotonic()-start,amortized_arm_seconds=summed,records=records,input_hashes=hashes)
  results.append(row);(folder/'records.json').write_text(json.dumps(row,indent=2)+'\n')
  (dest/'TIMING.json').write_text(json.dumps(dict(model_load_seconds=runner.load_seconds,patients=results,label_opens=0,external_pixel_opens=0),indent=2)+'\n')
 (dest/'STAGE_A_SEAL.json').write_text(json.dumps({'timestamp':stamp(),'files':{str(f.relative_to(dest)):sha(f) for f in dest.rglob('*') if f.is_file()},'declaration':sha(OUT/'DECLARED_EXTERNAL.md'),'labels_opened':0},indent=2)+'\n')
 print('TIMING_SEALED',a.sequence,stamp(),flush=True)
if __name__=='__main__':main()
