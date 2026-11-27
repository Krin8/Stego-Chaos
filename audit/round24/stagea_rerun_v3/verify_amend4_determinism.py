"""Recompute the predeclared 2% sample of Round 24 Amendment 4 maps on CPU."""
from __future__ import annotations
import hashlib, json, platform, shutil, time, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[3]; AUD=ROOT/'audit/round24'; SCR=Path.home()/'stego_scratch/round24'
SAMPLE=AUD/'ROUND24_AMENDMENT_4_DETERMINISM_SAMPLE.json'
MAP_MAN=AUD/'stagea_rerun_v3/ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json'
TRAIN=AUD/'RUN24_TRAINING_SEAL.json'
EXPECTED={'sample':'bf7b7a160cb4377bdd247e74ce65cf48c5564cda639c39f5f8c438770d853a3a',
'train':'79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d',
'helper':'65f6d829de173c084c84599dcb5cea0e5162715b4f26c6f55e873eaa70c1998f'}
DECLS={'DECLARED.md':'c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037',
'DECLARED_AMENDMENT_1.md':'c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b',
'DECLARED_ADDENDUM_2.md':'571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142',
'DECLARED_ADDENDUM_3.md':'590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a',
'DECLARED_ADDENDUM_4.md':'ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63',
'DECLARED_ADDENDUM_5.md':'29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059',
'DECLARED_AMENDMENT_2.md':'dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7',
'DECLARED_AMENDMENT_3.md':'d6f91d328b6e9ea77487ae44ff9ec6a7aa98543f27b00fbbeb73c2f07dc34a1a',
'DECLARED_AMENDMENT_4.md':'372353960c5a2d4b2bf05b096d6c3e8c72cd86d102bb202a3987d9b801ccb91f',
'DECLARED_AMENDMENT_4_EXECUTION.md':'58f3b1f4044c4f3210e6d740ce31307264b9e6ea2d5d4414ba74123b7e99a694'}
SNAPS=(0,100,200,300,500,1000); KS=(16,32,48)

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()

def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 if free<15: raise RuntimeError(f'scratch below 15 GiB before {unit}: {free:.3f}')
 elapsed=(time.time()-json.loads((AUD/'stagea_rerun_v3/RESTART_BUDGET.json').read_text())['start_epoch'])/3600
 if elapsed>=40: raise RuntimeError('40-hour Stage A cap reached; reserve Stage B time')

def main():
 gate('determinism')
 for n,h in DECLS.items():
  if sha(AUD/n)!=h: raise RuntimeError('declaration hash mismatch '+n)
 if sha(SAMPLE)!=EXPECTED['sample'] or sha(TRAIN)!=EXPECTED['train']: raise RuntimeError('sample/training seal hash mismatch')
 if sha(AUD/'cluster_map_readout.py')!=EXPECTED['helper']: raise RuntimeError('helper hash mismatch')
 mm=json.loads(MAP_MAN.read_text())
 if mm.get('map_count')!=23040 or mm.get('labels_opened')!=0: raise RuntimeError('map manifest incomplete/provenance mismatch')
 samples=json.loads(SAMPLE.read_text())['sample']
 if len(samples)!=461: raise RuntimeError('expected 461 predeclared maps')
 grouped=defaultdict(list)
 for r in samples: grouped[(int(r['fold']),r['arm'],r['case'])].append(r)
 sys.path.insert(0,str(ROOT))
 from audit.round24 import train as base
 from audit.round24 import cluster_map_readout as maps
 torch.set_num_threads(2); torch.set_grad_enabled(False)
 tr=json.loads(TRAIN.read_text()); trecs={(r['arm'],int(r['fold']),int(r['batch'])):r for r in tr['training_units']}
 cfg=json.loads((ROOT/'src_eagle/configs/ct_seed0_full.json').read_text()); cfg['_root']=str(ROOT)
 cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
 results=[]; started=time.monotonic()
 for (fold,arm,case), rows in sorted(grouped.items()):
  gate(f'{fold}/{arm}/{case}')
  checks=[]
  for r in rows:
   b=int(r['batch']); k=int(r['K'])
   p=SCR/'stagea_rerun_v3/candidate_cluster_maps'/f'fold_{fold}'/arm/case/f'batch{b:04d}_K{k}.npy'
   q=p.with_suffix('.json')
   if not p.exists() or sha(p)!=json.loads(q.read_text())['new_map_sha256']: raise RuntimeError('map hash mismatch '+str(p))
   checks.append((r,p,json.loads(q.read_text())))
  meta,x=base.load_case(arm,case,verify_hash=True); windows=base.ensure_windowed(case,meta); n=len(meta['z_indices'])
  batches=sorted({int(r['batch']) for r in rows}); heads={}
  for b in batches:
   tr=trecs[(arm,fold,b)]
   if sha(Path(tr['checkpoint']))!=tr['checkpoint_sha256']: raise RuntimeError('checkpoint hash mismatch')
   ck=torch.load(Path(tr['checkpoint']),map_location='cpu',weights_only=False)
   h=base.ResidualHead().cpu().eval(); h.load_state_dict(ck['model'],strict=True); heads[b]=h
  extractor=base.KeyExtractor(cfg,device='cpu'); codes={b:[] for b in batches}
  try:
   for r0 in range(0,n,8):
    gate(f'rows {fold}/{arm}/{case}/{r0}')
    r1=min(n,r0+8); ims=[]; toks=[]
    for ri in range(r0,r1):
     im=np.asarray(windows[ri],dtype=np.float32)/65535.
     if arm=='W': area=base.crop(im,meta['boxes'][ri])
     else:
      y,x0,y1,x1=map(int,meta['rectangles'][ri]); area=im[y:y1,x0:x1]
     ims.append(base.img_tensor(area)); toks.append(np.asarray(x[ri],dtype=np.float32).reshape(28,28,768).transpose(2,0,1).copy())
    image=torch.stack(ims); t=torch.from_numpy(np.stack(toks))
    with torch.inference_mode():
     key=extractor(image)
     for b in batches:
      z=F.normalize(t,dim=1) if b==0 else heads[b](t,key)
      codes[b].append(z.detach().cpu().numpy().transpose(0,2,3,1).astype(np.float32,copy=True))
    del image,t,key,ims,toks
  finally: extractor.close()
  codearr={b:np.concatenate(codes[b],axis=0) for b in batches}
  centers,_=maps.load_centers(arm,fold)
  for r,p,receipt in checks:
   b=int(r['batch']);k=int(r['K']); code=codearr[b]
   ch=hashlib.sha256(code.tobytes(order='C')).hexdigest()
   code_hash_equal=(ch==receipt['normalized_code_tensor_sha256'])
   if not code_hash_equal: raise RuntimeError(f'code tensor hash mismatch {fold}/{arm}/{case}/b{b}/K{k}')
   ids=maps.kmeans_assign(code.reshape(-1,768),centers[(b,k)]).reshape(n,784)
   expected=np.load(p,mmap_mode='r',allow_pickle=False)
   if ids.dtype!=expected.dtype or ids.shape!=expected.shape or not np.array_equal(ids,expected):
    raise RuntimeError(f'non-determinism {fold}/{arm}/{case}/b{b}/K{k}')
   results.append({'fold':fold,'arm':arm,'case':case,'batch':b,'K':k,'map_sha256':sha(p),'code_sha256_recomputed':ch,'code_hash_equal_to_first_pass':code_hash_equal,'bitwise_equal':True})
   del ids,expected
  print('AMEND4_DETERMINISM_CASE',fold,arm,case,'maps',len(checks),'total',len(results),flush=True)
  del codearr,windows,x
 out={'schema':'Round24 Amendment4 seeded 2 percent deterministic map reproduction','sample_sha256':sha(SAMPLE),'map_manifest_sha256':sha(MAP_MAN),'helper_sha256':sha(AUD/'cluster_map_readout.py'),'script_sha256':sha(Path(__file__)),'device':'cpu','dtype':'float32 code/centers, uint8 maps','python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'sampled_maps':len(results),'all_bitwise_equal':len(results)==461 and all(r['bitwise_equal'] for r in results),'code_tensor_hash_equal_count':sum(r['code_hash_equal_to_first_pass'] for r in results),'maps':results,'elapsed_seconds':time.monotonic()-started,'labels_opened':0,'test_features_opened':0,'mri_opened':0,'free_GiB':shutil.disk_usage(SCR).free/2**30}
 p=AUD/'stagea_rerun_v3/ROUND24_AMENDMENT_4_DETERMINISM_RESULT.json'; p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
 (AUD/'stagea_rerun_v3/ROUND24_AMENDMENT_4_DETERMINISM_RESULT.sha256').write_text(sha(p)+'  '+p.name+'\n')
 print('AMEND4_DETERMINISM_DONE',sha(p),out['sampled_maps'],out['all_bitwise_equal'],flush=True)

if __name__=='__main__': main()
