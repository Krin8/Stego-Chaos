"""Generate sealed image-only soft scores for Round 24 N-dense readouts.

Each saved map contains the training-fold-selected N-dense cluster probability
for liver and spleen at the declared 28x28 every-third-slice grid. No labels,
TEST inputs, or MRI inputs are read.
"""
from __future__ import annotations
import hashlib, json, os, platform, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from audit.round24 import train as base
from audit.round24 import cluster_map_readout as maps

AUD=ROOT/'audit/round24'; SCR=Path.home()/'stego_scratch/round24'
OUT=SCR/'stagea_rerun_v3/candidate_ndense_soft_scores_amend4'
OUT_AUD=AUD/'stagea_rerun_v3/candidate_ndense_soft_scores_amend4'
DECLS={'DECLARED.md':'c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037',
 'DECLARED_AMENDMENT_1.md':'c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b',
 'DECLARED_ADDENDUM_2.md':'571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142',
 'DECLARED_ADDENDUM_3.md':'590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a',
 'DECLARED_ADDENDUM_4.md':'ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63','DECLARED_ADDENDUM_5.md':'29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059','DECLARED_AMENDMENT_2.md':'dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7','DECLARED_AMENDMENT_3.md':'d6f91d328b6e9ea77487ae44ff9ec6a7aa98543f27b00fbbeb73c2f07dc34a1a','DECLARED_AMENDMENT_4.md':'372353960c5a2d4b2bf05b096d6c3e8c72cd86d102bb202a3987d9b801ccb91f','DECLARED_AMENDMENT_4_EXECUTION.md':'58f3b1f4044c4f3210e6d740ce31307264b9e6ea2d5d4414ba74123b7e99a694'}
TRAIN_SHA='79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d'
SNAPS=(0,100,200,300,500,1000); KS=(16,32,48); ARMS=('W','R')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 started=json.loads((AUD/'stagea_rerun_v3/RESTART_BUDGET.json').read_text())['start_epoch']
 elapsed=(time.time()-started)/3600
 with (AUD/'stagea_rerun_v3/RUN24_FREE_SPACE.jsonl').open('a') as f:
  f.write(json.dumps({'unit':'N-dense soft scores '+unit,'free_GiB':free,'elapsed_wall_hours':elapsed,'utc_epoch':time.time(),'labels_opened':0,'test_features_opened':0,'mri_opened':0})+'\n')
 if free<15:raise RuntimeError(f'STOP below 15 GiB before {unit}: {free:.3f}')
 if elapsed>=40:raise RuntimeError(f'STOP 48-hour cap before {unit}: {elapsed:.3f} h')
 for n,h in DECLS.items():
  if sha(AUD/n)!=h:raise RuntimeError('declaration hash mismatch '+n)

def main():
 gate('preflight')
 if sha(AUD/'RUN24_TRAINING_SEAL.json')!=TRAIN_SHA:raise RuntimeError('training seal hash mismatch')
 cmap=AUD/'stagea_rerun_v3/ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json'
 cdata=json.loads(cmap.read_text())
 if sha(cmap)!=(AUD/'stagea_rerun_v3/ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json.sha256').read_text().split()[0] or cdata.get('stageA_complete') or cdata.get('labels_opened')!=0:raise RuntimeError('candidate cluster map partial seal invalid')
 choice_path=AUD/'stagea_rerun_v3/N1_N2_N3_ND_CHOICES_AMEND4.json'
 if sha(choice_path)!=(AUD/'stagea_rerun_v3/N1_N2_N3_ND_CHOICES_AMEND4.sha256').read_text().split()[0]:raise RuntimeError('N1/N2/N3/N-dense choice seal invalid')
 choices=json.loads(choice_path.read_text())
 if choices.get('record_count')!=180 or choices.get('labels_opened')!=0:raise RuntimeError('incomplete or non-image-only decisions')
 records={(int(r['fold']),r['feature_arm'],int(r['snapshot']),int(r['K'])):r for r in choices['records']}
 train_seal=json.loads((AUD/'RUN24_TRAINING_SEAL.json').read_text())
 outunits=[]
 for fold in range(5):
  for arm in ARMS:
   gate(f'start fold{fold}_{arm}')
   ixp=AUD/'stagea_rerun_v3/candidate_cluster_maps'/f'fold_{fold}_{arm}_cluster_map_index.json'
   ixu=next(u for u in cdata['units'] if int(u['fold'])==fold and u['arm']==arm)
   if sha(ixp)!=ixu['index_sha256']:raise RuntimeError('cluster index hash mismatch '+str(ixp))
   ixdata=json.loads(ixp.read_text())
   if len(ixdata['maps'])!=128*6*3:raise RuntimeError('incomplete cluster index')
   maplookup={(r['case'],int(r['snapshot']),int(r['K'])):r for r in ixdata['maps']}
   device='cpu'
   torch.set_num_threads(2);torch.set_grad_enabled(False)
   heads,head_hashes=maps.load_heads(arm,fold,train_seal,device)
   centers,cmeta=maps.load_centers(arm,fold)
   cfg=json.loads((ROOT/'src_eagle/configs/ct_seed0_full.json').read_text())
   cfg['_root']=str(ROOT);cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
   extractor=base.KeyExtractor(cfg,device=device)
   unit_start=time.monotonic();unit_records=[]
   try:
    for ci,case in enumerate(sorted(base.DEV),1):
     gate(f'fold{fold}_{arm}_{case}')
     case_recs=[]
     for snap in SNAPS:
      for k in KS:
       p=OUT/f'fold_{fold}'/arm/case/f'batch{snap:04d}_K{k}.npy';q=p.with_suffix('.json')
       if p.exists() and q.exists():
        rec=json.loads(q.read_text())
        if sha(p)!=rec.get('sha256') or rec.get('labels_opened')!=0:raise RuntimeError('existing soft-score hash/provenance mismatch '+str(p))
        unit_records.append(rec);continue
       case_recs.append((snap,k,p,q))
     if not case_recs:continue
     meta,x=base.load_case(arm,case)
     windows=base.ensure_windowed(case,meta)
     n=len(meta['z_indices'])
     case_dir=(OUT/f'fold_{fold}'/arm/case);case_dir.mkdir(parents=True,exist_ok=True)
     arrays={}; finals={}; map_arrays={}
     for snap,k,p,q in case_recs:
      p.parent.mkdir(parents=True,exist_ok=True)
      part=p.with_suffix('.npy.partial')
      arrays[(snap,k)]=np.lib.format.open_memmap(part,mode='w+',dtype=np.float16,shape=(n,784,2))
      finals[(snap,k)]=(p,q,part)
      maprec=maplookup[(case,snap,k)]; cluster_path=Path(maprec['map_path'])
      if sha(cluster_path)!=maprec['sha256']:raise RuntimeError('candidate cluster map hash mismatch '+str(cluster_path))
      map_arrays[(snap,k)]=np.load(cluster_path,mmap_mode='r',allow_pickle=False)
     body_path=(base.B if arm=='W' else base.R)/f'{case}_body.npy'
     body_hash=sha(body_path)
     feature_path=(base.B if arm=='W' else base.R)/f'{case}.npy'
     feature_hash=sha(feature_path)
     for r0 in range(0,n,4):
      gate(f'fold{fold}_{arm}_{case}_rows{r0}')
      r1=min(n,r0+4); ims=[]; toks=[]
      for row in range(r0,r1):
       im=np.asarray(windows[row],dtype=np.float32)/65535.
       if arm=='W': area=base.crop(im,meta['boxes'][row])
       else:
        y0,x0,y1,x1=map(int,meta['rectangles'][row]); area=im[y0:y1,x0:x1]
       ims.append(base.img_tensor(area))
       toks.append(np.asarray(x[row],dtype=np.float32).reshape(28,28,768).transpose(2,0,1).copy())
      images=torch.stack(ims).to(device); t=torch.from_numpy(np.stack(toks)).to(device)
      with torch.inference_mode():
       key=extractor(images)
       code_by={b:(F.normalize(t,dim=1) if b==0 else heads[b](t,key)).detach().cpu().numpy() for b in SNAPS}
      for snap,k,p,q in case_recs:
       recchoice=records[(fold,arm,snap,k)]
       dense=recchoice['N_dense']
       selected=np.asarray([int(dense['liver']),int(dense['spleen'])],dtype=np.int64)
       c=centers[(snap,k)]; temp=float(cmeta[(snap,k)]['temperature'])
       if not np.isfinite(temp) or temp<=0:raise RuntimeError('invalid temperature')
       code=code_by[snap].transpose(0,2,3,1).reshape(-1,768).astype(np.float32,copy=False)
       # Use one imported frozen assignment call for both hard IDs and the
       # exact distance matrix consumed by the softmax. Never recompute d here.
       amap,dist=maps.kmeans_assign(code,c,return_distances=True)
       hard=map_arrays[(snap,k)][r0:r1].reshape(-1)
       if not np.array_equal(amap,hard):raise RuntimeError(f'soft/hard argmin parity mismatch fold{fold}/{arm}/{case}/b{snap}/K{k} row{r0}')
       logits=-dist/temp; logits-=logits.max(axis=1,keepdims=True)
       prob=np.exp(logits,dtype=np.float32); prob/=prob.sum(axis=1,keepdims=True,dtype=np.float32)
       picked=prob[:,selected].reshape(r1-r0,784,2)
       if not np.isfinite(picked).all() or np.any(picked<0) or np.any(picked>1):raise RuntimeError('invalid probability values')
       arrays[(snap,k)][r0:r1]=picked.astype(np.float16)
      del images,t,key,code_by,ims,toks
     for snap,k,p,q in case_recs:
      arr=arrays.pop((snap,k));arr.flush();del arr
      p,q,part=finals[(snap,k)];os.replace(part,p)
      mrec=maplookup[(case,snap,k)];choice=records[(fold,arm,snap,k)]
      rec={'schema':'Round24 image-only N-dense selected-cluster soft probability map','case':case,'fold':fold,'feature_arm':arm,'snapshot':snap,'K':k,'shape':[n,28,28,2],'dtype':'float16','channels':['liver','spleen'],'selected_clusters':[choice['N_dense']['liver'],choice['N_dense']['spleen']],'temperature':float(cmeta[(snap,k)]['temperature']),'probability':'softmax(-squared Euclidean distance / sealed training-fit temperature), selected N-dense cluster; computed on full 28x28 grid','feature_sha256':feature_hash,'body_sha256':body_hash,'cluster_map_sha256':mrec['sha256'],'centers_sha256':cmeta[(snap,k)]['centers_sha256'],'fit_record_sha256':cmeta[(snap,k)]['fit_record_sha256'],'checkpoint_sha256':head_hashes[snap],'choices_sha256':sha(choice_path),'labels_opened':0,'test_features_opened':0,'mri_opened':0,'device':'cpu','code_dtype':'float32','center_dtype':'float32','map_dtype':'uint8','soft_dtype':'float16','python_version':platform.python_version(),'numpy_version':np.__version__,'torch_version':torch.__version__,'assignment_helper':'audit.round24.cluster_map_readout.kmeans_assign','assignment_helper_sha256':sha(AUD/'cluster_map_readout.py'),'soft_score_script_sha256':sha(Path(__file__)),'sha256':sha(p)}
      q.write_text(json.dumps(rec,sort_keys=True)+'\n');unit_records.append(rec)
      print('NDENSE_SOFT_MAP_DONE',fold,arm,case,snap,k,'free_GiB',round(shutil.disk_usage(SCR).free/2**30,2),flush=True)
    unit_index={'schema':'Round24 N-dense soft probability partial image-only unit','fold':fold,'arm':arm,'case_count':len(base.DEV),'map_count':len(unit_records),'maps':unit_records,'elapsed_seconds':time.monotonic()-unit_start,'labels_opened':0,'test_features_opened':0,'mri_opened':0}
    ip=OUT_AUD/f'fold_{fold}_{arm}_soft_index.json';ip.parent.mkdir(parents=True,exist_ok=True)
    itmp=ip.with_suffix('.json.partial');itmp.write_text(json.dumps(unit_index,sort_keys=True)+'\n');os.replace(itmp,ip)
    isha=sha(ip);ip.with_suffix('.sha256').write_text(isha+'  '+ip.name+'\n')
    unit={'fold':fold,'arm':arm,'path':str(ip),'index_sha256':isha,'map_count':len(unit_records),'elapsed_seconds':unit_index['elapsed_seconds']}
    outunits.append(unit)
    print('NDENSE_SOFT_UNIT_SEALED',fold,arm,isha,'maps',len(unit_records),'elapsed_s',round(unit_index['elapsed_seconds'],1),flush=True)
   finally:extractor.close()
 manifest={'schema':'Round24 partial N-dense soft scores; image-only; not global Stage A seal','units':outunits,'unit_count':len(outunits),'map_count':sum(u['map_count'] for u in outunits),'folds':5,'arms':list(ARMS),'snapshots':list(SNAPS),'K_values':list(KS),'channels':['liver','spleen'],'labels_opened':0,'test_features_opened':0,'mri_opened':0,'stageA_complete':False,'declarations_sha256':{n:sha(AUD/n) for n in DECLS},'training_seal_sha256':TRAIN_SHA,'candidate_cluster_manifest_sha256':sha(cmap),'choices_sha256':sha(choice_path),'elapsed_wall_hours':(time.time()-json.loads((AUD/'stagea_rerun_v3/RESTART_BUDGET.json').read_text())['start_epoch'])/3600,'scratch_free_GiB':shutil.disk_usage(SCR).free/2**30}
 mp=AUD/'stagea_rerun_v3/NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.json';mp.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n');(AUD/'stagea_rerun_v3/NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.sha256').write_text(sha(mp)+'  '+mp.name+'\n')
 print('NDENSE_SOFT_PARTIAL_MANIFEST',sha(mp),'units',len(outunits),'maps',manifest['map_count'],'labels_opened',0,flush=True)

if __name__=='__main__':main()
