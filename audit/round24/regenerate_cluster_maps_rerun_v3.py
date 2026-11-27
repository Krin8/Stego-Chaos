"""CPU-only deterministic Round 24 hard-map regeneration (Amendment 4)."""
from __future__ import annotations
import gc, hashlib, json, os, platform, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]; AUD=ROOT/'audit/round24'; SCR=Path.home()/'stego_scratch/round24'
OUT=SCR/'stagea_rerun_v3/candidate_cluster_maps'; OUT_AUD=AUD/'stagea_rerun_v3/candidate_cluster_maps'
SNAPS=(0,100,200,300,500,1000); KS=(16,32,48); ARMS=('W','R')
TRAIN_SEAL=AUD/'RUN24_TRAINING_SEAL.json'; TRAIN_SHA='79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d'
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
SAMPLE_SHA='bf7b7a160cb4377bdd247e74ce65cf48c5564cda639c39f5f8c438770d853a3a'
CAP=120.0  # Existing approved total cap; no extension.

sys.path.insert(0,str(ROOT))
from audit.round24 import train as base
from audit.round24 import cluster_map_readout as maps

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def env():
 return {'device':'cpu','code_dtype':'float32','center_dtype':'float32','map_dtype':'uint8',
  'python_version':platform.python_version(),'numpy_version':np.__version__,'torch_version':torch.__version__,
  'platform':platform.platform(),'assignment_helper':'audit.round24.cluster_map_readout.kmeans_assign',
  'assignment_helper_sha256':sha(AUD/'cluster_map_readout.py'),
  'regeneration_script_sha256':sha(Path(__file__)),
  'declaration_hashes':{n:sha(AUD/n) for n in DECLS}}
ENV=env()
SESSION=json.loads((SCR/'round24_session.json').read_text()); START_EPOCH=float(SESSION['start_epoch'])
LOG=AUD/'stagea_rerun_v3/FREE_SPACE.jsonl'

def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30; elapsed=(time.time()-START_EPOCH)/3600
 rec={'unit':unit,'free_GiB':free,'elapsed_wall_hours':elapsed,'labels_opened':0,**ENV}
 with LOG.open('a') as f:f.write(json.dumps(rec,sort_keys=True)+'\n')
 if free<15:raise RuntimeError(f'STOP scratch below 15 GiB before {unit}: {free:.3f}')
 if elapsed>=CAP:raise RuntimeError(f'STOP to preserve 8-hour Stage B reserve at {unit}: elapsed {elapsed:.3f} h')

def check_declarations():
 for n,h in DECLS.items():
  if sha(AUD/n)!=h:raise RuntimeError('declaration hash mismatch '+n)
 if sha(TRAIN_SEAL)!=TRAIN_SHA:raise RuntimeError('training seal hash mismatch')
 sample_path=AUD/'ROUND24_AMENDMENT_4_DETERMINISM_SAMPLE.json'
 if sha(sample_path)!=SAMPLE_SHA:raise RuntimeError('determinism-sample hash mismatch')

def gap_stats(code, old_ids, new_ids, centers):
 bad=np.flatnonzero(old_ids!=new_ids)
 if not len(bad):return 0,0.0,0
 x=np.asarray(code[bad],dtype=np.float64); c=np.asarray(centers,dtype=np.float64)
 oi=old_ids[bad].astype(np.int64); ni=new_ids[bad].astype(np.int64)
 do=np.sum((x-c[oi])**2,axis=1,dtype=np.float64); dn=np.sum((x-c[ni])**2,axis=1,dtype=np.float64)
 small=np.minimum(do,dn); large=np.maximum(do,dn); good=np.isfinite(small+large)&(small>0)
 gaps=np.zeros(len(bad),dtype=np.float64); gaps[good]=(large[good]-small[good])/small[good]
 return int(len(bad)),(float(gaps[good].max()) if np.any(good) else None),int(np.count_nonzero(~good))

def main():
 OUT.mkdir(parents=True,exist_ok=True); OUT_AUD.mkdir(parents=True,exist_ok=True)
 gate('preflight'); check_declarations()
 train=json.loads(TRAIN_SEAL.read_text())
 if train.get('labels_opened')!=0 or len(train.get('training_units',[]))!=60:raise RuntimeError('unexpected training seal state')
 old_manifest_path=AUD/'CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json'
 old_manifest=json.loads(old_manifest_path.read_text())
 if sha(old_manifest_path)!=(AUD/'CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.sha256').read_text().split()[0]:raise RuntimeError('old v1 map manifest hash mismatch')
 if old_manifest.get('cluster_maps_total')!=23040 or old_manifest.get('labels_opened')!=0:raise RuntimeError('old v1 map inventory invalid')
 old_indices={}; old_lookup={}
 for fold in range(5):
  for arm in ARMS:
   gate(f'verify old-index fold{fold}_{arm}')
   ip=AUD/'candidate_cluster_maps'/f'fold_{fold}_{arm}_cluster_map_index.json'
   unit=next(u for u in old_manifest['units'] if int(u['fold'])==fold and u['arm']==arm)
   if sha(ip)!=unit['index_sha256']:raise RuntimeError(f'v1 index hash mismatch {ip}')
   idx=json.loads(ip.read_text()); lookup={(r['case'],int(r['snapshot']),int(r['K'])):r for r in idx['maps']}
   if len(lookup)!=128*18:raise RuntimeError('incomplete v1 map index')
   old_indices[(fold,arm)]=ip;old_lookup[(fold,arm)]=lookup
 torch.set_num_threads(2);torch.set_grad_enabled(False)
 units=[]; total_maps=0; total_changed=0; max_gap_all=0.0; max_gap_rec=None; total_uncomputable=0
 feature_cache={}; window_cache={}
 for fold in range(5):
  for arm in ARMS:
   gate(f'start fold{fold}_{arm}')
   heads,head_hashes=maps.load_heads(arm,fold,train,'cpu')
   centers,center_meta=maps.load_centers(arm,fold)
   cfg=json.loads((ROOT/'src_eagle/configs/ct_seed0_full.json').read_text());cfg['_root']=str(ROOT)
   cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
   extractor=base.KeyExtractor(cfg,device='cpu')
   unit_maps=[]; unit_start=time.monotonic()
   try:
    for case in sorted(base.DEV):
     gate(f'case fold{fold}_{arm}_{case}')
     case_dir=OUT/f'fold_{fold}'/arm/case; case_dir.mkdir(parents=True,exist_ok=True)
     case_index_path=case_dir/'case_index.json'; case_side=case_index_path.with_suffix('.json.sha256')
     if case_index_path.exists() or case_side.exists():
      if not(case_index_path.exists() and case_side.exists()) or sha(case_index_path)!=case_side.read_text().split()[0]:
       raise RuntimeError('partial or invalid regenerated case index: '+str(case_index_path))
      old_case=json.loads(case_index_path.read_text())
      if (old_case.get('fold')!=fold or old_case.get('arm')!=arm or old_case.get('case')!=case
          or old_case.get('map_count')!=18 or old_case.get('assignment_helper_sha256')!=ENV['assignment_helper_sha256']):
       raise RuntimeError('regenerated case receipt provenance mismatch: '+str(case_index_path))
      for rec in old_case['maps']:
       mp=Path(rec['map_path']); rp=Path(rec['receipt_path'])
       if sha(mp)!=rec['map_sha256'] or sha(rp)!=rec['receipt_sha256']:
        raise RuntimeError('regenerated case output hash mismatch: '+str(mp))
       receipt=json.loads(rp.read_text())
       if receipt.get('assignment_helper_sha256')!=ENV['assignment_helper_sha256'] or receipt.get('labels_opened')!=0:
        raise RuntimeError('resumed output receipt metadata mismatch: '+str(rp))
       total_maps+=1;total_changed+=int(rec['mismatch_count']);total_uncomputable+=int(rec['uncomputable_gap_count'])
       if rec.get('max_relative_gap') is not None and rec['max_relative_gap']>max_gap_all:
        max_gap_all=float(rec['max_relative_gap']);max_gap_rec={'fold':fold,'arm':arm,'case':case,'batch':rec['batch'],'K':rec['K'],'max_gap':max_gap_all}
      unit_maps.extend(old_case['maps'])
      print('AMEND4_CASE_RESUMED',fold,arm,case,'free_GiB',round(shutil.disk_usage(SCR).free/2**30,2),flush=True)
      continue
     if (arm,case) not in feature_cache:
      meta,x=base.load_case(arm,case,verify_hash=True)
      feature_path=(base.B if arm=='W' else base.R)/f'{case}.npy'
      feature_cache[(arm,case)]=(meta,x,sha(feature_path))
     meta,x,feature_sha=feature_cache[(arm,case)]
     if case not in window_cache:window_cache[case]=base.ensure_windowed(case,meta)
     windows=window_cache[case]; n=len(meta['z_indices'])
     body_path=(base.B if arm=='W' else base.R)/f'{case}_body.npy'; body_sha=sha(body_path)
     old_records=old_lookup[(fold,arm)]
     case_records=[]; old_arrays={}; new_arrays={}; paths={}; metrics={}; code_hashers={b:hashlib.sha256() for b in SNAPS}
     for snap in SNAPS:
      for k in KS:
       gate(f'create output fold{fold}_{arm}_{case}_b{snap}_K{k}')
       oldrec=old_records[(case,snap,k)]; oldpath=Path(oldrec['map_path'])
       if sha(oldpath)!=oldrec['sha256']:raise RuntimeError('v1 map changed/hash mismatch '+str(oldpath))
       old_arrays[(snap,k)]=np.load(oldpath,mmap_mode='r',allow_pickle=False)
       p=case_dir/f'batch{snap:04d}_K{k}.npy'; part=p.with_suffix('.npy.partial')
       if part.exists(): part.unlink()
       new_arrays[(snap,k)]=np.lib.format.open_memmap(part,mode='w+',dtype=np.uint8,shape=(n,784));paths[(snap,k)]=(p,part)
       metrics[(snap,k)]={'mismatch_count':0,'patch_count':n*784,'max_relative_gap':0.0,'uncomputable_gap_count':0,'v1_map_sha256':oldrec['sha256'],'center_sha256':center_meta[(snap,k)]['centers_sha256'],'checkpoint_sha256':head_hashes[snap]}
     start=time.monotonic()
     for r0 in range(0,n,8):
      gate(f'infer rows fold{fold}_{arm}_{case}_{r0}')
      r1=min(n,r0+8); ims=[]; toks=[]
      for row in range(r0,r1):
       im=np.asarray(windows[row],dtype=np.float32)/65535.0
       if arm=='W':area=base.crop(im,meta['boxes'][row])
       else:
        y,x0,y1,x1=map(int,meta['rectangles'][row]);area=im[y:y1,x0:x1]
       ims.append(base.img_tensor(area))
       toks.append(np.asarray(x[row],dtype=np.float32).reshape(28,28,768).transpose(2,0,1).copy())
      images=torch.stack(ims).to('cpu');tokens=torch.from_numpy(np.stack(toks)).to('cpu')
      with torch.inference_mode():
       keys=extractor(images)
       codes={b:(F.normalize(tokens,dim=1) if b==0 else heads[b](tokens,keys)) for b in SNAPS}
      for snap in SNAPS:
       arr=codes[snap].detach().cpu().numpy().transpose(0,2,3,1).astype(np.float32,copy=True)
       code_hashers[snap].update(arr.tobytes(order='C'))
       flat=arr.reshape(-1,768)
       for k in KS:
        ctr=centers[(snap,k)]
        ids=maps.kmeans_assign(flat,ctr).reshape(r1-r0,784)
        old=np.asarray(old_arrays[(snap,k)][r0:r1],dtype=np.uint8)
        newflat=ids.reshape(-1);oldflat=old.reshape(-1)
        changed,gap,unc=gap_stats(flat,oldflat,newflat,ctr)
        m=metrics[(snap,k)];m['mismatch_count']+=changed;m['uncomputable_gap_count']+=unc
        if gap is not None and (m['max_relative_gap'] is None or gap>m['max_relative_gap']):m['max_relative_gap']=gap
        if changed:
         mism=np.flatnonzero(oldflat!=newflat)
         # Add row/patch examples only to aggregate naming diagnostics; full patch details are not required here.
         if 'first_mismatch' not in m:
          ix=int(mism[0]);m['first_mismatch']={'row':r0+ix//784,'patch':ix%784,'v1_id':int(oldflat[ix]),'v2_id':int(newflat[ix])}
        new_arrays[(snap,k)][r0:r1]=ids
        del ids,old,newflat,oldflat
       del arr,flat
      del images,tokens,keys,codes,ims,toks
     code_hashes={b:code_hashers[b].hexdigest() for b in SNAPS}
     for snap in SNAPS:
      for k in KS:
       arr=new_arrays.pop((snap,k));arr.flush();del arr
       p,part=paths[(snap,k)];os.replace(part,p); map_sha=sha(p)
       m=metrics[(snap,k)]; m['mismatch_rate']=m['mismatch_count']/m['patch_count']
       if m['max_relative_gap']==0.0 and m['mismatch_count']==0:m['max_relative_gap']=0.0
       receipt={'schema':'Round24 Amendment 4 deterministic CPU hard cluster-ID map receipt',**ENV,
        'fold':fold,'arm':arm,'case':case,'batch':snap,'snapshot':snap,'K':k,'shape':[n,28,28],
        'normalized_code_tensor_sha256':code_hashes[snap],'normalized_code_tensor_dtype':'float32','normalized_code_tensor_order':'N,H,W,C contiguous float32 bytes, rows ascending',
        'feature_sha256':feature_sha,'body_sha256':body_sha,'center_sha256':center_meta[(snap,k)]['centers_sha256'],'fit_record_sha256':center_meta[(snap,k)]['fit_record_sha256'],'checkpoint_sha256':head_hashes[snap],
        'v1_map_sha256':m['v1_map_sha256'],'new_map_path':str(p),'new_map_sha256':map_sha,'map_path':str(p),'sha256':map_sha,
        'v1_vs_v2_mismatch_count':m['mismatch_count'],'patch_count':m['patch_count'],'v1_vs_v2_mismatch_rate':m['mismatch_rate'],
        'max_float64_relative_gap':m['max_relative_gap'],'uncomputable_gap_count':m['uncomputable_gap_count'],'first_mismatch':m.get('first_mismatch'),
        'labels_opened':0,'test_features_opened':0,'mri_opened':0,'elapsed_case_seconds':time.monotonic()-start}
       rp=p.with_suffix('.json');rp.write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n');rsha=sha(rp);rp.with_suffix('.json.sha256').write_text(rsha+'  '+rp.name+'\n')
       case_records.append({'case':case,'batch':snap,'snapshot':snap,'K':k,'map_path':str(p),'map_sha256':map_sha,'sha256':map_sha,'body_sha256':body_sha,'receipt_path':str(rp),'receipt_sha256':rsha,**m,'normalized_code_tensor_sha256':code_hashes[snap]})
       total_maps+=1;total_changed+=m['mismatch_count'];total_uncomputable+=m['uncomputable_gap_count']
       if m['max_relative_gap'] is not None and m['max_relative_gap']>max_gap_all:
        max_gap_all=m['max_relative_gap'];max_gap_rec={'fold':fold,'arm':arm,'case':case,'batch':snap,'K':k,'max_gap':max_gap_all}
     for a in old_arrays.values():del a
     case_index={'schema':'Round24 Amendment 4 case hard-map index','fold':fold,'arm':arm,'case':case,'map_count':18,'maps':case_records,**ENV,'labels_opened':0}
     cip=case_dir/'case_index.json';cip.write_text(json.dumps(case_index,sort_keys=True,indent=2)+'\n');csha=sha(cip);cip.with_suffix('.json.sha256').write_text(csha+'  '+cip.name+'\n')
     unit_maps.extend(case_records)
     print('AMEND4_CASE_DONE',fold,arm,case,'maps',len(case_records),'v1_mismatches',sum(r['mismatch_count'] for r in case_records),'max_gap',max((r['max_relative_gap'] or 0) for r in case_records),'free_GiB',round(shutil.disk_usage(SCR).free/2**30,2),flush=True)
     # The caches are case-scoped. Retaining full feature/window arrays across
     # folds caused APFS available space to fall below the declared floor.
     feature_cache.pop((arm,case),None)
     window_cache.pop(case,None)
     del x, windows, meta, feature_sha, old_records, old_arrays, new_arrays, paths, metrics, code_hashers, code_hashes, case_records
     gc.collect()
   finally:extractor.close()
   idx={'schema':'Round24 Amendment 4 regenerated hard map unit index','fold':fold,'arm':arm,'case_count':len(base.DEV),'map_count':len(unit_maps),'maps':unit_maps,'elapsed_seconds':time.monotonic()-unit_start,**ENV,'labels_opened':0}
   op=OUT_AUD/f'fold_{fold}_{arm}_cluster_map_index.json';OUT_AUD.mkdir(parents=True,exist_ok=True);op.write_text(json.dumps(idx,sort_keys=True)+'\n');oh=sha(op);op.with_suffix('.json.sha256').write_text(oh+'  '+op.name+'\n')
   units.append({'fold':fold,'arm':arm,'index_path':str(op),'index_sha256':oh,'map_count':idx['map_count'],'elapsed_seconds':idx['elapsed_seconds']})
   print('AMEND4_UNIT_DONE',fold,arm,'maps',idx['map_count'],'index_sha256',oh,'elapsed_h',round(idx['elapsed_seconds']/3600,3),flush=True)
 manifest={'schema':'Round24 Amendment 4 regenerated hard maps; Stage A partial until all downstream declared items seal','units':units,'unit_count':len(units),'map_count':total_maps,'expected_map_count':23040,'v1_maps_status':'superseded v1; retained unchanged','v1_map_manifest_sha256':sha(old_manifest_path),'v1_vs_v2_mismatch_count':total_changed,'v1_vs_v2_uncomputable_gap_count':total_uncomputable,'maximum_v1_vs_v2_relative_gap':max_gap_all,'maximum_gap_record':max_gap_rec,'labels_opened':0,'test_features_opened':0,'mri_opened':0,'stageA_complete':False,'determinism_check':'pending','declaration_hashes':{n:sha(AUD/n) for n in DECLS},**ENV,'elapsed_wall_hours':(time.time()-START_EPOCH)/3600,'scratch_free_GiB':shutil.disk_usage(SCR).free/2**30}
 mp=AUD/'stagea_rerun_v3/ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json';mp.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n');mh=sha(mp);mp.with_suffix('.json.sha256').write_text(mh+'  '+mp.name+'\n')
 if total_maps!=23040:raise RuntimeError(f'incomplete hard map regeneration: {total_maps}')
 print('AMEND4_HARD_MAPS_COMPLETE',json.dumps({k:v for k,v in manifest.items() if k not in ('units','declaration_hashes')},sort_keys=True),flush=True)

if __name__=='__main__':main()
