"""Create fold-local, label-free N1/N2/N3 and N-dense choices for Round24."""
from __future__ import annotations
import hashlib,json,shutil,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3];AUD=ROOT/'audit/round24';SCR=Path.home()/'stego_scratch/round24'
GEOM=SCR/'n2_geometry';GREC=AUD/'stagea_rerun_v3/verified_geometry_receipts';MAPS=SCR/'stagea_rerun_v3/candidate_cluster_maps';FITS=SCR/'candidate_fits'
N1_PATH=AUD/'N1_RANKINGS.json';GEOM_MAN=AUD/'N2_GEOMETRY_PARTIAL_MANIFEST.json'
SNAPS=(0,100,200,300,500,1000);KS=(16,32,48);ARMS=('W','R')
DECLS={'DECLARED.md':'c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037','DECLARED_AMENDMENT_1.md':'c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b','DECLARED_ADDENDUM_2.md':'571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142','DECLARED_ADDENDUM_3.md':'590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a','DECLARED_ADDENDUM_4.md':'ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63','DECLARED_ADDENDUM_5.md':'29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059','DECLARED_AMENDMENT_2.md':'dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7','DECLARED_AMENDMENT_3.md':'d6f91d328b6e9ea77487ae44ff9ec6a7aa98543f27b00fbbeb73c2f07dc34a1a','DECLARED_AMENDMENT_4.md':'372353960c5a2d4b2bf05b096d6c3e8c72cd86d102bb202a3987d9b801ccb91f','DECLARED_AMENDMENT_4_EXECUTION.md':'58f3b1f4044c4f3210e6d740ce31307264b9e6ea2d5d4414ba74123b7e99a694'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30;elapsed=(time.time()-json.loads((AUD/'stagea_rerun_v3/RESTART_BUDGET.json').read_text())['start_epoch'])/3600
 with (AUD/'stagea_rerun_v3/RUN24_FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps({'unit':'N1/N2/N3/ND naming '+unit,'free_GiB':free,'elapsed_wall_hours':elapsed,'utc_epoch':time.time(),'labels_opened':0})+'\n')
 if free<15:raise RuntimeError(f'STOP below15GiB before {unit}: {free:.3f}')
 if elapsed>=40:raise RuntimeError(f'STOP 48h cap before {unit}: {elapsed:.3f}h')
 for n,h in DECLS.items():
  if sha(AUD/n)!=h:raise RuntimeError('declaration hash mismatch '+n)

def main():
 dev=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
 folds=json.loads((Path.home()/'stego_scratch/round16_v2/fold_membership.json').read_text())['folds']
 n1man=json.loads(N1_PATH.read_text())
 if sha(N1_PATH)!=(AUD/'N1_RANKINGS.sha256').read_text().split()[0] or n1man.get('labels_opened')!=0:raise RuntimeError('N1 ranking seal/provenance invalid')
 n1={(int(r['fold']),r['feature_arm'],int(r['snapshot']),int(r['K'])):r for r in n1man['records']}
 if len(n1)!=180:raise RuntimeError('incomplete N1 grid')
 gmsha=sha(GEOM_MAN)
 if gmsha!=(AUD/'N2_GEOMETRY_PARTIAL_MANIFEST.sha256').read_text().split()[0]:raise RuntimeError('N2 geometry manifest sidecar mismatch')
 gm=json.loads(GEOM_MAN.read_text())
 if gm.get('case_count')!=128 or gm.get('labels_opened')!=0:raise RuntimeError('incomplete/nonzero N2 geometry manifest')
 geoms={}
 for rr in gm['cases']:
  case=rr['case'];gate('geometry-load '+case)
  p=GEOM/f'{case}.npz';rp=GREC/f'{case}.json';side=rp.with_suffix('.sha256')
  if sha(p)!=rr['output_sha256'] or sha(rp)!=rr['receipt_sha256'] or sha(p)!=json.loads(rp.read_text())['output_sha256'] or sha(rp)!=side.read_text().split()[0]:raise RuntimeError('geometry receipt/hash mismatch '+case)
  r=json.loads(rp.read_text())
  if any(r.get(k)!=0 for k in ('labels_opened','test_features_opened','mri_opened')):raise RuntimeError('geometry receipt reports forbidden access '+case)
  with np.load(p,allow_pickle=False) as z:
   geoms[case]={'z_indices':z['z_indices'].copy(),'W':z['W_geometry'].copy(),'R':z['R_geometry'].copy()}
   if geoms[case]['W'].shape!=geoms[case]['R'].shape or geoms[case]['W'].shape[0]!=len(geoms[case]['z_indices']):raise RuntimeError('geometry shape mismatch '+case)
 # Check N-dense inputs and hashes.
 ndmanp=AUD/'stagea_rerun_v3/N_DENSE_CHOICES_AMEND4_PARTIAL_MANIFEST.json'
 if sha(ndmanp)!=(AUD/'stagea_rerun_v3/N_DENSE_CHOICES_AMEND4_PARTIAL_MANIFEST.sha256').read_text().split()[0]:raise RuntimeError('N-dense manifest sidecar mismatch')
 ndman=json.loads(ndmanp.read_text())
 if ndman.get('unit_count')!=10 or ndman.get('labels_opened')!=0 or ndman.get('test_features_opened')!=0:raise RuntimeError('N-dense manifest incomplete')
 nd={}
 for f in range(5):
  for arm in ARMS:
   tag=f'fold_{f}_{arm}';p=AUD/'stagea_rerun_v3/n_dense_choices_amend4'/f'{tag}.json'
   unit=next(u for u in ndman['units'] if int(u['fold'])==f and u['arm']==arm)
   if sha(p)!=unit['sha256']:raise RuntimeError('N-dense unit hash mismatch '+tag)
   data=json.loads(p.read_text())
   if data.get('labels_opened')!=0 or data.get('feature_arm')!=arm or data.get('fold')!=f:raise RuntimeError('N-dense unit provenance mismatch '+tag)
   nd[(f,arm)]={(int(c['snapshot']),int(c['K'])):c for c in data['choices']}
 records=[];map_input_count=0;map_hashes=[]
 for fold in range(5):
  held=set(folds[str(fold)]);fitcases=sorted(dev-held)
  for arm in ARMS:
   for snap in SNAPS:
    for k in KS:
     key=(fold,arm,snap,k);gate(f'fit{fold}_{arm}_b{snap}_K{k}')
     counts=np.zeros(k,dtype=np.int64);sums=np.zeros((k,3),dtype=np.float64);used_hashes=[]
     for case in fitcases:
      d=geoms[case];geom=d[arm]
      p=MAPS/f'fold_{fold}'/arm/case/f'batch{snap:04d}_K{k}.npy';q=p.with_suffix('.json')
      meta=json.loads(q.read_text())
      if (meta.get('case')!=case or meta.get('arm')!=arm or int(meta.get('fold'))!=fold or int(meta.get('snapshot'))!=snap or int(meta.get('K'))!=k or meta.get('labels_opened')!=0):raise RuntimeError('cluster map metadata mismatch '+str(p))
      mh=sha(p)
      if mh!=meta.get('sha256'):raise RuntimeError('cluster map hash mismatch '+str(p))
      a=np.load(p,allow_pickle=False).reshape(-1).astype(np.int16)
      if a.shape!=(geom.shape[0]*784,):raise RuntimeError('cluster map row mismatch '+str(p))
      flat=geom.reshape(-1,5)
      if np.any((a<0)|(a>=k)):raise RuntimeError('cluster index out of range '+str(p))
      eligible=flat[:,0]>0
      for c in range(k):
       use=(a==c)&eligible
       counts[c]+=int(use.sum())
       if np.any(use):sums[c]+=flat[use,1:4].astype(np.float64).sum(0)
      used_hashes.append({'case':case,'sha256':mh});map_input_count+=1
     if counts.sum()==0:raise RuntimeError(f'no eligible body patches for {key}')
     means=np.divide(sums,counts[:,None],out=np.zeros_like(sums),where=counts[:,None]>0)
     areas=counts/counts.sum()
     stats=[]
     for c in range(k):
      x,y,h=means[c]
      stats.append({'cluster':c,'body_patch_count':int(counts[c]),'area_fraction':float(areas[c]),'centroid_x':float(x),'centroid_y':float(y),'mean_patch_HU':float(h),'liver_candidate':bool(counts[c]>0 and x<.5 and y<.6 and 40<=h<=180),'spleen_candidate_pre_liver_exclusion':bool(counts[c]>0 and x>.5 and y>.5 and 30<=h<=200)})
     liver_cands=[c for c in range(k) if stats[c]['liver_candidate']]
     n2_liver=min(liver_cands,key=lambda c:(-areas[c],c)) if liver_cands else None
     n1r=n1[key];n1_liver=int(n1r['N1_liver_cluster']);n1_spleen=int(n1r['N1_spleen_cluster_exact_override'])
     n3_liver=n1_liver if n2_liver is not None and n1_liver==n2_liver else None
     spleen_cands=[c for c in range(k) if c!=n3_liver and stats[c]['spleen_candidate_pre_liver_exclusion']]
     n2_spleen=min(spleen_cands,key=lambda c:(-areas[c],c)) if spleen_cands else None
     n3_spleen=n1_spleen if n2_spleen is not None and n1_spleen==n2_spleen else None
     ndchoice=nd[(fold,arm)][(snap,k)]['organs']
     fitrec=json.loads((FITS/f'fold_{fold}'/arm/f'batch{snap:04d}'/f'K{k}_fit.json').read_text())
     records.append({'fold':fold,'feature_arm':arm,'snapshot':snap,'K':k,'train_case_count':len(fitcases),'heldout_case_ids':sorted(held),'N1':{'liver':n1_liver,'spleen':n1_spleen,'liver_margin_z':n1r['N1_liver_margin_z'],'spleen_margin_z':n1r['N1_spleen_margin_z']},'N2':{'liver':n2_liver,'spleen':n2_spleen},'N3':{'liver':n3_liver,'spleen':n3_spleen,'abstains':{'liver':n3_liver is None,'spleen':n3_spleen is None}},'N2_spleen_excluded_liver_cluster':n3_liver,'N2_cluster_stats':stats,'N1_cross_prompt_cluster_ranking':n1r['cross_prompt_cluster_ranking'],'N_dense':{'liver':ndchoice['liver']['selected_cluster'],'spleen':ndchoice['spleen']['selected_cluster'],'liver_top3':ndchoice['liver']['top3'],'spleen_top3':ndchoice['spleen']['top3']},'temperature':float(fitrec['temperature']),'centers_sha256':fitrec['centers_sha256'],'candidate_fit_record_sha256':sha(FITS/f'fold_{fold}'/arm/f'batch{snap:04d}'/f'K{k}_fit.json'),'training_map_hashes':used_hashes,'labels_opened':0})
     print('N2_NAMING_DONE',fold,arm,snap,k,'N3',n3_liver,n3_spleen,'abstain',n3_liver is None,n3_spleen is None,'maps',len(used_hashes),flush=True)
 manifest={'schema':'Round24 fold-local N1/N2/N3 and N-dense naming; image-only; not StageA global seal','records':records,'record_count':len(records),'folds':5,'arms':list(ARMS),'snapshots':list(SNAPS),'K_values':list(KS),'training_map_count':map_input_count,'n1_rankings_sha256':sha(N1_PATH),'n2_geometry_manifest_sha256':gmsha,'n_dense_manifest_sha256':sha(ndmanp),'candidate_map_manifest_sha256':sha(AUD/'stagea_rerun_v3/ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json'),'labels_opened':0,'test_features_opened':0,'mri_opened':0,'stageA_complete':False,'declarations_sha256':{n:sha(AUD/n) for n in DECLS}}
 p=AUD/'stagea_rerun_v3/N1_N2_N3_ND_CHOICES_AMEND4.json';p.write_text(json.dumps(manifest,sort_keys=True,separators=(',',':'))+'\n');(AUD/'stagea_rerun_v3/N1_N2_N3_ND_CHOICES_AMEND4.sha256').write_text(sha(p)+'  '+p.name+'\n')
 print('N1_N2_N3_ND_CHOICES_SEALED',sha(p),'records',len(records),'training_maps',map_input_count,'labels_opened',0,flush=True)

if __name__=='__main__':main()
