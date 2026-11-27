"""Head-off parity on cached frozen tokens; no labels or image decoding."""
import json,hashlib,shutil,datetime,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; AUD=ROOT/'audit/round24'; SCR=Path.home()/'stego_scratch/round24'; SCR.mkdir(parents=True,exist_ok=True)
CACHE=Path.home()/'stego_scratch/round16_v2/features_third'; ST=Path.home()/'stego_scratch/round16_v2/stageA'; SPLIT=Path.home()/'stego_scratch/round16_v2/fold_membership.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 with (AUD/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps(dict(unit=unit,free_GiB=free,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()) )+'\n')
 if free<15:raise RuntimeError('STOP below15GiB')
assert sha(AUD/'DECLARED.md')==(AUD/'DECLARED.sha256').read_text().split()[0]
assert sha(AUD/'DECLARED_AMENDMENT_1.md')==(AUD/'DECLARED_AMENDMENT_1.sha256').read_text().split()[0]
# This gate uses only sealed Round 16 outputs; do not traverse unrelated earlier
# audit trees, which may contain online-only files.
folds=json.loads(SPLIT.read_text())['folds']; scores=json.loads((ST/'scores/index.json').read_text()); names=json.loads((ST/'naming/index.json').read_text())['fits']; name_by={(int(x['fold']),int(x['K'])):x for x in names}; score_by={(int(x['fold']),x['case_id'],int(x['K'])):x for x in scores['records']}
feature_manifest=json.loads((ROOT/'audit/round16/stageA_v2/final_evidence/FEATURE_CACHE_MANIFEST.json').read_text())
assert scores['labels_opened']==0
fails=[];checked=0;inputs={}
for fid in range(5):
 gate(f'head-off parity fold{fid}')
 for k in [8,12,16]:
  fit=ST/'fits'/f'fold_{fid}'/f'K{k}_fit.json';cent=ST/'fits'/f'fold_{fid}'/f'K{k}_centers.npy';assert sha(cent)==json.loads(fit.read_text())['centers_sha256'];C=np.load(cent,allow_pickle=False);temp=json.loads(fit.read_text())['temperature'];nm=ST/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json';assert nm.exists();nd=json.loads(nm.read_text());record=name_by[fid,k];assert record['centers_sha256']==sha(cent)
  # Frozen naming decision hash and semantic IDs are what the inference path consumes.
  assert record['N1']==nd['N1'] and record['N2']==nd['N2'] and record['N3']==nd['N3']
  inputs[str(cent)]=sha(cent);inputs[str(nm)]=sha(nm)
  cases=sorted(case for ff,case,kk in score_by if ff==fid and kk==k)
  # All 128 cases per fit; recompute cluster IDs and N3 soft scores from exact sealed fp16 tokens.
  for case in cases:
   gate(f'head-off parity {case} f{fid} K{k}')
   featp=CACHE/(case+'.npy');metap=CACHE/(case+'.json');receipt=json.loads(metap.read_text());assert sha(featp)==feature_manifest['cases'][case]['output_sha256'][featp.name]
   X=np.load(featp,mmap_mode='r');n=len(X);cluster=np.empty((n,784),np.uint8);ls=np.zeros((n,784),np.float16);ss=np.zeros((n,784),np.float16)
   for st in range(0,n,32):
    block=np.asarray(X[st:st+32],dtype=np.float32);rows_n=len(block);xx=block.reshape(-1,768);d=np.maximum(0.,(xx*xx).sum(1,keepdims=True)+(C*C).sum(1)[None,:]-2.*xx@C.T);a=d.argmin(1).astype(np.uint8);w=np.exp(-(d-d.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True);cluster[st:st+rows_n]=a.reshape(rows_n,784)
    for org,out in [('liver',ls),('spleen',ss)]:
     ci=nd['N3'][org]
     if ci is not None:out[st:st+rows_n]=w[:,int(ci)].reshape(rows_n,784).astype(np.float16)
   refp=ST/'scores'/f'fold_{fid}'/f'K{k}'/(case+'.npz');
   with np.load(refp,allow_pickle=False) as ar:
    for key,val in [('cluster_ids',cluster.reshape(n,28,28)),('liver_soft',ls.reshape(n,28,28)),('spleen_soft',ss.reshape(n,28,28))]:
     same=np.array_equal(ar[key],val)
     if not same:
      ix=np.argwhere(ar[key]!=val);fails.append(dict(fold=fid,K=k,case=case,field=key,differences=len(ix),first=ix[0].tolist() if len(ix) else None))
   checked+=1
  # fit-level N1/N2/N3 decision objects reproduce the sealed record, including abstentions.
  assert record['N1']==nd['N1'] and record['N2']==nd['N2'] and record['N3']==nd['N3']
result=dict(case_fit_outputs=checked,expected=5*3*128,bitwise_match=not fails,failures=fails[:20],naming_decisions_compared=15,labels_opened=0,TEST=0,MRI=0)
(AUD/'PARITY.json').write_text(json.dumps(result,indent=2)+'\n');(AUD/'PARITY_INPUT_HASHES.json').write_text(json.dumps(inputs,indent=2)+'\n');print(json.dumps(result),flush=True)
if fails:raise SystemExit('STOP parity mismatch')
(AUD/'PARITY_PASS.json').write_text(json.dumps(dict(all_1920_case_fits_match=True,naming_15_fits_match=True,bitwise=True))+'\n')
