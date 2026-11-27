import os,sys,json,hashlib,datetime,importlib.util,zipfile,shutil
from pathlib import Path
sys.dont_write_bytecode=True
R=Path.cwd();S=Path.home()/'stego_scratch/round16';O=S/'stageA';D=R/'audit/round16/stageA_sealed';OUT=R/'audit/round16/stageB_preflight'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
assert shutil.disk_usage(S).free/2**30>=15
m=json.loads((O/'stageA_manifest.json').read_text());expected='5d71b083773f0e3e6b82819d2aef6b45509b140caca702ff64bd96c727f6db09'
assert sha(O/'stageA_manifest.json')==sha(D/'stageA_manifest.json')==expected
for base in [O,D]:
 for rel,h in m['outputs_sha256'].items():assert sha(base/rel)==h,(base,rel)
for p,h in m['declaration_sha256'].items():assert sha(R/p)==h,p
for p,h in m['source_sha256'].items():assert sha(Path(p) if Path(p).is_absolute() else R/p)==h,p
print('SEAL_OK',len(m['outputs_sha256']),flush=True)
# Import only function definitions; main does not execute. No labels are imported or opened.
spec=importlib.util.spec_from_file_location('r16',S/'stageA_run.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
import numpy as np
rows,folds,test=a.load_inputs();by={r['case_id']:r for r in rows};reg=json.loads((O/'regression/sample_list.json').read_text());checks=[]
with zipfile.ZipFile(a.ARCH) as z:
 for s in reg['samples']:
  case=s['case_id'];f=s['fold'];zi=s['z_index'];si=s['slice_row'];vol,image_hash=a.load_archive_vol(z,by[case]);meta=json.loads((a.CACHE/(case+'.json')).read_text());assert image_hash==meta['image_member_sha256']
  im=np.rint(a.normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
  for k in reg['K']:
   with np.load(O/'scores'/f'fold_{f}'/f'K{k}'/f'{case}.npz',allow_pickle=False) as ar:
    for organ in reg['organs']:
     for t in reg['thresholds']:
      p=O/'regression'/f'fold_{f}_{case}_z{zi}_K{k}_{organ}_thr{t:.2f}.npy'
      rendered=a.render_f1(ar[organ+'_soft'][si],im,meta['boxes'][si],t);old=np.load(p,allow_pickle=False)
      n=int(np.count_nonzero(rendered!=old));checks.append({'file':str(p),'different_pixels':n});assert n==0,p
  print('REGRESSION_OK',case,flush=True)
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage_a_seal':expected,'verified_outputs_per_copy':len(m['outputs_sha256']),'copies_verified':['scratch','Drive'],'declarations_unchanged':True,'regression_masks_checked':len(checks),'max_different_pixels':max(c['different_pixels'] for c in checks),'regression_checks':checks,'label_opens':0,'test_image_opens':0,'stage_b_selection_started':False,'protocol_bug':'N1 nearest200 candidates incorrectly restricted to current hard cluster; frozen reference uses all body patches','bug_source':'stageA_support/stageA_run.py:211','reference':'audit/naming/stage_a.py:11,57-58','impact_on_naming_and_scores':'UNVERIFIED','historical_test_label_audit':'not reached; stopped at Stage A correctness gate'}
(OUT/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
print('DONE',sha(OUT/'VERIFICATION.json'),flush=True)
