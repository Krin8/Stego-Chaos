from common import *
import subprocess
D=OUT/'phaseB';D.mkdir(exist_ok=True)
assert read(OUT/'control/comparison.json')['passes']
def run(script,args,log):
 with open(log,'x') as f:subprocess.run([sys.executable,'-B',str(OUT/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,PYTHONUNBUFFERED='1'))
run('feature_phase_b.py',[],D/'extraction.log')
variants=read(D/'timing.json')['variants'];rr=read(ROOT/'audit/naming/image_records.json');pids=sorted({str(r['patient']) for r in rr if r['split']=='train'},key=int)
for v in variants:
 for pid in pids:
  print('START_FOLD',v,pid,flush=True);run('phase_b_fit.py',[v,pid],D/(v+'_patient'+pid+'.log'));print('END_FOLD',v,pid,flush=True)
paths=sorted((D/'lopo').glob('*/*/manifest.json'));assert len(paths)==len(variants)*16
dump(D/'all_lopo_sealed.json',dict(timestamp=now(),labels_read=False,manifests={str(p.relative_to(D)):sha(p) for p in paths},declaration_sha256=sha(OUT/'DECLARED.md')))
run('phase_b_score.py',[],D/'selection_scoring.log');print('SELECTION_DONE',read(D/'selection_results.json')['selected'],flush=True)
