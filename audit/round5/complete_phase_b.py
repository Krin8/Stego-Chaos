from common import *
import subprocess
D=OUT/'phaseB'
selection=read(D/'selection_results.json')
def run(script,args,log):
 with open(log,'x') as f:subprocess.run([sys.executable,'-B',str(OUT/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,PYTHONUNBUFFERED='1'))
run('descriptors_phase_b.py',[],D/'descriptors.log')
if not selection['accepted']:
 dump(D/'completion.json',dict(timestamp=now(),phaseB_stop='B2 acceptance criterion not met; retain B12',B3='not run',B4='not run'));print('STOP_AFTER_B2',flush=True);sys.exit(0)
for v in ['B12',selection['selected']]:run('phase_b_confirmation_fit.py',[v],D/(v+'_confirmation.log'))
paths=sorted((D/'confirmation').glob('*/manifest.json'));assert len(paths)==2;dump(D/'confirmation_sealed.json',dict(timestamp=now(),labels_read=False,manifests={str(p.relative_to(D)):sha(p) for p in paths}));run('phase_b_confirmation_score.py',[],D/'confirmation_scoring.log')
if not read(D/'confirmation_results.json')['passed']:
 dump(D/'completion.json',dict(timestamp=now(),phaseB_stop='B3 confirmation criterion not met; no MRI transfer',B4='not run'));print('STOP_AFTER_B3',flush=True);sys.exit(0)
for seq,mode in [('T1DUAL','original'),('T2SPIR','original'),('T2SPIR','repaired')]:run('mri_transfer_stage_a.py',[seq,mode],D/(seq+'_'+mode+'_transfer.log'))
paths=sorted((D/'mri').glob('*/*/manifest.json'));assert len(paths)==3;dump(D/'mri_all_sealed.json',dict(timestamp=now(),labels_read=False,manifests={str(p.relative_to(D)):sha(p) for p in paths}));run('mri_transfer_stage_b.py',[],D/'mri_scoring.log');dump(D/'completion.json',dict(timestamp=now(),status='B1-B4 complete'))
