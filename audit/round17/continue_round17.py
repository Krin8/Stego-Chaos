from pathlib import Path
import subprocess,time,json,hashlib,datetime,shutil,sys
R=Path('/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO');A=R/'audit/round17';S=Path.home()/'stego_scratch/round17'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def status(state,**extra):
 (A/'STATUS.json').write_text(json.dumps(dict(state=state,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra),indent=2)+'\n')
assert sha(A/'DECLARED.md')=='83e5eccc7995cd1aacfd0e667c1d3864b1902438ba762b3582e2e2e01e9a5293'
checks=json.loads((A/'DIAGNOSTIC_SYNTHETIC_TESTS.json').read_text());assert all(checks['checks'].values())
assert checks['script_sha256']==sha(A/'diagnostics.py')
# The previous global verification receipt is local; verify it against its completion manifest.
b=R/'audit/round16/stageB_v2';cm=json.loads((b/'COMPLETION_MANIFEST.json').read_text());vp=b/'ALLSLICE_SEAL_VERIFIED.json';assert sha(vp)==cm['files'][str(vp)]
(A/'REFERENCE_VERIFICATION_SCOPE.json').write_text(json.dumps(dict(prior_global_verification=json.loads(vp.read_text()),verification_receipt_sha256=sha(vp),current_check='Each local UNIT_SEAL output hash is rechecked before a reference prediction is used.',unverified='Fresh re-read of the earlier global all-slice manifest: it remains online-only. No data were returned by the cancelled read attempt; no labels were opened.',metadata_read_attempt='Attempted ALLSLICE_GLOBAL_SEAL.json read blocked on online-only content and was cancelled; no download command was issued.'),indent=2)+'\n')
status('ROI_extraction_running',labels_opened=0)
started=time.monotonic()
while not (A/'ROI_EXTRACTION_MANIFEST.json').exists():
 if time.monotonic()-started>10800:raise RuntimeError('extraction wait exceeded three hours')
 if shutil.disk_usage(S).free/2**30<15:raise RuntimeError('free space below15GiB')
 time.sleep(10)
rm=json.loads((A/'ROI_EXTRACTION_MANIFEST.json').read_text());assert len(rm['receipts'])==128
for name,h in rm['receipts'].items():assert sha(S/'roi_features'/name)==h
for phase,script,args in [('prepare','diagnostics.py',['prepare']),('probes','diagnostics.py',['probes']),('clusters','diagnostics.py',['clusters']),('report','summarize.py',[])]:
 if shutil.disk_usage(S).free/2**30<15:raise RuntimeError('free space below15GiB')
 status('running_'+phase)
 cmd=[sys.executable,'-u',str(A/script),*args]
 with (A/'COMMANDS.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),argv=cmd,script_sha256=sha(A/script)))+'\n')
 with (S/(phase+'.log')).open('a') as f:p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 if p.returncode:
  status('stopped_'+phase,exit_code=p.returncode,log=str(S/(phase+'.log')));raise SystemExit(p.returncode)
 print('PHASE_COMPLETE',phase,flush=True)
