"""Sequential authorized Round16 StageB stages; stop on any failed gate."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,time,datetime,shutil
R=Path('/Users/navneetbavineni/STEGO').resolve();A=R/'audit/round16/stageB_v2';S=Path.home()/'stego_scratch/round16/stageB_v2';PID=90681
scripts=['select_sampled.py','infer_all_slices.py','score_heldout.py']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,d):
 q=p.with_name(p.name+'.partial');q.write_text(json.dumps(d,indent=2)+'\n');os.replace(q,p)
def gate(unit):
 free=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE_CONTROLLER.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),unit=unit,free_GiB=free))+'\n')
 if free<15:raise RuntimeError('STOP disk below15GiB '+str(free))
 return free
def status(stage,**kw):atomic(A/'EXECUTION_STATUS.json',dict(utc=utc(),stage=stage,**kw))
def selections_ready():
 for i in range(5):
  p=A/'selections'/f'fold_{i}.json';h=p.with_suffix('.sha256')
  if not p.exists() or not h.exists():return False
  if sha(p)!=h.read_text().strip():raise RuntimeError('Selection hash mismatch '+str(i))
 return True
def run(script,log):
 for p,h in hashes.items():
  if sha(p)!=h:raise RuntimeError('Runner changed after launch '+p)
 gate('launch '+script);cmd=[sys.executable,'-u',str(A/script)]
 with (A/'COMMANDS_STAGEB.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),command=cmd,log=str(S/log)))+'\n')
 with (S/log).open('ab',buffering=0) as out:
  p=subprocess.Popen(cmd,cwd=R,stdout=out,stderr=subprocess.STDOUT)
  status('running '+script,pid=p.pid,log=str(S/log));rc=p.wait()
 if rc:raise RuntimeError(script+' exited '+str(rc)+'; see '+str(S/log))

def main():
 global hashes
 receipt=json.loads((A/'CONTINUATION_PLAN.json').read_text());hashes=receipt['script_sha256'];gate('controller startup');status('waiting for all hashed selections')
 while not selections_ready():
  try:os.kill(PID,0)
  except ProcessLookupError:raise RuntimeError('Selection process ended before all selections sealed; see selection.log')
  time.sleep(15)
 # Last fold seal may precede process exit by milliseconds; no label phase overlaps inference.
 while True:
  try:os.kill(PID,0)
  except ProcessLookupError:break
  time.sleep(3)
 run('infer_all_slices.py','all_slices.log')
 p=A/'ALLSLICE_GLOBAL_SEAL.json';assert sha(p)==p.with_suffix('.sha256').read_text().strip();v=json.loads((A/'ALLSLICE_SEAL_VERIFIED.json').read_text());assert v['seal_sha256']==sha(p)
 tests=json.loads((A/'HELDOUT_SCORER_SYNTHETIC_TESTS.json').read_text());assert tests['scorer_sha256']==hashes[str(A/'score_heldout.py')] and tests['labels_opened']==0 and tests['empty_and_full_exact']
 run('score_heldout.py','heldout_scoring.log')
 # Only compressed teachers are copied; probability grids/features stay in local scratch.
 teachers=json.loads((A/'TEACHER_LIST.json').read_text())['cases'];copied=[];before=gate('before teacher copy');dest=A/'compressed_teachers';dest.mkdir(exist_ok=True)
 for row in teachers:
  gate('copy teacher '+row['case_id']);src=Path(row['path']);assert sha(src)==row['sha256'];dst=dest/(row['case_id']+'.npz')
  if dst.exists():assert sha(dst)==row['sha256']
  else:
   tmp=dst.with_suffix('.npz.partial');shutil.copyfile(src,tmp);assert sha(tmp)==row['sha256'];os.replace(tmp,dst)
  copied.append(dict(case_id=row['case_id'],local_path=str(src),drive_path=str(dst),sha256=row['sha256']));gate('after teacher '+row['case_id'])
 after=gate('after teacher copy');atomic(A/'TEACHER_COPY_VERIFICATION.json',dict(utc=utc(),files=copied,free_before_GiB=before,free_after_GiB=after,large_soft_scores_copied=False,features_copied=False))
 # Completion includes report/result manifests, declaration hashes, execution/label ledgers and verified teacher copies.
 names=['REPORT.md','RESULTS.json','STAGEB_RESULT_MANIFEST.json','ALLSLICE_GLOBAL_SEAL.json','ALLSLICE_SEAL_VERIFIED.json','TEACHER_LIST.json','TEACHER_COPY_VERIFICATION.json','LABEL_USE_LEDGER_FINAL.json','HISTORICAL_AUDIT_COMPLETE.json','CONTINUATION_PLAN.json']
 files={str(A/n):sha(A/n) for n in names};atomic(A/'COMPLETION_MANIFEST.json',dict(utc=utc(),files=files,compressed_teacher_count=len(copied),script_sha256=hashes,training_performed=False,TEST_label_opens=0,MRI_label_opens=0));(A/'COMPLETION_MANIFEST.sha256').write_text(sha(A/'COMPLETION_MANIFEST.json')+'\n');status('complete',manifest_sha256=sha(A/'COMPLETION_MANIFEST.json'),report=str(A/'REPORT.md'));print('ROUND16_STAGEB_COMPLETE',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  status('STOPPED',reason=str(e));raise
