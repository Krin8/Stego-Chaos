"""Handoff from the serial selector only once another completed case is on disk."""
import pathlib,subprocess,sys,time,os,signal,json,hashlib,shutil
d=pathlib.Path(__file__).resolve().parent
scratch=pathlib.Path.home()/'stego_scratch/round24'
budget=json.loads((d.parent/'stagea_rerun_v3/RESTART_BUDGET.json').read_text())
end=budget['start_epoch']+72*3600
bench=json.loads((d/'CPU_BENCHMARK.json').read_text())
assert bench['parity'] and bench['speedup']>1
pid=int(sys.argv[1])
def command():
 r=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
 return r.stdout.strip()
selector=str(d/'select_stageb.py')
assert command().endswith(selector),'Existing serial selector not identified'
log=d.parent/'stagea_rerun_v3/RESUMED_FROM_22086.log'
with log.open() as f:
 f.seek(0,2)
 while True:
  line=f.readline()
  if line.startswith('TRAIN_CASE_SELECTION_DONE'):
   cols=line.split();fold=cols[1];case=cols[4]
   for arm in ('W','R'):
    p=scratch/'stageb_v3/selection_counts'/f'fold_{fold}'/f'{case}_{arm}.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.json.sha256').read_text().split()[0]
   assert command().endswith(selector)
   os.kill(pid,signal.SIGTERM)
   for i in range(200):
    if not command():break
    time.sleep(.05)
   assert not command(),'Serial worker still active'
   print('Verified handoff at',line.strip(),flush=True)
   break
  if time.time()>=end or not command():raise RuntimeError('Handoff stopped before checkpoint')
  time.sleep(.04)
for task in ('select_parallel','infer_heldout','score_heldout','report'):
 left=end-time.time()
 assert left>0 and shutil.disk_usage(scratch).free>=15*2**30
 print('Starting',task,'workers',bench['workers'],flush=True)
 subprocess.run([sys.executable,'-Bu',str(d/(task+'.py'))],check=True,timeout=left)
