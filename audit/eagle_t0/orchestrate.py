"""Sequential predeclared T0; a >12h projection stops before full runs."""
import datetime,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
p=pathlib.Path(__file__).resolve().parent;root=p.parents[1]
lock=(p/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(name,data):(p/name).write_text(json.dumps(data,indent=2)+'\n')
def run(script,args=''):
    write('status.json',dict(state='running',script=script,args=args,utc=now()))
    cmd=f'python3 -B audit/eagle_t0/{script}'+(' '+args if args else '')
    subprocess.run([sys.executable,'-B',str(p/'run_logged.py'),cmd],env=env,cwd=root,check=True)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
assert not (p/'status.json').exists(),'No silent restart'
try:
    run('verify.py');run('part1.py');run('part1_score.py');run('report.py')
    start=time.monotonic();run('snapshot_readout.py','--run part1_seed0 --batch 0');readout_seconds=time.monotonic()-start
    times={}
    for arm in ['T-B','T-A','T-C']:
        run('trainer.py',f'--arm {arm} --seed 0 --benchmark')
        times[arm]=json.loads((p/f'{arm}_seed0_timing/complete.json').read_text())
    training=sum(2*500/20*v['seconds'] for v in times.values());init=sum(2*v['initialization_seconds'] for v in times.values());scoring=42*readout_seconds
    projection=dict(utc=now(),arms=times,readout_seconds=readout_seconds,projected_training_hours=training/3600,projected_readout_hours=scoring/3600,projected_initialization_hours=init/3600,total_hours=(training+init+scoring)/3600,limit_hours=12)
    write('timing_projection.json',projection);print('TOTAL PROJECTION',json.dumps(projection),flush=True);run('report.py')
    if projection['total_hours']>12:
        write('status.json',dict(state='awaiting_user_runtime_approval',utc=now(),projection=projection));sys.exit(0)
    for arm in ['T-B','T-A','T-C']:
        for seed in [0,1]:
            run('trainer.py',f'--arm {arm} --seed {seed}')
            for batch in [0,50,100,200,250,300,500]:
                run('snapshot_readout.py',f'--run {arm}_seed{seed} --batch {batch}')
                run('report.py')
    run('report.py');write('status.json',dict(state='complete',utc=now()))
    write('final_manifest.json',dict(utc=now(),files={str(q.relative_to(p)):sha(q) for q in p.rglob('*') if q.is_file() and q.name not in ['final_manifest.json','MANIFEST.sha256','orchestrate.log','suite.lock','training.lock']}))
    (p/'MANIFEST.sha256').write_text(sha(p/'final_manifest.json')+'  final_manifest.json\n')
except Exception as e:
    write('status.json',dict(state='failed',utc=now(),error=repr(e)));print('STOPPED',repr(e),flush=True);raise
