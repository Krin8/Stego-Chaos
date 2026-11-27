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

archive=p/'interrupted_attempt_20261101'
assert not archive.exists(), 'Restart already attempted'
try:
    process_text=subprocess.check_output(['ps','-axo','pid,ppid,state,etime,command'],text=True)
    rows=[line.strip().split(None,4) for line in process_text.splitlines()[1:]]
    parents={int(r[0]):int(r[1]) for r in rows if len(r)==5}
    ancestors={os.getpid()};pid=os.getpid()
    while pid in parents and parents[pid] not in ancestors:
        pid=parents[pid];ancestors.add(pid)
    hits=[r for r in rows if len(r)==5 and int(r[0]) not in ancestors and 'python' in pathlib.Path(r[4].split()[0]).name.lower() and any(s in r[4] for s in ['trainer.py','train_segmentation','train_bounded.py','orchestrate.py','orchestrate_restart.py','bounded_suite.py'])]
    assert not hits,hits
    seal=json.loads((p/'implementation_seal.json').read_text())
    for path,digest in seal['files'].items():assert sha(root/path)==digest,path
    assert json.loads((p/'T-B_seed0/complete.json').read_text())['batch']==500
    for batch in [0,50,100,200,250,300,500]:
        q=p/'T-B_seed0'/f'batch{batch:04d}.pt'
        assert sha(q)==json.loads(q.with_name(q.stem+'_checkpoint.json').read_text())['sha256']
        assert q.with_name(q.stem+'_readout.json').exists()
    assert not (p/'T-B_seed1/complete.json').exists()
    for arm,seed in [('T-A',0),('T-A',1),('T-C',0),('T-C',1)]:assert not (p/f'{arm}_seed{seed}').exists()
    archive.mkdir();(archive/'processes_before.txt').write_text(process_text)
    import shutil
    for name in ['T-B_seed1','status.json','orchestrate.log','REPORT.md','snapshot_table.json','decisions.json']:
        q=p/name
        if name=='T-B_seed1':q.rename(archive/name)
        elif q.exists():shutil.copy2(q,archive/name)
    write('restart_record.json',dict(utc=now(),authorization='User: restart; continue',cause='UNVERIFIED: processes absent, original log ended at batch280 without recorded error',retained_complete='T-B seed0',restart='T-B seed1 from batch0; no checkpoint resume',method_changes=False,script_sha256=sha(pathlib.Path(__file__)),archive_hashes={str(q.relative_to(archive)):sha(q) for q in archive.rglob('*') if q.is_file()}))
    print('RESTART VERIFIED: partial outputs preserved; completed T-B seed0 retained',flush=True)
    for arm,seed in [('T-B',1),('T-A',0),('T-A',1),('T-C',0),('T-C',1)]:
        run('trainer.py',f'--arm {arm} --seed {seed}')
        for batch in [0,50,100,200,250,300,500]:
            run('snapshot_readout.py',f'--run {arm}_seed{seed} --batch {batch}')
            run('report.py')
    run('report.py');write('status.json',dict(state='complete',utc=now(),restart_record='restart_record.json'))
    write('final_manifest.json',dict(utc=now(),files={str(q.relative_to(p)):sha(q) for q in p.rglob('*') if q.is_file() and q.name not in ['final_manifest.json','MANIFEST.sha256','orchestrate.log','orchestrate_restart.log','suite.lock','training.lock']}))
    (p/'MANIFEST.sha256').write_text(sha(p/'final_manifest.json')+'  final_manifest.json\n')
except Exception as e:
    write('status.json',dict(state='failed',utc=now(),error=repr(e)));print('STOPPED',repr(e),flush=True);raise
