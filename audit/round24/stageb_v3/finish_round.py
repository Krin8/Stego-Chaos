"""Stay inside the authorized budget and run stages in their declared order."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
stage=here.parent/'stagea_rerun_v3'
scratch=Path.home()/'stego_scratch/round24'
budget=json.loads((stage/'RESTART_BUDGET.json').read_text())
while not (stage/'STAGEA_V3_SEAL.json.sha256').exists():
    if time.time()>=budget['start_epoch']+48*3600 or shutil.disk_usage(scratch).free<15*2**30:raise RuntimeError('Stage A budget/space gate')
    for p in (stage/'RESTART_WORKER.log',stage/'RESTART_SEAL_WORKER.log'):
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-8192))
            if b'Traceback (most recent call last)' in f.read():raise RuntimeError('Stage A worker stopped: '+str(p))
    time.sleep(20)
for step in ('preflight','select_stageb','infer_heldout','score_heldout','report'):
    limit=48 if step=='preflight' else (72 if json.loads((here/'STAGEB_PROJECTION.json').read_text())['needs_extension'] else 48)
    left=budget['start_epoch']+limit*3600-time.time()
    if left<=0 or shutil.disk_usage(scratch).free<15*2**30:raise RuntimeError('Approved deadline/scratch floor')
    print('START',step,time.time(),flush=True)
    subprocess.run([sys.executable,'-B','-u',str(here/(step+'.py'))],check=True,timeout=left,env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
