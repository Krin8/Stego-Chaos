"""Continue the image-only rerun after the hard-map worker finishes."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
scratch = Path.home()/'stego_scratch/round24'
budget = here/'RESTART_BUDGET.json'
assert hashlib.sha256(budget.read_bytes()).hexdigest() == budget.with_suffix('.json.sha256').read_text().split()[0]
b = json.loads(budget.read_text())
deadline = b['start_epoch'] + b['hours']*3600
def gate():
    if time.time() >= deadline or shutil.disk_usage(scratch).free < 15*2**30:
        raise RuntimeError('Budget or scratch floor reached')
hard = here/'ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json'
while not hard.with_suffix('.json.sha256').exists():
    gate()
    tail = (here/'RESTART_WORKER.log').read_bytes()[-4096:]
    if b'Traceback (most recent call last)' in tail:
        raise RuntimeError('Hard-map worker stopped; inspect RESTART_WORKER.log')
    time.sleep(10)
assert hashlib.sha256(hard.read_bytes()).hexdigest() == hard.with_suffix('.json.sha256').read_text().split()[0]
assert json.loads(hard.read_text())['map_count'] == 23040
for script in ('verify_amend4_determinism','build_ndense_choices_amend4','build_n1_n2_ndense_decisions_amend4','generate_ndense_soft_scores_amend4','seal_rerun'):
    gate()
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    print('Starting',script,flush=True)
    subprocess.run([sys.executable,'-u',str(here/(script+'.py'))],check=True,env=env,timeout=max(1,deadline-time.time()))
