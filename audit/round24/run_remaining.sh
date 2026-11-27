#!/bin/bash
set -euo pipefail
for fold in 1 2 3 4; do
  for arm in W R; do
    echo "START arm=${arm} fold=${fold} seed=0"
    python3 -u audit/round24/run_snapshots.py --arm "${arm}" --fold "${fold}" --seed 0
    ARM="${arm}" FOLD="${fold}" python3 - <<'PY'
import hashlib,json,os,time
from pathlib import Path
arm=os.environ['ARM']; fold=int(os.environ['FOLD'])
run=Path.home()/'stego_scratch/round24/runs'/f'{arm}_seed0'/f'fold_{fold}'
rows=[]
for b in (0,100,200,300,500,1000):
 p=run/f'snapshot_batch{b:04d}.pt'; j=run/f'snapshot_batch{b:04d}.json'
 meta=json.loads(j.read_text()); h=hashlib.sha256(p.read_bytes()).hexdigest()
 if h!=meta['sha256']: raise SystemExit(f'hash mismatch {arm} fold {fold} batch {b}')
 rows.append({'batch':b,'sha256':h,'bytes':p.stat().st_size})
rec={'arm':arm,'seed':0,'fold':fold,'status':'hash_verified','snapshots':rows,'verified_epoch':time.time(),'labels_opened':0}
out=Path('audit/round24/RUN24_UNIT_VERIFY.jsonl')
with out.open('a') as f: f.write(json.dumps(rec)+'\n')
print(json.dumps({'event':'unit_hashes_verified','arm':arm,'fold':fold,'snapshots':len(rows),'labels_opened':0}))
PY
  done
done
