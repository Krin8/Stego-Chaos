"""Sequential R18 Stage B runner: verify, train-only score/select, then heldout."""
import datetime,hashlib,json,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];A=R/'audit/round19';S=Path.home()/'stego_scratch/round19';script=A/'scoring.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
record={'started':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scorer_sha256':sha(script),'commands':[],'labels_opened_at_start':0}
(A/'STAGE_B_RUN_V2.json').write_text(json.dumps(record,indent=2)+'\n')
def run(phase,fold=None):
    cmd=[sys.executable,'-B',str(script),phase]
    if fold is not None:cmd+=['--fold',str(fold)]
    log=S/(f'stageB_v2_{phase}'+(f'_fold{fold}' if fold is not None else '')+'.log')
    with (A/'STAGE_B_COMMANDS.jsonl').open('a') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'argv':cmd,'log':str(log)})+'\n')
    with log.open('w') as out:result=subprocess.run(cmd,cwd=R,stdout=out,stderr=subprocess.STDOUT)
    record['commands'].append(dict(argv=cmd,returncode=result.returncode,log=str(log),finished=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    (A/'STAGE_B_RUN_V2.json').write_text(json.dumps(record,indent=2)+'\n')
    if result.returncode:raise SystemExit(result.returncode)
    assert sha(script)==record['scorer_sha256'],'scorer changed during run'
run('verify')
for fold in range(5):
    for c in ['train','select','heldout']:run(c,fold)
print('ROUND19_STAGE_B_COMPLETE',flush=True)
