"""Monitor the existing CT scorer; never restart it or open a label."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent
PID=int(sys.argv[1])

def alive():
 try:os.kill(PID,0);return True
 except ProcessLookupError:return False

def status(state):
 events=[]
 p=OUT/'label_access.jsonl'
 if p.exists():events=[json.loads(x) for x in p.read_text().splitlines()]
 record=dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),state=state,pid=PID,
  completed_cases=len(list((OUT/'cases').glob('*.json'))),
  CT_label_opens=sum(e['action']=='label_member_open' for e in events),MRI_label_opens=0,
  behavior='Monitor only; never restart/reopen labels; finalize saved counts after normal completion')
 (OUT/'RUN_STATUS.json').write_text(json.dumps(record,indent=2)+'\n')
 return record

while alive():
 status('SCORING_RUNNING')
 time.sleep(15)
record=status('SCORER_EXITED')
if not (OUT/'SCORING_COMPLETE.json').exists() or list(OUT.glob('STOPPED_*.json')):
 print('STOP: scorer exited without clean completion; preserve outputs; no restart',flush=True)
 sys.exit(1)
assert record['completed_cases']==40 and record['CT_label_opens']==40
status('SCORING_COMPLETE_REPORT_FINALIZATION')
subprocess.run([sys.executable,str(OUT/'finalize.py')],check=True)
# Do not change RUN_STATUS or any manifest-bound output after finalization.
print('COMPLETE: CT_RESULTS.md and MANIFEST.sha256; MRI remains deferred',flush=True)
