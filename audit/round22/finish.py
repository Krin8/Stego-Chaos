"""Finish declared scoring/report after the image-only Part C seal appears."""
import json,os,subprocess,sys,time,hashlib
from pathlib import Path
A=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
deadline=time.monotonic()+4*3600
while not (A/'C_MANIFEST.json').exists():
 log=(A/'TEXT_ARM.log').read_text() if (A/'TEXT_ARM.log').exists() else ''
 if 'Traceback' in log or 'STOP:' in log or time.monotonic()>deadline:
  (A/'FINISH_STOP.json').write_text(json.dumps(dict(reason=log[-3000:] if log else 'timeout',part_C_sealed=False),indent=2)+'\n')
  subprocess.run([sys.executable,'-B',str(A/'report.py')],check=True)
  raise SystemExit('Part C stopped; partial report sealed')
 time.sleep(30)
p=A/'C_MANIFEST.json';assert sha(p)==(A/'C_MANIFEST.sha256').read_text().strip();assert len(json.loads(p.read_text())['units'])==128
with (A/'SCORE_C.log').open('w') as out:
 subprocess.run([sys.executable,'-B',str(A/'score.py'),'C'],stdout=out,stderr=subprocess.STDOUT,check=True)
with (A/'REPORT.log').open('w') as out:
 subprocess.run([sys.executable,'-B',str(A/'report.py')],stdout=out,stderr=subprocess.STDOUT,check=True)
print('ROUND22_COMPLETE',sha(A/'MANIFEST.json'),flush=True)
