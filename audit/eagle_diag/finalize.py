"""Last command: record invocation, seal evidence, then hash closed transport logs."""
import datetime
import hashlib
from pathlib import Path
import subprocess
import sys

out=Path(__file__).resolve().parent;root=out.parents[1]
with (out/'commands.txt').open('a') as f:
    f.write('\n'+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\npython3 audit/eagle_diag/finalize.py\n')
subprocess.run([sys.executable,str(out/'run_logged.py'),'PYTHONDONTWRITEBYTECODE=1 python3 audit/eagle_diag/seal.py'],cwd=root,check=True)
lines=[]
for name in ('commands.txt','command_outputs.txt'):
    lines.append(hashlib.sha256((out/name).read_bytes()).hexdigest()+'  '+name)
(out/'transport_logs.sha256').write_text('\n'.join(lines)+'\n')
print('Final evidence seal:',(out/'MANIFEST.sha256').read_text().strip())
print('Report:',out/'DIAGNOSIS.md')
