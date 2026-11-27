"""Read logs only; record monitoring commands."""
from pathlib import Path
import datetime,sys,shlex
p=Path(__file__).resolve().parent
with (p/'commands.txt').open('a') as f:
    f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+shlex.join([sys.executable,'-B',str(p/'progress.py')])+'\n')
print((p/'status.json').read_text())
print('\n'.join((p/'orchestrate.log').read_text().splitlines()[-8:]))
