"""Log every audit/fix command; write only in this new work directory."""
import datetime
import os
from pathlib import Path
import subprocess
import sys

OUT=Path(__file__).resolve().parent
os.environ['PYTHONDONTWRITEBYTECODE']='1'
command=sys.argv[1];stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
with (OUT/'commands.txt').open('a') as f:f.write('\n'+stamp+'\n'+command+'\n')
with (OUT/'command_outputs.txt').open('a') as f:
    f.write('\n'+stamp+'\nCOMMAND: '+command+'\n');f.flush()
    proc=subprocess.Popen(command,shell=True,executable='/bin/zsh',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in proc.stdout:f.write(line);f.flush();print(line,end='',flush=True)
    code=proc.wait();f.write('\nEXIT: '+str(code)+'\n')
sys.exit(code)
