"""Record diagnostic commands and their stdout/stderr without changing the pipeline."""
import datetime
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
command = sys.argv[1]
stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
with (ROOT / 'commands.txt').open('a') as stream:
    stream.write('\n' + stamp + '\n' + command + '\n')
with (ROOT / 'command_outputs.txt').open('a') as stream:
    stream.write('\n' + stamp + '\nCOMMAND: ' + command + '\n')
    stream.flush()
    proc = subprocess.Popen(command, shell=True, executable='/bin/zsh', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        stream.write(line);stream.flush()
        print(line, end='', flush=True)
    code=proc.wait()
    stream.write('\nEXIT: ' + str(code) + '\n')
sys.exit(code)
