"""Read-only progress monitor; no image, label or feature access."""
import collections
import datetime
import json
import pathlib
import shlex
import sys

p = pathlib.Path(__file__).resolve().parent
with (p / 'commands.txt').open('a') as f:
    f.write(datetime.datetime.now(datetime.timezone.utc).isoformat() + ' ' + shlex.join([sys.executable, '-B', str(p / 'monitor.py')]) + '\n')
print((p / 'status.json').read_text())
print('\n'.join((p / 'run.py.log').read_text().splitlines()[-6:]))
rows = json.loads((p / 'fold_results.json').read_text())
print('Completed folds:', dict(collections.Counter(r['feature'] for r in rows)))
