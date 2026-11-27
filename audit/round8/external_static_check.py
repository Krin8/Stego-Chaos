"""Check that full external execution separates prediction and scoring invocations."""
import ast,json
from pathlib import Path
P=Path(__file__).resolve().parent
source=(P/'external_eval.py').read_text();tree=ast.parse(source)
assert "base+['--phase','predict']" in source
assert "base+['--phase','score','--labels',str(a.labels)]" in source
assert source.index("subprocess.run(base+['--phase','predict']")<source.index("subprocess.run(base+['--phase','score'")
assert "R=guard(labels=False)" in source and "R=guard(labels=True)" in source
assert "assert all(sha(a.output/n)==h for n,h in seal['files'].items())" in source
assert "if a.dry_run:" in source
report=dict(status='PASS: static orchestration/guard/seal checks',limitations='not an external-data or end-to-end inference test',external_data_used=False,dry_run=json.loads((P/'external_dry_run/DRY_RUN.json').read_text()))
(P/'external_static_check.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['status'])
