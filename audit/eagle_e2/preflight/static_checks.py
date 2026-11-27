from pathlib import Path
import ast,json,hashlib,datetime
import numpy as np
p=Path(__file__).resolve().parent.parent
s=json.loads((p/'split.json').read_text());rr={int(i):r for i,r in s['records'].items()};assert set(s['fit_indices']).isdisjoint(s['heldout_indices']);assert set(s['fit_indices'])|set(s['heldout_indices'])==set(s['all_indices']);assert not {'5','6','8','30'}&{r['patient'] for r in rr.values()}
ns={'np':np,'REC':rr};node=next(n for n in ast.parse((p/'score_report.py').read_text()).body if getattr(n,'name',None)=='metrics');exec(compile(ast.Module([node],[]),'score_report.py','exec'),ns)
ix=[s['fit_indices'][0],s['fit_indices'][-1]];m=ns['metrics'](np.array([[10,0,0],[20,0,0]]),ix,np.array([10,20]),[12,18]);assert m['mean']==[100.,100.]
z=ns['metrics'](np.zeros((2,3),int),ix,np.zeros(2),[0,0]);assert z['mean']==[0.,0.]
for q in p.glob('*.py'):ast.parse(q.read_text())
checks=json.loads((p/'preflight/init_checks.json').read_text());assert all(r['passed'] for r in checks)
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),patient_isolation=True,perfect_synthetic_metrics=m['mean'],empty_synthetic_metrics=z['mean'],syntax=True,init_all_pass=True,label_reads=0,source_sha256=hashlib.sha256((p/'score_report.py').read_bytes()).hexdigest())
(p/'preflight/static_checks.json').write_text(json.dumps(out,indent=1));print(out)
