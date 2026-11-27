from common import *
D=OUT/'phaseB';files=list((D/'lopo').glob('*/*/manifest.json'));by={};times=[]
for p in files:
 m=read(p);v=p.parent.parent.name;by[v]=by.get(v,0)+1;times.append(m['seconds'])
print(json.dumps(dict(sealed_folds=len(files),total=128,by_variant=by,median_seconds=float(np.median(times)) if times else None,scoring_started=(D/'selection_scoring.log').exists(),selection_available=(D/'selection_results.json').exists(),latest_progress=(OUT/'phaseB_progress.log').read_text().splitlines()[-3:]),indent=2))
