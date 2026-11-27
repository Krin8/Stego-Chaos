# Read-only progress; never reads labels or segmentation scores.
import json,datetime
from pathlib import Path
D=Path(__file__).resolve().parent/'phaseB';files=sorted((D/'lopo').glob('*/*/manifest.json'));by={};times=[]
for p in files:
 m=json.loads(p.read_text());by[p.parent.parent.name]=by.get(p.parent.parent.name,0)+1;times.append(m['seconds'])
print(json.dumps({'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'folds_sealed':len(files),'total_folds':128,'by_variant':by,'mean_seconds_per_finished_fold':sum(times)/len(times) if times else None,'scoring_started':(D/'selection_scoring.log').exists()},indent=2))
