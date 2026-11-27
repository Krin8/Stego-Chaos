"""POST-HOC contrasts/distributions from sealed counts only; zero label reopens."""
import json,csv,itertools
import numpy as np
from scipy.stats import trim_mean
from common import *
ids,records=start('statistics');verify()
cases={c:json.loads((B/'cases'/f'{c}.json').read_text()) for c in ids}
idx=np.random.default_rng(20261104).integers(0,40,(10000,40))
contrasts=[];deltas=[];distributions=[]
for policy in ['primary','secondary']:
 for metric in ['iou','dice']:
  for a,b in [('A4','A1'),('A4','A5'),('A1','A3')]:
   d=np.array([cases[c]['arms'][a][policy][metric]-cases[c]['arms'][b][policy][metric] for c in ids]);ci=np.quantile(d[idx].mean(1),[.025,.975]);wins=[c for c,v in zip(ids,d) if v>0];losses=[c for c,v in zip(ids,d) if v<0];ties=[c for c,v in zip(ids,d) if v==0]
   contrasts.append(dict(policy=policy,metric=metric,contrast=f'{a}-{b}',mean_delta_pp=float(100*d.mean()),ci95_pp=(100*ci).tolist(),first_wins=wins,second_wins=losses,ties=ties,n=40))
   deltas.extend(dict(case=c,policy=policy,metric=metric,contrast=f'{a}-{b}',delta_pp=float(v*100)) for c,v in zip(ids,d))
  for a in ARMS:
   x=np.array([cases[c]['arms'][a][policy][metric] for c in ids]);q=np.quantile(x,[.25,.5,.75]);filtered=[v for c,v in zip(ids,x) if c not in FAILURES[:3]]
   distributions.append(dict(policy=policy,metric=metric,arm=a,n=40,all_mean=100*float(x.mean()),median=100*float(q[1]),q1=100*float(q[0]),q3=100*float(q[2]),iqr=100*float(q[2]-q[0]),trimmed_mean10=100*float(trim_mean(x,.10)),sensitivity_mean37=100*float(np.mean(filtered)),excluded=FAILURES[:3]))
save('contrasts.json',contrasts);save('distributions.json',distributions)
with (OUT/'paired_case_deltas.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(deltas[0]));w.writeheader();w.writerows(deltas)
meta=ROOT/'external_data/amos22/labeled_data_meta_0000_0599.csv';raw=meta.read_bytes();assert hashlib.md5(raw).hexdigest()=='524fdc33d32ca06b37ae4b5ff4ddf5f4'
rows=list(csv.DictReader(raw.decode().splitlines()));lookup={str(r['amos_id']).split('.')[0]:r for r in rows}
# Normalize case identifiers, not acquisition fields.
byid={}
for r in rows:
 text=r['amos_id'].strip().replace('amos_','').split('.')[0]
 if text.isdigit():byid[f'amos_{int(text):04d}']=r
assert set(ids)<=set(byid)
def known(x):return str(x).strip().lower() not in ('','nan','none','null','na','n/a','unknown','-')
metadata=[]
for c in ids:
 r=byid[c];g=records[c]['geometry'];receipt=records[c]['image_receipt']
 metadata.append(dict(case=c,age=r["Patient's Age"],sex=r["Patient's Sex"],manufacturer=r['Manufacturer'],model=r["Manufacturer's Model Name"],acquisition_date=r['Acquisition Date'],site=r['Site'],dimensions=g['shape'],spacing_mm=g['spacing'],slope=receipt['slope'],intercept=receipt['intercept'],slice_count=records[c]['slices']))
flags=[]
for a,b in itertools.combinations(metadata,2):
 ra,rb=byid[a['case']],byid[b['case']]
 dob=all(known(ra[k]) and known(rb[k]) and ra[k]==rb[k] for k in ["Patient's Birth Date","Patient's Sex"])
 demog=all(known(a[k]) and known(b[k]) and a[k]==b[k] for k in ['age','sex','manufacturer','model'])
 dimensions=a['dimensions']==b['dimensions'];spacing=bool(np.allclose(a['spacing_mm'],b['spacing_mm'],rtol=0,atol=1e-6))
 scanner=all(known(a[k]) and known(b[k]) and a[k]==b[k] for k in ['manufacturer','model'])
 acquisition=scanner and dimensions and spacing
 if dob or demog or acquisition:flags.append(dict(case_a=a['case'],case_b=b['case'],same_recorded_birthdate_and_sex=dob,same_age_sex_scanner=demog,same_dimensions=dimensions,same_spacing=spacing,same_scanner=scanner,acquisition_collision=acquisition,interpretation='possible repeat only; independence UNVERIFIED' if dob or demog else 'acquisition collision only; not evidence of repeated patient'))
missing={k:sum(not known(r[k]) for r in metadata) for k in ['age','sex','manufacturer','model','acquisition_date','site']}
save('metadata40.json',metadata);save('possible_repeats.json',dict(pairs=flags,missing_counts=missing,csv_sha256=hashlib.sha256(raw).hexdigest(),rules='PROTOCOL.md section4',patient_independence='UNVERIFIED',birth_dates_not_published=True))
print('Contrasts/distributions and metadata-only duplicate screen complete; CT/MRI label reopens 0',flush=True)
