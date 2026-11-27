"""Final EC1 integrity checks, counts and manifest; no label access."""
from common import *
s=read(OUT/'stage_a_seal.json')
for n,h in s['outputs'].items():assert sha(OUT/n)==h,n
r=read(OUT/'scores.json');l=read(OUT/'train_label_ledger.json');assert len(r['rows'])==8 and l['distinct_train_rows']==200 and l['validation_label_rows_opened']==0
for x in r['rows']:assert x['advances']==all(x['checks'].values())
# Explicit output list; generated module cache is not scientific evidence.
files={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in ['final_manifest.json','final_manifest.sha256']}
save('final_manifest.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(OUT/'PROTOCOL.md'),stage_a_seal_sha256=sha(OUT/'stage_a_seal.json'),outputs=files,training_label_rows=200,validation_label_rows=0,no_training=True,advancing=[x['arm'] for x in r['rows'] if x['advances']],provenance=['first_check_reads.json','generation_summary.json','input_rows.json','score_reads.json','train_label_ledger.json'],scope='train200 exploratory; spectral cue boundaries retained; no production change'))
h=sha(OUT/'final_manifest.json')
with (OUT/'final_manifest.sha256').open('x') as f:f.write(h+'\n')
for n,v in files.items():assert sha(OUT/n)==v
print('FINAL SEAL',h,'files',len(files))
