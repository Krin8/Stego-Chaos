"""Metadata-only whole-task gate: Stage A, Stage B, and new P dependencies."""
from pathlib import Path
import json,hashlib,datetime,collections
D=Path(__file__).resolve().parent; R=D.parents[2]
assert hashlib.sha256((D/'DECLARED_AMENDMENT.md').read_bytes()).hexdigest()=='e454ccb304c519c16d76e34e30d75e604e26b3b514de29d2e148dae678e70a22'
def read(p):
 assert not p.stat().st_flags&0x40000000,p
 return json.loads(p.read_text())
a=read(R/'audit/round12/predictions/access.json'); b=read(R/'audit/round12/stage_b_ledger.json')
paths=set(a['expected_inputs'])|set(a['images'])
paths.update(x['path'] for x in a['reads']);paths.update(x['path'] for x in b['inputs']);paths.update(x['mask'] for x in b['label_rows'])
for x in read(D/'INPUT_AVAILABILITY.json')['rows']:paths.add(x['path'])
# Include local model package dependencies without opening any weight content.
for p in (R/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224').rglob('*'):
 if p.is_file() and '.cache' not in p.parts:paths.add(str(p))
unique={str(Path(p).resolve()) for p in paths if Path(p).is_absolute() and not Path(p).is_dir()}
excluded_prior_outputs=[p for p in unique if Path(p).is_relative_to(R/'audit/round12/predictions')]
unique.difference_update(excluded_prior_outputs)
rows=[]
for p in sorted(unique):
 q=Path(p)
 try:s=q.stat();state='online-only' if s.st_flags&0x40000000 else 'resident';size=s.st_size
 except FileNotFoundError:state='missing';size=None
 rows.append(dict(path=p,status=state,size=size))
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
result=dict(utc=stamp,passed=all(x['status']=='resident' for x in rows),label_content_opens=0,metadata_only=True,scope='Stage A and B registered dependencies plus new P inputs; previous predictions excluded because fresh Stage A regenerates them; irrelevant .cache metadata excluded; label paths stat only',excluded_prior_outputs=sorted(excluded_prior_outputs),counts=dict(collections.Counter(x['status'] for x in rows)),rows=rows,remaining=[x for x in rows if x['status']!='resident'])
p=D/f'ALL_INPUT_AVAILABILITY_{stamp}.json'
with p.open('x') as f:json.dump(result,f,indent=2)
p.with_suffix('.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
with (D/'commands.txt').open('a') as f:f.write(stamp+' | python3 audit/round12/prototype_rerun/check_all_inputs.py (stat only, including scoring inputs; zero label content reads)\n')
print(json.dumps(dict(receipt=str(p),passed=result['passed'],counts=result['counts'])))
for x in result['remaining']:print(x['status'],x['path'])
