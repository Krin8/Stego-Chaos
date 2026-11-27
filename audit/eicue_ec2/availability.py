"""Stat-only image availability; hash only the resident label-free text alternative."""
from pathlib import Path
import json,hashlib,datetime
p=Path(__file__).resolve().parent;r=Path(json.loads((p/'DECLARATION.json').read_text())['root'])
s=json.loads((p/'copied/audit__eagle_e2__split.json').read_text());allowed=set(s['all_indices'])
paths={Path(v['image']) for k,v in s['records'].items() if int(k) in allowed}
paths.update(r/x for x in ['audit/improve/B2_448_features.npy','audit/eagle_diag/sample_images.npy','audit/eagle_diag/sample_keys.npy','audit/eicue_ec1/cues.npz','audit/naming/body_patch_geometry.npy','audit/naming/patch_centres_xy.npy','audit/eagle_e2/preflight/text_embeddings.npy'])
rows=[]
for q in sorted(paths):
 try:
  st=q.stat();state='ONLINE_ONLY' if st.st_flags&0x40000000 else 'LOCAL'
  rows.append(dict(path=str(q),state=state,size=st.st_size,flags=st.st_flags))
 except FileNotFoundError:rows.append(dict(path=str(q),state='MISSING'))
alt=r/'audit/round7/text_embeddings.npy';assert not alt.stat().st_flags&0x40000000
with alt.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
expected='99a139219c56eb8d162404c74bfb5cf5d56323c942badf58040585809141b7f2';assert h==expected
unavailable=[x for x in rows if x['state']!='LOCAL']
needed=[x for x in unavailable if not x['path'].endswith('text_embeddings.npy')]
(p/'ONLINE_ONLY.txt').write_text(''.join(x['path']+'\n' for x in needed))
(p/'availability.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checked=len(rows),rows=rows,unavailable=len(unavailable),unresolved=len(needed),text_alternative=dict(path=str(alt),sha256=h,matches_prior_seal=True),label_opens=0),indent=2)+'\n')
print(json.dumps(dict(checked=len(rows),unavailable=len(unavailable),unresolved=len(needed),text_alternative_sha256=h)))
