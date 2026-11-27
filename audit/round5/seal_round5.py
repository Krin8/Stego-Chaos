from common import *
assert (OUT/'phaseB/completion.json').exists()
assert (OUT/'integrity_final.json').exists()
files={}
for p in sorted(OUT.rglob('*')):
 if not p.is_file() or any(x in p.parts for x in ['.cache','mpl','__pycache__']) or 'torchinductor' in str(p):continue
 if p.name in ['round5_manifest.json','round5_manifest.sha256'] or p.suffix not in ['.py','.md','.json','.tsv','.png','.npy','.txt','.log','.sha256']:continue
 files[str(p.relative_to(OUT))]=sha(p)
m=dict(timestamp=now(),files=files,declaration_sha256=sha(OUT/'DECLARED.md'),labels='Phase A approved exceptions and diagnostics; Phase B scoring only after relevant prediction seals; see ROUND5.md and LABEL_LEDGER_SCOPE.md',completion=read(OUT/'phaseB/completion.json'),original_integrity=read(OUT/'integrity_final.json'),exclusions='This self-referential manifest/digest, incidental compiler/font caches. Earlier failed attempts are retained and hashed, not called successful replays.')
dump(OUT/'round5_manifest.json',m)
with (OUT/'round5_manifest.sha256').open('x') as f:f.write(sha(OUT/'round5_manifest.json')+'  round5_manifest.json\n')
print('ROUND5_SEALED',sha(OUT/'round5_manifest.json'),len(files))
