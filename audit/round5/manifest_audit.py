from common import *
R=guard();paths=read(OUT/'manifest_paths.json');matches=[]
for name in paths:
 p=ROOT/name
 if p.stat().st_size>20000000:continue
 try:text=p.read_text()
 except (OSError,UnicodeDecodeError):continue
 if any(s in text for s in ['run_untrained.py','ensemble/verify4','VERIFY4']):
  matches.append(dict(path=name,sha256=sha(p),lines=[dict(line=i,text=l[:800]) for i,l in enumerate(text.splitlines(),1) if any(s in l for s in ['run_untrained.py','ensemble/verify4','VERIFY4'])]))
files=[]
for folder in [ROOT/'audit/colocated/verify2',ROOT/'audit/ensemble/verify4']:
 for p in sorted(folder.rglob('*')):
  if p.is_file():files.append(dict(path=str(p.relative_to(ROOT)),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p) if p.stat().st_size<50000000 else None))
dump(OUT/'manifest_audit.json',dict(timestamp=now(),search_scope=paths,matches=matches,files=files,reads=R));print('Matching manifest references',len(matches));print(json.dumps(matches,indent=2)[:4000])
