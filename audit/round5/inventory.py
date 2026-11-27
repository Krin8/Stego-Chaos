from pathlib import Path
import os,json,subprocess,hashlib,datetime
O=Path(__file__).resolve().parent;R=O.parents[1];env=dict(os.environ,GIT_OPTIONAL_LOCKS='0');git=lambda *a:subprocess.check_output(['git',*a],cwd=R,env=env,text=True)
state=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),revision=git('rev-parse','HEAD').strip(),status=git('status','--short'),history=git('log','-8','--format=%H %s'));tracked=git('ls-files','-z').split('\0');sizes=[]
for name in tracked:
 if name:
  p=R/name
  if p.is_file():sizes.append((p.stat().st_size,name))
state['largest_tracked']=sorted(sizes,reverse=True)[:20];state['tracked_files']=len(sizes);state['disk_free']=__import__('shutil').disk_usage(R).free
metadata={};manifests=[];sources=[];git_bytes=0
for base,ds,fs in os.walk(R,followlinks=False):
 ds[:]=[d for d in ds if Path(base)/d!=O]
 for name in fs:
  p=Path(base)/name
  try:s=p.lstat()
  except OSError:continue
  rel=str(p.relative_to(R));metadata[rel]=[s.st_size,s.st_mtime_ns,s.st_mode]
  if rel.startswith('.git/'):git_bytes+=s.st_size
  if not any(a in p.parts for a in ['.git','.venv','.venv-crf','node_modules','site-packages']):
   if any(t in name.lower() for t in ['seal','manifest','ledger']) and p.suffix in ['.json','.sha256','.log','.txt']:manifests.append(rel)
   if p.suffix in ['.py','.md'] and s.st_size<5000000:sources.append(rel)
state['git_bytes']=git_bytes
for name,obj in [('initial_state.json',state),('original_file_metadata.json',metadata),('manifest_paths.json',manifests),('source_paths.json',sources)]:
 with (O/name).open('x') as f:json.dump(obj,f,indent=2)
print('Inventory',len(metadata),'files;',len(manifests),'manifests/ledgers')
