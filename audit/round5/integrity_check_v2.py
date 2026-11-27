from common import *
import subprocess
before=read(OUT/'original_file_metadata.json');changed=[];missing=[]
for rel,old in before.items():
 p=ROOT/rel
 try:s=p.lstat();v=[s.st_size,s.st_mtime_ns,s.st_mode]
 except FileNotFoundError:missing.append(rel);continue
 if v!=old:changed.append(dict(path=rel,before=old,after=v))
env=dict(os.environ,GIT_OPTIONAL_LOCKS='0');rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,env=env,text=True).strip();status=subprocess.check_output(['git','status','--short'],cwd=ROOT,env=env,text=True)
dump(OUT/('integrity_'+sys.argv[1]+'.json'),dict(timestamp=now(),checked_original_files=len(before),changed=changed,missing=missing,revision=rev,status=status,revision_unchanged=rev==read(OUT/'initial_state.json')['revision'],method='Compare original lstat size,mtime_ns,mode for every snapshotted existing file (including .git); not a blanket content hash. Content SHA checks of reused/manifests separately recorded. No Git mutation command run.'))
print('INTEGRITY',len(before),'changed',len(changed),'missing',len(missing));print(changed[:20])
