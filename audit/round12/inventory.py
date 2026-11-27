from pathlib import Path
import os,stat,json,hashlib,sys,time
p=Path(__file__).resolve().parent;a=p.parent;root=a.parent;alias=Path('/Users/navneetbavineni/STEGO/audit')
def sha(q):
 with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(p/'DECLARED.md')==(p/'DECLARED.sha256').read_text().split()[0]
trees=['eagle_diag','eagle_gate0','eagle_gate1h','eagle_h0','eagle_r4','eagle_e1']
allow='--allow-project-hydration' in sys.argv
tag='authorized' if allow else 'offline'
def scan(q):
 paths={}
 def rec(d):
  for f in d.iterdir():
   s=f.lstat();k=str(f.relative_to(q));paths[k]=s
   if stat.S_ISDIR(s.st_mode):rec(f)
 rec(q);return paths
summary={}
with (p/f'tree_hashes_{tag}.jsonl').open('w') as out:
 for tree in trees:
  d=a/tree;e=alias/tree;b=scan(d);c=scan(e);n=dict(regular=0,hashed=0,placeholders=0,errors=0,differences=0,directories=0,links=0,same_tree=os.path.samefile(d,e))
  for k in sorted(b.keys()|c.keys()):
   q=d/k;r=e/k;x=b.get(k);y=c.get(k);v=dict(tree=tree,path=k)
   if x is None or y is None or stat.S_IFMT(x.st_mode)!=stat.S_IFMT(y.st_mode):v['difference']='missing or type';n['differences']+=1
   elif stat.S_ISREG(x.st_mode):
    n['regular']+=1;same=(x.st_dev,x.st_ino)==(y.st_dev,y.st_ino);v.update(bytes=x.st_size,same_inode=same)
    offline=bool((x.st_flags|y.st_flags)&0x40000000);n['placeholders']+=offline
    if offline and not allow:v['digest_status']='online-only'
    else:
     try:
      h=sha(q);j=h if same else sha(r);v.update(drive_sha256=h,local_sha256=j);n['hashed']+=1
      if h!=j or x.st_size!=y.st_size:v['difference']='content';n['differences']+=1
     except OSError as ex:v['read_error']=str(ex);n['errors']+=1
   elif stat.S_ISDIR(x.st_mode):n['directories']+=1
   elif stat.S_ISLNK(x.st_mode):
    n['links']+=1;v['target']=os.readlink(q)
    if os.readlink(r)!=v['target']:v['difference']='symlink target';n['differences']+=1
   out.write(json.dumps(v)+'\n')
  summary[tree]=n
  (p/f'tree_summary_{tag}.json').write_text(json.dumps(summary,indent=2))
