from pathlib import Path
import hashlib,json,shutil,time
out=Path(__file__).resolve().parent
root=out.parents[1];A=root/'audit/round24/stagea_rerun_v3';B=root/'audit/round24/stageb_v3'
scratch=Path.home()/'stego_scratch/round25'
def gate():
 assert shutil.disk_usage(scratch).free>=15*2**30
 assert time.time()- (out/'DECLARED.md').stat().st_mtime<86400
def local(p):
 p=Path(p)
 if p.stat().st_flags & 0x40000000:raise RuntimeError('online only: '+str(p))
 return p
def read(p):return json.loads(local(p).read_bytes())
def h(p):
 with local(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,d):
 gate();got=h(p)
 if got!=d:raise RuntimeError(f'{p} expected {d} got {got}')
def side(p):check(p,local(p.with_suffix('.json.sha256')).read_text().split()[0]);return read(p)
def save(name,obj):(out/name).write_text(json.dumps(obj,indent=2)+'\n')
def main():
 check(out/'DECLARED.md',(out/'DECLARED.sha256').read_text().split()[0])
 for p,d in side(A/'STAGEA_V3_SEAL.json')['sha256'].items():check(p,d)
 rep=side(B/'REPORT_MANIFEST.json')
 for p,d in rep['sha256'].items():check(B/p,d)
 held=side(B/'HELDOUT_GLOBAL_SEAL.json')
 for i,d in enumerate(held['selection_hashes']):check(B/'selections'/f'fold_{i}.json',d)
 for n in ['ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json','NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.json','N_DENSE_CHOICES_AMEND4_PARTIAL_MANIFEST.json']:
  total=0
  for u in read(A/n)['units']:
   ix=u.get('index_path') or u['path'];check(ix,u.get('index_sha256') or u['sha256'])
   for r in read(ix).get('maps',[]):
    if 'map_path' in r:
     check(r['map_path'],r['map_sha256']);check(r['receipt_path'],r['receipt_sha256'])
    else:
     q=Path.home()/'stego_scratch/round24/stagea_rerun_v3/candidate_ndense_soft_scores_amend4'/f"fold_{u['fold']}"/u['arm']/r['case']/f"batch{r['snapshot']:04d}_K{r['K']}.npy"
     check(q,r['sha256']);assert read(q.with_suffix('.json'))==r
    total+=1
  print(n,total,flush=True)
 for c,d in held['cases'].items():
  q=B/'all_slice_cases'/f'{c}.json';check(q,d)
  for r in read(q)['outputs']:check(r['path'],r['sha256'])
  check(B/'scored_cases'/f'{c}.json',rep['scored_case_hashes'][c])
 for n,r in read(B/'TEACHER_EXPORT.json').items():check(B/'teachers'/n,r['sha256'])
 save('VERIFIED.json',{str(p):h(p) for p in [A/'STAGEA_V3_SEAL.json',B/'REPORT_MANIFEST.json',B/'HELDOUT_GLOBAL_SEAL.json']})
if __name__=='__main__':main()
