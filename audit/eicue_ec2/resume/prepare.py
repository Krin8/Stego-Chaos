from runtime import *
# No labels, cues, pipeline masks or prototypes copied into training inputs.
old={}
for line in (A/'eagle_e2/access.jsonl').read_text().splitlines():
 v=json.loads(line)
 if v.get('event')=='input':old[str(Path(v['path']).resolve())]=v['sha256']
(O/'images').mkdir(exist_ok=False);stats=[]
for i in ALL:
 q=Path(REC[i]['image']).resolve();download=O/'downloads'/q.name;source=download if download.exists() else q
 h=sha(track(source));assert h==old[str(q)],('old image hash',q)
 target=O/'images'/q.name;shutil.copyfile(source,target);assert sha(target)==h
 stats.append(dict(index=i,patient=REC[i]['patient'],source=str(q),local=str(target),sha256=h))
seal=read(A/'eagle_e2/preflight/prepare_seal.json')
for n in ['neighbors.npy','neighbors.json']:
 q=track(A/'eagle_e2/preflight'/n);assert sha(q)==seal['files'][n];shutil.copyfile(q,O/n)
assert read(O/'neighbors.json')['ordered_sample_ids']==[REC[i]['sample_id'] for i in FIT]
q=track(A/'round7/text_embeddings.npy');assert sha(q)=='99a139219c56eb8d162404c74bfb5cf5d56323c942badf58040585809141b7f2';shutil.copyfile(q,O/'text_embeddings.npy')
put('local_input_manifest.json',dict(images=stats,neighbors_sha256=sha(O/'neighbors.npy'),text_sha256=sha(O/'text_embeddings.npy'),labels_opened=0))
print('LOCAL IMAGES VERIFIED',len(stats),flush=True)
