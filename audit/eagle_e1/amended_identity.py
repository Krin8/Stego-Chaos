"""E1 mandatory real-image batch-0 gate. No labels, network or optimizer."""
from pathlib import Path
import hashlib, json, os, sys
p=Path(__file__).resolve().parent
root=p.parents[1]
sys.path.insert(0,str(root))
reads=set()
def guard(event,args):
    if event=='socket.connect': raise PermissionError('offline')
    if event=='open' and not isinstance(args[0],int):
        path=Path(os.fsdecode(args[0])).resolve()
        if any(k in str(path).lower() for k in ['/labels/','/ground/','scoring_masks','patch_labels']): raise PermissionError(path)
        if path.is_relative_to(root): reads.add(path)
sys.addaudithook(guard)
import numpy as np
import torch
from residual_head import ResidualHead
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(q):return json.loads(q.read_text())
def dump(q,data):q.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
assert sha(p/'PROTOCOL.md')==(p/'PROTOCOL.sha256').read_text().split()[0]
cfg=read(root/'src_eagle/configs/ct_seed0_full.json')
plan=read(root/'audit/eagle_diag/feature_plan.json')
records=read(root/'audit/naming/image_records.json')
keysfile=root/'audit/eagle_diag/sample_keys.npy'
tokenfile=root/'audit/improve/B2_448_features.npy'
key_hash=sha(keysfile);token_hash=sha(tokenfile)
assert key_hash==read(root/'audit/eagle_diag/feature_tests_complete.json')['keys_sha256']
assert token_hash==read(root/'audit/eagle_r2b/train_seal.json')['inputs'][str(tokenfile)]
keys=np.load(keysfile,mmap_mode='r');tokens=np.load(tokenfile,mmap_mode='r')
ids=list(dict.fromkeys(plan['anchors']))[:8];assert len(ids)==8 and all(records[i]['split']=='train' for i in ids)
torch.set_num_threads(2)
rows=[]
with torch.inference_mode():
    for seed in (0,1):
        torch.manual_seed(seed);head=ResidualHead().eval()
        parameters={n:t.numel() for n,t in head.named_parameters() if t.requires_grad}
        for i in ids:
            x=torch.from_numpy(keys[plan['extraction_ids'].index(i)].copy()).reshape(28,28,2304).permute(2,0,1)[None]
            z=torch.from_numpy(tokens[i].copy()).float().reshape(28,28,768).permute(2,0,1)[None]
            cached=z
            z=torch.nn.functional.normalize(cached,dim=1)
            bitdiff=lambda a,b:int((a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum())
            residual=head.residual(x)
            out=head(z,x)
            direct=head(cached,x)
            rows.append(dict(seed=seed,index=i,sample=records[i]['sample_id'],patient=records[i]['patient'],
                shape=list(out.shape),residual_max=float(residual.abs().max()),
                addition_bitdiff=bitdiff(z+residual,z),outer_norm_replay_bitdiff=bitdiff(out,torch.nn.functional.normalize(z,dim=1)),
                changed=bitdiff(out,z),elements=z.numel(),max_error=float((out-z).abs().max()),
                stored_direct_changed=bitdiff(direct,cached),stored_direct_max_error=float((direct-cached).abs().max())))
passed=all(r['changed']==0 and r['max_error']==0 for r in rows)
dump(p/'amended_identity.json',dict(tensor_gate=passed,rows=rows,parameters=parameters,total=sum(parameters.values()),
     readout_gate='pending' if passed else 'not reached',label_opens=0,optimizer_steps=0))
inputs={str(q.relative_to(root)):sha(q) for q in sorted(reads) if q.is_file() and not q.is_relative_to(p) and q not in (keysfile,tokenfile)}
inputs.update({str(keysfile.relative_to(root)):key_hash,str(tokenfile.relative_to(root)):token_hash})
dump(p/'amended_input_hashes.json',inputs)
print('tensor gate',passed,'parameters',parameters,'total',sum(parameters.values()),'max_error',max(r['max_error'] for r in rows))
