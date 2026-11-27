"""Score a frozen snapshot on train200 only; cannot open validation labels."""
from readout import *
from src_eagle.utils import load_config
from src_eagle.modules import EagleHead
import argparse,time

p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--batch',type=int,required=True);a=p.parse_args()
assert a.batch in [250,500,750,1000,1500,2000]
run=OUT/a.run;prefix=f'{a.run}/batch{a.batch:04d}'
if (OUT/(prefix+'_readout.json')).exists():raise FileExistsError(prefix)
plan,records,target,score_fn=context();cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'))
checkpoint=track(run/f'batch{a.batch:04d}.pt')
state=torch.load(checkpoint,map_location='cpu',weights_only=True)
assert state['batch']==a.batch
model=EagleHead(cfg).eval().requires_grad_(False);model.load_state_dict(state['state_dict'],strict=True)
keys=array('audit/eagle_diag/sample_keys.npy');lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
needed=sorted(set(plan['anchors']+plan['randoms']))
assert all(records[i]['split']=='train' for i in needed)
codes=np.zeros((len(lookup),784,512),dtype=np.float32)
begin=time.monotonic()
with torch.no_grad():
    for st in range(0,len(needed),4):
        ids=needed[st:st+4]
        k=torch.from_numpy(np.stack([keys[lookup[i]] for i in ids])).reshape(-1,28,28,2304).permute(0,3,1,2)
        z=model.embed(k).permute(0,2,3,1).reshape(-1,784,512).numpy()
        for i,row in zip(ids,z):codes[lookup[i]]=row
r=fit_readout(np.stack([codes[lookup[i]] for i in plan['anchors']]),0,score_fn,prefix)
r['code_metrics']=code_metrics(codes,plan,records,target,cfg)
r.update(producer='snapshot_readout.py',checkpoint_sha256=sha(checkpoint),batch=a.batch,run=a.run,
         elapsed_seconds=time.monotonic()-begin,validation_labels_opened=0,
         label_use='Training labels only: same-sample oracle mapping/scoring and pair AUC, never gradient training.')
dump(prefix+'_readout.json',r)
print(json.dumps(dict(run=a.run,batch=a.batch,iou_percent=100*r['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean'],**r['code_metrics'],active_clusters=r['active_clusters_ge_1pct'])),flush=True)
