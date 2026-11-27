"""Compare the two bounded color ablations on train200 only, with fixed K8 settings."""
from common import *
import time
from sklearn.cluster import KMeans
from src_eagle.modules import EagleHead
from src_eagle.train_segmentation import monitor
from src2.preprocessing import inverse_grid
from src2.metrics import scores,aggregate

assert read(OUT/'h2_completed.json')['labels_opened']==0
plan=read(OUT/'feature_plan.json');ids=plan['anchors'];lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
records=read('audit/naming/image_records.json');keys=array(OUT/'sample_keys.npy')
assert all(records[i]['split']=='train' for i in ids)
ns=reuse(OUT/'train_representations.py',['score_grids','fit'])
ns.update(time=time,OUT=OUT,ids=ids,records=records,inverse_grid=inverse_grid,scores=scores,aggregate=aggregate,
    KMeans=KMeans,sha=sha,dump=dump,refscore=reuse('audit/scratch/forensics/common.py',['scores'])['scores'])
results={}
for arm in ('color1','color0'):
    state=torch.load(track(OUT/arm/'final.pt'),map_location='cpu',weights_only=True)
    assert state['batch']==300 and state['labels_read'] is False
    model=EagleHead(state['config']).eval().requires_grad_(False);model.load_state_dict(state['state_dict'],strict=True)
    allcodes=[]
    with torch.no_grad():
        for st in range(0,200,8):
            chosen=ids[st:st+8];k=torch.from_numpy(np.stack([keys[lookup[i]] for i in chosen])).reshape(-1,28,28,2304).permute(0,3,1,2)
            allcodes.append(model.embed(k).permute(0,2,3,1).reshape(-1,784,512).numpy())
    # Predictions and centres fit without labels; score only once the fit is fixed.
    # The reused function reads target only after KMeans.fit finishes.
    ns['target']=array('audit/improve/scoring_masks_native.npy')
    results[arm]=ns['fit'](arm,np.concatenate(allcodes))
    results[arm]['monitor']=read(OUT/arm/'complete.json')['monitor']
    del model
original=[json.loads(line) for line in track('src_eagle/runs/ct_seed0_training/train.jsonl').read_text().splitlines()][:300]
control=[json.loads(line) for line in track(OUT/'color1/train.jsonl').read_text().splitlines()]
assert len(control)==len(original)==300
keys_to_check=['loss','correspondence','positive','negative','eigen','object_nce','cluster_probe','mix']
error={k:max(abs(a[k]-b[k]) for a,b in zip(original,control)) for k in keys_to_check}
delta=100*(results['color0']['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']-results['color1']['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean'])
dump('h2_readout.json',dict(producer='h2_readout.py',results=results,control_vs_original_first300_max_error=error,
    train_patient_mean_iou_delta_points=delta,labels='Train16 sample labels for diagnostic mapping/scoring only. No validation readout or selection.',
    limitation='300 batches per arm from scratch; cannot establish the outcome at 5000 batches. K8 mapping on the same train sample is an optimistic diagnostic, not deployable naming.'))
print('color0 minus color1 train200 mean IoU points',delta,'control reproduction',error,flush=True)
