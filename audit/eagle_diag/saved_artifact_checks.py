"""Check source/checkpoint identity and live CPU codes against the sealed inference arrays."""
from common import *
from src2.clustering import distances
plan=read(OUT/'feature_plan.json');cfg=read('src_eagle/runs/ct_seed0_training/resolved_config.json')
records=read('audit/naming/image_records.json');train=[i for i,r in enumerate(records) if r['split']=='train'];pos={i:j for j,i in enumerate(train)}
checkpoint=track('src_eagle/runs/ct_seed0_training/final.pt');state=torch.load(checkpoint,map_location='cpu',weights_only=True)
complete=read('src_eagle/runs/ct_seed0_training/complete.json');fit=read('src_eagle/runs/ct_seed0_fit/fit.json')
assert sha(checkpoint)==complete['checkpoint_sha256']==fit['checkpoint_sha256']
assert state['config']==cfg==fit['config']
source_checks={name:sha(track('src_eagle/'+name))==h for name,h in state['source_hashes'].items()}
assert all(source_checks.values())
codes=array(OUT/'sample_codes.npy');saved=array('src_eagle/runs/ct_seed0_fit/train_codes.npy');centers=array('src_eagle/runs/ct_seed0_fit/centers.npy')
raw=array('src_eagle/runs/ct_seed0_evaluation/raw_clusters.npy');val=[i for i,r in enumerate(records) if r['split']=='val'];vpos={i:j for j,i in enumerate(val)}
lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
errors=[];agree=[]
for i in plan['anchors']:
    a=codes[lookup[i]];b=saved[pos[i]*784:(pos[i]+1)*784]
    errors.append(float(np.max(np.abs(a-b))))
    agree.append(float(np.mean(distances(a,centers).argmin(1)==distances(b,centers).argmin(1))))
vchecks={str(i):int(np.count_nonzero(distances(codes[lookup[i]],centers).argmin(1).reshape(28,28)!=raw[vpos[i]])) for i in plan['fixed']}
dump('saved_artifact_verification.json',dict(producer='saved_artifact_checks.py',checkpoint_sha256=sha(checkpoint),
    checkpoint_batch=state['batch'],config_exact_match=True,all_source_files_unchanged=all(source_checks.values()),source_checks=source_checks,
    train200_cpu_vs_saved_mps_max_code_difference=max(errors),train200_cluster_agreement=float(np.mean(agree)),
    eight_val_cpu_vs_saved_cluster_differing_tokens=vchecks,labels_used=False))
print('artifact checks',max(errors),float(np.mean(agree)),vchecks,flush=True)
