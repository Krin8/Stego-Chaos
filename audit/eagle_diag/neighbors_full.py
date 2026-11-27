"""Audit all existing train-kNN edges; train labels used only to describe purity."""
from common import *
from src2.preprocessing import crop_image

records=read('audit/naming/image_records.json');ids=[i for i,r in enumerate(records) if r['split']=='train']
metadata=read('src_eagle/runs/ct_seed0_training/neighbors.json')
neighbors=array('src_eagle/runs/ct_seed0_training/train_neighbors.npy')
assert metadata['ordered_sample_ids']==[records[i]['sample_id'] for i in ids]
assert neighbors.shape==(len(ids),30)
assert neighbors.min()>=0 and neighbors.max()<len(ids)
assert not np.any(neighbors==np.arange(len(ids))[:,None])
assert all(len(set(row.tolist()))==30 for row in neighbors)
target=array('audit/improve/scoring_masks_native.npy')
labels=[]
for i in ids:
    cropped=crop_image((target[i]==1).astype(np.float32),records[i]['box'])
    small=F.interpolate(torch.from_numpy(cropped)[None,None],(448,448),mode='nearest')
    labels.append((F.avg_pool2d(small,16)[0,0].numpy()>.5).reshape(784))
labels=np.stack(labels);fractions=labels.mean(1)
patients=np.array([records[i]['patient'] for i in ids]);rows=np.arange(len(ids))
result={}
for k in (7,30):
    edges=neighbors[:,:k];same=patients[edges]==patients[:,None]
    # The cache is ordered by patient then physical slice order (recorded IDs).
    rank_difference=np.abs(edges-rows[:,None])[same]
    anchor=fractions[:,None];partner=fractions[edges]
    ll=(anchor*partner).mean();mixed=(anchor*(1-partner)+(1-anchor)*partner).mean()
    result[str(k)]=dict(edges=int(edges.size),same_patient_fraction=float(same.mean()),
        same_patient_order_difference_quantiles={str(q):float(np.quantile(rank_difference,q)) for q in (0,.25,.5,.75,.95,1)},
        same_patient_within3_fraction_of_all_edges=float((same&(np.abs(edges-rows[:,None])<=3)).mean()),
        all_patch_pairs_same_label=float(1-mixed),all_patch_pairs_liver_liver=float(ll),all_patch_pairs_mixed=float(mixed),
        liver_anchor_target_liver_share=float((anchor*partner).sum()/(anchor.sum()*k)),
        caveat='All grid-patch combinations across the image edges, BEFORE any affinity threshold. Background padding remains in the grid. Not a patch-kNN cache.')
dump('neighbors_full.json',dict(producer='neighbors_full.py',labels='All train16 labels for diagnostic scoring only; no validation entries indexed.',
    train_slices=len(ids),ordering='Exact ordered_sample_ids; difference is within-patient row rank, not millimetres.',
    self_exclusion_and_unique_indices=True,patch_liver_fraction=float(fractions.mean()),results=result))
print(json.dumps(result,indent=2),flush=True)
