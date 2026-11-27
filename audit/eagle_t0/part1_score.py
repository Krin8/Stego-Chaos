"""Gate0 scoring copied for 32 online cue classes; train masks only."""
from readout import *
plan,records,target,_=context();ids=plan['anchors'];seal=read(OUT/'part1_seal.json')
for path,h in seal['outputs'].items():assert sha(OUT/path)==h
def score(g,nclasses):
    details=[]
    for j,i in enumerate(ids):
        y=target[i].astype(bool);raw=inverse_grid(g[j],records[i],mode='nearest',outside=32).astype(int)
        choices=[]
        for c in range(nclasses):
            p=raw==c;tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum())
            choices.append((tp/max(1,tp+fp+fn),tp/max(1,tp+fn),tp/max(1,tp+fp)))
        c=max(range(nclasses),key=lambda c:choices[c][0]);p=raw==c
        pb=p&~ndi.binary_erosion(p);yb=y&~ndi.binary_erosion(y);tol=2*records[i]['box'][2]/28
        if pb.any() and yb.any():
            bp=float((ndi.distance_transform_edt(~yb)[pb]<=tol).mean());br=float((ndi.distance_transform_edt(~pb)[yb]<=tol).mean());bf=2*bp*br/max(bp+br,1e-12)
        else:bf=0.
        details.append(dict(index=i,patient=records[i]['patient'],iou=choices[c][0],recall=choices[c][1],precision=choices[c][2],boundary_f1=bf,cluster=c))
    patients={}
    for patient in sorted({d['patient'] for d in details}):
        ds=[d for d in details if d['patient']==patient];patients[patient]={m:float(np.mean([d[m] for d in ds])) for m in ['iou','recall','precision','boundary_f1']}
    return dict(patients=patients,slices=details,summary={m:float(np.mean([d[m] for d in patients.values()])) for m in ['iou','recall','precision','boundary_f1']})
rows=[]
for seed in [0,1]:
    with np.load(track(OUT/f'part1_seed{seed}/cues.npz'),allow_pickle=False) as a:
        for name in a.files:
            r=score(a[name],32);dump(f'part1_seed{seed}/{name}_scores.json',r)
            rows.append(dict(seed=seed,cue=name,**r['summary']))
ref=array('audit/eagle_fix/baseline_seed0_grids.npy');r=score(ref,8)
dump('part1_reference_scores.json',r);rows.append(dict(seed=0,cue='frozen_K8_reference',**r['summary']))
dump('part1_results.json',dict(rows=rows,validation_label_reads=0,producer='part1_score.py'))
print(json.dumps(rows),flush=True)
