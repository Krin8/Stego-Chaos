"""Steps 0-2: saved-array cross-scoring, frozen train mappings and oracle diagnostics."""
from common import *
from src2.metrics import counts, scores, aggregate
from src2.preprocessing import inverse_grid, resize224
from src2.clustering import distances

for p in ('src2/metrics.py','src2/preprocessing.py','src2/clustering.py','src_eagle/eval_segmentation.py',
          'src_eagle/fit_clusters.py','src_eagle/backbone.py','src_eagle/modules.py','src_eagle/loss.py',
          'src_eagle/train_segmentation.py','src_eagle/data.py','src_eagle/reference.py','src_eagle/utils.py'):
    track(p)
reference = reuse('audit/final_pipeline/segment_ct.py',['inverse_grid','resize224'])
reference_score = reuse('audit/scratch/forensics/common.py',['scores'])['scores']
records = read('audit/naming/image_records.json')
cfg = read('src_eagle/runs/ct_seed0_training/resolved_config.json')
fit = read('src_eagle/runs/ct_seed0_fit/fit.json')
manifest = read('src_eagle/runs/ct_seed0_evaluation/prediction_manifest.json')
old = read('src_eagle/runs/ct_seed0_evaluation/metrics.json')
named = read('audit/naming/inductive_s0_naming.json')
ref_saved = read('audit/naming/inductive_s0_scores.json')
ref_mapping = read('audit/final_pipeline/inductive_seed0.json')
y_native = array('audit/improve/scoring_masks_native.npy')
y224 = array('audit/improve/scoring_masks_224.npy')
ref_grid = array('audit/naming/inductive_s0_grids.npy')
eagle_grid = array('src_eagle/runs/ct_seed0_evaluation/raw_clusters.npy')
hard = array('src_eagle/runs/ct_seed0_evaluation/N2_hard.npy')
refined = array('src_eagle/runs/ct_seed0_evaluation/N2_refined.npy')
train_ids = [i for i,r in enumerate(records) if r['split']=='train']
val_ids = [i for i,r in enumerate(records) if r['split']=='val']
assert manifest['indices']==val_ids
assert fit['train_ids']==[records[i]['sample_id'] for i in train_ids]
for p in manifest['outputs']:
    assert track('src_eagle/runs/ct_seed0_evaluation/'+p) and INPUTS['src_eagle/runs/ct_seed0_evaluation/'+p]['sha256']==manifest['outputs'][p]
def conf(pr,y):
    return np.bincount(np.asarray(pr,dtype=np.int64).ravel()*2+np.asarray(y,dtype=np.int64).ravel(),minlength=18).reshape(9,2)
def row_from_conf(c,subset,i):
    s = reference_score(c,subset)
    tn=int(c[:,0].sum())-s['fp']
    return dict(index=i,patient=records[i]['patient'],sample_id=records[i]['sample_id'],**scores([s['tp'],s['fp'],s['fn'],tn]))

# Required scoring control is first, before train labels or any experimental comparison.
control={};eagle_ref={};differences=dict(reference_inverse_pixels=0,eagle_hard_pixels=0,mask224_pixels=0)
val_conf={'reference':{},'eagle':{}}
for scale in (512,224):
    rr=[];er=[];rc=[];ec=[]
    for j,i in enumerate(val_ids):
        r=records[i]
        raw=inverse_grid(ref_grid[i].reshape(28,28),r,mode='nearest',outside=8).astype(np.uint8)
        original=reference['inverse_grid'](ref_grid[i].reshape(28,28),r,mode='nearest',outside=8).astype(np.uint8)
        differences['reference_inverse_pixels']+=int(np.count_nonzero(raw!=original))
        eg=reference['inverse_grid'](eagle_grid[j],r,mode='nearest',outside=8).astype(np.uint8)
        pred=eg==fit['naming']['selected_cluster']
        differences['eagle_hard_pixels']+=int(np.count_nonzero(pred!=hard[j]))
        y=y_native[i]==1
        if scale==224:
            raw=resize224(raw).astype(np.uint8);eg=resize224(eg).astype(np.uint8);y=resize224(y)>0
            differences['mask224_pixels']+=int(np.count_nonzero(y!=(y224[i]==1)))
        c=conf(raw,y);ce=conf(eg,y);rc.append(c);ec.append(ce)
        pred=np.isin(raw,ref_mapping['liver_clusters'])
        rr.append(dict(index=i,patient=r['patient'],sample_id=r['sample_id'],**scores(counts(pred,y))))
        er.append(row_from_conf(ce,[fit['naming']['selected_cluster']],i))
    control[str(scale)]=aggregate(rr);eagle_ref[str(scale)]=aggregate(er)
    val_conf['reference'][str(scale)]=np.stack(rc);val_conf['eagle'][str(scale)]=np.stack(ec)
    expected=ref_saved['rules']['N2']['results']['hard'][str(scale)]['summary']['pooled']['iou']['mean']
    actual=control[str(scale)]['patient_summary']['pooled']['liver_iou']['mean']
    assert abs(expected-actual)<1e-12,(scale,expected,actual)
    actual_e=eagle_ref[str(scale)]['patient_summary']['pooled']['liver_iou']['mean']
    assert abs(actual_e-old['results']['hard'][str(scale)]['patient_summary']['pooled']['liver_iou']['mean'])<1e-12
assert not any(differences.values()),differences
dump('control_results.json',dict(passed=True,differences=differences,reference_through_eagle=control,eagle_through_reference=eagle_ref,
      producer='controls.py',labels='validation scoring only; stored reference train16 mapping'))
print('CONTROL PASSED', {s:control[s]['patient_summary']['pooled']['liver_iou'] for s in control},flush=True)

# Infer train clusters from the already fitted saved EAGLE codes/centres, no new fit.
codes=array('src_eagle/runs/ct_seed0_fit/train_codes.npy')
centers=array('src_eagle/runs/ct_seed0_fit/centers.npy')
assert centers.shape==(8,512) and codes.shape==(len(train_ids)*784,512)
train_grid=np.empty((len(train_ids),28,28),np.uint8)
train_conf={name:{s:[] for s in ('512','224')} for name in ('reference','eagle')}
for j,i in enumerate(train_ids):
    train_grid[j]=distances(codes[j*784:(j+1)*784],centers).argmin(1).reshape(28,28)
    for name,g in [('reference',ref_grid[i].reshape(28,28)),('eagle',train_grid[j])]:
        pr=inverse_grid(g,records[i],mode='nearest',outside=8).astype(np.uint8)
        train_conf[name]['512'].append(conf(pr,y_native[i]==1))
        train_conf[name]['224'].append(conf(resize224(pr),y224[i]==1))
    if j%300==0:print('train conf',j,len(train_ids),flush=True)
np.save(OUT/'eagle_train_grids.npy',train_grid,allow_pickle=False)
for name in train_conf:
    for scale in train_conf[name]:
        train_conf[name][scale]=np.stack(train_conf[name][scale])
np.savez_compressed(OUT/'confusions.npz',**{f'{n}_{split}_{s}':values for split,d in [('train',train_conf),('val',val_conf)] for n,dd in d.items() for s,values in dd.items()})

def mapping(c):
    majority=np.flatnonzero(c[:8,1]>c[:8,0]).tolist()
    allscores=[reference_score(c,[i for i in range(8) if bits>>i&1]) for bits in range(256)]
    best=max(allscores,key=lambda x:x['iou'])
    one=max((reference_score(c,[i]) for i in range(8)),key=lambda x:x['iou'])
    total=int(c.sum());liver=int(c[:,1].sum())
    return dict(majority=majority,optimal=best,best_single=one,outside_crop=c[8].tolist(),
        liver_fraction=liver/total,active_clusters_at_1_percent=sum(c[k].sum()/total>=.01 for k in range(8)),
        clusters=[dict(cluster=k,pixel_fraction=float(c[k].sum()/total),liver_pixels=int(c[k,1]),background_pixels=int(c[k,0]),
          precision=float(c[k,1]/max(1,c[k].sum())),recall=float(c[k,1]/max(1,liver))) for k in range(8)])
result={}
for name in ('reference','eagle'):
    train_map=mapping(train_conf[name]['512'].sum(0))
    chosen=fit['naming']['selected_cluster'] if name=='eagle' else named['N2']['selected_cluster']
    maps=dict(N2=[chosen],train_majority=train_map['majority'],train_optimal=train_map['optimal']['clusters'])
    result[name]=dict(train_mapping=train_map,settings=dict(k=8,n_classes=8 if name=='eagle' else None),scores={},rankings={})
    for split,ids,d in [('train',train_ids,train_conf),('val',val_ids,val_conf)]:
        result[name]['scores'][split]={};result[name]['rankings'][split]={}
        for scale in ('512','224'):
            cs=d[name][scale];rank=mapping(cs.sum(0))
            result[name]['rankings'][split][scale]=rank
            variants=dict(maps,oracle_subset=rank['optimal']['clusters'])
            result[name]['scores'][split][scale]={rule:aggregate([row_from_conf(c,subset,i) for c,i in zip(cs,ids)]) for rule,subset in variants.items()}
            # A per-patient oracle is an additional optimistic ceiling, never a mapping recommendation.
            pp=[]
            for patient in sorted({records[i]['patient'] for i in ids},key=int):
                pairs=[(c,i) for c,i in zip(cs,ids) if records[i]['patient']==patient]
                subset=mapping(sum((c for c,i in pairs),start=np.zeros((9,2),np.int64)))['optimal']['clusters']
                pp.extend(row_from_conf(c,subset,i) for c,i in pairs)
            result[name]['scores'][split][scale]['per_patient_oracle']=aggregate(pp)
dump('mapping_results.json',dict(producer='controls.py',label_use='Train16 labels define train mappings. Val4 labels score only; validation oracles are diagnostic upper bounds, not deployable results.',results=result))
dump('inventory.json',dict(config=cfg,train_patients=sorted({records[i]['patient'] for i in train_ids},key=int),
    val_patients=sorted({records[i]['patient'] for i in val_ids},key=int),train_slices=len(train_ids),val_slices=len(val_ids),
    split_disjoint=not ({records[i]['patient'] for i in train_ids}&{records[i]['patient'] for i in val_ids}),
    naming=fit['naming'],reference_naming={k:named[k] for k in ('N1','N2','N3')},refinement_scores={k:v for k,v in old['results']['refined'].items() if k in ('512','224')}))
for name in result:
    print(name,'train maps',result[name]['train_mapping']['majority'],result[name]['train_mapping']['optimal']['clusters'],flush=True)
    print(name,'val native',{k:v['patient_summary']['pooled']['liver_iou']['mean'] for k,v in result[name]['scores']['val']['512'].items()},flush=True)
