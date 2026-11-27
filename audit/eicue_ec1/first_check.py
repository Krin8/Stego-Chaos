from common import *
ns=reuse('audit/eicue_ec1/pilot_generate.py',['norm','partition','graph_cues']);norm=ns['norm'];partition=ns['partition'];graph_cues=ns['graph_cues']
plan=read('audit/eagle_diag/feature_plan.json');ids=plan['anchors'];records=read('audit/naming/image_records.json');assert len(ids)==200 and all(records[i]['split']=='train' for i in ids)
lookup={i:j for j,i in enumerate(plan['extraction_ids'])};tokens=np.load(resident(ROOT/'audit/improve/B2_448_features.npy'),mmap_mode='r');images=np.load(resident(ROOT/'audit/eagle_diag/sample_images.npy'),mmap_mode='r');cfg=read('src_eagle/configs/ct_seed0_full.json');p=cfg['preprocessing'];sigma=read('audit/eagle_gate0/calibration.json')['sigma_rgb']
pilot=read('audit/eicue_repair_ct/stage_a_seal.json')
for n,h in pilot['outputs'].items():assert sha(ROOT/'audit/eicue_repair_ct'/n)==h,n
oldc=np.load(track('audit/eicue_repair_ct/cues.npz'))['dense'];oldg=np.load(track('audit/eicue_repair_ct/groups.npz'))['dense'];y,x=np.indices((28,28));local=(x.ravel()[:,None]-x.ravel())**2+(y.ravel()[:,None]-y.ravel())**2<=1
cues=[];desc=[];rows=[]
for j,i in enumerate(ids):
 raw=tokens[i];im=images[lookup[i]];f=norm(raw);small=F.interpolate(torch.from_numpy(np.array(im))[None],(28,28),mode='bilinear',align_corners=False);rgb=small[0].numpy().transpose(1,2,0).reshape(784,3)*np.array(p['std'])+np.array(p['mean']);color=np.zeros((784,784),np.float64);a,b=np.where(local);color[a,b]=np.exp(-np.sum((rgb[a]-rgb[b])**2,axis=1)/(2*sigma**2));g=next(graph_cues(f,color)).reshape(28,28).astype(np.uint8)
 if not np.array_equal(g,oldc[j]):
  save('FIRST_CHECK_FAILED.json',dict(reason='Pilot partition not bit-identical',row=j,index=i,ari=adjusted_rand_score(g.ravel(),oldc[j].ravel())));raise RuntimeError('First check failed; no labels opened')
 cues.append(g);desc.extend(norm(f[g.ravel()==c].mean(0)) for c in range(8));rows.append(dict(index=i,tokens_sha256=hashlib.sha256(raw).hexdigest(),image_sha256=hashlib.sha256(im).hexdigest()))
 if (j+1)%25==0:print('Pilot dense reproduced',j+1,flush=True)
g=np.array(cues);mapping=partition(np.stack(desc)).reshape(200,8);groups=mapping[np.arange(200)[:,None,None],g].astype(np.uint8);assert np.array_equal(groups,oldg)
# Historical scores re-aggregated without new label reads.
patients=read('audit/eicue_repair_ct/patient_scores.json');slices=read('audit/eicue_repair_ct/slice_scores.json');scores=read('audit/eicue_repair_ct/scores.json')['arms'];check={}
for arm in ['dense','frozen_ref']:
 ps=patients[arm];best=np.mean([np.mean([r['best_region_iou'] for r in slices[arm] if str(r['patient'])==str(pid)]) for pid in ps]);subset=np.mean([v['subset_pooled']['tp']/max(1,v['subset_pooled']['tp']+v['subset_pooled']['fp']+v['subset_pooled']['fn']) for v in ps.values()]);assert abs(best-scores[arm]['best_region_iou'])*100<1e-6 and abs(subset-scores[arm]['subset_iou'])*100<1e-6;check[arm]=dict(best_region_iou=best,shared_group_iou=subset)
ref=np.load(track('audit/eagle_fix/baseline_seed0_grids.npy'));assert np.array_equal(ref,np.load(ROOT/'audit/eicue_repair_ct/cues.npz')['frozen_ref'])
base=read('audit/eagle_fix/baseline_seed0.json');cp=track('audit/eagle_diag/train200_final_tokens_centers.npy');assert sha(cp)==base['centers_sha256'],'Local alternate dictionary differs'
save('first_check.json',dict(passed=True,metrics=check,pilot_partition_bit_identical=True,pilot_groups_bit_identical=True,reference_grids_bit_identical=True,dictionary=str(cp),dictionary_sha256=sha(cp),label_opens=0,score_reproduction='Saved sealed counts re-aggregated; independent train-label recomputation deferred until final cue seal'))
np.savez_compressed(OUT/'reproduction.npz',dense=g,dense_groups=groups,frozen_ref=ref);save('input_rows.json',rows);print('FIRST CHECK PASS',check,flush=True)
