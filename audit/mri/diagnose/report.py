from helpers import *
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=guard();diags=read(OUT/'diagnostics.json');primary=read(BASE/'scores.json');body=read(OUT/'body_stats_slices.json');probes=read(OUT/'probe_scores.json');norm=read(OUT/'normalization/scores.json')
def pct(v):return f'{100*v:.2f}'
def fmt(s):return f"{100*s['mean']:.2f} ± {100*s['std']:.2f} [{100*s['min']:.2f}, {100*s['max']:.2f}]"
def lookup(seq,scope,k,seed,organ,method='soft_f1',rows=primary):return next(r for r in rows if (r['sequence'],r['scope'],r['k'],r['seed'],r['organ'],r['method'],r['scale'])==(seq,scope,k,seed,organ,method,'native'))
lines=['# MRI diagnosis','', '**Exploratory: the 20 labeled MRI patients per sequence have already been scored.** The primary protocol and sealed results are unchanged. All choices were declared in DECLARED.md; no tuning based on these diagnostics. Mapping diagnostics use scoring-set labels and are optimistic. The probe is supervised diagnosis, not a label-free method or a proven upper bound.','', '## Main naming versus clustering table','', 'Percentages are mean across patient-pooled native scores; all individual fit rows retained. Source diagnostics.py → diagnostics.json; primary stage_b.py → ../scores.json.','', '| Sequence | Fit | K | Seed | Organ | N3 F1 IoU / Dice | Majority F1 IoU / Dice | Optimal subset F1 IoU / Dice | Best single precision / recall | Crop target coverage |','|---|---|---|---|---|---|---|---|---|---|']
for r in diags:
 n=lookup(r['sequence'],r['scope'],r['k'],r['seed'],r['organ']) if r['k']!=5 and r['organ']!='kidney' else None
 score=lambda v:f"{pct(v['iou']['mean'])} / {pct(v['dice']['mean'])}"
 lines.append(f"| {r['sequence']} | {r['scope']} | {r['k']} | {r['seed']} | {r['organ']} | {score(n['summary']) if n else 'N/A'} | {score(r['majority']['f1']['summary'])} | {score(r['optimal']['f1']['summary'])} | {pct(r['best_single']['precision'])} / {pct(r['best_single']['recall'])} | {pct(r['crop_target_coverage'])} |")
lines+=['','## Naming rankings and reasons','', 'N2 ranks only eligible clusters and preserves original exclusions; fewer than three is not padded. Right/left kidney share kidney naming. “Equals” is membership in a potentially multi-cluster subset; exact-single equality is separately in diagnostics.json. K5 naming is N/A because the sealed protocol did not name K5.','', '| Sequence | Fit | K | Seed | Organ | N1 top3 | N2 top3 | N3 reason | Majority subset | Optimal subset | N1/N2 in majority | N1/N2 in optimal |','|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in diags:lines.append(f"| {r['sequence']} | {r['scope']} | {r['k']} | {r['seed']} | {r['organ']} | {r['N1_top3']} | {r['N2_top3']} | {r['N3_reason']} | {r['majority']['clusters']} | {r['optimal']['clusters']} | {r.get('N1_in_majority')}/{r.get('N2_in_majority')} | {r.get('N1_in_optimal')}/{r.get('N2_in_optimal')} |")
lines+=['','Complete raw mapping precision/recall, chosen clusters, cluster rankings, N1 z-scores, N2 centroid/area ranks and best-single/max-recall-single statistics: diagnostics.json. Every optimal subset is exhaustive over 2^K, selected by hard IoU, not F1. Different right/left oracle subsets are diagnostic and do not change the sealed shared-kidney naming rule.','', '## Per-patient liver','', 'Every fit is listed; N3 unavailable for K5. Body statistics are equal-slice averages of per-slice statistics, not pooled-body percentiles. Sources diagnostics.py → body_stats_slices.json and report.py → patient_liver.json.','', '| Sequence | Fit | K | Seed | Patient | Slices | Native size | N3 IoU % | Oracle F1 IoU % | N3 abstain | Raw body mean | Raw body SD | Percentile low/high means | Normalized body mean |','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
patientrows=[]
for r in diags:
 if r['organ']!='liver':continue
 n=lookup(r['sequence'],r['scope'],r['k'],r['seed'],'liver') if r['k']!=5 else None;nm={v['patient']:v for v in n['patients']} if n else {}
 for v in r['optimal']['f1']['patients']:
  bb=[b for b in body if b['sequence']==r['sequence'] and b['patient']==v['patient']];means={key:float(np.mean([b[key] for b in bb])) for key in ('raw_body_mean','raw_body_std','normalized_body_mean','normalized_body_std','low','high','body_fraction')};row=dict(sequence=r['sequence'],scope=r['scope'],k=r['k'],seed=r['seed'],patient=v['patient'],slice_count=len(bb),native_sizes=sorted({tuple(b['shape']) for b in bb}),n3_iou=nm[v['patient']]['iou'] if n else None,oracle_iou=v['iou'],abstained=r['N3'] is None if n else None,**means);patientrows.append(row)
  lines.append(f"| {r['sequence']} | {r['scope']} | {r['k']} | {r['seed']} | {v['patient']} | {len(bb)} | {row['native_sizes']} | {pct(row['n3_iou']) if n else 'N/A'} | {pct(v['iou'])} | {row['abstained']} | {means['raw_body_mean']:.2f} | {means['raw_body_std']:.2f} | {means['low']:.2f}/{means['high']:.2f} | {means['normalized_body_mean']:.4f} |")
dump(OUT/'patient_liver.json',patientrows)
associations=[];groups=[]
lines+=['','### Descriptive patient associations (fixed K8 seed0 transductive)','', 'Spearman associations are descriptive, n=20 per sequence, not causal evidence; no score-driven split or threshold was selected.','', '| Sequence | Statistic | Spearman vs N3 IoU | Spearman vs oracle F1 IoU |','|---|---|---|---|']
for seq in ('T1DUAL','T2SPIR'):
 rr=[r for r in patientrows if r['sequence']==seq and r['scope']=='transductive' and r['k']==8 and r['seed']==0]
 for key in ('slice_count','raw_body_mean','raw_body_std','low','high','normalized_body_mean','body_fraction'):
  a={m:float(spearmanr([v[key] for v in rr],[v[m] for v in rr]).statistic) for m in ('n3_iou','oracle_iou')};associations.append(dict(sequence=seq,statistic=key,**a));lines.append(f"| {seq} | {key} | {a['n3_iou']:.3f} | {a['oracle_iou']:.3f} |")
 for size in sorted({str(v['native_sizes']) for v in rr}):
  g=[v for v in rr if str(v['native_sizes'])==size];groups.append(dict(sequence=seq,size=size,patients=[v['patient'] for v in g],n3_mean=float(np.mean([v['n3_iou'] for v in g])),oracle_mean=float(np.mean([v['oracle_iou'] for v in g]))))
dump(OUT/'associations.json',dict(spearman=associations,size_groups=groups))
lines+=['','| Sequence | Native size | Patients | N3 mean IoU % | Oracle mean IoU % |','|---|---|---|---|---|']
for g in groups:lines.append(f"| {g['sequence']} | {g['size']} | {g['patients']} | {pct(g['n3_mean'])} | {pct(g['oracle_mean'])} |")
lines+=['','### Crop coverage diagnostic','', 'Source crop_coverage.py → crop_coverage.json; labels used only to count organ pixels within the existing square crop. This measures feature availability before inverse-crop/refinement. Morphological closing can extend boundaries by a few pixels but cannot recover a missing organ from image features outside the crop.','', '| Sequence | Patient | Organ | Pixels inside crop | Organ pixels | Coverage % |','|---|---|---|---|---|---|']
for r in read(OUT/'crop_coverage.json'):lines.append(f"| {r['sequence']} | {r['patient']} | {r['organ']} | {r['inside']} | {r['total']} | {pct(r['coverage'])} |")
lines+=['','## Supervised five-fold feature headroom','', 'Patient-separated folds; final epoch only, no selection. Linear probe labels are explicitly used for fitting on other patients; scoring uses only held-out patients. Unweighted BCE, soft patch targets, 30 epochs and LR0.01 were fixed before running. Original F1 after sigmoid probabilities. It is a tested headroom estimate, not proof of the best achievable feature performance. Source probe.py → probe_scores.json; folds and final probe states retained.','', '| Sequence | Scale | Organ | IoU mean ± SD [min,max] % | Dice mean ± SD [min,max] % |','|---|---|---|---|---|']
for r in probes:lines.append(f"| {r['sequence']} | {r['scale']} | {r['organ']} | {fmt(r['summary']['iou'])} | {fmt(r['summary']['dice'])} |")
lines+=['','## Per-patient normalization (exploratory)','', 'N3 softF1 native results; same K8, seeds and transductive setting. No labels read in new Stage A. New manifest: normalization/stageA_manifest.json, SHA256 '+sha(OUT/'normalization/stageA_manifest.json')+'. Full hard, softF1, exploratory hardF1,224,native and per-patient rows in normalization/scores.json. Sources norm_stage_a.py/norm_helpers.py/norm_stage_b.py.','', '| Sequence | Seed | Organ | Primary IoU ± SD % | Per-patient IoU ± SD % | Primary Dice ± SD % | Per-patient Dice ± SD % |','|---|---|---|---|---|---|---|']
for r in norm:
 if r['method']!='soft_f1' or r['scale']!='native':continue
 old=lookup(r['sequence'],'transductive',8,r['seed'],r['organ']);f=lambda z,m:f"{pct(z['summary'][m]['mean'])} ± {pct(z['summary'][m]['std'])}"
 lines.append(f"| {r['sequence']} | {r['seed']} | {r['organ']} | {f(old,'iou')} | {f(r,'iou')} | {f(old,'dice')} | {f(r,'dice')} |")
# Figure only original predetermined K8 seed0 transductive slices.
(OUT/'figures').mkdir(exist_ok=True);labelindex={v['sample_id']:v['mask'] for v in read(BASE/'phase0_label_records.json')}
for seq in ('T1DUAL','T2SPIR'):
 rr=read(BASE/seq/'records.json');lookup_id={r['sample_id']:i for i,r in enumerate(rr)};ids=read(BASE/'fixed_slices.json')[seq];packed=np.load(BASE/seq/'transductive_k8_s0/soft_f1_packed.npy',mmap_mode='r');fig,axes=plt.subplots(8,4,figsize=(13,24))
 for row,sid in enumerate(ids):
  i=lookup_id[sid];r=rr[i];h,w=r['shape'];im=p.normalize(r['dicom'])[0];gt=np.array(Image.open(labelindex[sid]));pred=np.unpackbits(packed[i],axis=1).reshape(4,320,320)[:,:h,:w];oracle=np.load(OUT/'fixed_predictions'/f'{hashlib.sha256(sid.encode()).hexdigest()}.npz')
  for col in range(4):axes[row,col].imshow(im,cmap='gray',vmin=0,vmax=1);axes[row,col].axis('off')
  for j,(o,code,color) in enumerate(zip(ORGANS[:4],CODES,['red','lime','cyan','yellow'])):
   for col,mask in ((1,gt==code),(2,pred[j]),(3,oracle[o])):
    if mask.any():axes[row,col].contour(mask,levels=[.5],colors=[color],linewidths=.7)
  axes[row,0].set_title(f"Patient {r['patient_id']} | {r['physical_position']:.1f}")
 for col,title in enumerate(['Input','Ground truth','Sealed N3 F1','Label-optimal subset F1']):axes[0,col].set_title(title)
 fig.suptitle(seq+' | original fixed slices, K8 seed0 transductive\nRed liver; green right kidney; cyan left kidney; yellow spleen. Last column uses labels.');fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(OUT/'figures'/f'{seq}_diagnosis.png',dpi=160);fig.savefig(OUT/'figures'/f'{seq}_diagnosis.pdf');plt.close(fig)
lines+=['','## Figure paths','',str(OUT/'figures/T1DUAL_diagnosis.png'),str(OUT/'figures/T1DUAL_diagnosis.pdf'),str(OUT/'figures/T2SPIR_diagnosis.png'),str(OUT/'figures/T2SPIR_diagnosis.pdf'),'','## Label-use ledger','', '- Primary artifacts: read only; primary seal unchanged.','- diagnostics.py: labels select optimistic subsets and score; figures use labels.','- probe.py: other-fold labels fit linear probe; held-fold labels score.','- norm_stage_a.py: images only; read audit hook and hashes; norm_stage_b.py opens masks after seal verification.','- No selected score updates the primary method.','', '## UNVERIFIED','', '- External-cohort performance and causality of patient-level associations.','- Maximum attainable supervised performance: a single fixed linear-probe specification is not an upper bound.','- Ground-truth geometry beyond existing Phase0 verification; no new anatomy-dependent alignment changes.','- N2 spine proxy can be anatomically wrong; no actual spine localization used.']
(OUT/'DIAGNOSE.md').write_text('\n'.join(lines)+'\n');dump(OUT/'report_ledger.json',dict(timestamp=stamp(),reads=sorted(R)))
print('REPORT',len(diags),len(probes),len(norm),flush=True)
