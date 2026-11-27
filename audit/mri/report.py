from common import *
p0=read(OUT/'phase0_summary.json');scores=read(OUT/'scores.json');names=read(OUT/'naming_summary.json')
lines=['# CHAOS MRI frozen BiomedCLIP study','', '**Disclosure:** K=8, 448 input and F1 morphology were chosen on CT using labels. Per-slice percentile normalization was informed by DECISIONS.md analysis of MRI masks. MRI scores were otherwise untouched by development choices; Phase 0 used masks only for pairing/geometry/data checks. No head or network training.','',f'Stage-A manifest SHA256: `{sha(OUT/"stageA_manifest.json")}`. All scripts and outputs are under audit/mri. See PROTOCOL.json and AMENDMENTS.md.','', '## Phase 0','', '| Sequence | Train slices / patients | Validation slices / patients | Native matrices |','|---|---|---|---|']
for seq,v in p0.items():lines.append(f'| {seq} | {v["split_counts"]["train"]} / 16 | {v["split_counts"]["val"]} / 4 | {v["image_shapes"]} |')
lines+=['','All same-ID image/mask pairs established before sorting by projected physical position; unique positions within series. DICOM directions support image-left = patient-right and image-top = anterior. Six inspected overlays support native orientation; no flip/transpose applied. Evidence: phase0.py, phase0_summary.json, phase0_label_records.json and overlays/phase0_*.png.','', '| Sequence | Patient | Split | Slices |','|---|---|---|---|']
for seq,v in p0.items():
 for r in v['patients']:lines.append(f'| {seq} | {r["patient"]} | {r["split"]} | {r["slices"]} |')
lines+=['','| Sequence | Mask code | Organ | Pixels |','|---|---|---|---|']
for seq,v in p0.items():
 for code,organ in zip([0]+CODES,['background']+ORGANS):lines.append(f'| {seq} | {code} | {organ} | {v["mask_pixel_counts"].get(str(code),0)} |')
lines+=['','## Naming and abstentions','', 'Produced by stage_a.py; no labels. One naming decision per fit and organ; kidney decision shared across two component-side outputs. Abstention scores empty masks. Equalities across clusters do not force exclusive multiclass predictions; each organ scored one-vs-rest.','', '| Sequence | Scope | K | Seed | N1 (liver/spleen/kidney) | N2 | N3 | Organ abstention fraction |','|---|---|---|---|---|---|---|---|']
for r in names:lines.append(f'| {r["sequence"]} | {r["scope"]} | {r["k"]} | {r["seed"]} | {r["N1"]} | {r["N2"]} | {r["N3"]} | {r["abstention_fraction"]:.4f} |')
lines+=['','Per-organ abstention rates across the three predeclared seeds (no labels):','', '| Sequence | Scope | K | Organ | Abstentions / 3 |','|---|---|---|---|---|']
for seq in ('T1DUAL','T2SPIR'):
 for scope in ('transductive','inductive'):
  for k in (8,16):
   selected=[v for v in names if v['sequence']==seq and v['scope']==scope and v['k']==k]
   for organ in ORGANS:
    o='kidney' if 'kidney' in organ else organ
    lines.append(f'| {seq} | {scope} | {k} | {organ} | {sum(v["N3"][o] is None for v in selected)} / 3 |')
lines+=['','## Scores: every declared arm','', 'All numbers below use labels for scoring. K5 also uses scoring-set labels for Hungarian matching, and is not label-free. Soft F1 is primary; hard F1 is exploratory; hard is nearest-cluster assignment. Native frame is primary, nearest-resized 224 secondary. Each patient score pools all its slice pixels; summaries use equal-patient mean and sample SD (ddof=1). Empty denominators score zero. Liver rows are the requested liver-vs-rest results. No seed or arm selected by score. Source: stage_b.py → scores.json.','', '| Sequence | Scope | K | Seed | Method | Scale | Organ | IoU mean ± SD [min,max] % | Dice mean ± SD [min,max] % |','|---|---|---|---|---|---|---|---|---|']
fmt=lambda s:f'{100*s["mean"]:.2f} ± {100*s["std"]:.2f} [{100*s["min"]:.2f}, {100*s["max"]:.2f}]'
for r in scores:lines.append(f'| {r["sequence"]} | {r["scope"]} | {r["k"]} | {r["seed"]} | {r["method"]} | {r["scale"]} | {r["organ"]} | {fmt(r["summary"]["iou"])} | {fmt(r["summary"]["dice"])} |')
lines+=['','## Per-patient pooled-pixel scores','', '| Sequence | Scope | K | Seed | Method | Scale | Organ | Patient | IoU % | Dice % |','|---|---|---|---|---|---|---|---|---|---|']
for r in scores:
 for patient in r['patients']:lines.append(f'| {r["sequence"]} | {r["scope"]} | {r["k"]} | {r["seed"]} | {r["method"]} | {r["scale"]} | {r["organ"]} | {patient["patient"]} | {100*patient["iou"]:.3f} | {100*patient["dice"]:.3f} |')
lines+=['','## Label-using diagnostic','', 'label_diagnostics.json reports every cluster’s native precision/recall and all strict-majority organ-vs-rest clusters. Majority mapping can select zero or multiple clusters; there is no mathematically unique “majority choice” in that case. N3_in_majority tests membership, without changing predictions. Kidney cluster precision/recall here is before component-side separation. K5 confusion matrices and Hungarian maps are included in the same file.','', '## Figures','', 'Fixed slices: two physical-position quartiles (25%,75%, floor index) in each of the four validation patients, fixed before predictions; fixed_slices.json lists IDs. overlays/T1DUAL_fixed8.png/.pdf and overlays/T2SPIR_fixed8.png/.pdf show transductive K8 seed0 N3 soft F1, a predetermined display arm. All arms scored regardless of figure selection.','', '## Label-use ledger','', '| Stage | Label access | Evidence |','|---|---|---|','| Phase 0 | All MRI masks for counts, pairing, geometry and six overlays | phase0_ledger.json |','| Stage A | None; audit hook rejects labels, network and writes outside audit/mri | T1DUAL/stageA_ledger.json, T2SPIR/stageA_ledger.json |','| Stage B | Scoring and declared diagnostics only, after global seal verification | stageB_ledger.json |','', '## UNVERIFIED and limits','', '- External-cohort generalization, other MRI acquisitions, and clinical validity: UNVERIFIED.','- Spine location is a fixed posterior-midline proxy, not a detected vertebra.','- N2 geometric heuristics can select wrong anatomy; abstention and poor rows retained.','- Phase 0 visual inspection covers six sampled slices; numerical checks cover all pairs.','- CT-informed method choices and MRI-mask-informed historical intensity normalization prevent a wholly development-untouched claim.','- K16 is secondary; hard F1 exploratory; K5 uses labels for its mapping.','- No gradient training, installs, downloads, or modifications to original sources/artifacts were performed.']
(OUT/'MRI.md').write_text('\n'.join(lines)+'\n')
print('REPORT',OUT/'MRI.md','rows',len(scores))

with (OUT/'MRI.md').open('a') as f:
 f.write('\n## N3 cluster versus label-assisted majority (diagnostic only)\n\n| Sequence | Scope | K | Seed | Organ | N3 | Majority clusters | Equals a majority cluster | Precision % | Recall % |\n|---|---|---|---|---|---|---|---|---|---|\n')
 for r in read(OUT/'label_diagnostics.json'):
  if r['type']!='label-assisted cluster comparison':continue
  hit=next((v for v in r['ranking'] if v['cluster']==r['N3']),None)
  p=f"{100*hit['precision']:.3f}" if hit else 'abstain';q=f"{100*hit['recall']:.3f}" if hit else 'abstain'
  f.write(f"| {r['sequence']} | {r['scope']} | {r['k']} | {r['seed']} | {r['organ']} | {r['N3']} | {r['majority_clusters']} | {r['N3_in_majority']} | {p} | {q} |\n")
