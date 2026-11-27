"""Verify completed artifacts and explain errors from saved outputs only."""
import pathlib,json,hashlib,datetime,collections
import numpy as np
p=pathlib.Path(__file__).resolve().parent
def read(n):return json.loads((p/n).read_text())
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
seal=read('train_seal.json');bad=[n for n,h in seal['prediction_hashes'].items() if sha(p/'train_predictions'/n)!=h]
assert not bad,bad
assert sha(p/'PROTOCOL.md')==read('execution_seal_v2.json')['sha256']
assert all(sha(p/n)==h for n,h in read('execution_seal_v2.json')['scripts'].items())
pr=read('train_score_provenance.json');labelrows=pr['inputs']['audit/improve/scoring_masks_224.npy']['rows']
assert set(map(int,labelrows))==set(range(1869))
assert read('decision.json')['selected'] is None
assert not (p/'val_predictions').exists()
d=read('train_scores.json');failure=read('train_failure.json');out={}
base=d['results']['F1'];g=base['globally_pooled']
for cue in ['V2_8','V5_4']:
 name=cue+'_t0.5_F1';r=d['results'][name];rg=r['globally_pooled'];bs={x['index']:x for x in base['slices']}
 out[cue]=dict(fp_change=rg['fp']-g['fp'],fn_change=rg['fn']-g['fn'],slices_with_more_FP=sum(x['fp']>bs[x['index']]['fp'] for x in r['slices']),slices_with_more_FN=sum(x['fn']>bs[x['index']]['fn'] for x in r['slices']),worst=[])
 for row in failure[cue]:
  i=row['index']
  with np.load(p/'train_predictions'/f'{i:04d}.npz',allow_pickle=False) as a:
   field=a[cue+'_t0.5_field'];hard=a[cue+'_t0.5_hard'];final=a[name]
   out[cue]['worst'].append(dict(index=i,patient=row['patient'],voted_hard_pixels=int(hard.sum()),voted_field_max=float(field.max()),final_pixels=int(final.sum()),accepted_segments=row['accepted_segments']))
(p/'verification.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),prediction_hash_mismatches=bad,script_hashes_unchanged=True,training_label_rows=1869,validation_label_rows=0,diagnostics=out,producer='finalize.py'),indent=2)+'\n')
summary=['## Verified conclusion','',
'Gate1H fails. Segment voting lowers both hard and F1 patient-mean IoU for both primary candidates. Neither candidate improves even one of the16 patients after F1, so validation remains closed. All sensitivities also score below the unvoted F1 baseline; they were not eligible for selection.',
'',f"Train16 baseline hard IoU/Dice: {100*d['results']['hard']['patient_summary']['pooled']['liver_iou']['mean']:.4f}% / {100*d['results']['hard']['patient_summary']['pooled']['liver_dice']['mean']:.4f}%. Baseline F1: {100*base['patient_summary']['pooled']['liver_iou']['mean']:.4f}% / {100*base['patient_summary']['pooled']['liver_dice']['mean']:.4f}%. These are training scores, not replacements for historical validation70.83/77.96.",'', '### Failure mechanism and spill','']
for cue,z in out.items():
 name=cue+'_t0.5_F1';r=d['results'][name]['patient_summary']['pooled'];paired=d['paired'][name]
 summary.append(f"{cue}, tau0.5: F1 IoU {100*r['liver_iou']['mean']:.4f}%, Dice {100*r['liver_dice']['mean']:.4f}%, delta {paired['mean_delta_iou']:.4f} points; improved {paired['improved']}/16. Across224 pixels, FP change {z['fp_change']:+d}, FN change {z['fn_change']:+d}. FP increased on {z['slices_with_more_FP']} slices, FN increased on {z['slices_with_more_FN']} slices. Source: train_scores.json; calculations finalize.py -> verification.json.")
 summary.append('Worst five native final-mask pixel counts: '+', '.join(f"slice{x['index']}={x['final_pixels']}" for x in z['worst'])+'. Saved segment gate counts and maximum soft fields: verification.json. These slices were selected by lowest votedF1 IoU, tie global index, as declared; ties all happen to be patient1, so the panels are not a representative cohort sample.')
summary+=['','The net failure is loss of liver recall, not a net increase in spill: both candidates reduce false-positive pixels but add substantially more false-negative pixels. Coarse cue segments mix liver-seeded patches with other patches; voting and averaging can erase spatially localized evidence, and thresholding can remove the remaining region. The five worst examples yield empty final masks even where the original F1 retained liver. The figures show broad cue regions crossing the liver boundary; specific other-organ identity remains UNVERIFIED with binary liver labels. Slice-level spill increases still occur and are counted above. This is an observed failure of the declared voting rule, not evidence for another untested rule.',
'','### Verification and execution history','All1869 prediction hashes match the pre-scoring seal. Protocol and run-script hashes match execution_seal_v2. Scoring ledger contains exactly1869 training rows and zero validation rows. No validation directory was created. Shared Gate0 test cues matched bitwise. Baseline per-slice K8 assignments and F1 outputs matched the original implementation during prediction. These checks are in run.py assertions, train_parity.json, train_seal.json, execution_seal_v2.json and verification.json.',
'The first attempt was stopped while waiting on a cloud-only centres file, before predictions or labels. The restart used a SHA-identical existing local copy, recorded in TRANSPORT_AMENDMENT.md. The model-construction warning about random initialization occurs before the explicit strict local weight load in src2/backbone.py; the extractor runs only after that load succeeds. No head was instantiated or trained.',
'','### Label-use ledger','Prediction stage: zero label arrays opened; all prediction hashes sealed before scoring. Scoring stage: exact224-mask byte ranges for train indices0..1868; training labels used only for metrics, the declared gate and the five-worst-slice diagnosis. Validation: zero rows. New diagnostic finalize.py reads already-produced scores/predictions only, no labels. These patients informed earlier development choices.']
report=(p/'REPORT.md').read_text();(p/'REPORT.md').write_text('\n'.join(summary)+'\n\n'+report)
with (p/'commands.txt').open('a') as f:f.write('\nContinuation commands: AST syntax check of run.py/common.py/launch.py; caffeinate -i python3 -B audit/eagle_gate1h/launch.py. Repeated tail/status reads and process inspection. Transport checks: lsof -p 80069; ls -lO naming/final_pipeline centres; kill -TERM 80069; shasum -a256 audit/final_pipeline_n3/inductive_seed0_centers.npy; restart same launch command after recorded transport amendment. Post-run compact scores/error-count reads; view_image train_V2_8_worst5.png. Final verification: python3 -B audit/eagle_gate1h/finalize.py. No other label-scoring command run.\n')
(p/'final_manifest.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files={q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name!='final_manifest.json'},validation_scored=False,predictions='train_seal.json'),indent=2)+'\n')
print(json.dumps(out,indent=2))
