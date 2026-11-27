"""Summarize sealed Stage A v2; no arrays or labels are decoded."""
from pathlib import Path
import json,hashlib,shutil,datetime
A=Path(__file__).resolve().parent;ROOT=A.parents[2];S=Path.home()/'stego_scratch/round16_v2';O=S/'stageA';R=A/'final_evidence';R.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def j(p):return json.loads(Path(p).read_text())
manifest=j(O/'stageA_manifest.json');mh=sha(O/'stageA_manifest.json');assert mh==(O/'stageA_manifest.sha256').read_text().split()[0];assert mh=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
# Re-verify immutable declarations and all completed pre-resumption evidence.
for p,h in manifest['declaration_sha256'].items():assert sha(p)==h,p
old=j(A/'EVIDENCE_MANIFEST_ADDENDUM4.json')
for rel,h in old['outputs_sha256'].items():assert sha(A/rel)==h,rel
for p,h in old['scratch_parity_lists_sha256'].items():assert sha(p)==h,p
v1=Path.home()/'stego_scratch/round16/stageA/stageA_manifest.json';assert sha(v1)=='5d71b083773f0e3e6b82819d2aef6b45509b140caca702ff64bd96c727f6db09'
parity=j(A/'resumed_parity/ALL_GATES_PASS.json');assert all(parity['gates'].values());cache=j(S/'features_third/ALL_DEV_CASES.json');fits=j(O/'fold_membership_and_fits.json');names=j(O/'naming/index.json')['fits'];diff=j(O/'V1_V2_NAMING_DIFF.json')['rows'];samples=j(O/'regression/sample_list.json')['samples'];replay=j(O/'regression/REPLAY_VERIFICATION.json');assert replay['pass'] and replay['masks']==90
space=[jline for line in (S/'timing/free_space.jsonl').read_text().splitlines() if (jline:=json.loads(line))];before=shutil.disk_usage(S).free/2**30;assert before>=15
copied={}
for p,name in [(O/'stageA_manifest.json','stageA_manifest.json'),(O/'stageA_manifest.sha256','stageA_manifest.sha256'),(O/'V1_V2_NAMING_DIFF.json','V1_V2_NAMING_DIFF.json'),(O/'naming/index.json','NAMING_DECISIONS.json'),(O/'fold_membership_and_fits.json','FITS_AND_TIMINGS.json'),(O/'regression/sample_list.json','REGRESSION_SAMPLES.json'),(O/'regression/REPLAY_VERIFICATION.json','REGRESSION_REPLAY.json'),(O/'LABEL_USE_LEDGER.json','STAGE_A_LABEL_USE_LEDGER.json'),(S/'features_third/ALL_DEV_CASES.json','FEATURE_CACHE_MANIFEST.json'),(S/'timing/free_space.jsonl','FREE_SPACE.jsonl')]:
 if shutil.disk_usage(S).free/2**30<15:raise RuntimeError('STOP below15GiB before evidence copy')
 q=R/name;assert not q.exists();shutil.copyfile(p,q);assert sha(p)==sha(q);copied[name]=sha(q)
for name in ['extract_v2.log','fit_v2.log','naming_v2.log','scores_v2.log','scores_v2_attempt2.log','regression_v2.log','regression_replay.log','seal_v2.log']:
 p=S/name;q=R/name;shutil.copyfile(p,q);assert sha(p)==sha(q);copied[name]=sha(q)
after=shutil.disk_usage(S).free/2**30
extra={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scientific_seal_sha256':mh,'scientific_output_root':str(O),'feature_cache_root':str(S/'features_third'),'copied_evidence_sha256':copied,'copy_free_GiB_before':before,'copy_free_GiB_after':after,'large_outputs':'remain only in local scratch; copied manifests refer to the recorded scratch roots','completed_preexisting_evidence_unchanged':True,'v1_manifest_unchanged':True,'label_opens':{'DEV':0,'TEST':0,'MRI':0},'historical_TEST_label_inventory_started':False,'stage_B_started':False,'partial_files_excluded':[str(S/'failed_partial_npz/amos_0006.npz.partial')],'process_interruption':'chat wait was interrupted; extraction process continued normally, no completed unit rerun','phase_sources':{'extraction_fits_naming':'b96b809459101a3b48dd18bc2a3d6c4b3c06272e8d03a7945716738e24d0f6f4','candidate_maps_regression_seal':sha(A/'rerun_v2.py')},'operational_repair':'new-output NPZ guard only; details in rerun_records/NPZ_GUARD_STOP_AND_REPAIR.json; before global v2 seal; no parameter change'}
(R/'HANDOFF.json').write_text(json.dumps(extra,indent=2)+'\n')
ex=sum(r['seconds'] for r in cache['cases'].values());ft=sum(r['fit_seconds'] for f in fits['folds'] for r in f['fits']);nt=sum(r['seconds'] for r in names);changed=[r for r in diff if r['changed']]
fmt=lambda x:'abstain' if x is None else 'C'+str(x)
lines=['# Round16 Stage A correction v2 — sealed and verified','',f'Global scientific seal SHA-256: `{mh}`. Stage B and the historical TEST-label ledger inventory are STOPPED pending separate approval. DEV, TEST and MRI label opens are all zero. No segmentation accuracy was measured.','',
'## Outcome','',
'All339 previously unavailable required parity files were local by filesystem stat flags. No downloads or installs were performed in this resume. Gates a,b,c,e,f,g,h passed; completed evidence was retained and hash-verified unchanged. Raw AMOS extraction, refitting, corrected naming, candidate maps and regression samples completed. The v1 manifest, its outputs and original declarations were not modified.','',
'All128 DEV cases /6768 every-third slices reproduced v1 features, body membership, crop boxes, slice indices and image-member hashes exactly. All15 refits reproduced sample IDs, centre arrays and temperatures exactly. N2 geometry/raw-HU statistics and N1 float32 patch centres were regenerated from raw inputs; full prompt rankings are saved for each cluster and organ.','',
'New v2 N3 results: liver accepted15/15; spleen accepted2/15 and abstained13/15. This13/15 is an independent v2 recomputation, not reuse of superseded v1 evidence. All30 organ-level N1/N2/N3 decision triples are unchanged versus v1. The corrected candidate lists and N2 metadata do not change these final cluster IDs; this is not evidence of better segmentation. No fit has a changed naming decision.','',
'## Parity evidence','',
'| Gate | Result | Evidence |','|---|---|---|',
'| a |1600 saved candidate tuples exact; fresh N1/N2/N3=C2/C2/C2; fresh z-score max difference0 | resumed_parity/N1_FRESH_DECISION_PARITY.json; CHAOS_CACHED_PARITY.json |',
'| b |180/180 frozen-reference cluster lists exact; regenerated v2 lists independently match them | AMOS_CANDIDATE_PARITY.json; rerun_records/REGENERATED_N1_LIST_VERIFICATION.json |',
'| c |13 assigned patches still receives200 candidates from all eligible body patches | SYNTHETIC_PARITY.json |',
'| d |5 named slices,90 masks regenerated; all90 replay bitwise | final_evidence/REGRESSION_REPLAY.json |',
'| e |max absolute z-score difference2.384185791015625e-6; all15 prompt winners identical | resumed_parity/N1_BATCH_PARITY.json |',
'| f |all1869 raw CHAOS training images: geometry/float32 centres exact; cluster stats, candidate set and C2 winner exact | resumed_parity/N2_FULL_PARITY.json |',
'| g |preserved eight-slice exact fp16 feature parity | FEATURE_PARITY.json |',
'| h |cross-cutoff ties exactly match frozen full-sort/truncate | SYNTHETIC_PARITY.json |','',
'Empty N2 body-mask count in v1:0/6768. The frozen raise-on-empty behavior was retained; none triggered in v2. Source: EMPTY_BODY_CHECK.json and new feature-cache manifest. The additional deviations in the immutable DEVIATIONS.md are addressed by Addendum4 and the passed parity evidence; see DEVIATIONS_RESOLUTION.md.','',
'## Naming, all fits','',
'| Fold | K | Liver N1 / N2 / N3 | Spleen N1 / N2 / N3 | Change vs v1 |','|---|---|---|---|---|']
for n in names:lines.append(f"| {n['fold']} | {n['K']} | {' / '.join(fmt(n[t]['liver']) for t in ['N1','N2','N3'])} | {' / '.join(fmt(n[t]['spleen']) for t in ['N1','N2','N3'])} | none |")
lines+=['','Source: final_evidence/NAMING_DECISIONS.json and V1_V2_NAMING_DIFF.json. Complete z-scores, cosine similarities, all15 prompt rankings, nearest200 candidates and float32-derived N2 statistics are in the scratch naming records referenced by the global manifest.','',
'## Timings and storage','',f'Measured extraction case-time sum: {ex:.3f}s ({ex/60:.2f}min). K-means fit-time sum: {ft:.3f}s ({ft/60:.2f}min). Naming fit-time sum: {nt:.3f}s ({nt/60:.2f}min). Candidate-map phase:207.020s; regression generation:2.201s. These are producer-recorded phase/unit timings, not total chat elapsed time.','',
'| Fold | K | Fresh fit seconds | Centres/temperature vs v1 |','|---|---|---|---|']
for f in fits['folds']:
 for r in f['fits']:lines.append(f"| {f['fold']} | {r['K']} | {r['fit_seconds']:.3f} | bitwise / exact |")
lines+=['',f"Minimum logged free scratch space: {min(x['free_GiB'] for x in space):.3f}GiB; stop threshold15GiB. Evidence-copy free space: {before:.3f}GiB before, {after:.3f}GiB after. Full log: final_evidence/FREE_SPACE.jsonl. Large files remain in `{S}`; only evidence/manifests/reports were copied to Drive and verified by SHA-256.",'',
'## Regression samples','',
'| Fold | Case | Native z |','|---|---|---|']
for s in samples:lines.append(f"| {s['fold']} | {s['case_id']} | {s['z_index']} |")
lines+=['','Each sample covers K8/12/16, liver/spleen and thresholds0.50/0.30/0.10:90 masks total. All v1 samples remain superseded and untouched. New filenames/hashes: final_evidence/REGRESSION_REPLAY.json.','',
'## Sealed contents and hashes','',
f"Scientific output root: `{O}`. Feature-cache root: `{S/'features_third'}`. The global manifest verifies {len(manifest['outputs_sha256'])} Stage A files and {len(manifest['feature_outputs_sha256'])} cache files. It binds15 fits,5 sample-ID arrays,15 naming records,1920 candidate-map units,90 masks, regression replay, naming diff, sources and declarations. Per-file hashes are in final_evidence/stageA_manifest.json; relative output paths resolve under the scratch root, not the evidence-copy directory.",'',
'Full source/run ledger: final_evidence/STAGE_A_LABEL_USE_LEDGER.json. Its opened_read_paths field records the sealing process; earlier image sources are additionally recorded per case in the feature manifest and guarded archive allowlist. Parity producers retain their own read logs. No claim of a separate full operating-system syscall trace is made.','',
'## Operational interruption/repair','',
'A chat wait was interrupted, but extraction continued; no extraction unit was restarted. The first candidate-map attempt stopped before completing its first NPZ because the new input-archive guard also intercepted NPZ output members. The partial file was preserved outside the scientific seal. After that process exited, the guard was narrowed to allow only the three declared prediction-array members in the new scratch scores directory; a synthetic round-trip passed. Only the failed map-writing phase was restarted. Mathematical code, parameters, completed extraction/fits/naming and declarations were unchanged. Both source versions, the failed log, repair record and partial-file hash are retained. This occurred before the v2 global seal; no post-seal bug was found.','',
'## Label-use ledger and boundaries','',
'- DEV label opens:0. TEST label opens:0. MRI label/prediction opens:0.','- Archived member decoding was restricted to the128 DEV CT image members. No label member was decoded/opened/hashed.','- Historical TEST-label ledger inventory: not started. Stage B selection, label diagnostics and scoring: not started.','- No training, downloads, installs, parameter/grid/declaration changes or earlier-artifact edits.','',
'## UNVERIFIED','',
'- V2 liver/spleen IoU/Dice and performance changes: not measured; labels remain closed.','- Historical TEST-label-open inventory: separately gated and not performed.','- Stage B selection, all-slice inference and final OOF teacher masks: not performed.','- Google Drive server-side synchronization of the copied evidence: not verified. Local copied bytes/hashes verified.','',
'Producers: rerun_v2.py, verify_rendered_v2.py, write_resume_report.py and resumed_parity/{check_availability,full_n2,n1_fresh,verify_gates}.py. Original completed gate producers remain unchanged in this directory.']
(A/'REPORT_V2.md').write_text('\n'.join(lines)+'\n')
resolution='''# Fidelity deviations — Addendum4 resolution\n\nThe original DEVIATIONS.md is preserved. Its additional deviations were explicitly authorized for fidelity correction in DECLARED_ADDENDUM_4.md, whose hash is unchanged.\n\n- N1 assigned-only pool: corrected through frozen update_nearest on ALL eligible body patches; all180 regenerated lists match frozen-reference lists.\n- Cutoff ties: frozen full tuple sort before truncation; no argpartition selection. Synthetic tied-cutoff gate passes.\n- N1 centres: regenerated/stored float32; frozen native rounding/cropping and image normalization reused. Fresh CHAOS decisions exactly reproduce saved outputs; batching winners match.\n- N2: raw HU footprint means and float32 geometry reused from frozen source AST. Full1869-image CHAOS reconstruction matches bitwise. Raw AMOS metadata regenerated; features/body masks unchanged.\n- Empty body: v1 count0; frozen raise retained. No empty body encountered.\n- Full cross-prompt N1 rankings: saved for both organ prompt sets in all15 fits.\n- Feature wrapper/tap/window/crop: eight-slice CHAOS gate passes; all6768 AMOS regenerated fp16 features match v1 exactly.\n- Fits/folds/samples/temperature: all15 fresh fits exact; no configuration changes.\n\nFrozen source blocks are imported by AST rather than executing earlier top-level scripts. The N1 scoring AST is mechanically parameterized for declared K and target-organ column; no scoring formula is rewritten. Source/excerpt hashes are recorded in the seal ledger. The separate NPZ guard repair affects new-output I/O only; see rerun_records/NPZ_GUARD_STOP_AND_REPAIR.json. No post-seal defect was found.\n'''
(A/'DEVIATIONS_RESOLUTION.md').write_text(resolution)
(A/'COMMANDS_RESUME.txt').write_text('Working directory: '+str(ROOT)+'\nRead-only inspection commands and progress polls appear in the chat tool transcript. Scientific producers executed in this resume:\n'+'\n'.join('PYTHONDONTWRITEBYTECODE=1 python3 '+s for s in ['audit/round16/stageA_v2/resumed_parity/check_availability.py','audit/round16/stageA_v2/resumed_parity/full_n2.py','audit/round16/stageA_v2/resumed_parity/n1_fresh.py','audit/round16/stageA_v2/resumed_parity/verify_gates.py','audit/round16/stageA_v2/rerun_v2.py extract','audit/round16/stageA_v2/rerun_v2.py fit','audit/round16/stageA_v2/rerun_v2.py name','audit/round16/stageA_v2/rerun_v2.py scores  # first attempt: output guard stop','audit/round16/stageA_v2/rerun_v2.py scores  # after output-only guard repair and synthetic test','audit/round16/stageA_v2/rerun_v2.py regression','audit/round16/stageA_v2/verify_rendered_v2.py','audit/round16/stageA_v2/rerun_v2.py seal','audit/round16/stageA_v2/write_resume_report.py'])+'\n')
files=[A/'REPORT_V2.md',A/'DEVIATIONS_RESOLUTION.md',A/'COMMANDS_RESUME.txt',Path(__file__),A/'rerun_v2.py',A/'verify_rendered_v2.py']+list(R.rglob('*'))+list((A/'rerun_records').rglob('*'))
outputs={str(p.relative_to(A)):sha(p) for p in sorted(files) if p.is_file()}
receipt={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'v2 scientific seal verified; STOP before Stage B','scientific_seal_sha256':mh,'outputs_sha256':outputs,'preserved_parity_manifest_sha256':sha(A/'resumed_parity/MANIFEST.json'),'original_declarations_unchanged':True,'completed_prior_evidence_unchanged':True,'labels_opened':0}
p=A/'COMPLETION_MANIFEST.json';p.write_text(json.dumps(receipt,indent=2)+'\n');h=sha(p);(A/'COMPLETION_MANIFEST.sha256').write_text(h+'  COMPLETION_MANIFEST.json\n')
for rel,d in outputs.items():assert sha(A/rel)==d,rel
print(json.dumps({'scientific_seal':mh,'completion_manifest':h,'report':str(A/'REPORT_V2.md'),'naming_decision_changes':len(changed),'free_GiB':after},indent=2))
