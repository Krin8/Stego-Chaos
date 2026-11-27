"""Record the completed parity evidence and input-availability stop; never a v2 scientific seal."""
from pathlib import Path
import json,hashlib,datetime,shutil
O=Path(__file__).resolve().parent;S=Path.home()/'stego_scratch/round16_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
b=json.loads((O/'AMOS_CANDIDATE_PARITY.json').read_text());assert b['clusters_checked']==180 and b['pass']
a=json.loads((O/'CHAOS_CACHED_PARITY.json').read_text());g=json.loads((O/'FEATURE_PARITY.json').read_text());f=json.loads((O/'GEOMETRY_SAMPLE_PARITY.json').read_text());s=json.loads((O/'SYNTHETIC_PARITY.json').read_text());empty=json.loads((O/'EMPTY_BODY_CHECK.json').read_text())
assert a['a_patch_list']['pass'] and a['f_cached_statistics_only']['pass'] and g['pass'] and f['pass_on_sample'] and s['c']['pass'] and s['h']['pass']
prior=json.loads((O/'AUDIT_MANIFEST.json').read_text())
for name,h in prior['original_records_sha256'].items():assert sha(Path(name))==h
for name,h in prior['source_sha256'].items():assert sha(Path(name))==h
pending=json.loads((O/'REQUIRED_PARITY_AVAILABILITY.json').read_text());still=[]
for v in pending['records']:
 p=Path(v['path'])
 if not p.exists() or p.stat().st_flags&0x40000000:still.append(v)
assert len(still)==339,'availability changed; recheck before recording stop'
free=shutil.disk_usage(S).free/2**30
ledger={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'Stage A v2 parity preflight only','DEV_label_opens':0,'TEST_label_opens':0,'MRI_label_opens':0,'downloads':0,'training':False,'StageB_started':False,'new_AMOS_extraction_started':False,'reads':'source, declarations, cache/seal metadata, frozen features/body geometry and eight local CHAOS DICOM/PNG images only; scientific input hashes in per-test JSON','earlier_artifacts_modified':False,'new_code':'AST reuse of verbatim frozen nearest sort, geometry and accumulation statements plus parity harnesses; full corrected AMOS runner not launched','parity_pending_files':len(still)}
(O/'LABEL_USE_LEDGER_ADDENDUM4.json').write_text(json.dumps(ledger,indent=2)+'\n')
report=f'''# Round16 Stage A v2: Addendum4 parity status

**BLOCKED before the raw-input AMOS rerun and scientific v2 seal.** No test has failed. Full required tests(a),(e),(f) remain incomplete because 339 parity-image inputs are online-only:316 CHAOS train DICOMs and23 PNGs used by the frozen global crop batch list. Files were checked by stat flags only and not downloaded. Paths: ONLINE_ONLY_REQUIRED_PARITY.txt.

Addendum4 SHA-256: `{sha(O/'DECLARED_ADDENDUM_4.md')}`. Original declaration, amendment, Addendum2 and v1 manifest hashes were verified unchanged against the original audit receipt. Addendum3 remains untouched. V1 supersession remains a new record only, including all90 regression masks; old13/15 spleen abstentions are not v2 evidence.

| Gate | Result | Producer/evidence |
|---|---|---|
| Empty body |0/6768 DEV every-third slices; frozen raise-on-empty behavior required|EMPTY_BODY_CHECK.json (initial recorded Python command)|
| a CHAOS saved candidates |PASS: all8 lists,1600 distance/image/patch tuples exact, max distance error0; fresh N1 naming decision recomputation still pending|parity_cached.py; CHAOS_CACHED_PARITY.json|
| b AMOS candidates |PASS: all180 clusters across15 fits match the frozen comparison producer exactly, including distances; original diagnostic comparison flags/counts reproduced|parity_amos_candidates.py; AMOS_CANDIDATE_PARITY.json|
| c Sparse assigned cluster |PASS:13 assigned patches still yield200 candidates from300 eligible patches|parity_cached.py; SYNTHETIC_PARITY.json|
| d v2 regression samples |NOT RUN; required after successful rerun. All90 v1 samples remain superseded by record only|V1_SUPERSEDED.json|
| e N1 batching/z-score comparison |BLOCKED:23 original global-batching PNGs online-only; no replacement batching silently substituted|REQUIRED_PARITY_AVAILABILITY.json|
| f N2 raw fidelity |PARTIAL: saved-geometry accumulation reproduces all8 cluster statistics and winner2 exactly; raw reconstruction and float32 centres match on8/8 local slices, max error0. Full1869-image reconstruction blocked by316 DICOMs|CHAOS_CACHED_PARITY.json; parity_geometry_sample.py; GEOMETRY_SAMPLE_PARITY.json|
| g Feature parity |PASS:8/8 raw CHAOS slices; window/PNG, body box, resize wrapper and fp16 features exact, max error0; {g['seconds']:.2f}s including setup|parity_features.py; FEATURE_PARITY.json|
| h Cutoff tie ordering |PASS:900 tied synthetic candidates over3 images; same200 as full frozen sorting|parity_cached.py; SYNTHETIC_PARITY.json|

Verbatim-source reuse and hashes are recorded in the per-test JSON files. Frozen N1 candidate sorting and N2 geometry are reused via AST extraction, not rewritten. The full AMOS v2 runner, full cross-prompt output and regenerated metadata caches have not been produced yet. No v2 names, scores or naming differences are claimed. Gate b required {b['seconds']:.2f}s; eight-slice feature verification required {g['seconds']:.2f}s; AMOS extraction and fit times remain NOT RUN.

Free scratch capacity at this checkpoint: {free:.3f}GiB; floor15GiB. Recorded in FREE_SPACE_ADDENDUM4.jsonl and test outputs. Large parity lists are under `{S}`, never in Drive. The initial feature-test import failed because its temporary directory was outside allowed outputs; it was retried with TMPDIR in authorized scratch before any feature computation. Both attempt logs and STARTUP_NOTE.md are retained; no scientific setting changed.

## Label-use ledger
DEV0; TEST0; MRI0. No masks, training, downloads, Stage B, historical TEST-label inventory, or earlier-artifact modifications. This report's evidence manifest is an audit receipt, **not a Stage A v2 prediction seal**.

## Remaining UNVERIFIED
Full N1 scoring/naming and per-case-vs-global z-score parity; full raw N2 reconstruction; complete v2 AMOS metadata, raw feature rerun and K-means reproduction; full cross-prompt ranking; v1-v2 names and abstentions; new90 regression masks; final v2 seal. No segmentation scoring is authorized here.

To unblock: make the339 image files in ONLINE_ONLY_REQUIRED_PARITY.txt local through Drive, outside this no-download task. Resume the incomplete parity gates only; retain completed test evidence. Do not start the rerun until all required gates pass. Stage B remains separately gated.
'''
(O/'REPORT_ADDENDUM4.md').write_text(report)
files={p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file() and p.name not in ['EVIDENCE_MANIFEST_ADDENDUM4.json','EVIDENCE_MANIFEST_ADDENDUM4.sha256']}
scratch={str(p):sha(p) for p in sorted(S.glob('parity_candidates_*.json'))}
m={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'parity preflight blocked; NOT a scientific prediction seal','outputs_sha256':files,'scratch_parity_lists_sha256':scratch,'labels_opened':0,'free_GiB':free}
p=O/'EVIDENCE_MANIFEST_ADDENDUM4.json';p.write_text(json.dumps(m,indent=2)+'\n');(O/'EVIDENCE_MANIFEST_ADDENDUM4.sha256').write_text(sha(p)+'  '+p.name+'\n')
for name,h in files.items():assert sha(O/name)==h
for name,h in scratch.items():assert sha(Path(name))==h
print(json.dumps({'status':m['status'],'verified_output_files':len(files),'verified_scratch_lists':len(scratch),'manifest_sha256':sha(p),'online_only_images':len(still),'free_GiB':free,'labels_opened':0}))
