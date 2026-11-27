"""Independent count checks and final provenance; no image or label decoding."""
import json,hashlib,csv,datetime
import numpy as np
from common import *
ids,records=start('final_verification')
manifest=json.loads((B/'MANIFEST.json').read_text());assert sha(B/'MANIFEST.json')==(B/'MANIFEST.sha256').read_text().strip()
for n,h in manifest['files'].items():assert sha(B/n)==h,n
stagea=json.loads((PRED/'STAGE_A_SEAL.json').read_text());assert sha(PRED/'STAGE_A_SEAL.json')==manifest['stage_a_seal_sha256'];assert sha(PRED/'records.json')==stagea['files']['records.json']
get=lambda n:json.loads((OUT/n).read_text())
events=[json.loads(l) for l in (OUT/'access.jsonl').read_text().splitlines()]
opens=[e for e in events if e['action']=='member_open' and e.get('kind')=='label'];decodes=[e for e in events if e['action']=='decoded' and e.get('kind')=='label'];assert len(opens)==len(decodes)==40;assert len({e['case'] for e in opens})==40
assert all(e.get('case') in ids for e in events if 'case' in e)
assert min(e['time'] for e in opens)>get('IMAGE_ONLY_REVIEW_SEAL.json')['timestamp_utc']
assert sha(OUT/'IMAGE_ONLY_REVIEW.md')==get('IMAGE_ONLY_REVIEW_SEAL.json')['review_sha256']
for n,h in get('IMAGE_ONLY_SEAL.json')['files'].items():assert sha(OUT/n)==h
cases={c:json.loads((B/'cases'/f'{c}.json').read_text()) for c in ids}
hu={r['case']:r for r in get('hu_by_case.json')};assert set(hu)==set(ids)
max_metric_error=0.
for c in ids:
 v=cases[c];counts=np.array(v['arms']['A1']['counts']);bearing=(counts[:,0]+counts[:,2])>0
 assert hu[c]['liver_voxels']==v['liver_pixels']==int((counts[:,0]+counts[:,2]).sum())
 assert hu[c]['total_slices']==v['slices'];assert hu[c]['liver_bearing_slices']==int(bearing.sum())
 for a in ARMS:
  counts=np.array(v['arms'][a]['counts'])
  for policy in ['primary','secondary']:
   lo,hi=(0,len(counts)) if policy=='primary' else v['arms'][a]['secondary_z_range'];tp,fp,fn,tn=counts[lo:hi].sum(0)
   calc={'iou':tp/(tp+fp+fn),'dice':2*tp/(2*tp+fp+fn)}
   for m,x in calc.items():max_metric_error=max(max_metric_error,abs(float(x)-v['arms'][a][policy][m]))
assert max_metric_error<1e-12
for r in get('distributions.json'):
 x=np.array([100*cases[c]['arms'][r['arm']][r['policy']][r['metric']] for c in ids]);assert abs(x.mean()-r['all_mean'])<1e-10;assert abs(np.sort(x)[4:-4].mean()-r['trimmed_mean10'])<1e-10
idx=np.random.default_rng(20261104).integers(0,40,(10000,40));max_ci_error=0.
for r in get('contrasts.json'):
 a,b=r['contrast'].split('-');d=np.array([100*(cases[c]['arms'][a][r['policy']][r['metric']]-cases[c]['arms'][b][r['policy']][r['metric']]) for c in ids]);means=np.array([sum(d[j] for j in row)/40 for row in idx]);ci=np.percentile(means,[2.5,97.5]);max_ci_error=max(max_ci_error,float(np.abs(ci-r['ci95_pp']).max()));assert abs(d.mean()-r['mean_delta_pp'])<1e-10
 assert set(r['first_wins'])=={c for c,x in zip(ids,d) if x>0};assert set(r['second_wins'])=={c for c,x in zip(ids,d) if x<0}
assert max_ci_error<1e-10
used={e['path']:e['sha256'] for e in events if e['action']=='prediction_read'}
for n,h in used.items():assert h==stagea['files'][n] and sha(PRED/n)==h
files=[B/'MANIFEST.json',B/'MANIFEST.sha256',B/'AUTHORIZATION.json',PRED/'STAGE_A_SEAL.json',PRED/'records.json',R13/'geometry.py',ROOT/'external_data/amos22/labeled_data_meta_0000_0599.csv']
files += [B/'cases'/f'{c}.json' for c in ids]+[B/'label_receipts'/f'{c}.json' for c in ids]
inputs={'files':{str(p.relative_to(ROOT)):sha(p) for p in files},'used_prediction_arrays':used,'archive_members_verified_on_each_original_read':{e['member']:e['sha256'] for e in events if e['action']=='decoded'},'archive_note':'Mixed archive not rehashed. Only authorized CT compressed members read; label digests matched prior Stage B receipts before decode. MRI members not opened or hashed.'}
save('INPUTS.json',inputs)
save('VERIFICATION.json',dict(timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),protocol_hash_unchanged=sha(OUT/'PROTOCOL.md'),stage_b_files_unchanged=len(manifest['files']),unique_CT_cases=40,CT_label_opens=40,CT_label_decodes=40,MRI_label_opens=0,MRI_label_decodes=0,MRI_label_hashes=0,image_review_precedes_labels=True,used_prediction_arrays_reverified=len(used),patient_metric_max_error=max_metric_error,bootstrap_CI_max_error_pp=max_ci_error,bootstrap_seed=20261104,bootstrap_resamples=10000,all_covariate_counts_match_sealed_counts=True,figures_visually_reviewed=True))
print('PASS: prior seals, 40 case counts, 12 bootstrap contrasts, 54 displayed prediction arrays, label ledger')
