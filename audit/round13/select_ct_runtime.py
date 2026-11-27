from pathlib import Path
import json,hashlib,datetime
O=Path(__file__).resolve().parent
j=json.loads((O/'timing/CT/TIMING.json').read_text());seal=json.loads((O/'timing/CT/STAGE_A_SEAL.json').read_text())
for n,h in seal['files'].items():assert hashlib.sha256((O/'timing/CT'/n).read_bytes()).hexdigest()==h
order=json.loads((O/'CT_SAMPLING_ORDER.json').read_text());rate=max(p['elapsed_seconds']/p['slices'] for p in j['patients']);setup=j['model_load_seconds']
estimates=[dict(n=n,slices=order['candidate_prefixes'][str(n)]['total_header_slices'],seconds=setup+rate*order['candidate_prefixes'][str(n)]['total_header_slices']) for n in [40,30,20]]
passing=[r for r in estimates if r['seconds']<=86400]
if not passing:raise SystemExit('STOP: n20 exceeds24h, ask user')
selected=passing[0];cases=order['candidate_prefixes'][str(selected['n'])]['cases'];census=json.loads((O/'HEADER_CENSUS.json').read_text())
ct={r['case_id']:r for r in census['records'] if r['modality_from_readme']=='CT'}
mri=sorted([r for r in census['records'] if r['modality_from_readme']=='MRI_unknown' and r['eligible_header']],key=lambda r:r['numeric_id'])
result=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected_n=selected['n'],selected_ct_cases=cases,estimates=estimates,max_measured_seconds_per_slice=rate,model_load_seconds=setup,CT_records=[ct[c] for c in cases],MRI_stress_records=mri,CT_seed=20261104,MRI_routes=['T1DUAL','T2SPIR'],external_pixels_used_for_CT_sample_selection=0,external_scores=0,execution_authorized=False,source_order_sha256=hashlib.sha256((O/'CT_SAMPLING_ORDER.json').read_bytes()).hexdigest(),timing_seal_sha256=hashlib.sha256((O/'timing/CT/STAGE_A_SEAL.json').read_bytes()).hexdigest(),projection_scope='Measured all-five-arm elapsed time including prediction writes. Header slice counts. Adds model loading once. Excludes external archive decompression, statistical scoring, and machine variability; projection only.')
(O/'EXTERNAL_CASE_LOCK.json').write_text(json.dumps(result,indent=2)+'\n');(O/'EXTERNAL_CASE_LOCK.sha256').write_text(hashlib.sha256((O/'EXTERNAL_CASE_LOCK.json').read_bytes()).hexdigest()+'\n')
print(json.dumps({'selected_n':selected['n'],'estimates':estimates,'MRI_stress_cases':len(mri)},indent=2))
