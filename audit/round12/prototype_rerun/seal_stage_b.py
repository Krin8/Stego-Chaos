from pathlib import Path
import json, hashlib,datetime
d=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files='''DECLARED.md DECLARED_AMENDMENT.md STAGE_A_SEAL.json STAGE_A_VERIFICATION.json STAGE_A_INPUT_HASHES.json LABEL_USE_LEDGER_STAGE_A.json STAGE_B_STAT_20261104T003903Z.json STAGE_B_INTEGRITY_PASS.json MASK_OFFLINE_RECEIPT_20261104T003059Z.json DRIVE_MATERIALIZE_20261104T002647Z.json MASKS_PENDING.txt mask_integrity_opens.jsonl mask_score_opens.jsonl LABEL_USE_LEDGER.json score_stage_b.py stage_b_integrity.py reduce_stage_b.py report_stage_b.py seal_stage_b.py calibration.py commands.txt stage_b_counts.npz native_patient_scores.csv oof_patient_scores.csv paired_CT.json cv_results.json FINAL_CHECKS.json FROZEN_V32.json FROZEN_V32.md FROZEN_V32.diff FROZEN_V32.sha256 ../EAGLE_SUMMARY.md ../CT_VALIDATION_LEDGER.md ../offline_recovery/tree_verification.json ../offline_recovery/scoring_input_reads.jsonl ../../round9/FROZEN_V31.md ../../round9/AMENDED_FOLDS.json'''.split()
m=d/'FINAL_MANIFEST.json'
with m.open('x') as f:json.dump(dict(sealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files={s:digest(d/s) for s in files},external_data_accessed=False),f,indent=2)
h=digest(m)
with (d/'FINAL_MANIFEST.sha256').open('x') as f:f.write(h+'  FINAL_MANIFEST.json\n')
with (d/'ROUND12.md').open('a') as f:f.write('\nFinal evidence manifest SHA-256: '+h+'\n')
report=d/'ROUND12.md'
with (d/'ROUND12_FINAL.sha256').open('x') as f:f.write(digest(report)+'  ROUND12.md\n')
for s,v in json.loads(m.read_text())['files'].items():assert digest(d/s)==v,s
print(h)
