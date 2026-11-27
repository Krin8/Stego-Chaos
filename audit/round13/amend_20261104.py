from pathlib import Path
import datetime,hashlib,json,shutil
O=Path(__file__).resolve().parent
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
H=O/'history_before_mri_stress_amendment';H.mkdir(exist_ok=False)
for n in ['MANIFEST.json','MANIFEST.sha256','DECLARED_EXTERNAL.md','FROZEN_EXTERNAL.md','DECLARATION_MANIFEST.json','DECLARATION_MANIFEST.sha256','READINESS.md','LABEL_USE_LEDGER.json']:
 shutil.copyfile(O/n,H/n)
text='''\n\n# User-approved resumption amendment — UTC STAMP

This amendment is recorded after the metadata-only stop and before any external pixel read, header read, timing or prediction. It supersedes conflicting original stop/licence/archive-read rules only as follows. Earlier declaration identities are preserved under history_before_mri_stress_amendment/.

1. Hydrate and read only the local extracted AMOS readme.md (not a label); report per-case sequence, phase and acquisition-plane information. No other download/network/install is authorized.
2. Record verbatim licence statements from the user and local sources in LICENCE.txt. Working restriction: attribution, non-commercial, share-alike; no data or derived-mask redistribution planned. This is a conservative working assumption, not a resolved legal interpretation or independently verified paper quote.
3. Recompute metadata CSV MD5 against524fdc33d32ca06b37ae4b5ff4ddf5f4 and whole local amos22.zip MD5 against67717b2a483ac0744c89c3016b7aaef7 (DOI10.5281/zenodo.7262581). Stop on any mismatch. Whole-archive hashing is specifically authorized: archive opaque bytes include compressed label members, but no label member may be decompressed, interpreted or separately hashed. Report this exception explicitly, not as zero archive reads. Record SHA256 alongside MD5. Use local stored official metadata; no network.
4. CT proceeds under the declared public-label, fixed random sampling and runtime rules.
5. AMOS MRI is now a SEQUENCE-UNKNOWN STRESS TEST, not the primary MRI external evaluation. No sequence is inferred from appearance. Eligible cases have public training/validation label paths and header/affine axial plane under the inherited2.5-degree near-cardinal rule. Determine stored slice normal from the third native voxel axis, record full affine/axis angles, reject non-axial/unsupported geometry and list IDs/reasons. This is a header-based plane proxy, not proof of original acquisition plane if a volume was previously resampled; disclose that limitation. Do not exclude by image appearance or organ prediction. Stop if fewer than10 qualify.
For EVERY eligible MRI case run both frozen settings as separate labelled routes, no per-scan selection: T1 route with T1 template/preprocessing,scale0.5,threshold0.30; T2 route with T2 template/preprocessing,scale0.5,threshold0.40. Preserve all original MRI comparisons: B1-T1/B2-T1 at0.5/0.30 and B1-T2/B2-T2 at0.5/0.40; B3-T1/B3-T2 defaults1/0.50. B2 has shifts. Paired B1-B3 CIs per route, all cases, no choice between routes. Settings are not claimed to match acquisition sequence. True sequence-specific primary external MRI remains unavailable. Image-only montage smallest3 eligible MRI IDs; both route interpretations disclosed. No predictions on external data this readiness round.
6. Header-only census may read NIfTI fixed headers (no pixel arrays). Raw image member CRC/size verification against the validated official archive may read eligible image bytes without decoding pixels, to establish extracted identity. Do not open or decode label members, test images or unlabeled images. Reading the ZIP directory is permitted as archive metadata for this identity check; no label-payload reads except the whole opaque checksum above.
7. Frozen arms and all remaining steps/metrics unchanged. Ask before external run. Preserve the original no-label rule, with zero external label files opened/decoded; separately report opaque archive-byte access. No new selection from external information.
'''.replace('STAMP',stamp)
for n in ['DECLARED_EXTERNAL.md','FROZEN_EXTERNAL.md']:
 with (O/n).open('a') as f:f.write(text)
(O/'LICENCE.txt').write_text('''User-supplied licence statements (verbatim, received before external pixels):
Zenodo CC BY 4.0
dataset.json CC BY-SA 4.0
AMOS paper CC BY-NC-SA

Local official Zenodo JSON literal: "cc-by-4.0".
Local extracted dataset.json literal: "CC-BY-SA 4.0".
Paper statement is user-supplied; exact paper text/version has not been independently verified in this round. No web lookup performed.
Working assumption as instructed: attribution, non-commercial, share-alike. No redistribution of data or derived masks is planned. This does not resolve the conflicting licences or assert that all statements govern the same material.
''')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m={'timestamp_utc':stamp,'external_pixel_reads_before_amendment':0,'external_label_file_opens_before_amendment':0,'supersedes_declaration_sha256':sha(H/'DECLARED_EXTERNAL.md'),'supersedes_freeze_sha256':sha(H/'FROZEN_EXTERNAL.md'),'files':{n:sha(O/n) for n in ['DECLARED_EXTERNAL.md','FROZEN_EXTERNAL.md','LICENCE.txt','amend_20261104.py']}}
(O/'DECLARATION_AMENDED_MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n');(O/'DECLARATION_AMENDED_MANIFEST.sha256').write_text(sha(O/'DECLARATION_AMENDED_MANIFEST.json')+'\n')
print(json.dumps(m,indent=2))
