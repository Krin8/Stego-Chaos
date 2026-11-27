"""Build the frozen parity-stop report from saved comparisons, never opening labels."""
from pathlib import Path
import hashlib,json,time,shutil
d=Path(__file__).resolve().parent
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,obj):(d/name).write_text(json.dumps(obj,indent=2)+'\n')
r=json.loads((d/'PARITY.json').read_text())
v=r[-1];assert v['unequal_float32_words'] or v.get('mismatched_patches',0) or not (v['sample_match'] and v['sample_ids_match'])
assert not any(k.exists() for k in d.glob('SELECTION*.json'))
space=[json.loads(l)['free_GiB'] for l in (d/'SPACE.jsonl').read_text().splitlines()]
save('LABEL_USE_LEDGER.json',dict(DEV_label_member_opens=0,TEST_label_member_opens=0,MRI_label_member_opens=0,TEST_features_opened=0,actual_label_members=[],stage='image-only parity gate'))
paragraph=(f"The refit differed in {v['unequal_float32_words']:,} of 36,864 float32 centre coordinates. Maximum absolute coordinate difference was {v['max_abs_center_difference']:.12g}." if v['unequal_float32_words'] else 'The centre arrays were bitwise identical.')
if 'first_failing_case' in v:paragraph+=f" The first hard-map mismatch occurred in {v['first_failing_case']}, with {v['mismatched_patches']} differing assignments out of {v['total_patches']} patches."
if v['sample_match'] and v['sample_ids_match'] and v['unequal_float32_words']:paragraph+=' Both the sample indices and the exact fit input matched their original SHA-256; the first measured divergence is at the fitted centres. The specific numerical cause is unverified.'
table='\n'.join('| {fold} | {seed} | {sample_ids_match} | {sample_match} | {unequal_float32_words} | {maps_matched} | {fit_seconds:.2f} |'.format(**row) for row in r)
(d/'REPORT.md').write_text(f"""# Round 26 | stopped at K=48 parity

The image-only replay failed the declared bitwise gate in outer fold {v['fold']}. {paragraph} The comparison used the imported Round 24 fit implementation; no tolerance or configuration was changed.

| Fold | Seed | Sample IDs hash match | Sample tensor hash match | Different centre words | Hard maps matched before stop | Fit seconds |
|---|---:|---|---|---:|---:|---:|
{table}

Sealed centre SHA-256: `{v['ref_center_sha256']}`. Refit: `{v['new_center_sha256']}`. See PARITY.json, the original Round 24 v3 map index and the preserved local fit receipts. Runtime projection was 6–12 hours within the 24-hour cap. Wall time to the stop report: {(time.time()-(d/'DECLARED.md').stat().st_mtime)/60:.2f} minutes. Minimum observed pre-unit free space: {min(space):.2f} GiB. Partial outputs in ~/stego_scratch/round26 are preserved. A preflight list/set type error was corrected before sampling or fitting.

## Scope of the stop

No larger-K fit, selection, assembly or diagnostic evaluation was run. No model was trained. DEV, TEST and MRI label member opens were zero. No TEST features were accessed. Earlier scores remain the results of their original rounds. UNVERIFIED: any untested K48 fold/map, larger-K headroom, bracket status, new combined-pipeline metrics and error anatomy. The integrity digest for MANIFEST.json is in MANIFEST.sha256.
""")
save('MANIFEST.json',{str(p.relative_to(d)):sha(p) for p in sorted(d.rglob('*')) if p.is_file() and not p.name.startswith('MANIFEST')})
(d/'MANIFEST.sha256').write_text(sha(d/'MANIFEST.json')+'  MANIFEST.json\n')
