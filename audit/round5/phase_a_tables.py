from common import *
R=guard();state=read(OUT/'initial_state.json');sd=read(OUT/'sd_recomputations.json');calls=read(OUT/'sd_code_locations.json');mentions=read(OUT/'sd_report_mentions.json')
with (OUT/'SD_CORRECTIONS.md').open('x') as f:
 f.write('# SD audit — new corrections only\n\nAll values below are recomputed from stored patient records; raw masks are not opened. Mean/SD units follow the source. `sd_recomputations.json` gives all observations, patient IDs, means, population SD and corrected sample SD for every recovered group. `sd_report_mentions.json` preserves each report file:line and printed pair. A printed pair without a unique producer and patient-set match remains UNVERIFIED; numerical coincidence does not establish attribution. Algorithmic N1 z-score population SD is unchanged. Across-seed SD is not a patient SD.\n\n| Historical item | Evidence | Old SD (percentage points) | Patient sample SD | Status |\n|---|---|---:|---:|---|\n')
 for arm in ['untrained','frozen']:
  r=next(r for r in read(OUT/'historical_metrics.json') if r['arm']==arm and r['seed']=='0' and r['method']=='F1' and r['resolution']=='224')
  for metric in ['iou','dice']:f.write(f"| VERIFY4 {arm}, seed0 {metric} | {r['source']} / N3/F1/224; historical_metrics.py | {100*r[metric]['population_sd']:.6f} | {100*r[metric]['sample_sd']:.6f} | Per-patient counts recovered |\n")
 f.write('\n## Every located SD call\n\n| File:line | Call | Classification |\n|---|---|---|\n')
 for r in calls:f.write(f"| {r['file']}:{r['line']} | `{r['call'].replace(chr(10),' ')}` | {r['classification']} |\n")
 f.write('\n## Coverage and remaining attribution\n\nScan scope and parse failures: `sd_scope.json`. The full report-occurrence ledger is `sd_report_mentions.json`; the complete corrections table of recoverable per-patient groups is `sd_corrections.tsv`. Reports without stored patient-level observations or without a unique producer link remain UNVERIFIED, not silently repaired. VERIFY4 seed1/seed2 means differ from verify2 stored results; their report SD cannot be corrected using a different run. No historical report has been edited.\n')
with (OUT/'sd_corrections.tsv').open('x') as f:
 f.write('source\tjson_path\tmetric\tpatients\tmean\tpopulation_sd\tsample_sd\n')
 for r in sd:f.write('\t'.join(map(str,[r['file'],r['path'],r['metric'],','.join(r['patient_ids']),r['mean'],r['population_sd'],r['sample_sd']]))+'\n')
with (OUT/'REPO_PROPOSAL.md').open('x') as f:
 f.write('# Repository hygiene proposal — NOT APPLIED\n\nRead-only Git snapshot: initial_state.json. No Git state-changing command was run. Existing dirty source and bytecode were already dirty before this audit. .git logical file bytes: '+str(state['git_bytes'])+'; this does not equal transferable pack size.\n\n| Tracked working-tree path | Bytes |\n|---|---:|\n')
 for size,name in state['largest_tracked']:f.write(f'| {name} | {size} |\n')
 f.write('''\nSuggested ignore patterns, for future review only (adding an ignore does not untrack existing files):
```
**/__pycache__/
**/.cache/
**/torchinductor_*/
.venv*/
Dataset/
**/pytorch_data_dir/
**/weights/
**/*.ckpt
**/*.pth
**/*.pt
**/*.safetensors
logs/wandb/
```
Keep code, configs, provenance, small metadata and reports in Git. Store generated dense feature/prediction arrays in external artifact storage with SHA256 manifests. If binary artifacts truly belong in Git, consider LFS patterns for selected `.npy`, `.npz`, `.bin` and checkpoints only after reviewing existing history and quota; no blanket migration is proposed here. Duplicate reports and font caches account for large tracked working-tree files, but history-object attribution remains UNVERIFIED; no destructive cleanup recommended without a separate inventory.

Proposed tag command, NOT RUN:
```
git tag -a round5-phase-a-audit 6afbd3d0d0d14f12920c93780d85fbcd8d0d306a -m "Source revision audited in round5; dirty working-tree evidence recorded separately"
```
A Git tag names the commit, not the uncommitted audit/source state. Preserve initial_state.json and hashes alongside it.
''')
o=read(OUT/'orientation.json')
with (OUT/'MRI_ORIENTATION.md').open('x') as f:
 f.write('# MRI DICOM orientation audit\n\nProducer: mri_image_audit.py; all per-slice headers in mri_headers.json; all ordering arrays in orientation.json. No masks read. First triplet is direction when column index increases; second when row index increases; physical position projected on their cross product. “Axial exact” uses the declared 1e-4 component tolerance; slight obliquity is flagged without calling it a side reversal.\n\n| Sequence | Patient | Slices | Column-index direction | Row-index direction | Exact axial / dominant | Position order | Duplicates |\n|---|---|---:|---|---|---|---|---:|\n')
 for r in o['series']:f.write(f"| {r['sequence']} | {r['patient']} | {r['slices']} | {r['orientation'][:3]} | {r['orientation'][3:]} | {r['axis_assumption']} / {r['dominant_match']} | {'strictly ascending' if r['record_order_ascending'] else 'FLAG'} | {r['duplicate_positions']} |\n")
print('Phase A tables saved')
