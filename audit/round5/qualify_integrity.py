from common import *
j=read(OUT/'integrity_final.json');initial=read(OUT/'initial_state.json');non_git=[r for r in j['changed'] if not r['path'].startswith('.git/')];missing_non_git=[p for p in j['missing'] if not p.startswith('.git/')]
hashes=read(OUT/'phaseB/source_provenance.json')['files'];bad=[]
for name,h in hashes.items():
 p=Path(name) if name.startswith('/') else ROOT/name
 if sha(p)!=h:bad.append(name)
out=dict(original_files=j['checked_original_files'],non_git_metadata_changes=non_git,non_git_missing=missing_non_git,git_metadata_changed=len(j['changed'])-len(non_git),git_missing=[p for p in j['missing'] if p.startswith('.git/')],git_changes_are_mtime_only=all(r['before'][0]==r['after'][0] and r['before'][2]==r['after'][2] for r in j['changed']),revision_unchanged=j['revision_unchanged'],dependency_hashes_checked=len(hashes),dependency_hash_mismatches=bad,cause_of_git_internal_changes='UNVERIFIED; no Git mutation command issued by the audit. Object content identity was not inferred from equal size. Scientific files are separately checked.')
dump(OUT/'integrity_qualified.json',out)
assert not non_git and not missing_non_git and not bad and j['revision_unchanged']
text='''# Final integrity qualification

Producer: qualify_integrity.py; inputs integrity_final.json and phaseB/source_provenance.json.

The final snapshot comparison found no size, modification-time or mode changes, and no missing paths, among pre-existing files outside `.git`. It did find 27,141 `.git/objects/` modification-time changes (all sizes and modes unchanged), and one missing internal `.git/refs/codex/turn-diffs/captures/.../base` reference. The Git revision is unchanged. The cause of these Git-internal changes is UNVERIFIED; equal object sizes do not establish identical object contents. The audit issued no Git mutation command and did not repair or restore Git internals.

All 12 explicitly recorded Phase-B source/dependency SHA-256 hashes still match. The final content-hash recheck of named entries in five earlier seals is in prior_seal_verification_final.json. Unlisted files have metadata evidence only, not a blanket content hash. This replaces any overbroad claim that every Git file remained unchanged. Earlier Phase-A checks remain historical snapshots.
'''
(OUT/'FINAL_INTEGRITY_NOTE.md').write_text(text)
p=OUT/'ROUND5.md';t=p.read_text();t=t.replace('No Git state changes.','No Git mutation commands. Final Git-internal metadata differences are disclosed in FINAL_INTEGRITY_NOTE.md.')
t=t.replace('Final unchanged-file check: integrity_final.json; prior content-hash checks: prior_seal_verification.json. No earlier sealed artifacts were overwritten.','Final check: integrity_final.json, qualified by FINAL_INTEGRITY_NOTE.md and integrity_qualified.json. Prior sealed-content rechecks: prior_seal_verification_final.json. Scientific-file metadata is unchanged; Git-internal metadata is not fully unchanged.')
t+='\n## Final integrity qualification\n\nSee FINAL_INTEGRITY_NOTE.md: zero changed or missing pre-existing scientific-file paths; all 12 recorded dependency hashes match. Git revision unchanged, but 27,141 Git object timestamps differ and one internal capture reference is absent. Cause UNVERIFIED. No restoration or Git mutation was attempted. Earlier sealed scientific outputs are checked separately by content hash in prior_seal_verification_final.json.\n';p.write_text(t)
print(json.dumps(out))
