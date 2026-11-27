# Final integrity qualification

Producer: qualify_integrity.py; inputs integrity_final.json and phaseB/source_provenance.json.

The final snapshot comparison found no size, modification-time or mode changes, and no missing paths, among pre-existing files outside `.git`. It did find 27,141 `.git/objects/` modification-time changes (all sizes and modes unchanged), and one missing internal `.git/refs/codex/turn-diffs/captures/.../base` reference. The Git revision is unchanged. The cause of these Git-internal changes is UNVERIFIED; equal object sizes do not establish identical object contents. The audit issued no Git mutation command and did not repair or restore Git internals.

All 12 explicitly recorded Phase-B source/dependency SHA-256 hashes still match. The final content-hash recheck of named entries in five earlier seals is in prior_seal_verification_final.json. Unlisted files have metadata evidence only, not a blanket content hash. This replaces any overbroad claim that every Git file remained unchanged. Earlier Phase-A checks remain historical snapshots.
