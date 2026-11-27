# Round 10 — cohort information required

Status: **NOT READY** for the single external run.

The supplied Round 10 request leaves `COHORT_ROOT` as a placeholder. No external cohort path has been supplied, so its presence, readability, identity and licence are UNVERIFIED. No cohort has been selected or inferred.

## Required from the user

- `COHORT_ROOT`: the absolute path to the external MRI cohort, or explicitly `not on disk`.
- Cohort name and exact version/release.
- Official source URL and documentation location.
- Local licence file path (or official licence URL if not available locally).
- If available, the original archive path and checksum, and the documentation describing sequence types, organ label codes, kidney laterality and annotation completeness.

If the cohort is not on disk, downloading it requires separate user authorization. No download has been attempted.

## Work stopped at the required prerequisite

The request says to stop after this file when the cohort is unavailable or unreadable. With its location unspecified, readiness cannot be established. No declaration, census, conversion, scoring, or external inference has been run. The frozen contract and all earlier artifacts remain unchanged. No state-changing Git commands were run.

## Label-use ledger

- External image pixel reads: **0**.
- External label file reads: **0**.
- CHAOS mask/label file reads: **0**.
- External inference runs: **0**.

These counts describe actions in this Round 10 turn only.

## UNVERIFIED

Cohort availability and identity; licence permissions; sequence eligibility; patient counts and minimum sample requirement; label completeness and compatibility; orientation; converter applicability and regression tests. All remain pending the information above.
