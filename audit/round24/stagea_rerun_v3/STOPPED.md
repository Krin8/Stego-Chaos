# Round 24 rerun stopped

The corrected Stage A rerun is stopped and must not be resumed from this directory without a fresh space check.

- Stage B v2 had already been stopped after the selection-sidecar variable-shadowing bug documented in `audit/round24/stageb_v2/BUG_STOP.md`.
- The rerun used a new CPU-only map generator, SHA-256 `100c706b3e0d9d6717353392d85391cdcbf145b6959ce72e4a87408075c10820`, under the hashed rerun declaration `3f8644d409f5115036da49b9341312b159b1a721520302f9c1b59968c068484c`.
- The last Stage A free-space record is for `case fold4_W_amos_0152`; the scratch-path measurement was 3.598651885 GiB, below the declared 15 GiB floor. The run did not complete and no Stage A rerun seal was produced.
- There are 20,330 `*.sha256` sidecar files in the partial rerun output tree; this count may include map, receipt, and index sidecars and is not a complete map count. The output is incomplete and not a seal. Preserve it unchanged.
- After the worker exited, a volume-level `df` reported 62 GiB available. The discrepancy between the scratch-path free-space measurement and volume-level available space is UNVERIFIED. The stricter scratch-path reading controls until resolved.
- No labels were opened by the rerun. Stage B v3 did not start; no held-out label was opened.

No further computation was performed after the space-floor stop. The original Stage A v2 seal and all prior outputs remain unchanged.
