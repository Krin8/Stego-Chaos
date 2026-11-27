# Round 15 declaration — stopped at disk gate

AMOS CT liver only. Setup only. No inference, training, downloads, installs, external label reads, or MRI label/prediction access. Earlier artifacts are read-only. EAGLE/EiCue paused.

Before any case list is built, hash this declaration. Metadata census will use existing local documentation only; nonlocal inputs must be reported without hydration. Restrict eligible CT to 512x512; other sizes are locked-size-shift and listed only. Reconcile all existing CT label-open records, including Round 13 Stage B and Round 14; previously opened cases belong to development. Ambiguous access history excludes a case from the never-opened test pool.

Group exact matches of available site, scanner, manufacturer, age, sex, spacing and dimensions; represent missing fields explicitly, never infer patient identity. True patient identity remains UNVERIFIED. Any group containing a previously opened case is development-only.

Proposed locked test: exactly 80 never-opened eligible cases, seed 20261111, stratified by documented site/scanner (missing is an explicit stratum), retaining whole metadata groups. If exact group-safe allocation is infeasible or provenance is insufficient, stop for clarification; never split a group or silently change test size. Case lists and split manifest have NOT been built.

Future development-only design: 5 outer group folds and 4 inner group folds, shuffle seed 20261111; all fitting, naming and parameter selection restricted to training folds. Development choices eligible for re-selection: K, CT window, probability thresholds and naming rules. Their candidate grids must be declared and hashed in a later amendment before any inference or scoring; no candidate grid selected in this setup. Primary objective: patient-pooled liver IoU averaged over patients; Dice secondary. Locked test stays closed until a later frozen pipeline declaration. CHAOS-frozen A1-A5 remain the transfer baseline, with historical AMOS scores labelled development history.

Read label dictionary only from dataset.json documentation. Cache plan: B12 28x28x768 fp16 only, compare all axial slices with every third slice over the whole volume. An organ-bearing range generally requires labels and is not authorized here; no such range may be derived from mask content. Use existing image slice metadata only. Reuse Round 13 scorer unchanged; plan synthetic regression only. Ask before inference.

Disk gate: STOP and ask if free disk is below 100 GB. This gate failed before census, case lists, split construction or label access. No large scratch files were created. Local scratch outside Drive and hash-verified final copy are required for future large outputs.
