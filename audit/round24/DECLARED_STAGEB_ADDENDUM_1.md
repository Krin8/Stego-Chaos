# Round 24 Stage B Addendum 1 — expanded all-slice curves

This addendum records the user's approval to extend the cap for the all-slice curves. The original Round 24 declarations and the Stage A seal remain unchanged.

## Cap and scope

- Extend the total Round 24 wall-clock cap from 48 to **72 hours**, measured from the existing `round24_session.json` start time. Keep the 15 GiB scratch floor. Stop if either is reached.
- Report out-of-fold **all-slice** L1/L2/L3 trajectories for every declared K (16, 32, 48) and snapshot (0, 100, 200, 300, 500, 1000), for both W and R arms, plus the head-off baseline. No extra arm, fit, seed, checkpoint, K-means center, prompt or threshold is introduced.
- Preserve the original fold-local selection rules: use outer-training labels only; select K and snapshot by the equal-weight L1 liver/spleen patient-mean pooled IoU on the declared every-third-slice selection scope; use the already sealed fold-local N1/N2/N3/N-dense identities and temperatures; select each organ's threshold on outer-training every-third-slice data from the sealed grid with the unchanged tie rule. Hash each fold's selection record before opening any held-out label.
- The all-slice curves use those frozen fold-specific selections and identities. They do not cause another setting selection. The selected-configuration all-slice OOF outputs remain the primary advancement readout; the fixed-0.30 row remains secondary and cannot cause advancement.
- All held-out all-slice predictions are generated and globally sealed before any held-out label is opened. No TEST or MRI data are accessed. No further training is authorized or run.

## Label-use order and immutability

The historical TEST-label audit must pass before Stage B label access. Stage B labels are opened only for DEV patients: training-fold members for the declared selection, followed by held-out members for scoring after the corresponding selection record is hashed and the all-slice predictions are sealed. The Stage A seal and all earlier artifacts remain read-only. A bug after a seal requires both affected stages to be rerun under the then-authorized rules.
