# Round 16 declaration

AMOS DEVELOPMENT only, liver primary and spleen separately. Round15 TEST locked and excluded from every operation; preserve all previous artifacts. No training, downloads or installs; MRI/EAGLE/EiCue paused. Verify Round15 declarations and split hashes before execution. All development patients have informed design choices; results exploratory.

User-approved sequence: Stage A opens images only, fits on every third whole-volume slice (offset zero), infers every slice, generates and seals ALL candidate predictions. Stage B selects configurations using only training-fold labels and assembles final OOF teachers from sealed candidates, then seals selected teachers. Each case's own labels are excluded from its teacher's fitted components and threshold/configuration selection.

Original requested grids: window [-150,250], [-100,240], [-200,300]; K 8/12/16; per-organ F1 threshold .50/.40/.30/.25/.20/.15/.10. Amendment supersedes window grid. Body mask, crop, orientation, B12 extraction, 448 input and F1 remain frozen. Kmeans shared between organs.

Five outer patient-group folds, seed 20261111, Round15 metadata groups kept intact; four inner group folds for configuration selection. Every inner fit excludes its inner validation group as well as outer heldout groups. K selection maximizes equal-weight liver/spleen inner OOF patient-mean pooled IoU; thresholds per organ chosen on inner OOF training-patient results only. Ties prefer K8 then smaller K; thresholds prefer nearest .30, then higher threshold. No grid extension.

Liver N1/N2/N3 as frozen. Spleen N1 prompt 'an axial CT image of the abdomen showing the spleen' among same organ words; N2 image-right/patient-left and posterior half, mean HU [30,200], largest eligible cluster excluding liver. N3 agrees or abstains to empty. Liver named before spleen. Stop if sealed orientation ambiguous.

Baseline refits K8/temperature only on respective training folds with fixed window [-150,250] and .30 threshold for both organs. Report per-case pooled native IoU/Dice, mean/sample SD, unconditional and nonempty conditional scores, abstention counts, configurations and grid edges; paired bootstrap 99% CI, 10000 resamples, seed 20261111. Primary all slices; empty-GT slice counts and FP pixels. Diagnostic label-optimal naming comparisons only in Stage B. If spleen abstains >30% of fits or OOF IoU <40%, report failure and recommend, do not run, dense text maps.

Record every label read. Stage A zero, Stage B DEVELOPMENT only, TEST zero. Bug after seal requires rerunning both stages. No inference until prerequisites and timing gates pass. Ask before any training.
