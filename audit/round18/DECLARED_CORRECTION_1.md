# Round 18 implementation fidelity correction

Recorded before corrective extraction and before any Round 18 label scoring.
The original DECLARED.md and existing extraction manifest remain unchanged.

The existing V12 ROI extraction used a 5x5 square opening and omitted the
largest body component. Round 17 instead used a radius-5 disk opening and
4-connected largest component before hole filling. The metadata-only fidelity
audit found 6593 differing ROI rectangles among 6768 slices, across all 128
development cases. This is an implementation defect, not a new experimental
arm. Existing ROI features are superseded and must not enter any readout.
Corrective extraction uses the hash-verified Round 17 saved rectangles exactly.
Whole-frame files have verified hashes and matching Round 16 crop boxes; they
may be reused after a fresh feature-path parity check. Existing outputs are
preserved. No scores have been generated in this round.

The following clarify the user's original specification where the original
declaration described it incorrectly; they do not introduce extra arms:

- ROI K-means N2 geometry uses ROI coordinates, as requested, not coordinates
  transformed back into the original body box. Liver precedes spleen; the
  remaining anatomical/HU rules are unchanged.
- Dense scale and threshold selection is per organ, on outer-training cases
  only. Unconditional liver/spleen scores contribute equally where both organs
  are present in an arm; abstentions are zero and are never omitted.
- Part C eligibility includes every declared label-free spleen arm, including
  K-means, not only dense maps. The >=40 OOF spleen gate is unchanged. Any final
  teacher's arm/configuration is chosen using only its outer-training cases;
  the case's own labels cannot choose its teacher. Ties first use declared
  configuration preferences, then the stable declared arm order (global
  K-means, ROI K-means, D1, D1-shift, D2, D2-shift). All results are reported.

All other grids, folds, seeds, frozen sources, no-training/network rules, and
TEST/MRI exclusions remain unchanged. Full Stage A sealing still precedes
label scoring. An extraction-only feature manifest is not a Stage A seal.

Corrective extraction and dense-map preparation reuse frozen function/class
bodies without executing earlier scripts' top-level code. A runtime guard
blocks network, online-only files, label paths, unapproved archive members,
and writes outside Round 18. Large files remain under the designated scratch.
Every completed output unit is hash-bound; incomplete units are excluded.
