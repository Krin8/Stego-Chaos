# Round 24 Addendum 2 — user authorization to launch after preflight

The original `DECLARED.md` and `DECLARED_AMENDMENT_1.md` remain unchanged. This addendum records the user's instruction “start it” after reviewing the prelaunch report and its failed checks, before any Round 24 optimizer step or label read.

## Explicitly authorized deviation

The preflight's post-normalization initialization check did not meet the declared `1e-6` bound: W max-absolute difference was `0.0001540184`; R was `0.0001749396`. The user authorized starting the declared training despite this failed check. The tolerance is **not** changed and the check is **not** retrospectively marked as passed. The run and all derived results will be marked as exploratory and nonconforming to the original init gate; this known difference must be considered when interpreting batch-zero and trained-head results. The exact-zero residual and bitwise pre-normalization checks remain required.

## Loss behavior carried forward unchanged

Preflight found zero sampled negative pairs with `A > negative_shift` in both W and R. The user authorized starting the existing declared arms; this does not authorize a new arm or a loss change. Keep the declared correspondence formula, shifts, clamp, coefficients, negatives, and sampling unchanged. Report the negative term as having no attractive entries in the preflight sample; do not claim it contributes repulsion there.

## Scope

No other parameter, fold, seed, feature, head, loss term, naming rule, selection rule, threshold, scoring scope, or advancement criterion changes. No label is authorized for training. Training remains label-free; labels are only for the already declared training-fold selection and held-out scoring. TEST and MRI remain excluded. Seed 1 remains unauthorized.

This addendum authorizes only the Round 24 seed-0 W and R runs already declared. Stop on any new code/parity error, scratch-space floor breach, or 12-hour runtime limit.
