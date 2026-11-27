# Round 16 amendment — user decision

Recorded UTC: 2026-11-10T20:30:50.715250+00:00

Before feature extraction. Preserve DECLARED.md hash. Scratch is ~/stego_scratch/round16 on internal disk, outside Drive and /tmp. Round15 gate requires >=36 GiB immediately free; stop if unmet.

HU window FIXED [-150,250] for all folds/organs. K grid 8/12/16 and threshold grid .50/.40/.30/.25/.20/.15/.10 only.

Fit Kmeans on a fixed uniform sample without replacement of 1,000,000 body patches from every-third-slice training images per fit; use all available patches if fewer, reporting this. Sample seed 20261111 + 1000*outer_fold + inner_fold (outer final fit inner_fold=0; inner fits 1..4). Use the same sample for all K in a given fit. No heldout patches in sampling. Assign all patches on all inference slices. Account for inner and outer fits, naming, all-slice extraction/prediction, hashing and copying in Stage A runtime estimate. Time 20 B12 slices and first-fold Kmeans fit; stop and ask if projected Stage A exceeds 12 hours.

Before Stage B, inventory all earlier AMOS label-access ledgers/logs, counts by DEVELOPMENT/TEST; stop if any TEST case has a documented prior label open. Report missing/unreadable evidence.

Stage A seals features, fits, naming and ALL candidate OOF teacher masks before labels. Final selected teacher masks assembled/sealed after training-fold-only selection as explicitly approved by user. No own-case label influence. No external inference/training added.
