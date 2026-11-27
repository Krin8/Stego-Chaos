# User clarification amendment — before replacement predictions and scoring

Timestamp: 2026-10-13T02:12:04.865399+00:00

The user answered the pending question: organ-only means a vocabulary restricted to liver, spleen and kidney. Keep the existing M1 sentence wording for each of these three words; change only the competing vocabulary. CT retains the train-16 fits, with separate train/validation reports.

The earlier bare-15 interpretation was stated and executed while the clarification was pending. Those predictions remain preserved under organ-only.npy, but are superseded and will NOT be scored or used for selection. index_final.json will point the reported organ-only arm to organ3.npy. The declaration and original parameters remain unchanged as historical records; this amendment and ACTIVE_PARAMETERS.json take precedence for this arm only. No Round8 segmentation scores have been computed or seen. The earlier accidental access to prior label-derived metadata remains disclosed; it did not motivate this user-requested clarification.

## T1DUAL restricted prompts, verbatim

- an axial T1-weighted in-phase MRI image of the abdomen showing the liver
- an axial T1-weighted in-phase MRI image of the abdomen showing the spleen
- an axial T1-weighted in-phase MRI image of the abdomen showing the kidney

## T2SPIR restricted prompts, verbatim

- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the liver
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the spleen
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the kidney

