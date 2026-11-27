# Round 24 Stage B GPU handoff

Authorized by the user after the three-volume CPU/MPS comparison. For the remaining all-slice inference use Apple MPS for new frozen backbone and residual-head forwards. Retain sealed CPU maps on every third slice. Run the imported cluster assignment, probabilities, morphology and scoring on CPU. Keep existing selections and completed outputs. This changes numerical backend only and permits small differences in newly inferred masks. Record device provenance in the case receipts. Stop on unavailable MPS. The current selection worker continues on CPU. All prior time, disk and cohort limits apply.

Prior inference source SHA-256 2fd60b66020d91634b2434481e11feac3a5b61e639e042a666c7516d8d5e609a
Paired benchmark results SHA-256 53e3224b8016b5f59b321b9c9e058f1618812b4e047ee5c2cc295167f3731e7b
