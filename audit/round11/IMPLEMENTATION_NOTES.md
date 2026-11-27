# Implementation corrections

Header census attempt 1 stopped before writing results: anonymized PatientID was empty, so integer sorting failed. Attempt 2 groups by the documented CHAOS directory patient ID plus SeriesInstanceUID, retaining the raw header PatientID. No labels, pixels or segmentation scores were opened; no methodological rule changed. The first access ledger is retained.
