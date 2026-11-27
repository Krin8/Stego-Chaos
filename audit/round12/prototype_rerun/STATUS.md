# Round 12 prototype rerun — stopped at input availability

Updated UTC: 2026-11-03T22:39:21.020398+00:00

Approved teacher scope: refit K8 and N3 independently within each outer fold using only its 16 training patients.

New amendment SHA-256: e454ccb304c519c16d76e34e30d75e604e26b3b514de29d2e148dae678e70a22

Input gate FAILED: 16 unique required files are online-only. The raw registry has 29 entries for these files because the local alias and physical Drive path name the same files. No file is missing. No download attempted.

No new inference, fit, prediction, score, or label read occurred. No external data accessed. Earlier artifacts and the original declaration hash are unchanged. Both stages remain pending and must run fresh once availability passes.

## Online-only files

- `audit/round5/phaseB/V12_features.npy`
- `audit/round5/phaseB/mri/T1DUAL/original/V12_features.npy`
- `audit/round5/phaseB/mri/T2SPIR/repaired/V12_features.npy`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/1/T1DUAL/DICOM_anon/InPhase/IMG-0004-00048.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/19/T2SPIR/DICOM_anon/IMG-0024-00007.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/20/T1DUAL/DICOM_anon/InPhase/IMG-0027-00020.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/20/T1DUAL/DICOM_anon/InPhase/IMG-0027-00026.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/3/T2SPIR/DICOM_anon/IMG-0002-00011.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/3/T2SPIR/DICOM_anon/IMG-0002-00012.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/38/T2SPIR/DICOM_anon/IMG-0022-00021.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/5/T1DUAL/DICOM_anon/InPhase/IMG-0016-00010.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/8/T1DUAL/DICOM_anon/InPhase/IMG-0034-00070.dcm`
- `src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets/MR/8/T2SPIR/DICOM_anon/IMG-0031-00020.dcm`
- `src/pytorch_data_dir/preprocessed_v2/val/images/CT_30_0135.png`
- `src/pytorch_data_dir/preprocessed_v2/val/images/CT_30_0198.png`
- `src/pytorch_data_dir/preprocessed_v2/val/images/CT_8_0012.png`

## Resume

Make the listed files available offline in Google Drive, then run a fresh metadata-only availability check into a newly named receipt (preserve this check). Stop again if any input is unavailable. Verify input content hashes against the earlier seals before using them. Preserve the new amendment hash and do not open labels until the combined fresh Stage A predictions are sealed.
