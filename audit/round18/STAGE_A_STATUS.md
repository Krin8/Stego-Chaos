# Round 18 Stage A status

The declaration hash is verified as `0e560516d3f1075afb1b7c7dda7cd6c4bb162d4a8654352df982eeb7a35f540e`.

The valid image-only V12 timing used the local scratch BiomedCLIP copy, with network access explicitly disabled. It processed 20 slices in 2.311287916 seconds, or 0.115564396 seconds per slice. The projection for 6,768 every-third development slices is 782.139831 seconds (0.217261064 hours), below the six-hour limit. The invalid first timing attempt emitted an offline warning while loading the model and is excluded from the result.

The V12 feature extraction completed for all 128 DEVELOPMENT cases and 6,768 every-third slices. Whole-frame and declared ROI caches are float16 arrays with shape `[N, 784, 768]`. The feature manifest reports zero label opens and zero TEST cases. Its copied audit hash is recorded in `V12_FEATURE_MANIFEST.sha256`; the manifest content hash is `135521d120f699ff8bd97998daf77e0b6a33f8aaaeeb507ed755d1b1df57dcb3`.

Scratch usage after extraction was approximately 15 GiB, with approximately 77 GiB free. The declared 15 GiB free-space floor remained satisfied.

This receipt seals extraction only. K-means and dense-map candidate predictions, Stage B selection, scoring, and the optional spleen teacher remain to be completed under the unchanged declaration. No DEV, TEST, or MRI label was opened.
