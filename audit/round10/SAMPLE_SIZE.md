# External sample-size / precision planning

Producer: `sample_size.py`; source: `/Users/navneetbavineni/STEGO/audit/round9/PER_PATIENT.csv`; SHA256 `4811559e107dd80495ecf199d43105b6df9ea5ce757d287e8321f4df4534d149`. Frozen V3.1-base448 F1 native rows; 20 existing development patient scores per sequence. No masks opened. Both means and SDs are percentages, so half-widths are percentage points.

Approximation: t(0.975,n−1) × development sample SD / sqrt(n). This is a conventional mean-CI precision estimate, not the exact width of the future percentile bootstrap CI, not a minimum-power calculation, and not a guarantee on a different acquisition cohort. External performance/heterogeneity may differ substantially. MRI four-organ SD uses the per-patient arithmetic mean, preserving within-patient correlation; it is not the mean of organ SDs.

## IOU — approximate 95% CI half-width

|Sequence / endpoint|Development SD|n=10|n=20|n=30|n=50|n=75|n=100|n=150|n=200|
|---|---|---|---|---|---|---|---|---|---|
|CT / liver|2.100|1.502|0.983|0.784|0.597|0.483|0.417|0.339|0.293|
|T1DUAL / liver|12.496|8.939|5.848|4.666|3.551|2.875|2.479|2.016|1.742|
|T1DUAL / right_kidney|19.072|13.643|8.926|7.121|5.420|4.388|3.784|3.077|2.659|
|T1DUAL / left_kidney|17.673|12.642|8.271|6.599|5.023|4.066|3.507|2.851|2.464|
|T1DUAL / spleen|14.412|10.309|6.745|5.381|4.096|3.316|2.860|2.325|2.010|
|T1DUAL / four_organ_mean|8.501|6.081|3.979|3.174|2.416|1.956|1.687|1.372|1.185|
|T2SPIR / liver|13.064|9.346|6.114|4.878|3.713|3.006|2.592|2.108|1.822|
|T2SPIR / right_kidney|18.549|13.269|8.681|6.926|5.271|4.268|3.680|2.993|2.586|
|T2SPIR / left_kidney|14.533|10.396|6.801|5.427|4.130|3.344|2.884|2.345|2.026|
|T2SPIR / spleen|17.043|12.192|7.976|6.364|4.844|3.921|3.382|2.750|2.376|
|T2SPIR / four_organ_mean|9.872|7.062|4.620|3.686|2.806|2.271|1.959|1.593|1.377|

## DICE — approximate 95% CI half-width

|Sequence / endpoint|Development SD|n=10|n=20|n=30|n=50|n=75|n=100|n=150|n=200|
|---|---|---|---|---|---|---|---|---|---|
|CT / liver|1.242|0.889|0.581|0.464|0.353|0.286|0.246|0.200|0.173|
|T1DUAL / liver|10.660|7.625|4.989|3.980|3.029|2.453|2.115|1.720|1.486|
|T1DUAL / right_kidney|25.014|17.894|11.707|9.340|7.109|5.755|4.963|4.036|3.488|
|T1DUAL / left_kidney|19.992|14.302|9.357|7.465|5.682|4.600|3.967|3.226|2.788|
|T1DUAL / spleen|19.985|14.296|9.353|7.462|5.680|4.598|3.965|3.224|2.787|
|T1DUAL / four_organ_mean|11.311|8.092|5.294|4.224|3.215|2.603|2.244|1.825|1.577|
|T2SPIR / liver|12.855|9.196|6.016|4.800|3.653|2.958|2.551|2.074|1.792|
|T2SPIR / right_kidney|20.808|14.885|9.738|7.770|5.913|4.787|4.129|3.357|2.901|
|T2SPIR / left_kidney|17.146|12.266|8.025|6.402|4.873|3.945|3.402|2.766|2.391|
|T2SPIR / spleen|19.382|13.865|9.071|7.237|5.508|4.459|3.846|3.127|2.703|
|T2SPIR / four_organ_mean|11.256|8.052|5.268|4.203|3.199|2.590|2.233|1.816|1.569|

USER must choose and freeze the sample-size/precision requirement before any external prediction. No target or minimum n is inferred from these development estimates.
