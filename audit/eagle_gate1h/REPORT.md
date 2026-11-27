## Verified conclusion

Gate1H fails. Segment voting lowers both hard and F1 patient-mean IoU for both primary candidates. Neither candidate improves even one of the16 patients after F1, so validation remains closed. All sensitivities also score below the unvoted F1 baseline; they were not eligible for selection.

Train16 baseline hard IoU/Dice: 69.4209% / 81.9110%. Baseline F1: 78.9260% / 88.1890%. These are training scores, not replacements for historical validation70.83/77.96.

### Failure mechanism and spill

V2_8, tau0.5: F1 IoU 71.8143%, Dice 83.5564%, delta -7.1117 points; improved 0/16. Across224 pixels, FP change -13880, FN change +527112. FP increased on 486 slices, FN increased on 1462 slices. Source: train_scores.json; calculations finalize.py -> verification.json.
Worst five native final-mask pixel counts: slice84=0, slice85=0, slice86=0, slice87=0, slice88=0. Saved segment gate counts and maximum soft fields: verification.json. These slices were selected by lowest votedF1 IoU, tie global index, as declared; ties all happen to be patient1, so the panels are not a representative cohort sample.
V5_4, tau0.5: F1 IoU 72.3538%, Dice 83.9354%, delta -6.5722 points; improved 0/16. Across224 pixels, FP change -39798, FN change +506426. FP increased on 334 slices, FN increased on 1555 slices. Source: train_scores.json; calculations finalize.py -> verification.json.
Worst five native final-mask pixel counts: slice83=0, slice85=0, slice86=0, slice87=0, slice88=0. Saved segment gate counts and maximum soft fields: verification.json. These slices were selected by lowest votedF1 IoU, tie global index, as declared; ties all happen to be patient1, so the panels are not a representative cohort sample.

The net failure is loss of liver recall, not a net increase in spill: both candidates reduce false-positive pixels but add substantially more false-negative pixels. Coarse cue segments mix liver-seeded patches with other patches; voting and averaging can erase spatially localized evidence, and thresholding can remove the remaining region. The five worst examples yield empty final masks even where the original F1 retained liver. The figures show broad cue regions crossing the liver boundary; specific other-organ identity remains UNVERIFIED with binary liver labels. Slice-level spill increases still occur and are counted above. This is an observed failure of the declared voting rule, not evidence for another untested rule.

### Verification and execution history
All1869 prediction hashes match the pre-scoring seal. Protocol and run-script hashes match execution_seal_v2. Scoring ledger contains exactly1869 training rows and zero validation rows. No validation directory was created. Shared Gate0 test cues matched bitwise. Baseline per-slice K8 assignments and F1 outputs matched the original implementation during prediction. These checks are in run.py assertions, train_parity.json, train_seal.json, execution_seal_v2.json and verification.json.
The first attempt was stopped while waiting on a cloud-only centres file, before predictions or labels. The restart used a SHA-identical existing local copy, recorded in TRANSPORT_AMENDMENT.md. The model-construction warning about random initialization occurs before the explicit strict local weight load in src2/backbone.py; the extractor runs only after that load succeeds. No head was instantiated or trained.

### Label-use ledger
Prediction stage: zero label arrays opened; all prediction hashes sealed before scoring. Scoring stage: exact224-mask byte ranges for train indices0..1868; training labels used only for metrics, the declared gate and the five-worst-slice diagnosis. Validation: zero rows. New diagnostic finalize.py reads already-produced scores/predictions only, no labels. These patients informed earlier development choices.

# Gate 1H train results

Patient-mean pooled224 IoU/Dice; diagnostic train labels for selection only.

|Variant|IoU % ± sample SD|Dice %|Boundary F1 %|Global pixel IoU %|Δ IoU points|Patients improved|
|---|---:|---:|---:|---:|---:|---:|
|hard|69.4209 ± 3.1908|81.9110|81.2980|69.3170|—|—|
|F1|78.9260 ± 3.1693|88.1890|86.5340|79.0304|—|—|
|V2_8_t0.3_hard|66.4882 ± 3.9035|79.8095|71.1865|66.3102|-2.9327277575076436|2|
|V2_8_t0.3_F1|72.1936 ± 2.9975|83.8188|74.5782|72.4117|-6.732370976264469|0|
|V2_8_t0.5_hard|67.8208 ± 3.3436|80.7808|69.4491|67.5823|-1.6001226566853044|5|
|V2_8_t0.5_F1|71.8143 ± 3.2482|83.5564|74.5310|72.0845|-7.111714841202149|0|
|V2_8_t0.7_hard|66.5704 ± 3.8646|79.8698|64.8326|66.4531|-2.850510926707982|2|
|V2_8_t0.7_F1|70.4529 ± 3.8731|82.6088|69.9940|70.7814|-8.47307813475044|0|
|V5_4_t0.3_hard|66.5610 ± 2.6139|79.8960|73.2558|66.4469|-2.8599111032476747|3|
|V5_4_t0.3_F1|73.2321 ± 2.8347|84.5191|77.0491|73.5061|-5.693893732604037|0|
|V5_4_t0.5_hard|67.1425 ± 2.9126|80.3073|71.9717|67.0606|-2.278479976659293|2|
|V5_4_t0.5_F1|72.3538 ± 2.5718|83.9354|76.8910|72.6162|-6.57220333927984|0|
|V5_4_t0.7_hard|66.5179 ± 3.2317|79.8501|69.5969|66.4978|-2.903088752462224|0|
|V5_4_t0.7_F1|70.7416 ± 2.6432|82.8376|74.4601|71.0846|-8.184341356771574|0|

## Per-patient paired changes

|Variant|Patient|IoU delta points|Dice delta points|
|---|---|---:|---:|
|V2_8_t0.3_hard|1|1.8692|1.2631|
|V2_8_t0.3_hard|2|-0.5799|-0.3825|
|V2_8_t0.3_hard|10|-3.2487|-2.2402|
|V2_8_t0.3_hard|14|-2.5947|-1.9134|
|V2_8_t0.3_hard|16|-3.8302|-2.7004|
|V2_8_t0.3_hard|18|-2.3862|-1.7244|
|V2_8_t0.3_hard|19|-0.4758|-0.3431|
|V2_8_t0.3_hard|21|-3.9712|-2.7158|
|V2_8_t0.3_hard|22|-8.1402|-5.8001|
|V2_8_t0.3_hard|23|-4.8429|-3.4521|
|V2_8_t0.3_hard|24|-4.3848|-3.1523|
|V2_8_t0.3_hard|25|0.0683|0.0480|
|V2_8_t0.3_hard|26|-2.9135|-1.9958|
|V2_8_t0.3_hard|27|-4.1212|-2.9478|
|V2_8_t0.3_hard|28|-3.2239|-2.5227|
|V2_8_t0.3_hard|29|-4.1477|-3.0449|
|V2_8_t0.3_F1|1|-4.3675|-2.7124|
|V2_8_t0.3_F1|2|-5.1916|-3.2090|
|V2_8_t0.3_F1|10|-6.0152|-3.9379|
|V2_8_t0.3_F1|14|-7.7664|-5.2829|
|V2_8_t0.3_F1|16|-8.6709|-5.5635|
|V2_8_t0.3_F1|18|-5.0270|-3.3885|
|V2_8_t0.3_F1|19|-5.8483|-3.9642|
|V2_8_t0.3_F1|21|-7.3522|-4.5494|
|V2_8_t0.3_F1|22|-8.8416|-5.7018|
|V2_8_t0.3_F1|23|-8.6617|-5.4461|
|V2_8_t0.3_F1|24|-5.6207|-3.7226|
|V2_8_t0.3_F1|25|-1.7195|-1.1256|
|V2_8_t0.3_F1|26|-9.3087|-6.1060|
|V2_8_t0.3_F1|27|-7.3673|-4.7315|
|V2_8_t0.3_F1|28|-6.7676|-4.5989|
|V2_8_t0.3_F1|29|-9.1917|-5.8822|
|V2_8_t0.5_hard|1|0.8864|0.6024|
|V2_8_t0.5_hard|2|0.0856|0.0562|
|V2_8_t0.5_hard|10|-3.6056|-2.4916|
|V2_8_t0.5_hard|14|-2.6146|-1.9283|
|V2_8_t0.5_hard|16|-2.4998|-1.7484|
|V2_8_t0.5_hard|18|2.1885|1.5389|
|V2_8_t0.5_hard|19|-0.8274|-0.5980|
|V2_8_t0.5_hard|21|-2.6949|-1.8292|
|V2_8_t0.5_hard|22|-2.2815|-1.5694|
|V2_8_t0.5_hard|23|-4.5809|-3.2601|
|V2_8_t0.5_hard|24|-0.9954|-0.7012|
|V2_8_t0.5_hard|25|0.6752|0.4725|
|V2_8_t0.5_hard|26|-3.0467|-2.0887|
|V2_8_t0.5_hard|27|-2.7196|-1.9289|
|V2_8_t0.5_hard|28|0.2033|0.1557|
|V2_8_t0.5_hard|29|-3.7746|-2.7646|
|V2_8_t0.5_F1|1|-4.3675|-2.7124|
|V2_8_t0.5_F1|2|-5.3071|-3.2825|
|V2_8_t0.5_F1|10|-6.0152|-3.9379|
|V2_8_t0.5_F1|14|-7.9456|-5.4105|
|V2_8_t0.5_F1|16|-8.7911|-5.6446|
|V2_8_t0.5_F1|18|-6.3138|-4.2884|
|V2_8_t0.5_F1|19|-5.9233|-4.0168|
|V2_8_t0.5_F1|21|-7.3522|-4.5494|
|V2_8_t0.5_F1|22|-10.9456|-7.1462|
|V2_8_t0.5_F1|23|-8.6617|-5.4461|
|V2_8_t0.5_F1|24|-5.7989|-3.8447|
|V2_8_t0.5_F1|25|-1.7958|-1.1761|
|V2_8_t0.5_F1|26|-10.0030|-6.5884|
|V2_8_t0.5_F1|27|-7.6851|-4.9447|
|V2_8_t0.5_F1|28|-7.5798|-5.1757|
|V2_8_t0.5_F1|29|-9.3017|-5.9563|
|V2_8_t0.7_hard|1|0.8864|0.6024|
|V2_8_t0.7_hard|2|-1.0329|-0.6830|
|V2_8_t0.7_hard|10|-7.2094|-5.0909|
|V2_8_t0.7_hard|14|-3.4699|-2.5725|
|V2_8_t0.7_hard|16|-3.9286|-2.7713|
|V2_8_t0.7_hard|18|-0.9118|-0.6530|
|V2_8_t0.7_hard|19|-3.2464|-2.3808|
|V2_8_t0.7_hard|21|-3.1910|-2.1722|
|V2_8_t0.7_hard|22|-2.9607|-2.0448|
|V2_8_t0.7_hard|23|-6.0428|-4.3390|
|V2_8_t0.7_hard|24|-1.0813|-0.7621|
|V2_8_t0.7_hard|25|0.5409|0.3788|
|V2_8_t0.7_hard|26|-3.2441|-2.2266|
|V2_8_t0.7_hard|27|-2.9057|-2.0632|
|V2_8_t0.7_hard|28|-2.7350|-2.1336|
|V2_8_t0.7_hard|29|-5.0759|-3.7476|
|V2_8_t0.7_F1|1|-4.3675|-2.7124|
|V2_8_t0.7_F1|2|-6.0919|-3.7847|
|V2_8_t0.7_F1|10|-9.5811|-6.4053|
|V2_8_t0.7_F1|14|-8.5841|-5.8677|
|V2_8_t0.7_F1|16|-11.3565|-7.4021|
|V2_8_t0.7_F1|18|-8.2520|-5.6701|
|V2_8_t0.7_F1|19|-8.2847|-5.6979|
|V2_8_t0.7_F1|21|-8.2974|-5.1619|
|V2_8_t0.7_F1|22|-11.4215|-7.4779|
|V2_8_t0.7_F1|23|-11.0979|-7.0769|
|V2_8_t0.7_F1|24|-6.1411|-4.0797|
|V2_8_t0.7_F1|25|-2.1191|-1.3904|
|V2_8_t0.7_F1|26|-10.1408|-6.6845|
|V2_8_t0.7_F1|27|-7.9186|-5.1019|
|V2_8_t0.7_F1|28|-11.7277|-8.2116|
|V2_8_t0.7_F1|29|-10.1875|-6.5573|
|V5_4_t0.3_hard|1|-0.8913|-0.6121|
|V5_4_t0.3_hard|2|-4.9734|-3.3653|
|V5_4_t0.3_hard|10|-3.4954|-2.4139|
|V5_4_t0.3_hard|14|-1.8254|-1.3398|
|V5_4_t0.3_hard|16|-4.0610|-2.8670|
|V5_4_t0.3_hard|18|0.7735|0.5484|
|V5_4_t0.3_hard|19|-0.3407|-0.2455|
|V5_4_t0.3_hard|21|-4.3459|-2.9786|
|V5_4_t0.3_hard|22|-4.7978|-3.3501|
|V5_4_t0.3_hard|23|-5.7929|-4.1531|
|V5_4_t0.3_hard|24|-3.9243|-2.8133|
|V5_4_t0.3_hard|25|0.4083|0.2862|
|V5_4_t0.3_hard|26|-3.6160|-2.4874|
|V5_4_t0.3_hard|27|-4.1715|-2.9847|
|V5_4_t0.3_hard|28|0.1837|0.1407|
|V5_4_t0.3_hard|29|-4.8884|-3.6050|
|V5_4_t0.3_F1|1|-4.0992|-2.5420|
|V5_4_t0.3_F1|2|-6.3054|-3.9220|
|V5_4_t0.3_F1|10|-5.2692|-3.4346|
|V5_4_t0.3_F1|14|-6.0101|-4.0458|
|V5_4_t0.3_F1|16|-5.7960|-3.6579|
|V5_4_t0.3_F1|18|-4.4331|-2.9778|
|V5_4_t0.3_F1|19|-5.0437|-3.4026|
|V5_4_t0.3_F1|21|-5.6108|-3.4378|
|V5_4_t0.3_F1|22|-7.9716|-5.1149|
|V5_4_t0.3_F1|23|-5.9652|-3.6935|
|V5_4_t0.3_F1|24|-5.8462|-3.8771|
|V5_4_t0.3_F1|25|-2.3797|-1.5638|
|V5_4_t0.3_F1|26|-8.5361|-5.5739|
|V5_4_t0.3_F1|27|-5.8593|-3.7305|
|V5_4_t0.3_F1|28|-4.0660|-2.7193|
|V5_4_t0.3_F1|29|-7.9106|-5.0249|
|V5_4_t0.5_hard|1|-1.5871|-1.0943|
|V5_4_t0.5_hard|2|-2.8870|-1.9297|
|V5_4_t0.5_hard|10|-3.2160|-2.2172|
|V5_4_t0.5_hard|14|-2.3609|-1.7385|
|V5_4_t0.5_hard|16|-1.4860|-1.0331|
|V5_4_t0.5_hard|18|-0.0328|-0.0234|
|V5_4_t0.5_hard|19|-0.8602|-0.6217|
|V5_4_t0.5_hard|21|-1.7883|-1.2074|
|V5_4_t0.5_hard|22|-3.0486|-2.1066|
|V5_4_t0.5_hard|23|-5.4717|-3.9152|
|V5_4_t0.5_hard|24|-3.4693|-2.4803|
|V5_4_t0.5_hard|25|0.7562|0.5289|
|V5_4_t0.5_hard|26|-4.9498|-3.4319|
|V5_4_t0.5_hard|27|-1.8922|-1.3354|
|V5_4_t0.5_hard|28|0.2135|0.1635|
|V5_4_t0.5_hard|29|-4.3756|-3.2166|
|V5_4_t0.5_F1|1|-5.1923|-3.2397|
|V5_4_t0.5_F1|2|-7.7182|-4.8397|
|V5_4_t0.5_F1|10|-6.1728|-4.0448|
|V5_4_t0.5_F1|14|-6.4239|-4.3349|
|V5_4_t0.5_F1|16|-6.5707|-4.1652|
|V5_4_t0.5_F1|18|-4.8836|-3.2891|
|V5_4_t0.5_F1|19|-5.6346|-3.8145|
|V5_4_t0.5_F1|21|-8.1706|-5.0793|
|V5_4_t0.5_F1|22|-9.0227|-5.8247|
|V5_4_t0.5_F1|23|-6.4260|-3.9891|
|V5_4_t0.5_F1|24|-6.3698|-4.2374|
|V5_4_t0.5_F1|25|-3.2010|-2.1135|
|V5_4_t0.5_F1|26|-10.0216|-6.6013|
|V5_4_t0.5_F1|27|-6.5155|-4.1639|
|V5_4_t0.5_F1|28|-4.3183|-2.8923|
|V5_4_t0.5_F1|29|-8.5137|-5.4269|
|V5_4_t0.7_hard|1|-2.9362|-2.0408|
|V5_4_t0.7_hard|2|-2.9177|-1.9506|
|V5_4_t0.7_hard|10|-3.8153|-2.6398|
|V5_4_t0.7_hard|14|-3.5908|-2.6641|
|V5_4_t0.7_hard|16|-1.2797|-0.8886|
|V5_4_t0.7_hard|18|-2.7648|-2.0025|
|V5_4_t0.7_hard|19|-2.2248|-1.6215|
|V5_4_t0.7_hard|21|-1.1102|-0.7466|
|V5_4_t0.7_hard|22|-3.8733|-2.6896|
|V5_4_t0.7_hard|23|-4.8800|-3.4793|
|V5_4_t0.7_hard|24|-2.6566|-1.8900|
|V5_4_t0.7_hard|25|-0.6242|-0.4402|
|V5_4_t0.7_hard|26|-5.6977|-3.9683|
|V5_4_t0.7_hard|27|-1.7586|-1.2401|
|V5_4_t0.7_hard|28|-1.4291|-1.1058|
|V5_4_t0.7_hard|29|-4.8905|-3.6066|
|V5_4_t0.7_F1|1|-7.9217|-5.0204|
|V5_4_t0.7_F1|2|-9.5708|-6.0657|
|V5_4_t0.7_F1|10|-8.9931|-5.9913|
|V5_4_t0.7_F1|14|-8.1072|-5.5259|
|V5_4_t0.7_F1|16|-7.6577|-4.8847|
|V5_4_t0.7_F1|18|-7.2236|-4.9330|
|V5_4_t0.7_F1|19|-6.9718|-4.7574|
|V5_4_t0.7_F1|21|-9.0777|-5.6726|
|V5_4_t0.7_F1|22|-10.9531|-7.1514|
|V5_4_t0.7_F1|23|-8.6652|-5.4484|
|V5_4_t0.7_F1|24|-6.9414|-4.6331|
|V5_4_t0.7_F1|25|-4.1807|-2.7761|
|V5_4_t0.7_F1|26|-11.6202|-7.7273|
|V5_4_t0.7_F1|27|-7.0514|-4.5204|
|V5_4_t0.7_F1|28|-6.6394|-4.5083|
|V5_4_t0.7_F1|29|-9.3745|-6.0055|

## Evidence
All results: train_scores.json; producer: run.py score. Predictions: train_predictions/; seal: train_seal.json; worst-five slices and segment liver/non-liver crossings: train_failure.json; figures: train_<cue>_worst5.png.
Every accepted segment uses its ORIGINAL mean soft probability; even an accepted hard vote may have probability below.5. No global relabeling of K8. The refinement can propagate or remove spill; examine per-slice false_positive_delta for evidence. Binary GT cannot establish which specific other organ a segment crosses (UNVERIFIED).
Inputs, source hashes and explicit label-row byte hashes: run_provenance.json (also copied per invocation by launcher). No main pipeline edits or gradient training. Calibration fixed from Gate0; sensitivities never eligible. No unseen external data.

## Gate decision

FAIL: no primary-tau cue passed; validation labels remain closed.

No validation experiment performed. No cue recommended for adoption under this gate.

## UNVERIFIED

Specific non-liver organ identity (binary masks only); generalization beyond this development cohort; seed variability (fixed seed0); validation benefit when gate fails. All choices and soft-field conversion declared before scores.
