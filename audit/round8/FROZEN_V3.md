# FROZEN V3 — exploratory development candidate

V3-base = M1-V12,15 competing prompts,no shifts. V3-shift = M3-V12, identical except four half-patch offsets. Neither is selected by Round8 scores. Default external candidate is V3-base. All patients have informed earlier choices; not an untouched evaluation.

## CT
Native512×512, no flip/transpose or spacing resampling. HU via DICOM slope/intercept; window[-150,250],linear[0,1],round to uint16/65535 to reproduce derivatives. Body mask threshold>0.05 on windowed image,8-connected largest component,hole fill; square body box with5% margin per side,zero outside. Use original saved boxes for development. The raw-HU>-500 body used for N2 is separate from this image crop. CT dense maps have no N2 or fit.

## T1 in-phase
Exclude out-phase. Original body rule:256-bin Otsu,opening disk3,largest8-connected component,hole fill. Per-slice body1st–99.9th percentile clip and[0,1]scale. Original square body crop with5%margin per side,zero padding. Constant/empty-body slices predict empty and are flagged. No intensity parameter adjustment.

## T2-SPIR
Repaired mask: threshold at0.25×Otsu,closing disk5 withzero padding,largest8-connected component,hole fill. Use mask only for per-slice body1–99.9 percentile normalization/body-box kidney split. FULL FRAME (square zero padding if rectangular), not body crop. Reason: original T2 body/crop could omit anatomy; the repaired-mask/full-frame choice was informed by prior scored development rounds and is not label-independent model selection. Constant/empty-body handling asT1.

## Shared extractor and logits
Replicate grayscale3; resize448 bilinear antialias=True; normalize once with mean[0.48145466,0.4578275,0.40821073],std[0.26862954,0.26130258,0.27577711]. Frozen local BiomedCLIP ViT-B/16,eval,inference_mode,CPU2threads.448→28×28; CT224 diagnostic→14×14.
V12 exact path: final block input→blocks[11].norm1→attn.qkv→value third→attn.proj→trunk.norm→dropCLS→L2. No last-block attention mixing,residual or MLP. Baseline token storage fp16, readfloat32→visual.head.proj(768→512,bias-free)→L2. Normal tower projects pooledCLS; projecting individual patches is our experimental adaptation. Text tower embeddings L2. Logits=exp(model.logit_scale)×cosine; softmax across15prompts. Saved modelscale85.2322769165039 (verified against model at runtime); temperature reciprocal. No learned head,clustering,naming or abstention in V3.
V3-shift: reflect-pad bottom/right8 inputpixels; windows(0,0),(0,8),(8,0),(8,8). Normalized tokens fp16 before projection for every offset. Interleave probabilities at centers7.5+8*r/c→56×56 at448 (28×28 at224). Inverse map uses actual centers,border replication inside crop,zero outside. No averaging logits,no prompt changes.

## F1 and kidney side
Organsoftmax→bilinear inverse crop(fullframe forT2)→guided filter radius8,epsilon0.01,reflect→threshold>=0.5→largest8-connected component→hole fill(default4-connected background)→binary closing disk3,zero-pad3 then crop. No F2. Hard argmax reported separately.
One kidney prompt. Assign each entire8-connected component by mean column relative to body-box midpoint: image-left=patient-right. Hard retains components eachside;F1 largest component perside then morphology. A midline-crossing component is not split. Independent organ masks may overlap. Dense methods do not abstain; empty threshold masks are empty predictions.

## CT M1 prompts, verbatim

- an axial abdominal CT image showing the liver
- an axial abdominal CT image showing the spleen
- an axial abdominal CT image showing the kidney
- an axial abdominal CT image showing the stomach
- an axial abdominal CT image showing the pancreas
- an axial abdominal CT image showing the gallbladder
- an axial abdominal CT image showing the aorta
- an axial abdominal CT image showing the vertebra
- an axial abdominal CT image showing the muscle
- an axial abdominal CT image showing the subcutaneous fat
- an axial abdominal CT image showing the bowel
- an axial abdominal CT image showing the lung
- an axial abdominal CT image showing the heart
- an axial abdominal CT image showing the rib
- an axial abdominal CT image showing the air

## T1DUAL M1 prompts, verbatim

- an axial T1-weighted in-phase MRI image of the abdomen showing the liver
- an axial T1-weighted in-phase MRI image of the abdomen showing the spleen
- an axial T1-weighted in-phase MRI image of the abdomen showing the kidney
- an axial T1-weighted in-phase MRI image of the abdomen showing the stomach
- an axial T1-weighted in-phase MRI image of the abdomen showing the pancreas
- an axial T1-weighted in-phase MRI image of the abdomen showing the gallbladder
- an axial T1-weighted in-phase MRI image of the abdomen showing the aorta
- an axial T1-weighted in-phase MRI image of the abdomen showing the vertebra
- an axial T1-weighted in-phase MRI image of the abdomen showing the muscle
- an axial T1-weighted in-phase MRI image of the abdomen showing the subcutaneous fat
- an axial T1-weighted in-phase MRI image of the abdomen showing the bowel
- an axial T1-weighted in-phase MRI image of the abdomen showing the lung
- an axial T1-weighted in-phase MRI image of the abdomen showing the heart
- an axial T1-weighted in-phase MRI image of the abdomen showing the rib
- an axial T1-weighted in-phase MRI image of the abdomen showing the air

## T2SPIR M1 prompts, verbatim

- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the liver
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the spleen
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the kidney
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the stomach
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the pancreas
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the gallbladder
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the aorta
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the vertebra
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the muscle
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the subcutaneous fat
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the bowel
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the lung
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the heart
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the rib
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the air
