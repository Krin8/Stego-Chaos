from common import *
qa=read(OUT/'mask_qa_image_only.json');pd={p['patient']:p for p in read(OUT/'mri_labeled_patient_diagnostics.json')};rows=read(OUT/'mri_labeled_slice_diagnostics.json')
with (OUT/'MRI_DIAGNOSTICS.md').open('x') as f:
 f.write('# A7/A8 per-patient and per-slice evidence\n\nProducer: mri_image_audit.py (image-only), mri_label_diagnostics.py (labels only after image_only_seal.json). Percentages; existing K8 seed0 N3 soft F1 arrays. No parameter changes.\n\n| T2 patient | Slices | Above-Otsu outside original body % | Outside repaired body % | Liver original crop retention % | Repaired crop retention % | Original liver IoU % | Repaired liver IoU % |\n|---|---:|---:|---:|---:|---:|---:|---:|\n')
 for q in qa:
  p=pd[q['patient']];v=p['organs']['liver'];f.write(f"| {p['patient']} | {p['slices']} | {100*q['old_outside_fraction']:.6f} | {100*q['repair_outside_fraction']:.6f} | {100*v['old_crop_fraction']:.6f} | {100*v['repair_crop_fraction']:.6f} | {100*p['old_liver_iou']:.6f} | {100*p['repair_liver_iou']:.6f} |\n")
 f.write('\n## Patient15: every slice\n\nEmpty truth plus empty prediction yields1; this is explicitly marked and not evidence of detecting liver.\n\n| Instance | Physical position | Liver pixels | Original IoU % | Repaired IoU % | Empty liver truth |\n|---|---:|---:|---:|---:|---|\n')
 for r in rows:
  if r['patient']=='15':f.write(f"| {r['instance']} | {r['physical_position']:.6f} | {r['liver_pixels']} | {100*r['old']['iou']:.6f} | {100*r['repair']['iou']:.6f} | {r['liver_pixels']==0} |\n")
 f.write('\n## Per-organ crop and body retention\n\n| Patient | Organ | Original crop % | Original body % | Repaired crop % | Repaired body % |\n|---|---|---:|---:|---:|---:|\n')
 for p in pd.values():
  for organ,v in p['organs'].items():f.write(f"| {p['patient']} | {organ} | {100*v['old_crop_fraction']:.6f} | {100*v['old_body_fraction']:.6f} | {100*v['repair_crop_fraction']:.6f} | {100*v['repair_body_fraction']:.6f} |\n")
print('MRI tables saved')
