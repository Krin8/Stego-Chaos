from mask_rule import *
R=guard('A')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rr=[r for r in read(BASE/'image_records.json') if r['modality']=='T2SPIR'];fixed=set(read(BASE/'fixed_slices.json')['T2SPIR']);chosen=[]
for patient in sorted({r['patient_id'] for r in rr},key=int):
 rows=[r for r in rr if r['patient_id']==patient]
 chosen.extend([rows[int(np.floor((len(rows)-1)*q))] for q in (.25,.5,.75)])
(O:=OUT/'figures').mkdir(exist_ok=True);ledger=[]
def plot(ax,r):
 raw=p.pydicom.dcmread(r['dicom']).pixel_array.astype(np.float32);lo,hi=np.percentile(raw,[1,99.9]);im,old,_,_=p.normalize(r['dicom']);_,new,_,flags=normalize_repaired(r['dicom'])
 ax.imshow(raw,cmap='gray',vmin=lo,vmax=max(lo+1,hi));ax.contour(old,levels=[.5],colors=['orange'],linewidths=.65);ax.contour(new,levels=[.5],colors=['cyan'],linewidths=.65);ax.set_title(f'P{r["patient_id"]} z={r["physical_position"]:.1f}',fontsize=9);ax.axis('off')
 return dict(sample_id=r['sample_id'],original_area_fraction=float(old.mean()),repaired_area_fraction=float(new.mean()),flags=flags)
for page in range(5):
 fig,axes=plt.subplots(4,3,figsize=(12,14))
 for ax,r in zip(axes.flat,chosen[page*12:(page+1)*12]):ledger.append(plot(ax,r))
 fig.suptitle('IMAGE ONLY: orange original body; cyan fixed repair (no organ labels)');fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(O/f'image_only_{page}.png',dpi=130);plt.close(fig)
fig,axes=plt.subplots(4,2,figsize=(10,18))
for ax,r in zip(axes.flat,[r for r in rr if r['sample_id'] in fixed]):plot(ax,r)
fig.suptitle('Original eight fixed T2 slices; orange original / cyan repaired body');fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(O/'image_only_fixed8.png',dpi=130);plt.close(fig)
dump(OUT/'mask_inspection.json',dict(timestamp=stamp(),rule_sha256=sha(OUT/'mask_rule.py'),declaration_sha256=sha(OUT/'DECLARED.md'),labels_read=False,slices=ledger,reads=sorted(R),figures={str(f.relative_to(OUT)):sha(f) for f in O.glob('*.png')}));print('INSPECTION_READY')
