from mask_rule import *
R=guard();assert (OUT/'stageA_manifest.json').exists();assert (OUT/'scores.json').exists()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
rr=read(BASE/'round3/T2SPIR/repair_full_body/data/records.json');fixed=read(BASE/'fixed_slices.json')['T2SPIR'];ix=[next(i for i,r in enumerate(rr) if r['sample_id']==sid) for sid in fixed];index={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};O=OUT/'figures';O.mkdir(exist_ok=True)
colors=np.array([[.2,1,.2],[1,.25,.25],[1,.7,.1],[.2,.65,1]])
for k in [8,16]:
 paths=read(OUT/f'k{k}_s0/predictions.json');cols=['baseline_N2','rank_N2','gate_N2','rank_N3'];fig,axes=plt.subplots(8,6,figsize=(15,20));titles=['Input','Ground truth','Original N2','Ranked N2','Gated N2','Ranked N3']
 for row,i in enumerate(ix):
  r=rr[i];h,w=r['shape'];im=normalize_repaired(r['dicom'])[0];y=np.array(Image.open(index[r['sample_id']]));masks=[None,np.stack([y==c for c in CODES])]
  for rule in cols:masks.append(np.unpackbits(np.load(paths[rule]['soft_f1'],mmap_mode='r')[i],axis=1).reshape(4,320,320)[:,:h,:w].astype(bool))
  for col,mask in enumerate(masks):
   ax=axes[row,col];rgb=np.repeat(im[:,:,None],3,axis=2)
   if mask is not None:
    for j,c in enumerate(colors):rgb[mask[j]]=rgb[mask[j]]*.5+c*.5
   ax.imshow(rgb,vmin=0,vmax=1);ax.axis('off')
   if row==0:ax.set_title(titles[col])
   if col==0:ax.text(0,-.03,f"P{r['patient_id']}, instance {r['instance']}",transform=ax.transAxes,fontsize=8)
 fig.legend(handles=[Patch(color=c,label=o) for c,o in zip(colors,ORGANS[:4])],loc='lower center',ncol=4)
 fig.suptitle(f'T2 K{k}, fixed seed0; native geometry; original eight fixed slices\nF1 masks: green liver, red right kidney, orange left kidney, blue spleen. Overlaps drawn in that order.',fontsize=12);fig.tight_layout(rect=[0,.02,1,.96]);fig.savefig(O/f'k{k}_seed0_fixed8.png',dpi=140);plt.close(fig)
print('FIGURES_DONE')
