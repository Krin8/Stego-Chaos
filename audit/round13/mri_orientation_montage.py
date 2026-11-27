from runtime import OUT,ROOT,install,stamp
install('mri_orientation',[ROOT/'external_data/amos22/amos22.zip'])
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from archive_input import load_public_image
census=json.loads((OUT/'HEADER_CENSUS.json').read_text())
cases=sorted([r for r in census['records'] if r['modality_from_readme']=='MRI_unknown' and r['eligible_header']],key=lambda r:r['numeric_id'])[:3]
fig,axes=plt.subplots(1,3,figsize=(12,4));receipts=[]
for ax,case in zip(axes,cases):
    volume,rule,receipt=load_public_image(case['case_id']);z=len(volume)//2;image=volume[z]
    lo,hi=np.percentile(image,[1,99.9]);display=np.clip((image-lo)/max(hi-lo,1e-12),0,1)
    ax.imshow(display,cmap='gray',vmin=0,vmax=1);ax.axis('off');ax.set_title(case['case_id']+' / central slice '+str(z))
    ax.text(.01,.5,'R',color='yellow',transform=ax.transAxes);ax.text(.95,.5,'L',color='yellow',transform=ax.transAxes);ax.text(.5,.98,'A',va='top',color='yellow',transform=ax.transAxes);ax.text(.5,.03,'P',color='yellow',transform=ax.transAxes)
    receipt.update(central_slice=z,canonical_shape=list(volume.shape),rule=rule,display_only_percentiles=[float(lo),float(hi)])
    receipts.append(receipt)
fig.suptitle('AMOS MRI sequence-unknown / image-only orientation check / labels closed');fig.tight_layout();fig.savefig(OUT/'MRI_ORIENTATION.png',dpi=160);plt.close(fig)
(OUT/'MRI_ORIENTATION.json').write_text(json.dumps(dict(timestamp=stamp(),image_receipts=receipts,labels_opened=0,model_inference=False,selection='smallest3 eligible numeric IDs before pixels',display_window='1-99.9 percentile for visualization only; no change to inference'),indent=2)+'\n')
print('MRI orientation montage complete', [r['case_id'] for r in receipts],flush=True)
