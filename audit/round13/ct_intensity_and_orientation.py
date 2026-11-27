from runtime import OUT,ROOT,install,stamp
install('ct_intensity_orientation',[ROOT/'external_data/amos22/amos22.zip'])
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from archive_input import load_public_image
lock=json.loads((OUT/'EXTERNAL_CASE_LOCK.json').read_text());cases=lock['selected_ct_cases'];rows=[]
fig,axes=plt.subplots(1,3,figsize=(12,4))
for i,case in enumerate(cases):
    volume,rule,receipt=load_public_image(case)
    quantiles=np.percentile(volume,[0,.5,1,5,50,95,99,99.5,100])
    receipt.update(canonical_shape=list(volume.shape),percentile_levels=[0,.5,1,5,50,95,99,99.5,100],percentiles=quantiles.tolist(),fraction_air_minus1100_to_minus700=float(np.mean((volume>=-1100)&(volume<=-700))),fraction_window_minus150_to250=float(np.mean((volume>=-150)&(volume<=250))),fraction_above1000=float(np.mean(volume>1000)),slope_intercept_application='NIfTI ArrayProxy applies stored slope/intercept once; no additional HU rescale',HU_assessment='Statistics are checked for HU plausibility; absolute physical calibration remains unverified from pixels alone.')
    rows.append(receipt)
    if i<3:
        z=len(volume)//2;image=np.clip((volume[z]+150)/400,0,1);ax=axes[i];ax.imshow(image,cmap='gray',vmin=0,vmax=1);ax.axis('off');ax.set_title(case+' / central slice '+str(z))
        for x,y,text in [(.01,.5,'R'),(.95,.5,'L'),(.5,.97,'A'),(.5,.03,'P')]:ax.text(x,y,text,color='yellow',transform=ax.transAxes)
    print('CT_HU_CHECK',i+1,len(cases),case,receipt['slope'],receipt['intercept'],quantiles[[0,4,-1]].tolist(),flush=True)
fig.suptitle('AMOS CT / frozen HU window [-150,250] / image-only orientation check');fig.tight_layout();fig.savefig(OUT/'CT_ORIENTATION.png',dpi=160);plt.close(fig)
(OUT/'CT_INTENSITY_CHECKS.json').write_text(json.dumps(dict(timestamp=stamp(),cases=rows,model_inference=False,label_files_opened=0,case_selection='Frozen random case lock, determined from CHAOS timing only',window_unchanged=[-150,250]),indent=2)+'\n')
