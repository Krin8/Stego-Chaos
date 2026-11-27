"""Prescribed fixed-slice spectral cue visualization, using existing diagnostic arrays."""
from common import *
import matplotlib.pyplot as plt
from src2.preprocessing import load_image
cfg=read('src_eagle/runs/ct_seed0_training/resolved_config.json');records=read('audit/naming/image_records.json')
ev=np.load(track(OUT/'eigen_maps.npz'));y=array('audit/improve/scoring_masks_native.npy')
fig,axes=plt.subplots(8,6,figsize=(18,23),layout='constrained')
for row,i in enumerate(ev['indices']):
    i=int(i);im=load_image(track(records[i]['image']),cfg)
    for ax in axes[row]:ax.axis('off')
    axes[row,0].imshow(im,cmap='gray');axes[row,0].set_title(f'Patient {records[i]["patient"]}, slice {i}')
    axes[row,1].imshow(y[i]==1,cmap='gray');axes[row,1].set_title('GT (display only)')
    for j in range(3):
        axes[row,j+2].imshow(ev['vectors'][row,j],cmap='coolwarm');axes[row,j+2].set_title(f'Eigenvector {j+2}, crop frame')
    axes[row,5].imshow(ev['clusters'][row],cmap='gist_ncar',vmin=0,vmax=31);axes[row,5].set_title('Learned 32-way eigen cues')
fig.savefig(OUT/'eight_eigen_cues.png',dpi=150);fig.savefig(OUT/'eight_eigen_cues.pdf');plt.close(fig)
print('Saved spectral cue figures',flush=True)
