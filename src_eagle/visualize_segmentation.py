"""Plot the actual sealed EAGLE predictions with existing CT geometry."""
from pathlib import Path
import json
import numpy as np
from src2.preprocessing import load_image,inverse_grid
from .utils import parser,load_config,resolve_path,new_output,sha256


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    p=parser(__doc__);p.add_argument('--evaluation-dir',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();cfg=load_config(a.config);evaluation=Path(a.evaluation_dir)
    manifest=json.loads((evaluation/'prediction_manifest.json').read_text())
    for name,h in manifest['outputs'].items():
        if sha256(evaluation/name)!=h:raise ValueError('Prediction seal mismatch')
    arrays=[np.load(evaluation/name,mmap_mode='r',allow_pickle=False)
            for name in ('raw_clusters.npy','N2_hard.npy','N2_refined.npy')]
    masks=np.load(resolve_path(cfg,cfg['paths']['scoring_masks']),mmap_mode='r',allow_pickle=False)
    lookup={i:j for j,i in enumerate(manifest['indices'])};ids=cfg['fixed_indices']
    out=new_output(a.output);fig,axes=plt.subplots(len(ids),5,figsize=(16,3.2*len(ids)),squeeze=False)
    cmap=ListedColormap([*plt.get_cmap('tab10').colors[:8],(0.,0.,0.)]);norm=BoundaryNorm(np.arange(-.5,9.5),9)
    for row,i in enumerate(ids):
        j=lookup[i];r=manifest['records'][j]
        im=load_image(resolve_path(cfg,r['image']),cfg)
        panels=[im,masks[i]==1,inverse_grid(arrays[0][j],r,mode='nearest',outside=8),arrays[1][j],arrays[2][j]]
        for col,panel in enumerate(panels):
            if col==2:artist=axes[row,col].imshow(panel,cmap=cmap,norm=norm,interpolation='nearest')
            else:axes[row,col].imshow(panel,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,col].set_axis_off()
        axes[row,0].set_title(r.get('stem',r['sample_id']))
    for col,title in enumerate(['CT','Ground truth','EAGLE + K=8','N2 hard mask','N2 guided refinement']):axes[0,col].set_title(title)
    fig.suptitle(f"EAGLE + BiomedCLIP seed 0; N2 liver cluster C{manifest['selected_cluster']}; black outside crop")
    bar=fig.colorbar(artist,ax=axes[:,2].tolist(),ticks=np.arange(9),fraction=.035)
    bar.ax.set_yticklabels([f'C{i}' for i in range(8)]+['outside'])
    fig.savefig(out/'fixed_slices.png',dpi=160,bbox_inches='tight');fig.savefig(out/'fixed_slices.pdf',bbox_inches='tight');plt.close(fig)
    print(out/'fixed_slices.png')


if __name__=='__main__':main()
