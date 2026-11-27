"""Existing-run trajectories and the inherited eight validation slices; no model fitting."""
from common import *
import csv
from PIL import Image
import matplotlib.pyplot as plt
from src2.preprocessing import inverse_grid, load_image
from src2.metrics import counts, scores

cfg=read('src_eagle/runs/ct_seed0_training/resolved_config.json')
records=read('audit/naming/image_records.json')
fixed=read('audit/improve/figure_selection.json')['eight_indices']
mapping=read(OUT/'mapping_results.json')
manifest=read('src_eagle/runs/ct_seed0_evaluation/prediction_manifest.json')
rowindex={i:j for j,i in enumerate(manifest['indices'])}
refgrids=array('audit/naming/inductive_s0_grids.npy')
eaglegrids=array('src_eagle/runs/ct_seed0_evaluation/raw_clusters.npy')
hard=array('src_eagle/runs/ct_seed0_evaluation/N2_hard.npy')
refined=array('src_eagle/runs/ct_seed0_evaluation/N2_refined.npy')
labels=array('audit/improve/scoring_masks_native.npy')
refname=read('audit/naming/inductive_s0_naming.json')['N2']['selected_cluster']

fig,axes=plt.subplots(8,6,figsize=(18,24),layout='constrained')
panels=[]
for n,i in enumerate(fixed):
    r=records[i];im=load_image(track(r['image']),cfg);j=rowindex[i];gt=labels[i]==1
    ref=inverse_grid(refgrids[i].reshape(28,28),r,mode='nearest',outside=8)==refname
    raw=inverse_grid(eaglegrids[j],r,mode='nearest',outside=8)
    preds=[ref,hard[j]>0,refined[j]>0]
    vals=[scores(counts(p,gt)) for p in preds]
    panels.append(dict(index=i,patient=r['patient'],reference=vals[0],eagle_hard=vals[1],eagle_refined=vals[2]))
    for ax in axes[n]:ax.axis('off')
    axes[n,0].imshow(im,cmap='gray',vmin=0,vmax=1);axes[n,0].set_title(f'Patient {r["patient"]}, slice {i}')
    axes[n,1].imshow(gt,cmap='gray',vmin=0,vmax=1);axes[n,1].set_title('Ground truth')
    axes[n,2].imshow(im,cmap='gray',vmin=0,vmax=1);axes[n,2].imshow(np.ma.masked_where(~ref,ref),cmap='Greens',alpha=.6,vmin=0,vmax=1);axes[n,2].set_title(f'Frozen K8: IoU {100*vals[0]["liver_iou"]:.1f}%')
    axes[n,3].imshow(raw,cmap='tab10',vmin=0,vmax=9);axes[n,3].set_title('EAGLE K8 (outside=8)')
    for col,p,v,title in [(4,preds[1],vals[1],'EAGLE N2 hard'),(5,preds[2],vals[2],'EAGLE refined')]:
        axes[n,col].imshow(im,cmap='gray',vmin=0,vmax=1)
        rgba=np.zeros((*p.shape,4));rgba[p]=[1,.15,.05,.45]
        axes[n,col].imshow(rgba);axes[n,col].contour(gt,levels=[.5],colors=['cyan'],linewidths=.5)
        axes[n,col].set_title(f'{title}: IoU {100*v["liver_iou"]:.1f}%')
fig.savefig(OUT/'eight_slices.png',dpi=150);fig.savefig(OUT/'eight_slices.pdf');plt.close(fig)
dump('figure_scores.json',dict(producer='figures_and_logs.py',slices=panels,labels='Validation masks only for overlays and scores; fixed slice set inherited from NAMING.'))

logpath=track('src_eagle/runs/ct_seed0_training/train.jsonl')
rows=[json.loads(line) for line in logpath.read_text().splitlines() if line]
mon=[r for r in rows if 'code_std' in r]
summary=[]
for lo,hi in [(1,200),(201,500),(501,1000),(1001,2000),(2001,4000),(4001,5000)]:
    a=[r for r in rows if lo<=r['batch']<=hi]
    vals={key:dict(mean=float(np.mean([r[key] for r in a])),std=float(np.std([r[key] for r in a]))) for key in ['loss','correspondence','positive','negative','eigen','object_nce','cluster_probe']}
    weighted=dict(correspondence=float(np.mean([(1-r['mix'])*r['correspondence'] for r in a])),object_nce=float(np.mean([r['mix']*r['object_nce'] for r in a])),eigen=vals['eigen']['mean'],cluster_probe=vals['cluster_probe']['mean'])
    summary.append(dict(first=lo,last=hi,terms=vals,weighted=weighted))
dump('log_analysis.json',dict(producer='figures_and_logs.py',batches=len(rows),first_batch=rows[0]['batch'],last_batch=rows[-1]['batch'],
    intervals=summary,monitor_checks=len(mon),unhealthy_checks=sum(not r['healthy'] for r in mon),final=rows[-1],
    labels_used=False,note='Eigen loss and detached online probe do not directly backpropagate into the semantic head. Scalar magnitudes alone do not show head gradient dominance.'))
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
x=np.array([r['batch'] for r in rows])
for key in ('correspondence','eigen','object_nce','cluster_probe'):
    yy=np.array([r[key] for r in rows]);smooth=np.convolve(yy,np.ones(50)/50,'valid')
    ax[0,0].plot(x[49:],smooth,label=key)
ax[0,0].legend();ax[0,0].set_title('Logged losses: rolling 50 batches')
ax[0,1].plot([r['batch'] for r in mon],[r['code_std'] for r in mon]);ax[0,1].set_title('Normalized code std')
ax[1,0].plot([r['batch'] for r in mon],[r['cross_image_cosine'] for r in mon]);ax[1,0].set_title('Cross-image cosine')
for k in range(8):ax[1,1].plot([r['batch'] for r in mon],[r['cluster_usage'][k] for r in mon],label=f'C{k}')
ax[1,1].set_title('Online probe usage (not offline K8 IDs)');ax[1,1].legend(ncol=4)
for a in ax.flat:a.set_xlabel('Batch');a.axvline(200,color='gray',linestyle='--')
fig.savefig(OUT/'training_trajectories.png',dpi=160);plt.close(fig)

with (OUT/'patient_scores.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['method','split','scale','mapping','patient','slices','pooled_iou_percent','pooled_dice_percent','mean_slice_iou_percent','mean_slice_dice_percent'])
    for method,r in mapping['results'].items():
        for split,scales in r['scores'].items():
            for scale,rules in scales.items():
                for rule,agg in rules.items():
                    for p,v in agg['patients'].items():writer.writerow([method,split,scale,rule,p,v['slices'],100*v['pooled']['liver_iou'],100*v['pooled']['liver_dice'],100*v['mean_slice']['liver_iou'],100*v['mean_slice']['liver_dice']])
with (OUT/'slice_scores.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['method','split','scale','mapping','patient','index','tp','fp','fn','tn','iou_percent','dice_percent'])
    for method,r in mapping['results'].items():
        for split,scales in r['scores'].items():
            for scale,rules in scales.items():
                for rule,agg in rules.items():
                    for v in agg['slices']:writer.writerow([method,split,scale,rule,v['patient'],v['index'],v['tp'],v['fp'],v['fn'],v['tn'],100*v['liver_iou'],100*v['liver_dice']])
print('Figures, complete per-patient and per-slice tables, and training log analysis written.',flush=True)
