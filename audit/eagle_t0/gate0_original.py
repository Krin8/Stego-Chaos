from common import *
import time
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
from src_eagle.reference import selected
from src2.preprocessing import inverse_grid

threadpool_limits(4)
plan=read('audit/eagle_diag/feature_plan.json'); records=read('audit/naming/image_records.json')
cfg=read('src_eagle/configs/ct_seed0_full.json'); ids=plan['anchors']
assert len(ids)==200 and all(records[i]['split']=='train' for i in ids)
lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
fixed=[]; seen=set()
for j,i in enumerate(ids):
    if records[i]['patient'] not in seen and len(fixed)<8:
        seen.add(records[i]['patient']);fixed.append(j)
dump('fixed_slices.json',[dict(row=j,index=ids[j],patient=records[ids[j]]['patient']) for j in fixed])
track(OUT/'PROTOCOL.md');track(OUT/'common.py');track(OUT/'run.py')
keys=array('audit/eagle_diag/sample_keys.npy'); images=array('audit/eagle_diag/sample_images.npy')
ref=np.load(track('audit/eagle_fix/baseline_seed0_grids.npy'),allow_pickle=False)
ns=dict(torch=torch,nn=torch.nn,F=F,np=np)
selected('eigen_modules.py',['get_diagonal','EigenLoss'],ns)
eig=ns['EigenLoss'](SimpleNamespace(eigen_cluster=9))
track('src_eagle/vendor/eigen_modules.py');track('src2/preprocessing.py')
mu=np.array(cfg['preprocessing']['mean'])[:,None,None];sd=np.array(cfg['preprocessing']['std'])[:,None,None]
yy,xx=np.mgrid[:28,:28]; coord=np.stack([yy.ravel(),xx.ravel()],1)
local=((coord[:,None]-coord[None,:])**2).sum(-1)<=1
def km(x):return KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit_predict(np.ascontiguousarray(x))
def prep(i):
    normalized=np.asarray(images[lookup[i]],dtype=np.float32)
    unit=(normalized*sd+mu).mean(0).clip(0,1).astype(np.float32)
    grad=np.hypot(ndi.sobel(unit,0)/8,ndi.sobel(unit,1)/8)
    def patches(a):return a.reshape(28,16,28,16).transpose(0,2,1,3).reshape(784,256)
    p=patches(unit); desc=np.stack([p.mean(1),patches(grad).mean(1),p.std(1)],1)
    labels,n=ndi.label(unit>.05,structure=np.ones((3,3)))
    if n:
        counts=np.bincount(labels.ravel());counts[0]=0;body=ndi.binary_fill_holes(labels==counts.argmax())
        b=patches(body).mean(1)>=.5
    else:b=np.ones(784,bool)
    fallback=not b.any()
    if fallback:b[:]=True
    c=coord[b];pos=(coord-c.min(0))/np.maximum(c.max(0)-c.min(0),1)
    small=F.interpolate(torch.from_numpy(normalized)[None],(28,28),mode='bilinear',align_corners=False)
    rgb=(small[0].numpy()*sd+mu).transpose(1,2,0).reshape(784,3)
    return normalized,unit,desc,b,pos,small,rgb,fallback
def sigma(a):
    a=a.reshape(28,28,-1);d=np.concatenate([abs(a[1:]-a[:-1]).reshape(-1,a.shape[-1]),abs(a[:,1:]-a[:,:-1]).reshape(-1,a.shape[-1])])
    return d
descs=[];rgbs=[]
for i in ids:
    _,_,d,_,_,_,rgb,_=prep(i);descs.append(sigma(d))
    a=rgb.reshape(28,28,3);rgbs.extend([np.linalg.norm(a[1:]-a[:-1],axis=-1).ravel(),np.linalg.norm(a[:,1:]-a[:,:-1],axis=-1).ravel()])
dd=np.concatenate(descs);rr=np.concatenate(rgbs)
sig=np.array([max(1e-6,float(np.median(dd[:,j][dd[:,j]>1e-6]))) for j in range(3)])
sig_rgb=float(np.median(rr[rr>1e-6]));dump('calibration.json',dict(sigma_rgb=sig_rgb,sigma_texture=sig,labels_opened=0))
names=['V1','reference']+[f'V{v}_{mode}' for v in [0,2,3,4,5,6] for mode in ['auto','4','8']]
grids={n:[] for n in names}; timing={n:[] for n in names}; spectrum=[]; checks=[]; eigen_pics={}
for j,i in enumerate(ids):
    begin=time.monotonic();im,unit,d,body,pos,small,rgb,fallback=prep(i)
    x=np.array(keys[lookup[i]],dtype=np.float32).reshape(784,-1);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    seg=np.maximum(x@x.T,0);seg/=seg.max()
    with torch.no_grad():color=eig.color_affinity(small.permute(0,2,3,1))[0].numpy()
    if j<8:
        off=~np.eye(784,dtype=bool)
        def stats(a):return dict(min=float(a.min()),max=float(a.max()),mean=float(a.mean()),q05=float(np.quantile(a,.05)),q95=float(np.quantile(a,.95)))
        checks.append(dict(index=i,color=stats(color[off]),seg=stats(seg[off]),color_graph_mass=float(color.sum()/(color.sum()+seg.sum())),cutoff_applied=False,body_fallback=fallback))
    start=time.monotonic();grids['V1'].append(km(x).reshape(28,28));timing['V1'].append(time.monotonic()-start)
    grids['reference'].append(ref[j]);timing['reference'].append(0.)
    c2=np.exp(-((rgb[:,None]-rgb[None,:])**2).sum(-1)/(2*sig_rgb**2))*local
    z=d/sig;c3=np.exp(-.5*((z[:,None]-z[None,:])**2).sum(-1))*local
    c4=c3*np.exp(-.5*((pos[:,None]-pos[None,:])**2).sum(-1)/.25**2)
    for v,pixel in [(0,color),(2,c2),(3,c3),(4,c4),(5,c4),(6,np.zeros_like(seg))]:
        start=time.monotonic();keep=np.flatnonzero(body) if v==5 else np.arange(784)
        if len(keep)<18:raise ValueError('Too few body tokens for declared spectrum')
        w=(seg+pixel)[np.ix_(keep,keep)].astype(np.float64);degree=w.sum(1)
        lap=np.eye(len(w))-w/np.sqrt(degree[:,None]*degree[None,:])
        vals,vec=eigh(lap,check_finite=False,driver='evr')
        auto=int(np.argmax(vals[3:18]-vals[2:17])+2)
        spec=dict(index=i,variant=f'V{v}',nodes=len(w),first18=vals[:18].tolist(),maximum=float(vals[-1]),trace=float(vals.sum()),k=auto,gap=float(vals[auto+1]-vals[auto]))
        spectrum.append(spec);base_time=time.monotonic()-start
        if j in fixed:
            ep=np.zeros((784,3));ep[keep]=vec[:,1:4];eigen_pics[f'{j}_V{v}']=ep.reshape(28,28,3)
        for mode,k in [('auto',auto),('4',4),('8',8)]:
            start=time.monotonic();g=np.full(784,8,dtype=np.uint8);g[keep]=km(vec[:,1:k+1]);name=f'V{v}_{mode}'
            grids[name].append(g.reshape(28,28));timing[name].append(base_time+time.monotonic()-start)
    if (j+1)%10==0:print('cues',j+1,200,flush=True)
dump('graph_train8.json',checks);dump('spectra.json',spectrum);dump('timings.json',timing)
np.savez_compressed(OUT/'eigenvectors_fixed.npz',**eigen_pics)
grouped={};group_times={}
for name in names:
    g=np.array(grids[name],dtype=np.uint8);grids[name]=g
    if name=='reference':grouped[name]=g;group_times[name]=0.;continue
    start=time.monotonic();ds=[];locations=[]
    for j,i in enumerate(ids):
        x=np.array(keys[lookup[i]],dtype=np.float32).reshape(784,-1);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        for c in range(8):
            mask=g[j].ravel()==c
            if mask.any():
                descriptor=x[mask].mean(0);descriptor/=max(np.linalg.norm(descriptor),1e-12)
                ds.append(descriptor);locations.append((j,c))
    groups=km(np.array(ds));out=np.full_like(g,8)
    for (j,c),v in zip(locations,groups):out[j][g[j]==c]=v
    grouped[name]=out;group_times[name]=time.monotonic()-start
np.savez_compressed(OUT/'cues.npz',**grids);np.savez_compressed(OUT/'descriptor_groups.npz',**grouped)
dump('stageA_seal.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),labels_opened=0,inputs=INPUTS,outputs={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.npz','.json','.md','.py']},group_seconds=group_times))
print('Stage A sealed; starting TRAIN-only scoring',flush=True)
from readout import context
_,_,target,score_fn=context()
rows=[];best_segments={}
for name in names:
    details=[];best_segments[name]=[]
    for j,i in enumerate(ids):
        y=target[i].astype(bool);raw=inverse_grid(grids[name][j],records[i],mode='nearest',outside=8).astype(int)
        choices=[]
        for c in range(8):
            p=raw==c;tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum())
            choices.append((tp/max(1,tp+fp+fn),tp/max(1,tp+fn),tp/max(1,tp+fp)))
        c=max(range(8),key=lambda c:choices[c][0]);best_segments[name].append(c);p=raw==c
        pb=p&~ndi.binary_erosion(p);yb=y&~ndi.binary_erosion(y);tol=2*records[i]['box'][2]/28
        if pb.any() and yb.any():
            bp=float((ndi.distance_transform_edt(~yb)[pb]<=tol).mean());br=float((ndi.distance_transform_edt(~pb)[yb]<=tol).mean());bf=2*bp*br/max(bp+br,1e-12)
        else:bf=0.
        details.append(dict(index=i,patient=records[i]['patient'],iou=choices[c][0],recall=choices[c][1],precision=choices[c][2],boundary_f1=bf,cluster=c))
    patients={}
    for patient in sorted({d['patient'] for d in details}):
        ds=[d for d in details if d['patient']==patient];patients[patient]={m:float(np.mean([d[m] for d in ds])) for m in ['iou','recall','precision','boundary_f1']}
    metrics={m:float(np.mean([d[m] for d in patients.values()])) for m in ['iou','recall','precision','boundary_f1']}
    cross=score_fn(grouped[name]);d=cross['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']
    row=dict(name=name,**metrics,consistency_iou=d,seconds_per_image=float(np.mean(timing[name])),group_seconds=group_times[name])
    rows.append(row);dump(name+'_scores.json',dict(summary=row,patients=patients,slices=details,cross_image=cross));print(row,flush=True)
base=next(r for r in rows if r['name']=='reference');v1=next(r for r in rows if r['name']=='V1')
for r in rows:
    mode=r['name'].split('_')[-1];v0=next((s for s in rows if s['name']=='V0_'+mode),None)
    r['passes']=bool(v0 and r['iou']>=v0['iou']+.05 and r['iou']>=v1['iou']+.05 and r['consistency_iou']>=base['consistency_iou']-.01)
passing=[r for r in rows if r['passes']];rank=lambda r:(-r['consistency_iou'],-r['iou'],r['name'])
selected_row=sorted(passing,key=rank)[0] if passing else None
spectral=sorted([r for r in rows if '_' in r['name']],key=rank)
visual=selected_row or spectral[0]
dump('results.json',dict(rows=rows,recommended=selected_row,figure_candidate=visual,validation_labels_opened=0))
import matplotlib.pyplot as plt
fig,axes=plt.subplots(8,5,figsize=(15,24),layout='constrained')
ef,ea=plt.subplots(8,6,figsize=(16,22),layout='constrained')
from src2.preprocessing import load_image
for rr,j in enumerate(fixed):
    i=ids[j];im=load_image(track(records[i]['image']),cfg);y=target[i]
    axes[rr,0].imshow(im,cmap='gray');axes[rr,0].set_title(f"Patient {records[i]['patient']} / {i}")
    axes[rr,1].imshow(y,cmap='gray');axes[rr,1].set_title('GT: train diagnostic')
    for col,name in enumerate(['V1','V3_auto',visual['name']],2):
        g=inverse_grid(grids[name][j],records[i],mode='nearest',outside=8);axes[rr,col].imshow(im,cmap='gray');axes[rr,col].imshow(np.ma.masked_where(g==8,g),cmap='tab10',vmin=0,vmax=9,alpha=.5)
        p=g==best_segments[name][j]
        if p.any():axes[rr,col].contour(p,levels=[.5],colors='red',linewidths=.7)
        axes[rr,col].set_title(name+'; red=oracle segment')
    for col in range(6):
        v='V0' if col<3 else visual['name'].split('_')[0]
        ea[rr,col].imshow(eigen_pics[f'{j}_{v}'][:,:,col%3],cmap='coolwarm');ea[rr,col].set_title(v+f' eigen {col%3+1}')
    for ax in list(axes[rr])+list(ea[rr]):ax.axis('off')
fig.savefig(OUT/'cue_comparison.png',dpi=140);fig.savefig(OUT/'cue_comparison.pdf');ef.savefig(OUT/'eigenvectors.png',dpi=140)
lines=['# Gate 0 CT cue quality','', 'All scores below are optimistic train200 diagnostics; no validation labels read. No head training.', '', '|Cue / eigen k|Best-segment IoU %|Recall %|Precision %|Boundary F1 %|Cross-image subset IoU %|Seconds/image|Pass|','|---|---:|---:|---:|---:|---:|---:|---|']
for r in rows:lines.append('|'+r['name']+'|'+'|'.join(f'{100*r[m]:.3f}' for m in ['iou','recall','precision','boundary_f1','consistency_iou'])+f"|{r['seconds_per_image']:.3f}|{r['passes']}|")
lines+=['','## Decision',str(selected_row) if selected_row else 'No variant passed. No cue recommended for a new head-training gate.', 'At least one adapted row beats V1 on single-segment IoU.' if any(r['iou']>v1['iou'] for r in rows if r['name'].startswith(('V2','V3','V4','V5'))) else 'No CT-adapted cue beats per-image k-means on best-segment IoU.', '', '## Spatial-cutoff audit', 'src_eagle/vendor/eigen_modules.py:191 defines compute_color_affinity(radius=1) with cutoff at line203; active color_affinity at221–231 has no cutoff, and lalign calls it at273. The active graph uses adj_code at274, replaced by frozen-key A_seg in this diagnostic as declared. Train8 ranges and mass fractions: graph_train8.json. First18 eigenvalues, full spectrum extrema/trace, automatic k and gap for each image: spectra.json.', '', '## Evidence and limits','Producer of every new numeric result: run.py. Calibration: calibration.json; scores: <row>_scores.json; spectrum: spectra.json; runtime excludes cached extraction and separately lists descriptor grouping. Reference graph runtime is unmeasured (0 sentinel; precomputed reference). All per-patient/per-slice numbers are saved in score files.', 'Figures: cue_comparison.png / cue_comparison.pdf; eigenvectors.png. Historical validation figure slices replaced with fixed training slices to respect the closed-label rule; fixed_slices.json records them.', 'Graph construction and descriptor clustering sealed before labels: stageA_seal.json. Training labels only for scoring and selection; train row hashes are in run_provenance.json. No deployment naming or held-out performance established. Label-free cue quality does not establish downstream head-training improvement. Eigenvectors have arbitrary sign and may rotate within degenerate eigenspaces. No further seed variability measured. Earlier fixed validation figure reproduction: UNVERIFIED by design.', '', '## Input/output hashes','See stageA_seal.json, run_provenance.json and final_manifest.json.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
dump('final_manifest.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),inputs=INPUTS,outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='final_manifest.json'},validation_labels_opened=0))
print('COMPLETE',flush=True)
