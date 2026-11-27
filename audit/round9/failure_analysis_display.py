from v31_amended import *
RUN=OUT/'amended';R=guard(True);started=now();seal=read(OUT/'STAGE_A_SEAL_AMENDED.json');assert all(sha(OUT/n)==h for n,h in seal['files'].items())
frozen=read(OUT/'FROZEN_V31.json');frozen_hash=sha(OUT/'FROZEN_V31.json');masks={r['sample_id']:r['mask'] for r in read(MRI/'phase0_label_records.json')}
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
results=[];paths=[];colors=plt.get_cmap('tab20',15)
for seq in ['T1DUAL','T2SPIR']:
 dest=RUN/(seq+'_448');rr=read(dest/'records.json');prob=np.load(dest/'ensemble_probabilities.npy',mmap_mode='r');hist=np.zeros((2,15),np.int64);outside=np.zeros(2,np.int64);per={};selected=[]
 for pid in ['15','20','21','36','38','39'] if seq=='T1DUAL' else []:
  ids=sorted([i for i,r in enumerate(rr) if str(r['patient_id'])==pid],key=lambda i:rr[i]['physical_position']);mid=len(ids)//2;selected+=ids[max(0,mid-1):mid+2]
 fc=frozen['settings'][seq];pred=np.load(dest/f"base_s{fc['scale_multiplier']:g}_t{fc['threshold']:g}.npy",mmap_mode='r');montages={}
 for i,r in enumerate(rr):
  y=np.array(Image.open(masks[r['sample_id']]));p=np.stack([inverse_grid(prob[i,:,:,k],r,'bilinear',0) for k in range(15)]);win=p.argmax(0);outframe=p.sum(0)==0
  for side,code in enumerate([126,189]):
   h=np.bincount(win[y==code],minlength=15);hist[side]+=h;outside[side]+=int((outframe&(y==code)).sum());key=(str(r['patient_id']),side);per.setdefault(key,np.zeros(15,np.int64));per[key]+=h
  if i in selected:
   im=normalize(r['dicom'])[0];h,w=im.shape;pr=np.unpackbits(pred[i,1],axis=-1).reshape(4,320,320)[:,:h,:w];montages.setdefault(str(r['patient_id']),[]).append((im,y,win,pr,r,outframe))
 for side in [0,1]:results.append(dict(sequence=seq,organ=ORGANS[side+1],words=WORDS,counts=hist[side].tolist(),percent=(100*hist[side]/max(1,hist[side].sum())).tolist(),outside_frame_pixels=int(outside[side]),per_patient={p:h.tolist() for (p,s),h in per.items() if s==side}))
 for pid,items in montages.items():
  fig,axes=plt.subplots(len(items),4,figsize=(15,3.8*len(items)),squeeze=False)
  for row,(im,y,win,pr,r,outframe) in zip(axes,items):
   for ax in row:ax.axis('off');ax.imshow(im,cmap='gray',vmin=0,vmax=1)
   row[0].set_title('T1 patient '+pid+' | z='+str(round(r['physical_position'],2)))
   truth=np.zeros_like(y);pm=np.zeros_like(y)
   for j,c in enumerate([63,126,189,252]):truth[y==c]=j+1;pm[pr[j]>0]=j+1
   cm=ListedColormap(['black','red','cyan','lime','yellow'])
   row[1].imshow(np.ma.masked_where(truth==0,truth),cmap=cm,vmin=0,vmax=4,alpha=.65);row[1].set_title('Ground truth (diagnostic only)')
   row[2].imshow(np.ma.masked_where(outframe,win),cmap=colors,vmin=-.5,vmax=14.5,alpha=.7);row[2].set_title('Winning ensemble prompt')
   row[3].imshow(np.ma.masked_where(pm==0,pm),cmap=cm,vmin=0,vmax=4,alpha=.65);row[3].set_title(f"Frozen F1 x{fc['scale_multiplier']:g} t{fc['threshold']:g}")
  from matplotlib.patches import Patch
  fig.legend(handles=[Patch(color=colors(k),label=w) for k,w in enumerate(WORDS)],loc='lower center',ncol=5,fontsize=8)
  fig.suptitle('Exploratory; label-free inference with label-assisted development choices\nGT/F1 colours: liver red; right kidney cyan; left kidney green; spleen yellow');fig.tight_layout(rect=[0,.075,1,.97]);p=OUT/f'T1_patient{pid}_prompt_winners_display.png';fig.savefig(p,dpi=150);plt.close(fig);paths.append(str(p))
assert sha(OUT/'FROZEN_V31.json')==frozen_hash
dump(RUN/'FAILURE_ANALYSIS_DISPLAY.json',dict(kidney_winners=results,figures=paths,uses_labels='scoring and diagnostic overlays only; cannot change settings',probability_storage='fp16, inversebilinear, ties wordorder; outsideframe flagged',frozen_contract_unchanged=True))
dump(RUN/'failure_display_ledger.json',dict(started=started,finished=now(),reads=R,usage='PartE scoring/diagnostics only',patients=['15','20','21','36','38','39'],frozen_sha256=frozen_hash));print('FAILURE_DIAGNOSTICS_COMPLETE',flush=True)
