from helpers import *
R=guard();seal=read(OUT/'stageA_manifest.json')
for field in ['outputs','scripts','dependencies']:
 for n,h in seal[field].items():assert sha(Path(n) if field=='dependencies' else OUT/n)==h,n
index={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};results=[];naming=[];confusions=[]
for seq in ['T1DUAL','T2SPIR']:
 for arm in ['original_crop_all','original_crop_body','full_frame_all','full_frame_body']+(['repair_full_body'] if seq=='T2SPIR' else []):
  dest=OUT/seq/arm;data=Path(read(dest/'inputs.json')['data']);rr=read(data/'records.json');ys=[np.array(Image.open(index[r['sample_id']])) for r in rr];ys224=[p.resize224(y) for y in ys]
  for k in [8,16]:
   for seed in [0,1,2]:
    folder=dest/f'k{k}_s{seed}';names=read(folder/'naming.json');raw=np.load(folder/'raw_clusters.npy',mmap_mode='r');conf=np.zeros((k,5),np.int64);total=np.zeros(5,np.int64)
    for i,r in enumerate(rr):
     pred=p.inverse_grid(raw[i],r,'nearest',k).astype(int);y=np.zeros_like(ys[i],int)
     for j,code in enumerate(CODES,1):y[ys[i]==code]=j
     conf+=np.bincount((pred*5+y).ravel(),minlength=(k+1)*5).reshape(k+1,5)[:k];total+=np.bincount(y.ravel(),minlength=5)
    confusions.append(dict(sequence=seq,arm=arm,k=k,seed=seed,cluster_by_label=conf.tolist(),label_totals=total.tolist(),label_order=['background']+ORGANS[:4]))
    for organ,cols in [('liver',[1]),('spleen',[4]),('kidney',[2,3])]:
     tp=conf[:,cols].sum(1);fp=conf.sum(1)-tp;tot=int(total[cols].sum());precision=tp/np.maximum(1,tp+fp);iou=tp/np.maximum(1,tot+fp);majority=np.flatnonzero(precision>.5).tolist();maj=max(majority,key=lambda c:(tp[c],-c)) if majority else None;opt=int(iou.argmax())
     for rule in ['N1','N2','N3']:
      c=names[rule][organ];naming.append(dict(sequence=seq,arm=arm,k=k,seed=seed,organ=organ,rule=rule,selected=c,abstained=c is None,majority_set=majority,majority_choice=maj,optimal_choice=opt,in_majority=c is not None and c in majority,equals_majority=c is not None and c==maj,equals_optimal=c is not None and c==opt,selected_precision=None if c is None else float(precision[c]),selected_recall=None if c is None else float(tp[c]/max(1,tot)),optimal_precision=float(precision[opt]),optimal_recall=float(tp[opt]/max(1,tot)),optimal_iou=float(iou[opt])))
    for rule in ['N1','N2','N3']:
     for method in ['hard','soft_f1']:
      packed=np.load(folder/f'{rule}_{method}_packed.npy',mmap_mode='r');acc={(o,scale):{} for o in ORGANS for scale in ['native','224']}
      for i,r in enumerate(rr):
       h,w=r['shape'];pred=np.unpackbits(packed[i],axis=1).reshape(4,320,320)[:,:h,:w];pred=np.concatenate([pred,(pred[1]|pred[2])[None]],0)
       for j,o in enumerate(ORGANS):
        for scale in ['native','224']:
         a,b=(pred[j],target(ys[i],o)) if scale=='native' else (p.resize224(pred[j]),target(ys224[i],o));v=acc[(o,scale)];v.setdefault(r['patient_id'],np.zeros(4,np.int64));v[r['patient_id']]+=counts(a,b)
      for (o,scale),v in acc.items():
       key='kidney' if 'kidney' in o else o;c=names[rule][key];results.append(dict(sequence=seq,arm=arm,k=k,seed=seed,rule=rule,method=method,scale=scale,organ=o,selected=c,abstained=c is None,**finalize(v)))
    print('SCORED',seq,arm,k,seed,flush=True)
dump(OUT/'scores.json',results);dump(OUT/'naming_diagnostics.json',naming);dump(OUT/'confusions.json',confusions);dump(OUT/'stageB_ledger.json',dict(timestamp=stamp(),reads=sorted(R),labels_use='Evaluation and cluster naming diagnostic only; no choices fed back to StageA'))
