from helpers import *
from scipy.stats import spearmanr
R=guard();labels_index={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};results=[];body_rows=[]
for seq in ('T1DUAL','T2SPIR'):
 rr=read(BASE/seq/'records.json');ff=np.load(BASE/seq/'features.npy',mmap_mode='r');ys=[np.array(Image.open(labels_index[r['sample_id']])) for r in rr];planes=[]
 for i,r in enumerate(rr):
  im,body,_,flags=p.normalize(r['dicom']);a=p.pydicom.dcmread(r['dicom']).pixel_array.astype(np.float32);planes.append(im);body_rows.append(dict(sequence=seq,patient=r['patient_id'],sample_id=r['sample_id'],shape=r['shape'],slice_count=1,raw_body_mean=float(a[body].mean()),raw_body_std=float(a[body].std()),normalized_body_mean=float(im[body].mean()),normalized_body_std=float(im[body].std()),low=flags['low'],high=flags['high'],body_fraction=float(body.mean())))
 for scope in ('transductive','inductive'):
  ids=[i for i,r in enumerate(rr) if scope=='transductive' or r['split']=='val']
  for k in (8,16,5):
   for seed in (0,1,2):
    key=f'{scope}_k{k}_s{seed}';folder=BASE/seq/key;fit=read(folder/'fit.json');centers=np.load(folder/'centers.npy');raw=np.load(folder/'raw_clusters.npy');naming=read(folder/'naming.json') if k!=5 else None;conf=np.zeros((k,5),np.int64);total=np.zeros(5,np.int64)
    for i in ids:
     pred=p.inverse_grid(raw[i],rr[i],'nearest',k).astype(int);y=np.zeros_like(ys[i],int)
     for j,code in enumerate(CODES,1):y[ys[i]==code]=j
     valid=pred<k;conf+=np.bincount((pred[valid]*5+y[valid]).ravel(),minlength=k*5).reshape(k,5);total+=np.bincount(y.ravel(),minlength=5)
    mappings={};organrows=[]
    for organ in ORGANS:
     cols=[2,3] if organ=='kidney' else [ORGANS.index(organ)+1];tp=conf[:,cols].sum(1);fp=conf.sum(1)-tp;tot=int(total[cols].sum());maj=np.flatnonzero(tp>fp).tolist();opt=subset_optimal(tp,fp,tot);single=int(np.argmax(tp/np.maximum(1,tot+fp)));rec=int(tp.argmax());mappings[organ]=dict(majority=maj,optimal=opt)
     row=dict(sequence=seq,scope=scope,k=k,seed=seed,organ=organ,majority=dict(clusters=maj,**subset_stats(tp,fp,tot,maj)),optimal=dict(clusters=opt,**subset_stats(tp,fp,tot,opt)),best_single=dict(cluster=single,**subset_stats(tp,fp,tot,[single])),max_recall_single=dict(cluster=rec,**subset_stats(tp,fp,tot,[rec])),crop_target_coverage=float(tp.sum()/max(1,tot)),ranking=[dict(cluster=c,**subset_stats(tp,fp,tot,[c])) for c in range(k)])
     if naming:
      o='kidney' if 'kidney' in organ else organ;j=p.OBJECTS.index(o);z=np.array(naming['z_scores'])[:,j];n1=sorted(range(k),key=lambda c:(-z[c],c))[:3];stats=fit['N2_stats'];n2=naming['N2'];pool=[v for v in stats if v['area']>0]
      if o=='liver':eligible=[v for v in pool if v['x']<.5 and v['y']<.5];eligible.sort(key=lambda v:(-v['area'],v['cluster']))
      elif o=='spleen':eligible=[v for v in pool if v['cluster']!=n2['liver'] and v['x']>.5 and v['y']>.5];eligible.sort(key=lambda v:(-v['area'],v['cluster']))
      else:eligible=[v for v in pool if v['cluster'] not in (n2['liver'],n2['spleen']) and v['y']>.5];eligible.sort(key=lambda v:((v['x']-.5)**2+(v['y']-.75)**2,v['cluster']))
      top=[v['cluster'] for v in eligible[:3]];assert (top[0] if top else None)==n2[o]
      row.update(N1_top3=n1,N1_top3_z=[float(z[c]) for c in n1],N2_top3=top,N2_top3_stats=eligible[:3],N1=naming['N1'][o],N2=n2[o],N3=naming['N3'][o],N3_reason='accepted: same cluster' if naming['N3'][o] is not None else 'abstained: no N2 eligible cluster' if n2[o] is None else 'abstained: N1/N2 disagree',N1_in_majority=naming['N1'][o] in maj,N2_in_majority=n2[o] in maj,N1_in_optimal=naming['N1'][o] in opt,N2_in_optimal=n2[o] in opt,N1_equals_best_single=naming['N1'][o]==single,N2_equals_best_single=n2[o]==single)
     else:row.update(N1_top3=None,N2_top3=None,N3=None,N3_reason='N/A: sealed K5 has no naming')
     organrows.append(row)
    accum={(o,m):{} for o in ORGANS for m in ('majority','optimal')};fixed_preds={}
    for i in ids:
     r=rr[i];d=p.distances(ff[i],centers);w=np.exp(-(d-d.min(1,keepdims=True))/fit['temperature']);w/=w.sum(1,keepdims=True)
     for organ in ORGANS:
      for method,sub in mappings[organ].items():
       pred=subset_f1(w,sub,planes[i],r,organ);acc=accum[(organ,method)];acc.setdefault(r['patient_id'],np.zeros(4,np.int64));acc[r['patient_id']]+=counts(pred,target(ys[i],organ))
       if scope=='transductive' and k==8 and seed==0 and r['sample_id'] in read(BASE/'fixed_slices.json')[seq] and method=='optimal':fixed_preds.setdefault(r['sample_id'],{})[organ]=pred.astype(np.uint8)
    for row in organrows:
     for method in ('majority','optimal'):row[method]['f1']=finalize(accum[(row['organ'],method)])
     results.append(row)
    if fixed_preds:
     for sid,org in fixed_preds.items():
      (OUT/'fixed_predictions').mkdir(exist_ok=True);np.savez_compressed(OUT/'fixed_predictions'/f'{hashlib.sha256(sid.encode()).hexdigest()}.npz',**org)
    dump(OUT/f'diagnostic_{seq}_{key}.json',organrows);print('DIAG',seq,key,flush=True)
dump(OUT/'diagnostics.json',results);dump(OUT/'body_stats_slices.json',body_rows);dump(OUT/'diagnostics_ledger.json',dict(timestamp=stamp(),label_use='scoring and optimistic mapping diagnosis only',reads=sorted(R)))
