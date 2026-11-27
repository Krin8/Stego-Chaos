from helpers import *
from torch.utils.data import DataLoader,TensorDataset
R=guard();index={v['sample_id']:v['mask'] for v in read(BASE/'phase0_label_records.json')};out=[]
for seq in ('T1DUAL','T2SPIR'):
 rr=read(BASE/seq/'records.json');features=np.load(BASE/seq/'features.npy',mmap_mode='r');labels=[np.array(Image.open(index[r['sample_id']])) for r in rr];targets=[]
 for r,y in zip(rr,labels):
  channels=[]
  for code in CODES:
   c=p.crop_image((y==code).astype(np.float32),r['box']);channels.append(torch.nn.functional.interpolate(torch.from_numpy(c)[None,None],(28,28),mode='area')[0,0])
  targets.append(torch.stack(channels).permute(1,2,0).reshape(784,4))
 targets=torch.stack(targets);patients=sorted({r['patient_id'] for r in rr},key=int);rng=np.random.default_rng(0);folds=[a.tolist() for a in np.array_split(rng.permutation(patients),5)];dump(OUT/f'probe_{seq}_folds.json',folds)
 acc={(o,s):{} for o in ORGANS[:4] for s in ('native','224')}
 for fold,held in enumerate(folds):
  torch.manual_seed(fold);train=[i for i,r in enumerate(rr) if r['patient_id'] not in held];test=[i for i,r in enumerate(rr) if r['patient_id'] in held]
  x=torch.from_numpy(np.array(features[train]).reshape(-1,768));y=targets[train].reshape(-1,4);loader=DataLoader(TensorDataset(x,y),batch_size=8192,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(fold));model=torch.nn.Linear(768,4);opt=torch.optim.Adam(model.parameters(),lr=.01);history=[]
  for epoch in range(30):
   model.train();total=0.;n=0
   for xx,yy in loader:
    opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(model(xx),yy);loss.backward();opt.step();total+=loss.item()*len(xx);n+=len(xx)
   history.append(total/n)
  model.eval();torch.save(dict(state_dict=model.state_dict(),fold=fold,held_patients=held,train_patients=sorted(set(patients)-set(held),key=int),epochs=30,loss=history),OUT/f'probe_{seq}_fold{fold}.pt')
  with torch.inference_mode():
   for i in test:
    r=rr[i];prob=model(torch.from_numpy(np.array(features[i]))).sigmoid().numpy();im=p.normalize(r['dicom'])[0]
    for j,o in enumerate(ORGANS[:4]):
     field=p.inverse_grid(prob[:,j].reshape(28,28),r,'bilinear',0);pr=refine(field,im,r,o);yy=labels[i]==CODES[j]
     for scale in ('native','224'):
      a,b=(pr,yy) if scale=='native' else (p.resize224(pr),p.resize224(yy));d=acc[(o,scale)];d.setdefault(r['patient_id'],np.zeros(4,np.int64));d[r['patient_id']]+=counts(a,b)
  del x,y,loader;print('PROBE',seq,fold,'held',held,'final_loss',history[-1],flush=True)
 for (o,scale),v in acc.items():out.append(dict(sequence=seq,organ=o,scale=scale,**finalize(v)))
 dump(OUT/f'probe_{seq}_scores.json',[v for v in out if v['sequence']==seq])
dump(OUT/'probe_scores.json',out);dump(OUT/'probe_ledger.json',dict(timestamp=stamp(),reads=sorted(R),labels_use='other-fold labels train supervised diagnostic; held-fold labels score only'))
