from mask_rule import *
R=guard();seal=read(OUT/'stageA_manifest.json');assert sha(OUT/'mask_rule.py')==seal['scripts']['mask_rule.py']
idx={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};tokens=[];grids=[];retention=[]
for seq in ['T1DUAL','T2SPIR']:
 rr=read(BASE/seq/'records.json');acc={(frame,o):{} for frame in ['original_crop','full_frame'] for o in ORGANS};nacc={};racc={}
 for r in rr:
  y=np.array(Image.open(idx[r['sample_id']]));full=dict(r,box=[0,0,r['shape'][0]])
  for o in ORGANS:
   yy=target(y,o)
   for frame,rec in [('original_crop',r),('full_frame',full)]:
    crop=p.crop_image(yy.astype(np.float32),rec['box']);f=torch.nn.functional.interpolate(torch.from_numpy(crop)[None,None],(28,28),mode='area')[0,0].numpy();recon=p.inverse_grid((f>.5).astype(np.float32),rec,'nearest',0)>0;v=acc[(frame,o)];v.setdefault(r['patient_id'],np.zeros(4,np.int64));v[r['patient_id']]+=counts(recon,yy)
    key=(frame,o,r['patient_id']);nacc.setdefault(key,[]);nacc[key].append(dict(majority=float((f>.5).sum()),occupied=float((f>0).sum()),equivalent=float(f.sum()),organ_present=bool(yy.any())))
  if seq=='T2SPIR':
   _,old,_,_=p.normalize(r['dicom']);_,new,_,_=normalize_repaired(r['dicom']);g0,_,_=p.geometry(old,full['box']);g1,_,_=p.geometry(new,full['box']);e0=p.inverse_grid((g0[:,0]>0).reshape(28,28),full,'nearest',0)>0;e1=p.inverse_grid((g1[:,0]>0).reshape(28,28),full,'nearest',0)>0
   for o in ORGANS:
    yy=target(y,o);key=(r['patient_id'],o);racc.setdefault(key,np.zeros(5,np.int64));racc[key]+=np.array([yy.sum(),(yy&old).sum(),(yy&new).sum(),(yy&e0).sum(),(yy&e1).sum()])
 for (frame,o),v in acc.items():grids.append(dict(sequence=seq,frame=frame,organ=o,grid=28,**finalize(v)))
 for (frame,o,pid),v in nacc.items():
  present=[r for r in v if r['organ_present']];tokens.append(dict(sequence=seq,frame=frame,organ=o,patient=pid,slices=len(v),organ_present_slices=len(present),all_slices={k:float(np.mean([r[k] for r in v])) for k in ['majority','occupied','equivalent']},organ_present_slices_mean={k:float(np.mean([r[k] for r in present])) if present else None for k in ['majority','occupied','equivalent']}))
 for (pid,o),v in racc.items():retention.append(dict(sequence=seq,patient=pid,organ=o,**dict(zip(['organ_pixels','old_body_pixels','new_body_pixels','old_eligible_pixels','new_eligible_pixels'],map(int,v)))))
 print('DIAGNOSTICS',seq,flush=True)
dump(OUT/'tokens_per_organ.json',tokens);dump(OUT/'grid_ceilings.json',grids);dump(OUT/'retention.json',retention);dump(OUT/'diagnostics_ledger.json',dict(timestamp=stamp(),reads=sorted(R),labels_use='Token count, majority reconstruction, body/eligible-token retention diagnostics only, after fixed rule and StageA seal'))
