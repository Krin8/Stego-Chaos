from v3 import *
R=guard(labels=False);started=now();model=Model();r7=ROOT/'audit/round7';r5=ROOT/'audit/round5'
assert sha(OUT/'DECLARED.md')==read(OUT/'MANIFEST.json')['declaration_sha256']
assert read(OUT/'PARAMETERS.json')['CT_fit']=='train16'
verified=verify_from_manifest(r7,'FINAL_MANIFEST.json',['records.json','CT_224/V12_features.npy']+[f'CT_{res}/k8_s{s}/{n}' for res in [224,448] for s in range(3) for n in ['centers.npy','fit.json']])
verified.update(verify_from_manifest(r5,'round5_manifest.json',['phaseB/V12_features.npy']));rr=read(r7/'records.json');d=OUT/'CT';d.mkdir(exist_ok=True);assert read(d/'records.json')==rr
for res in [448]:
 dest=d/str(res);dest.mkdir();g=res//16;feat=np.load(r7/'CT_224/V12_features.npy' if res==224 else r5/'phaseB/V12_features.npy',mmap_mode='r')
 arrays={a:np.lib.format.open_memmap(dest/(a+'.npy'),mode='w+',dtype=np.uint8,shape=(len(rr),2,4,32768)) for a in ['V3-base','V3-shift','K8-s0','K8-s1','K8-s2']}
 fits={s:read(r7/f'CT_{res}/k8_s{s}/fit.json') for s in range(3)};centers={s:np.load(r7/f'CT_{res}/k8_s{s}/centers.npy') for s in range(3)}
 for start in range(0,len(rr),8):
  ids=list(range(start,min(start+8,len(rr))));ims=[]
  for i in ids:
   with Image.open(rr[i]['image']) as im:ims.append(np.array(im,np.float32)/65535.)
  inp=torch.stack([image_tensor(crop_image(im,rr[i]['box']),res) for im,i in zip(ims,ids)]);base=model.probability(feat[ids], 'CT').reshape(len(ids),g,g,15);shift=model.shifted(inp,base,'CT')
  for j,i in enumerate(ids):
   for a,p,sh in [('V3-base',base[j],False),('V3-shift',shift[j],True)]:arrays[a][i]=pack(predict(p,ims[j],rr[i],'CT',res,sh),512)
   for s in range(3):
    pred=np.zeros((2,4,512,512),np.uint8);f=fits[s];c=f['N3']
    if c is not None:
     ds=distances(np.asarray(feat[i],np.float32),centers[s]);w=np.exp(-(ds-ds.min(1,keepdims=True))/f['temperature']);w/=w.sum(1,keepdims=True)
     pred[0,0]=inverse_grid((ds.argmin(1)==c).reshape(g,g).astype(np.float32),rr[i],'nearest',0)>=.5
     pred[1,0]=finish(largest(guided(ims[j],inverse_grid(w[:,c].reshape(g,g),rr[i],'bilinear',0))>=.5,np.ones((3,3),int)))
    arrays[f'K8-s{s}'][i]=pack(pred,512)
  if start%160==0:print('CT',res,start,len(rr),flush=True)
 for a in arrays.values():a.flush()
 # Record exact replay differences, then preserve previously sealed validation reference predictions.
 idx=[i for i,r in enumerate(rr) if r['split']=='val'];assert np.array_equal(arrays['V3-base'][idx,:,0],np.load(r7/f'CT_{res}/M1_V12.npy'))
 differences=[]
 for s in range(3):
  old=np.load(r7/f'CT_{res}/k8_s{s}/predictions.npy');delta=np.unpackbits(arrays[f'K8-s{s}'][idx,:,0]^old,axis=-1).sum(axis=(0,2));differences.append(dict(seed=s,different_pixels_by_kind=delta.tolist()))
  arrays[f'K8-s{s}'][idx,:,0]=old;arrays[f'K8-s{s}'].flush()
 dump(dest/'replay_differences.json',differences)
 dump(dest/'index.json',{a:dict(kind='packed',path=str(dest/(a+'.npy'))) for a in arrays});dump(dest/'checks.json',dict(exact_prior_val_prediction_match=True,reference_policy='reuse sealed Round7 val predictions; train predictions computed freshly',fit_patient_ids=fits[0]['fit_patient_ids'],logit_scale=model.scale,verified=verified))
dump(d/'ledger.json',dict(started=started,finished=now(),labels_read=False,reads=R));print('CT_COMPLETE',flush=True)
