from mask_rule import *
from ranking import compactness,select
import time
R=guard('A');start=time.monotonic();parent=BASE/'round3/T2SPIR/repair_full_body';data=parent/'data';deps={};outputs={}
scripts={n:sha(OUT/n) for n in ['helpers.py','mask_rule.py','ranking.py','stage_a.py','stage_b.py']}
def dep(f):
 f=Path(f)
 if str(f) not in deps:deps[str(f)]=sha(f)
 return f
rr=read(dep(data/'records.json'));geom=np.load(dep(data/'geometry.npy'));feat=np.load(dep(data/'features.npy'),mmap_mode='r');ims=[];bodies=[]
for r in rr:
 im,body,box,flags=normalize_repaired(dep(r['dicom']));assert flags==r['flags'];ims.append(im);bodies.append(body)
print('IMAGES',len(rr),flush=True)
pairs=[]
for patient in sorted({r['patient_id'] for r in rr},key=int):
 ix=sorted([i for i,r in enumerate(rr) if r['patient_id']==patient],key=lambda i:(rr[i]['physical_position'],rr[i]['instance']))
 pairs.extend(zip(ix[:-1],ix[1:]))
for k in [8,16]:
 for seed in [0,1,2]:
  old=parent/f'k{k}_s{seed}';folder=OUT/f'k{k}_s{seed}';folder.mkdir(exist_ok=False);meta=read(dep(old/'fit.json'));names=read(dep(old/'naming.json'));centers=np.load(dep(old/'centers.npy'));raw=np.load(dep(old/'raw_clusters.npy'));cm=np.zeros(k);areas=np.zeros(k);sn=np.zeros(k);ss=np.zeros(k);ni=np.zeros(k);frames=[]
  for i,r in enumerate(rr):
   valid=geom[i,:,0].reshape(28,28)>0
   for c in range(k):
    m=(raw[i]==c)&valid;a=int(m.sum());cm[c]+=a*compactness(m);areas[c]+=a
   # Intensity is descriptive only, using the unchanged normalized image.
   native=p.inverse_grid(raw[i],r,'nearest',k).astype(int)
   for c in range(k):
    vals=ims[i][(native==c)&bodies[i]].astype(np.float64);ni[c]+=len(vals);sn[c]+=vals.sum();ss[c]+=np.square(vals).sum()
   y0,x0,y1,x1=r['body_bbox'];ys=np.clip(np.floor(y0+(np.arange(64)+.5)*(y1-y0+1)/64).astype(int),0,r['shape'][0]-1);xs=np.clip(np.floor(x0+(np.arange(64)+.5)*(x1-x0+1)/64).astype(int),0,r['shape'][1]-1)
   frame=native[np.ix_(ys,xs)].copy();frame[~bodies[i][np.ix_(ys,xs)]]=k;frames.append(frame)
  inter=np.zeros(k);den=np.zeros(k)
  for a,b in pairs:
   for c in range(k):
    u,v=frames[a]==c,frames[b]==c;inter[c]+=2*np.count_nonzero(u&v);den[c]+=u.sum()+v.sum()
  cm=np.divide(cm,areas,out=np.zeros(k),where=areas>0);continuity=np.divide(inter,den,out=np.zeros(k),where=den>0)
  ranked,gated,ranking=select(meta['N2_stats'],cm,continuity)
  nn={'N1':names['N1'],'baseline_N2':names['N2'],'baseline_N3':names['N3'],'rank_N2':ranked,'gate_N2':gated}
  for tag in ['rank','gate']:nn[tag+'_N3']={o:nn[tag+'_N2'][o] if nn[tag+'_N2'][o]==names['N1'][o] else None for o in names['N1']}
  mu=np.divide(sn,ni,out=np.zeros(k),where=ni>0);sd=np.sqrt(np.maximum(0,np.divide(ss,ni,out=np.zeros(k),where=ni>0)-mu**2))
  dump(folder/'naming.json',dict(names=nn,ranking=ranking,compactness=cm.tolist(),continuity=continuity.tolist(),intensity_mean=mu.tolist(),intensity_std=sd.tolist(),intensity_pixels=ni.tolist(),stats=meta['N2_stats'],adjacent_pairs=len(pairs)))
  sources={};known={tuple(names[rule][o] for o in ['liver','spleen','kidney']):rule for rule in ['N1','N2','N3']};made={}
  for rule,n in nn.items():
   ident=tuple(n[o] for o in ['liver','spleen','kidney'])
   if ident in known:
    sources[rule]={kind:str(dep(old/f'{known[ident]}_{kind}_packed.npy')) for kind in ['hard','soft_f1']};continue
   if ident in made:sources[rule]=made[ident];continue
   arrays={kind:np.lib.format.open_memmap(folder/f'{rule}_{kind}_packed.npy',mode='w+',dtype=np.uint8,shape=(len(rr),4,12800)) for kind in ['hard','soft_f1']}
   for i,r in enumerate(rr):
    prediction=p.predict(feat[i],ims[i],r,centers,meta['temperature'],n)[1]
    for kind,a in arrays.items():
     padded=np.zeros((4,320,320),np.uint8);h,w=r['shape'];padded[:,:h,:w]=prediction[kind];a[i]=np.packbits(padded.reshape(4,-1),axis=1)
   for a in arrays.values():a.flush()
   sources[rule]={kind:str(folder/f'{rule}_{kind}_packed.npy') for kind in arrays};made[ident]=sources[rule]
  dump(folder/'predictions.json',sources);print('SEALED_FIT',k,seed,nn,'elapsed',round(time.monotonic()-start,1),flush=True)
assert scripts=={n:sha(OUT/n) for n in scripts}
dump(OUT/'stageA_ledger.json',dict(timestamp=stamp(),labels_read=False,reads=sorted(R),seconds=time.monotonic()-start))
for f in OUT.glob('k*/*'):
 if f.is_file():outputs[str(f.relative_to(OUT))]=sha(f)
for n in ['DECLARED.md','stageA_ledger.json']:outputs[n]=sha(OUT/n)
dump(OUT/'stageA_manifest.json',dict(timestamp=stamp(),labels_read=False,scripts=scripts,outputs=outputs,dependencies=deps));print('STAGE_A_SEALED',sha(OUT/'stageA_manifest.json'),flush=True)
