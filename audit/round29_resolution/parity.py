from shared import *
gate('parity');tr=model()
triples=sorted((fold[c],c,k) for c in cases for k in ks)
tests=[triples[j] for j in np.random.default_rng(20261112).choice(len(triples),20,replace=False)];save('SAMPLE.json',tests);rs=[]
with torch.inference_mode(),zipfile.ZipFile(sel.ARCH) as ar:
 for c in dict.fromkeys(c for _,c,_ in tests):
  meta,t,win=volume(ar,c);tnew=[]
  for i,w in enumerate(win):
   gate('parity slice '+c);im=w.astype(np.float32)/65535.;box=base.body_box(im);assert box==meta['boxes'][i]
   q=token(tr,base.img_tensor(base.crop(im,box))[None])[0].permute(1,2,0).contiguous().numpy().reshape(784,768).astype(np.float16)
   bad=q.view(np.uint16)!=t[i].view(np.uint16)
   if np.any(bad):
    ij=tuple(np.argwhere(bad)[0]);save('PARITY_STOP.json',dict(kind='features',case=c,slice=meta['z_indices'][i],patch=int(ij[0]),channel=int(ij[1]),mismatches=int(bad.sum()),expected=float(t[i][ij]),actual=float(q[ij])));raise RuntimeError('feature parity stop')
   tnew.append(q)
  for f,_,k in [v for v in tests if v[1]==c]:
   expected=ref(c,k);ctr=centers(f,k);actual=np.concatenate([maps.kmeans_assign(gridcode(tnew[j:j+8]),ctr).reshape(-1,784) for j in range(0,len(tnew),8)])
   b=actual!=expected;rs.append(dict(fold=f,case=c,K=k,slices=len(win),feature_word_differences=0,patches=b.size,hard_id_differences=int(b.sum())));save('PARITY.json',rs)
   if b.any():
    i,j=np.argwhere(b)[0];save('PARITY_STOP.json',dict(kind='cluster_ids',case=c,K=k,fold=f,z=meta['z_indices'][int(i)],patch=int(j),expected=int(expected[i,j]),actual=int(actual[i,j])));raise RuntimeError('hard map parity stop')
