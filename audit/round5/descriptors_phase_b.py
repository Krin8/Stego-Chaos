from common import *
R=guard(labels=False);D=OUT/'phaseB';variants=read(D/'timing.json')['variants'];rr=read(ROOT/'audit/naming/image_records.json');geom=np.load(ROOT/'audit/naming/body_patch_geometry.npy',mmap_mode='r');train=[i for i,r in enumerate(rr) if r['split']=='train'];result=[]
# Exact train population feature moments; blockwise accumulator, no masks/labels.
for variant in variants:
 f=np.load(D/(variant+'_features.npy'),mmap_mode='r');n=0;s=np.zeros(768,np.float64);ss=np.zeros((768,768),np.float64);means=[];token_cos=0.;token_n=0
 for i in train:
  a=np.asarray(f[i],np.float64)[geom[i,:,0]>0];n+=len(a);s+=a.sum(0);ss+=a.T@a;mu=a.mean(0);unit=mu/max(np.linalg.norm(mu),1e-12);means.append(unit);token_cos+=float((a@unit).sum());token_n+=len(a)
 cov=(ss-np.outer(s,s)/n)/max(1,n-1);eig=np.linalg.eigvalsh(cov)[::-1].clip(0);p=eig/eig.sum();rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0]))));a=np.array(means);cross=(np.square(a.sum(0)).sum()-np.square(a).sum())/(len(a)*(len(a)-1))
 result.append(dict(variant=variant,fit_patients=16,images=len(train),body_tokens=n,effective_rank=rank,pca_explained_variance_ratio=p.tolist(),mean_cross_image_cosine=float(cross),mean_patch_to_body_mean_cosine=token_cos/token_n,definition='Cross-image cosine of L2-normalized per-image BODY-token mean, all unordered distinct train image pairs; patch cosine to own image BODY-token mean; covariance/effective rank on all train BODY tokens. Label-free diagnostic only.'));print(variant,rank,cross,flush=True)
dump(D/'descriptors.json',result);dump(D/'descriptor_ledger.json',R)
