from graphs import *
import time
assert read(OUT/'first_check.json')['passed'];assert not (OUT/'stage_a_seal.json').exists()
plan=read('audit/eagle_diag/feature_plan.json');ids=plan['anchors'];records=read('audit/naming/image_records.json');assert all(records[i]['split']=='train' for i in ids)
lookup={i:j for j,i in enumerate(plan['extraction_ids'])};p=read('src_eagle/configs/ct_seed0_full.json')['preprocessing'];sigma=read('audit/eagle_gate0/calibration.json')['sigma_rgb']
tokens=np.load(resident(ROOT/'audit/improve/B2_448_features.npy'),mmap_mode='r');images=np.load(resident(ROOT/'audit/eagle_diag/sample_images.npy'),mmap_mode='r')
centers=norm(np.load(track(read(OUT/'first_check.json')['dictionary'])))
# Actual project extraction, only local weight-folder override.
from src2.backbone import load_backbone,tokens as extract_tokens
cfg=read('src2/configs/pipeline.yaml');folder=Path('/Users/navneetbavineni/.cache/huggingface/hub/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots/9f341de24bfb00180f1b847274256e9b65a3a32e')
for n in ['open_clip_pytorch_model.bin','open_clip_config.json']:track(folder/n)
cfg['paths']['backbone_folder']=str(folder);cfg['_root']=str(ROOT)
for n in ['src2/backbone.py','src2/utils.py','audit/eicue_ec1/graphs.py','audit/eicue_ec1/common.py']:track(n)
full=load_backbone(cfg);assert not full.training and not any(v.requires_grad for v in full.parameters())
rng=np.random.default_rng(20261106);mu=np.array(p['mean'],np.float32)[:,None,None];sd=np.array(p['std'],np.float32)[:,None,None]
base=[];aug=[];features=[];augfeatures=[];stats=[];perturb=[];t0=time.monotonic();old=np.load(OUT/'reproduction.npz')['dense']
for j,i in enumerate(ids):
 start=time.monotonic();im=np.array(images[lookup[i]]);f=norm(tokens[i]);u=(im*sd+mu).mean(0).clip(0,1);delta=int(rng.choice([-10,10]));noise=rng.normal(0,.01,u.shape);ua=np.clip(u-delta/400+noise,0,1).astype(np.float32);ima=(np.repeat(ua[None],3,axis=0)-mu)/sd
 ft=extract_tokens(full,torch.from_numpy(ima)[None]).permute(0,2,3,1).reshape(784,768).cpu().numpy().astype(tokens.dtype);fa=norm(ft)
 b=construct(f,im,p,sigma);a=construct(fa,ima,p,sigma);assert np.array_equal(b['E0']['grid'],old[j]),f'E0 changed row {j}'
 base.append(b);aug.append(a);features.append(f);augfeatures.append(fa);perturb.append(dict(index=i,delta_hu=delta,noise_sha256=hashlib.sha256(noise).hexdigest(),aug_tokens_sha256=hashlib.sha256(ft.tobytes(order="C")).hexdigest()))
 for arm in b:
  for version,obj in [('original',b[arm]),('perturbed',a[arm])]:stats.append(dict(index=i,arm=arm,version=version,k=obj['k'],nodes=len(obj['keep']),first_eigenvalues=obj['vals'],sigma_hu=obj['sigma_hu'],body_fallback=obj['body_fallback'],sign_fallbacks=obj['sign_fallbacks']))
 print(f'Graphs+aug {j+1}/200; slice {time.monotonic()-start:.2f}s; elapsed {time.monotonic()-t0:.1f}s',flush=True)
del full
cues={};groups={};auggrids={};shared={};stability=[]
# Same eight train images as the pilot basis test.
with np.load(track('audit/eagle_gate0/eigenvectors_fixed.npz')) as z:fixed=[int(n.split('_')[0]) for n in sorted(z.files) if n.endswith('_V0')]
assert len(fixed)==8
basis=[]
with np.load(ROOT/'audit/eagle_gate0/eigenvectors_fixed.npz') as z:
 for n in sorted(z.files):
  if not n.endswith('_V0'):continue
  x=z[n].reshape(784,3);g=partition(x,32)
  for col in range(3):
   y=x.copy();y[:,col]*=-1;basis.append(dict(embedding=n,axis=col,ari=adjusted_rand_score(g,partition(y,32))))
for arm in ['E0','E1','E2','E3']:
 cues[arm]=np.array([b[arm]['grid'] for b in base]);train=np.concatenate([b[arm]['eigen'][b[arm]['body']] for b in base]);km=KMeans(n_clusters=8,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',random_state=0).fit(np.ascontiguousarray(train));shared[arm]=km.cluster_centers_;np.save(OUT/f'{arm}_I2_centers.npy',km.cluster_centers_)
 for identity in ['I1','I2']:
  name=arm+'_'+identity;maps=[];amaps=[];ars=[];regions=[];bodies=[];signs=[]
  for j,(b,a) in enumerate(zip(base,aug)):
   b=b[arm];a=a[arm]
   g=identity1(b['grid'],features[j],centers) if identity=='I1' else identity2(b['grid'],b['eigen'],km.cluster_centers_)
   ga=identity1(a['grid'],augfeatures[j],centers) if identity=='I1' else identity2(a['grid'],a['eigen'],km.cluster_centers_)
   maps.append(g);amaps.append(ga);eligible=np.ones(784,bool) if arm=='E0' else b['body']&a['body'];assert eligible.any()
   ars.append(adjusted_rand_score(g.ravel()[eligible],ga.ravel()[eligible]));regions.append(adjusted_rand_score(b['grid'].ravel()[eligible],a['grid'].ravel()[eligible]));bodies.append(float((b['body']==a['body']).mean()))
   if j in fixed:
    for col in range(3):
     v=b['rawvec'].copy()
     if col<v.shape[1]:v[:,col]*=-1
     flipped=np.full(784,8,np.uint8);flipped[b['keep']]=partition(v);canon,fb=canonical(v,b['degree'],b['body'],b['keep'],b['k']);gflip=identity1(flipped,features[j],centers) if identity=='I1' else identity2(flipped,canon,km.cluster_centers_)
     use=np.ones(784,bool) if arm=='E0' else b['body'];signs.append(dict(row=j,index=ids[j],axis=col,identity_ari=adjusted_rand_score(g.ravel()[use],gflip.ravel()[use]),region_ari=adjusted_rand_score(b['grid'].ravel()[use],flipped[use]),padded_axis=col>=v.shape[1]))
  groups[name]=np.array(maps);auggrids[name]=np.array(amaps);stability.append(dict(arm=name,sign_mean=float(np.mean([s['identity_ari'] for s in signs])),sign_tests=signs,augmentation_mean=float(np.mean(ars)),augmentation_per_slice=ars,region_augmentation_mean=float(np.mean(regions)),region_augmentation_per_slice=regions,body_agreement_mean=float(np.mean(bodies)),no_common_body=0,fit_patches=len(train)))
np.savez_compressed(OUT/'cues.npz',**cues);np.savez_compressed(OUT/'groups.npz',**groups);np.savez_compressed(OUT/'aug_groups.npz',**auggrids)
save('spectra.json',stats);save('stability.json',stability);save('perturbations.json',perturb);save('pilot_basis_check.json',basis);save('generation_summary.json',dict(seconds=time.monotonic()-t0,fixed_rows=fixed,labels_opened=0,validation_label_opens=0,inputs=INPUTS))
# Seal every artifact needed for scoring before any label read. Include copied helpers.
paths=[p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.py','.md','.json','.npy','.npz'] and p.name!='stage_a_seal.json']
save('stage_a_seal.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),labels_opened=0,anchors=ids,outputs={p.name:sha(p) for p in paths},inputs=INPUTS))
print('STAGE A SEALED',sha(OUT/'stage_a_seal.json'),flush=True)
