"""H2/H4/H5/H6/H7 measurements using actual EAGLE extractor/head/loss helpers."""
from common import *
import time
from types import SimpleNamespace
from sklearn.metrics import roc_auc_score, average_precision_score, adjusted_rand_score
from src_eagle.utils import load_config
from src_eagle.backbone import KeyExtractor
from src_eagle.modules import EagleHead
from src_eagle.reference import CorrespondenceLoss, _ns
from src2.preprocessing import crop_image, load_image
from src_eagle.data import CTImages
from src_eagle.loss import eigen_cues
from src2.clustering import distances

start=time.monotonic();seed=20261031;rng=np.random.default_rng(seed)
cfg=load_config(ROOT/'src_eagle/configs/ct_seed0_full.json')
records=read('audit/naming/image_records.json')
neighbors=array('src_eagle/runs/ct_seed0_training/train_neighbors.npy')
meta=read('src_eagle/runs/ct_seed0_training/neighbors.json')
train=[i for i,r in enumerate(records) if r['split']=='train']
patients=sorted({records[i]['patient'] for i in train},key=int)
anchors=[]
for n,p in enumerate(patients):anchors.extend(rng.choice([i for i in train if records[i]['patient']==p],13 if n<8 else 12,replace=False).tolist())
rng.shuffle(anchors)
position={i:j for j,i in enumerate(train)}
partners=[train[int(neighbors[position[i],rng.integers(7)])] for i in anchors]
randoms=[int(rng.choice([j for j in train if j!=i])) for i in anchors]
fixed=read('audit/improve/figure_selection.json')['eight_indices']
ids=sorted(set(anchors+partners+randoms+fixed));index={i:j for j,i in enumerate(ids)}
dump('feature_plan.json',dict(seed=seed,anchors=anchors,partners=partners,randoms=randoms,extraction_ids=ids,
    patients=patients,labels_used_for_selection=False,sample_size=len(anchors),fixed= fixed,
    fixed_selection='Inherited eight slices; four were historically selected by GT liver area. No new selection.'))
data=CTImages(cfg)
track('src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')
for p in ('src2/backbone.py','src_eagle/backbone.py','src_eagle/loss.py','src_eagle/modules.py','src_eagle/reference.py','src_eagle/vendor/modules.py','src_eagle/data.py','src2/preprocessing.py'):
    track(p)
checkpoint=track('src_eagle/runs/ct_seed0_training/final.pt')
state=torch.load(checkpoint,map_location='cpu',weights_only=True)
head=EagleHead(cfg).eval().requires_grad_(False);head.load_state_dict(state['state_dict'],strict=True)
extractor=KeyExtractor(cfg,'cpu')
keys=np.lib.format.open_memmap(OUT/'sample_keys.npy',mode='w+',dtype=np.float32,shape=(len(ids),784,2304))
codes=np.lib.format.open_memmap(OUT/'sample_codes.npy',mode='w+',dtype=np.float32,shape=(len(ids),784,512))
images=np.lib.format.open_memmap(OUT/'sample_images.npy',mode='w+',dtype=np.float32,shape=(len(ids),3,448,448))
rawtokens=array('audit/improve/B2_448_features.npy')
checks=[]
with torch.no_grad():
    for st in range(0,len(ids),4):
        ix=ids[st:st+4]
        for i in ix:track(records[i]['image'])
        batch=data.batch(ix);k=extractor(batch);z=head.embed(k)
        keys[st:st+len(ix)]=k.permute(0,2,3,1).reshape(len(ix),784,2304).numpy()
        codes[st:st+len(ix)]=z.permute(0,2,3,1).reshape(len(ix),784,512).numpy()
        images[st:st+len(ix)]=batch.numpy()
        if st==0:
            k2=extractor(batch)
            from src2.backbone import tokens
            t=tokens(extractor.model,batch).permute(0,2,3,1).reshape(len(ix),784,768).numpy()
            checks=dict(keys_shape=list(k.shape),codes_shape=list(z.shape),determinism_max=float((k-k2).abs().max()),
                token_cache_max_error=float(np.max(np.abs(t-np.stack([rawtokens[i] for i in ix])))),
                model_eval=not extractor.model.training,all_backbone_frozen=all(not p.requires_grad for p in extractor.model.parameters()),
                key_norm_mean=float(k.norm(dim=1).mean()),code_norm_mean=float(z.norm(dim=1).mean()),parameters=sum(p.numel() for p in head.parameters()))
            dump('feature_load_checks.json',checks)
        if st%40==0:print('extract',st+len(ix),'/',len(ids),'seconds',round(time.monotonic()-start,1),flush=True)
keys.flush();codes.flush();images.flush();extractor.close();del extractor

# Label-dependent measurements begin only after the image-only sample is fixed.
target=array('audit/improve/scoring_masks_native.npy')
patch_labels={}
for i in ids:
    if records[i]['split']!='train':continue
    crop=crop_image((target[i]==1).astype(np.float32),records[i]['box'])
    small=F.interpolate(torch.from_numpy(crop)[None,None],size=(448,448),mode='nearest')
    patch_labels[i]=(F.avg_pool2d(small,16)[0,0].numpy()>.5).reshape(784)
np.savez_compressed(OUT/'train_patch_labels.npz',ids=np.array(list(patch_labels)),labels=np.stack(list(patch_labels.values())))
corr=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']))
sample=_ns['sample']
def grid(arr,chosen,channels):
    return torch.from_numpy(np.stack([arr[index[i]] for i in chosen])).reshape(-1,28,28,channels).permute(0,3,1,2)
def lab(chosen,coords):
    x=torch.from_numpy(np.stack([patch_labels[i].reshape(28,28) for i in chosen])).float()[:,None]
    return F.grid_sample(x,coords.permute(0,2,1,3),mode='nearest',padding_mode='border',align_corners=True)[:,0].numpy().reshape(len(chosen),121).astype(bool)
storage={name:{pool:dict(fd=[],categories=[],attract=[]) for pool in ('intra','knn','random')} for name in ('final_tokens','keys','codes')}
capture={}
original_correlation=corr.helper.__globals__['tensor_correlation']
def spy(a,b):
    value=original_correlation(a,b)
    if not capture:capture['raw_mean']=float(value.mean())
    return value
def affinity(f,g):
    capture.clear();corr.helper.__globals__['tensor_correlation']=spy
    one=torch.ones(len(f),1,11,11)
    try:loss,cd=corr.helper(f,g,one,one,True)
    finally:corr.helper.__globals__['tensor_correlation']=original_correlation
    shift=abs(capture['raw_mean']-1)
    return shift-loss/.8
torch.manual_seed(seed)
stats=[]
with torch.no_grad():
    for startbatch in range(0,200,16):
        aa=anchors[startbatch:startbatch+16];bb=partners[startbatch:startbatch+16];cc=randoms[startbatch:startbatch+16];n=len(aa)
        coords1=torch.rand(n,11,11,2)*2-1;coords2=torch.rand(n,11,11,2)*2-1
        la=lab(aa,coords1)
        for pool,other in [('intra',aa),('knn',bb),('random',cc)]:
            lb=lab(other,coords2);cat=(2*la[:,:,None]+lb[:,None,:]).astype(np.uint8)
            c1=sample(grid(codes,aa,512),coords1);c2=sample(grid(codes,other,512),coords2)
            cd=original_correlation(F.normalize(c1,dim=1),F.normalize(c2,dim=1))
            for name,arr,dim in [('final_tokens',rawtokens,768),('keys',keys,2304),('codes',codes,512)]:
                if name=='final_tokens':
                    f=torch.from_numpy(np.stack([arr[i] for i in aa])).reshape(-1,28,28,768).permute(0,3,1,2)
                    g=torch.from_numpy(np.stack([arr[i] for i in other])).reshape(-1,28,28,768).permute(0,3,1,2)
                else:f=grid(arr,aa,dim);g=grid(arr,other,dim)
                fd=affinity(sample(f,coords1),sample(g,coords2))
                shift=abs(float(fd.mean()-cd.mean())) if pool!='random' else float((fd.mean()+cd.mean())*3.5)
                record=storage[name][pool];record['fd'].append(fd.numpy().reshape(-1));record['categories'].append(cat.reshape(-1));record['attract'].append((fd>shift).numpy().reshape(-1))
                stats.append(dict(source=name,pool=pool,batch=startbatch//16,shift=shift,mean_affinity=float(fd.mean()),attraction=float((fd>shift).float().mean())))
        print('affinities',startbatch+n,'/200',flush=True)
result={}
for name,pools in storage.items():
    result[name]={}
    for pool,v in pools.items():
        x=np.concatenate(v['fd']);cat=np.concatenate(v['categories']);at=np.concatenate(v['attract']);liver=cat>=2
        def purity(mask):
            c=np.bincount(cat[mask],minlength=4)
            return dict(counts_BB_BL_LB_LL=c.tolist(),same_label=float((c[0]+c[3])/max(1,c.sum())),
                liver_liver=float(c[3]/max(1,c.sum())),mixed=float((c[1]+c[2])/max(1,c.sum())),liver_target_share=float(c[3]/max(1,c[2]+c[3])))
        result[name][pool]=dict(pairs=len(x),liver_anchor_pairs=int(liver.sum()),auc=float(roc_auc_score(cat[liver]==3,x[liver])),
            average_precision=float(average_precision_score(cat[liver]==3,x[liver])),base=purity(np.ones(len(x),bool)),
            at_eagle_dynamic_shift=dict(attraction=float(at.mean()),**purity(at)),quantiles=np.quantile(x,[.01,.05,.5,.95,.99]).tolist())
samepatient=[records[a]['patient']==records[b]['patient'] for a,b in zip(anchors,partners)]
result['neighbors']=dict(same_patient_fraction=float(np.mean(samepatient)),k=30,sampled_topk=7,anchors=200,
    training_liver_patch_fraction=float(np.mean([patch_labels[i].mean() for i in anchors])))
dump('affinity_results.json',dict(producer='feature_tests.py',seed=seed,labels='Train16 only; patch occupancy majority after nearest 448 crop.',results=result,batches=stats,
    caveat='Same-image and kNN pools diagnose teacher selectivity; actual positive loss is partner-versus-blurred-partner, not anchor-versus-neighbor.'))

# Quantify the exact color and semantic graph and spectral stability on eight fixed slices.
spectral=[];eigen_maps=[];probe_maps=[]
with torch.no_grad():
    for i in fixed:
        im=torch.from_numpy(np.array(images[index[i]:index[i]+1]))
        k=grid(keys,[i],2304);raw=head(k)[1]
        ev=eigen_cues(im,raw,4)
        rgb=F.interpolate(im,(28,28),mode='bilinear',align_corners=False).permute(0,2,3,1)
        pixels=(rgb/255.).reshape(1,784,3)
        color=torch.exp(-torch.cdist(pixels,pixels).square()/(2*.1**2))
        z=raw.flatten(2).transpose(1,2);sem=(z@z.transpose(1,2)).clamp_min(0);sem/=sem.amax((1,2),keepdim=True).clamp_min(1e-12)
        color/=color.amax((1,2),keepdim=True).clamp_min(1e-12)
        def spectrum(weight):
            a=sem+weight*color;d=a.sum(-1).clamp_min(1e-12)
            lap=torch.eye(784)[None]-a*d.rsqrt()[:,:,None]*d.rsqrt()[:,None,:]
            return torch.linalg.eigh(lap)
        values,v=spectrum(1);values0,v0=spectrum(0)
        rngtorch=torch.Generator().manual_seed(seed+i)
        delta=torch.randn(raw.shape,generator=rngtorch)*raw.std()*1e-5
        perturbed=eigen_cues(im,raw+delta,4)
        q=ev.flatten(2).transpose(1,2)[0];qp=perturbed.flatten(2).transpose(1,2)[0]
        singular=torch.linalg.svdvals(q.T@qp).clamp(0,1)
        _,pp=head.eigen_cluster(ev,1,log_probs=True)
        _,pp2=head.eigen_cluster(perturbed,1,log_probs=True)
        usage=torch.bincount(pp.argmax(1).flatten(),minlength=32).numpy()/784
        spectral.append(dict(index=i,patient=records[i]['patient'],color_min=float(color.min()),color_mean=float(color.mean()),color_std=float(color.std()),
            color_fraction_of_graph_mass=float(color.sum()/(color+sem).sum()),semantic_mean=float(sem.mean()),eigenvalues=values[0,:8].tolist(),
            first_discarded_vector_range=[float(v[0,:,0].min()),float(v[0,:,0].max())],boundary_eigen_gap=float(values[0,4]-values[0,3]),
            no_color_eigenvalues=values0[0,:8].tolist(),perturbation_relative=1e-5,subspace_min_cosine=float(singular.min()),
            perturbation_cue_ARI=float(adjusted_rand_score(pp.argmax(1).flatten(),pp2.argmax(1).flatten())),
            cue_clusters_used=int(np.count_nonzero(usage)),cue_usage=usage.tolist(),
            full_vs_no_color_subspace_cosines=torch.linalg.svdvals(v[0,:,1:4].T@v0[0,:,1:4]).tolist()))
        eigen_maps.append(ev[0].numpy());probe_maps.append(pp.argmax(1)[0].numpy())
np.savez_compressed(OUT/'eigen_maps.npz',indices=fixed,vectors=np.stack(eigen_maps),clusters=np.stack(probe_maps))
dump('spectral_results.json',dict(producer='feature_tests.py',labels_opened_for_spectral_analysis=False,slices=spectral))
dump('feature_tests_complete.json',dict(seconds=time.monotonic()-start,keys_sha256=sha(OUT/'sample_keys.npy'),codes_sha256=sha(OUT/'sample_codes.npy'),images_sha256=sha(OUT/'sample_images.npy')))
