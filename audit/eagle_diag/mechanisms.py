"""Fixed-train gradient, spatial-template, and cue purity diagnostics; no optimizer steps."""
from common import *
import time
from sklearn.metrics import adjusted_rand_score
from src_eagle.utils import load_config
from src_eagle.modules import EagleHead
from src_eagle.loss import EagleObjective,eigen_cues

start=time.monotonic();plan=read(OUT/'feature_plan.json');lookup={i:j for j,i in enumerate(plan['extraction_ids'])};anchors=plan['anchors'];partners=plan['partners']
cfg=load_config(ROOT/'src_eagle/configs/ct_seed0_full.json')
state=torch.load(track('src_eagle/runs/ct_seed0_training/final.pt'),map_location='cpu',weights_only=True)
model=EagleHead(cfg).eval();model.load_state_dict(state['state_dict'],strict=True)
keys=array(OUT/'sample_keys.npy');images=array(OUT/'sample_images.npy');codes=array(OUT/'sample_codes.npy')
def batch(arr,ids):return torch.from_numpy(np.stack([arr[lookup[i]] for i in ids]))
def keybatch(ids):return batch(keys,ids).reshape(-1,28,28,2304).permute(0,3,1,2)
aa=anchors[:4];bb=partners[:4]
inputs=[batch(images,aa),batch(images,bb),batch(images,bb)]
# A deterministic blur stands in for the randomly applied training blur; no updates.
from torchvision.transforms import functional as TF
inputs[2]=TF.gaussian_blur(inputs[2],[3,3],[1.,1.])
# Only keys for original partner are cached; forward actual extractor for its blurred view.
from src_eagle.backbone import KeyExtractor
extractor=KeyExtractor(cfg,'cpu');augkeys=extractor(inputs[2]);extractor.close();del extractor
kk=[keybatch(aa),keybatch(bb),augkeys]
values=[model(k) for k in kk];features,zz=zip(*values)
torch.manual_seed(20261031)
total,parts=EagleObjective(cfg)(model,inputs,features,zz,5000)
parameters=list(model.cluster1.parameters())+list(model.cluster2.parameters())
components=dict(correspondence=.1*parts['correspondence'],object_nce=.9*parts['object_nce'],eigen=parts['eigen'],cluster_probe=parts['cluster_probe'])
grads={};vectors={}
for name,loss in components.items():
    g=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
    vec=torch.cat([(torch.zeros_like(p) if v is None else v).flatten() for p,v in zip(parameters,g)])
    vectors[name]=vec
    grads[name]=dict(weighted_loss=float(loss.detach()),semantic_head_grad_norm=float(vec.norm()),nonzero_tensors=sum(v is not None and bool(v.any()) for v in g))
dot=F.cosine_similarity(vectors['correspondence'][None],vectors['object_nce'][None]).item()
dump('gradient_results.json',dict(producer='mechanisms.py',labels_used=False,dropout=False,train_indices=aa,partner_indices=bb,
    batch_units=5000,blur_sigma=1.,head_gradients=grads,correspondence_object_gradient_cosine=dot,
    caveat='One deterministic train batch at final state. A magnitude comparison is not a proof of historical causation.'))
print('gradients',grads,flush=True)
del total,parts,components,vectors,values,zz,features,augkeys,kk

# Spatial templates use cluster assignments only, without labels.
records=read('audit/naming/image_records.json');train=[i for i,r in enumerate(records) if r['split']=='train'];val=[i for i,r in enumerate(records) if r['split']=='val']
reference=array('audit/naming/inductive_s0_grids.npy');eagle_train=array(OUT/'eagle_train_grids.npy');eagle_val=array('src_eagle/runs/ct_seed0_evaluation/raw_clusters.npy')
spatial={}
for name,tr,va in [('eagle',eagle_train,eagle_val),('reference',reference[train].reshape(-1,28,28),reference[val].reshape(-1,28,28))]:
    histogram=np.stack([(tr==k).sum(0) for k in range(8)])
    template=histogram.argmax(0)
    np.save(OUT/f'{name}_position_template.npy',template.astype(np.uint8),allow_pickle=False)
    spatial[name]=dict(train_position_only_accuracy=float(np.mean(tr==template)),val_position_only_accuracy=float(np.mean(va==template)),
        majority_cluster_baseline_train=float(np.bincount(tr.flatten(),minlength=8).max()/tr.size),
        template_ari_val=float(adjusted_rand_score(np.broadcast_to(template,va.shape).ravel(),va.ravel())))
dump('spatial_template_results.json',dict(producer='mechanisms.py',labels_used=False,results=spatial))

# Class purity of actual eigen-probe assignments, train masks used for diagnosis only.
labeldata=np.load(track(OUT/'train_patch_labels.npz'));patch_labels={int(i):lab for i,lab in zip(labeldata['ids'],labeldata['labels'])}
cue_conf=np.zeros((32,2),np.int64);cue_usage=[]
with torch.no_grad():
    for st in range(0,200,4):
        chosen=anchors[st:st+4];raw=model(keybatch(chosen))[1]
        ev=eigen_cues(batch(images,chosen),raw,4);_,p=model.eigen_cluster(ev,1,log_probs=True);c=p.argmax(1).numpy().reshape(len(chosen),784)
        y=np.stack([patch_labels[i] for i in chosen]);cue_conf+=np.bincount((2*c+y).ravel(),minlength=64).reshape(32,2)
        cue_usage.extend(len(np.unique(row)) for row in c)
        if st%40==0:print('train eigen cues',st+len(chosen),flush=True)
den=int(cue_conf[:,1].sum());tot=int(cue_conf.sum())
dump('train_cue_purity.json',dict(producer='mechanisms.py',labels='200 stratified train slices; diagnostic only',
    eigen_cue_clusters=32,mean_active_per_image=float(np.mean(cue_usage)),
    rows=[dict(cluster=k,precision=float(c[1]/max(1,c.sum())),recall=float(c[1]/max(1,den)),usage=float(c.sum()/tot),liver_pixels=int(c[1]),background_pixels=int(c[0])) for k,c in enumerate(cue_conf)],
    seconds=time.monotonic()-start))
