"""Check image-local spectral cue purity; global cue IDs need not name one organ."""
from common import *
from src_eagle.modules import EagleHead
from src_eagle.loss import eigen_cues

plan=read(OUT/'feature_plan.json');ids=plan['anchors'];lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
state=torch.load(track('src_eagle/runs/ct_seed0_training/final.pt'),map_location='cpu',weights_only=True)
model=EagleHead(state['config']).eval().requires_grad_(False);model.load_state_dict(state['state_dict'],strict=True)
keys=array(OUT/'sample_keys.npy');images=array(OUT/'sample_images.npy')
ll=np.load(track(OUT/'train_patch_labels.npz'));labels={int(i):y for i,y in zip(ll['ids'],ll['labels'])}
rows=[]
with torch.no_grad():
    for st in range(0,200,4):
        chosen=ids[st:st+4]
        kk=torch.from_numpy(np.stack([keys[lookup[i]] for i in chosen])).reshape(-1,28,28,2304).permute(0,3,1,2)
        im=torch.from_numpy(np.stack([images[lookup[i]] for i in chosen]))
        raw=model(kk)[1];ev=eigen_cues(im,raw,4);_,prob=model.eigen_cluster(ev,1,log_probs=True)
        for i,c in zip(chosen,prob.argmax(1).numpy().reshape(-1,784)):
            y=labels[i];conf=np.bincount(c*2+y,minlength=64).reshape(32,2)
            total=int(y.sum());tp=conf[:,1];fp=conf[:,0]
            precision=tp/np.maximum(1,tp+fp);recall=tp/max(1,total);iou=tp/np.maximum(1,total+fp)
            best=int(iou.argmax())
            rows.append(dict(index=i,liver_patches=total,confusion=conf.tolist(),max_cluster_precision=float(precision.max()),
                best_iou_cluster=best,best_iou=float(iou[best]),best_precision=float(precision[best]),best_recall=float(recall[best])))
        if st%40==0:print('local cue purity',st+len(chosen),flush=True)
nonempty=[r for r in rows if r['liver_patches']>0]
summary={k:dict(mean=float(np.mean([r[k] for r in nonempty])),min=float(min(r[k] for r in nonempty)),max=float(max(r[k] for r in nonempty))) for k in ('max_cluster_precision','best_iou','best_precision','best_recall')}
dump('cue_per_image.json',dict(producer='cue_per_image.py',labels='200 train slices; diagnostic only, no fitting or parameter selection.',
    interpretation='Image-local oracle best SINGLE cue; 28x28 patch-label scoring, not native masks. Pooled cue ID precision alone cannot establish whether per-image object cues are pure.',
    samples=200,with_liver=len(nonempty),without_liver=200-len(nonempty),summary_liver_slices=summary,rows=rows))
print(summary,flush=True)
