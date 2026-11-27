"""Label-free exact batch-zero training cues, both graph variants/seeds/views."""
from runtime import *
from ablation import body_mask,restricted_eigen,masked_lookup,eigen_cues

plan=read('audit/eagle_diag/feature_plan.json');anchors=plan['anchors'];assert len(anchors)==200
for seed in [0,1]:
    out=OUT/f'part1_seed{seed}'
    lock=(OUT/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with labels_closed(),torch.no_grad():
        cfg,data,ids,neighbors,extractor,model,objective,opt,rng,fixed=initialize('T-B',seed,out)
        assert all(data.records[i]['split']=='train' for i in anchors)
        save_checkpoint(out,0,cfg,model,opt,rng,0)
        grids={n:[] for n in ['control','control_aug','body','body_aug']};bodycounts=[]
        start=time.monotonic();model.train()
        for st in range(0,200,16):
            aa=anchors[st:st+16]
            # Three-view call order matches training, with the fixed anchors as partner population.
            inputs=[data.batch(aa),data.batch(aa),data.batch(aa,augment=True)]
            keys=[extractor(x) for x in inputs];values=[model(k) for k in keys]
            sp,sa=values[1][1],values[2][1]
            im,ima=inputs[1].to(extractor.device),inputs[2].to(extractor.device)
            mask=body_mask(im,cfg);bodycounts.extend(mask.flatten(1).sum(1).cpu().tolist())
            for tag,image,code,lookup in [('control',im,sp,model.eigen_cluster),('control_aug',ima,sa,model.eigen_cluster_aug)]:
                ev=eigen_cues(image,code,4);_,p=lookup(ev,1,log_probs=True)
                grids[tag].extend(p.argmax(1).cpu().numpy().astype(np.uint8))
                ev=restricted_eigen(image,code,mask,4);_,p=masked_lookup(lookup,ev,mask)
                grids[tag.replace('control','body')].extend(p.cpu().numpy().astype(np.uint8))
            print('PART1',seed,min(st+16,200),flush=True)
        np.savez_compressed(out/'cues.npz',**{k:np.asarray(v) for k,v in grids.items()})
        dump(f'part1_seed{seed}/complete.json',dict(seed=seed,seconds=time.monotonic()-start,body_counts=bodycounts,labels_read=False,shapes={k:list(np.asarray(v).shape) for k,v in grids.items()}))
        extractor.close()
    lock.close()
dump('part1_seal.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),labels_opened=0,inputs=INPUTS,outputs={str(p.relative_to(OUT)):sha(p) for s in [0,1] for p in (OUT/f'part1_seed{s}').iterdir() if p.is_file()}))
print('PART1 PREDICTIONS SEALED',flush=True)
