"""Sequential bounded EAGLE experiment; imports immutable project implementation."""
from common import *
import argparse,fcntl,random,subprocess,time
from adapters import install
from src_eagle.utils import load_config,setup,labels_closed
from src_eagle.data import CTImages
from src_eagle.backbone import KeyExtractor
from src_eagle.modules import EagleHead
from src_eagle.train_segmentation import optimizer,monitor,one_batch,sync


def overlap():
    text=subprocess.check_output(['ps','-axo','pid,ppid,state,etime,command'],text=True)
    rows=[s.strip().split(None,4) for s in text.splitlines()[1:]]
    parents={int(r[0]):int(r[1]) for r in rows if len(r)==5}
    ancestors={os.getpid()};pid=os.getpid()
    while pid in parents and parents[pid] not in ancestors:
        pid=parents[pid];ancestors.add(pid)
    hits=[]
    for r in rows:
        if len(r)!=5 or int(r[0]) in ancestors:continue
        command=r[4];executable=Path(command.split()[0]).name.lower()
        if 'python' not in executable:continue
        if any(token in command for token in ['train_segmentation','train_bounded.py','/train.py','resume_seed','run_suite.py','train_fcn','train_gpu_end_to_end','train_cnn_head','h2_ablation.py','bounded_suite.py']):hits.append(' '.join(r))
    if hits:raise RuntimeError('Other training processes: '+'; '.join(hits))
    return text


def run(arm,seed):
    seal=read(OUT/'protocol_seal.json')
    for path,value in seal['files'].items():assert sha(ROOT/path)==value,(path,'changed after protocol seal')
    assert read(OUT/'adapter_verification.json')['existing_sources_unchanged']
    cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'));cfg['seed']=seed;cfg['eagle']['batches']=2000
    name=f'{arm}_seed{seed}';out=OUT/name
    if out.exists():raise FileExistsError('No resume or silent overwrite: '+str(out))
    snapshot=overlap();out.mkdir();(out/'processes.txt').write_text(snapshot)
    lock=(OUT/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg['audit_arm']=arm;dump(name+'/resolved_config.json',cfg)
    before={str(p):sha(p) for folder in ['src_eagle','src2'] for p in (ROOT/folder).glob('*.py')}
    setup(cfg);cal=read(OUT/'phase_a_measurements.json')
    neighbors=array('src_eagle/runs/ct_seed0_training/train_neighbors.npy');meta=read('src_eagle/runs/ct_seed0_training/neighbors.json')
    track('src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')
    with labels_closed():
        data=CTImages(cfg);ids=data.indices('train')
        assert meta['ordered_sample_ids']==[data.records[i]['sample_id'] for i in ids]
        for i in ids:track(data.records[i]['image'])
        extractor=KeyExtractor(cfg,'mps');model=EagleHead(cfg).to(extractor.device)
        objective=install(cfg,arm,cal);opt=optimizer(model,cfg);rng=np.random.default_rng(seed)
        monitor_ids=[next(i for i in ids if data.records[i]['patient']==p) for p in sorted({data.records[i]['patient'] for i in ids},key=int)]
        fixed=extractor(data.batch(monitor_ids));dump(name+'/initial.json',monitor(model,fixed))
        start=time.monotonic();bad=0;readout_seconds=0
        with (out/'train.jsonl').open('x') as log:
            for batch in range(1,2001):
                selected=rng.choice(len(ids),cfg['eagle']['batch_size'],replace=False)
                partner=[neighbors[j,rng.integers(cfg['eagle']['neighbor_sample_topk'])] for j in selected]
                anchors=[ids[j] for j in selected];partners=[ids[j] for j in partner]
                images=[data.batch(anchors),data.batch(partners),data.batch(partners,augment=True)]
                value,parts=one_batch(model,extractor,objective,opt,images,batch)
                row=dict(batch=batch,loss=value,**parts)
                if batch%50==0:
                    values=monitor(model,fixed);healthy=values['code_std']>.01 and values['cross_image_cosine']<.99
                    bad=0 if healthy else bad+1;row.update(**values,healthy=healthy,consecutive_bad_checks=bad)
                log.write(json.dumps(row)+'\n');log.flush()
                if batch%10==0:print(name,json.dumps(row),flush=True)
                if batch==10:
                    sync('mps');seconds=time.monotonic()-start
                    dump(name+'/timing.json',dict(first10_seconds=seconds,projected_2000_hours=seconds/10*2000/3600))
                    if arm=='control' and seed==0:
                        with track('src_eagle/runs/ct_seed0_training/train.jsonl').open() as original:
                            old=[json.loads(next(original)) for _ in range(10)]
                        new=[json.loads(s) for s in (out/'train.jsonl').read_text().splitlines()]
                        delta=max(abs(a[k]-b[k]) for a,b in zip(old,new) for k in ['loss','positive','negative','correspondence','object_nce','eigen','cluster_probe'])
                        dump(name+'/control_replay_check.json',dict(max_absolute_difference=delta,tolerance=2e-5))
                        if delta>2e-5:raise RuntimeError('Control replay failed; stop before comparing fixes')
                if batch in [250,500,750,1000,1500,2000]:
                    state=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),config=cfg,batch=batch,
                        numpy_rng=rng.bit_generator.state,python_rng=random.getstate(),
                        numpy_legacy_rng=(np.random.get_state()[0],np.random.get_state()[1].tolist(),*np.random.get_state()[2:]),
                        torch_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state(),labels_read=False,
                        protocol_sha256=sha(OUT/'PROTOCOL.md'),consecutive_bad_checks=bad)
                    path=out/f'batch{batch:04d}.pt';torch.save(state,path)
                    dump(name+f'/batch{batch:04d}_checkpoint.json',dict(sha256=sha(path),batch=batch,bytes=path.stat().st_size))
                    # Child scores train labels only; the training process remains label-closed.
                    command=f'python3 audit/eagle_fix/snapshot_readout.py --run {name} --batch {batch}'
                    tick=time.monotonic()
                    subprocess.run([sys.executable,str(OUT/'run_logged.py'),command],check=True,cwd=ROOT)
                    subprocess.run([sys.executable,str(OUT/'run_logged.py'),'python3 audit/eagle_fix/report.py'],check=True,cwd=ROOT)
                    readout_seconds+=time.monotonic()-tick
        extractor.close()
    assert before=={str(p):sha(p) for folder in ['src_eagle','src2'] for p in (ROOT/folder).glob('*.py')}
    dump(name+'/complete.json',dict(batch=2000,seconds=time.monotonic()-start,readout_seconds=readout_seconds,labels_read_by_trainer=False,sources_unchanged=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['control','color','negative','combined'],required=True);p.add_argument('--seed',type=int,choices=[0,1],required=True);a=p.parse_args()
    run(a.arm,a.seed)
