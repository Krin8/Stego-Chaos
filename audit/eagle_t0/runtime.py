"""Local copy/adaptation of bounded-control lifecycle; no earlier writes."""
from common import *
import random, subprocess, time, fcntl
from src_eagle.utils import load_config, setup, labels_closed
from src_eagle.data import CTImages
from src_eagle.backbone import KeyExtractor
from src_eagle.modules import EagleHead
from src_eagle.train_segmentation import optimizer, monitor, one_batch, sync
from ablation import AblationObjective

SNAPSHOTS=[0,50,100,200,250,300,500]

def check_seal():
    s=read(OUT/'implementation_seal.json')
    assert sha(OUT/'PROTOCOL.md')==read(OUT/'declaration_seal.json')['protocol_sha256']
    for path,digest in s['files'].items(): assert sha(ROOT/path)==digest,path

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
        if 'python' not in Path(r[4].split()[0]).name.lower():continue
        if any(v in r[4] for v in ['train_segmentation','train_bounded.py','/train.py','trainer.py','resume_seed','run_suite.py','train_fcn','train_gpu_end_to_end','train_cnn_head','h2_ablation.py','bounded_suite.py','eagle_t0/part1.py']):hits.append(' '.join(r))
    if hits:raise RuntimeError('Other training/compute processes: '+'; '.join(hits))
    return text

def initialize(arm,seed,out):
    check_seal()
    if out.exists(): raise FileExistsError('No overwrite/resume: '+str(out))
    snap=overlap();out.mkdir();(out/'processes.txt').write_text(snap)
    cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'))
    cfg['seed']=seed;cfg['eagle']['batches']=500;cfg['audit_arm']=arm
    dump(str(out.relative_to(OUT))+'/resolved_config.json',cfg)
    setup(cfg)
    for key in ['records','train_geometry','split_manifest']:track(cfg['paths'][key])
    for path in (ROOT/cfg['paths']['backbone_folder']).glob('*.json'):track(path)
    data=CTImages(cfg);ids=data.indices('train');assert len(ids)==1869
    neighbors=array('src_eagle/runs/ct_seed0_training/train_neighbors.npy')
    meta=read('src_eagle/runs/ct_seed0_training/neighbors.json')
    assert meta['ordered_sample_ids']==[data.records[i]['sample_id'] for i in ids]
    for i in ids:track(data.records[i]['image'])
    track('src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')
    for folder in ['src_eagle','src2']:
        for path in (ROOT/folder).glob('*.py'):track(path)
    for path in (ROOT/'src_eagle/vendor').glob('*.py'):track(path)
    extractor=KeyExtractor(cfg,'mps');model=EagleHead(cfg).to(extractor.device)
    objective=AblationObjective(cfg,arm);opt=optimizer(model,cfg);rng=np.random.default_rng(seed)
    mids=[next(i for i in ids if data.records[i]['patient']==p) for p in sorted({data.records[i]['patient'] for i in ids},key=int)]
    fixed=extractor(data.batch(mids));dump(str(out.relative_to(OUT))+'/initial.json',monitor(model,fixed))
    return cfg,data,ids,neighbors,extractor,model,objective,opt,rng,fixed

def save_checkpoint(out,batch,cfg,model,opt,rng,bad):
    state=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),config=cfg,batch=batch,
        numpy_rng=rng.bit_generator.state,python_rng=random.getstate(),
        numpy_legacy_rng=(np.random.get_state()[0],np.random.get_state()[1].tolist(),*np.random.get_state()[2:]),
        torch_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state(),labels_read=False,
        protocol_sha256=sha(OUT/'PROTOCOL.md'),consecutive_bad_checks=bad)
    path=out/f'batch{batch:04d}.pt';torch.save(state,path)
    dump(str(out.relative_to(OUT))+f'/batch{batch:04d}_checkpoint.json',dict(sha256=sha(path),batch=batch,bytes=path.stat().st_size))

def train(arm,seed,benchmark=False):
    name=f'{arm}_seed{seed}'+('_timing' if benchmark else '')
    out=OUT/name;lock=(OUT/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    begin=time.monotonic()
    with labels_closed():
        cfg,data,ids,neighbors,extractor,model,objective,opt,rng,fixed=initialize(arm,seed,out)
        init_seconds=time.monotonic()-begin
        save_checkpoint(out,0,cfg,model,opt,rng,0)
        ref=torch.load(track(OUT/f'part1_seed{seed}/batch0000.pt'),map_location='cpu',weights_only=True)['state_dict']
        assert all(torch.equal(v.cpu(),ref[k]) for k,v in model.state_dict().items()),'Initialization differs from Part1'
        del ref
        start=time.monotonic();bad=0;total=20 if benchmark else 500
        with (out/'train.jsonl').open('x') as log:
            for batch in range(1,total+1):
                selected=rng.choice(len(ids),cfg['eagle']['batch_size'],replace=False)
                partner=[neighbors[j,rng.integers(cfg['eagle']['neighbor_sample_topk'])] for j in selected]
                aa=[ids[j] for j in selected];pp=[ids[j] for j in partner]
                images=[data.batch(aa),data.batch(pp),data.batch(pp,augment=True)]
                value,parts=one_batch(model,extractor,objective,opt,images,batch)
                row=dict(batch=batch,loss=value,**parts)
                if batch%50==0:
                    values=monitor(model,fixed);healthy=values['code_std']>.01 and values['cross_image_cosine']<.99
                    bad=0 if healthy else bad+1;row.update(**values,healthy=healthy,consecutive_bad_checks=bad)
                log.write(json.dumps(row)+'\n');log.flush()
                if batch%10==0:print(name,json.dumps(row),flush=True)
                if not benchmark and batch in SNAPSHOTS:save_checkpoint(out,batch,cfg,model,opt,rng,bad)
        torch.mps.synchronize();elapsed=time.monotonic()-start
        dump(name+'/complete.json',dict(batch=total,seconds=elapsed,initialization_seconds=init_seconds,labels_read_by_trainer=False,benchmark=benchmark))
        extractor.close()
    check_seal();lock.close()

