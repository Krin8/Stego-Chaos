"""Paired 300-batch diagnostic only: color weight 1 versus 0; no label reads."""
from common import *
import fcntl
import time
from src_eagle.utils import load_config, setup, labels_closed
from src_eagle.data import CTImages
from src_eagle.backbone import KeyExtractor
from src_eagle.modules import EagleHead
from src_eagle.train_segmentation import one_batch, optimizer, monitor, sync
from src2.train_segmentation import overlap_check
import src_eagle.loss as loss_module

assert read(OUT/'control_results.json')['passed']
cfg=load_config(ROOT/'src_eagle/configs/ct_seed0_full.json')
track('src_eagle/configs/ct_seed0_full.json')
for p in ('src_eagle/backbone.py','src_eagle/loss.py','src_eagle/modules.py','src_eagle/train_segmentation.py','src_eagle/data.py','src_eagle/reference.py','src_eagle/vendor/modules.py','src_eagle/vendor/eigen_modules.py','src2/backbone.py'):
    track(p)
source_before={str(p.relative_to(ROOT)):sha(p) for folder in ('src_eagle','src2') for p in (ROOT/folder).glob('*.py')}
track('src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')
neighbors=array('src_eagle/runs/ct_seed0_training/train_neighbors.npy')
neighbor_meta=read('src_eagle/runs/ct_seed0_training/neighbors.json')
original_eigen=loss_module.eigen_cues

# Clone the actual function AST and change one expression, not any source file.
tree=ast.parse((ROOT/'src_eagle/loss.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='eigen_cues')
changed=0
for stmt in ast.walk(node):
    if isinstance(stmt,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='adjacency' for t in stmt.targets):
        assert ast.unparse(stmt.value)=='sem + color'
        stmt.value=ast.parse('sem + 0.0 * color',mode='eval').body
        changed+=1
assert changed==1
ast.fix_missing_locations(node)
namespace=dict(loss_module.__dict__)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(OUT/'h2_ablation.py'),'exec'),namespace)
no_color=namespace['eigen_cues']
dump('h2_change.json',dict(change='adjacency = sem + color -> adjacency = sem + 0.0 * color',
    source='src_eagle/loss.py:20',batches=300,seed=0,validation_labels_opened=False,selection='none; fixed paired diagnostic'))

lock=(OUT/'h2.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for arm,fn in [('color1',original_eigen),('color0',no_color)]:
    snapshot=overlap_check()
    (OUT/f'{arm}_processes.txt').write_text(snapshot)
    output=OUT/arm
    if output.exists():raise FileExistsError(output)
    output.mkdir()
    setup(cfg)
    with labels_closed():
        data=CTImages(cfg);ids=data.indices('train')
        assert neighbor_meta['ordered_sample_ids']==[data.records[i]['sample_id'] for i in ids]
        extractor=KeyExtractor(cfg,cfg['eagle']['device'])
        model=EagleHead(cfg).to(extractor.device)
        loss_module.eigen_cues=fn
        objective=loss_module.EagleObjective(cfg)
        opt=optimizer(model,cfg)
        rng=np.random.default_rng(cfg['seed'])
        monitor_ids=[next(i for i in ids if data.records[i]['patient']==p) for p in sorted({data.records[i]['patient'] for i in ids},key=int)]
        fixed=extractor(data.batch(monitor_ids))
        dump(f'{arm}/initial.json',monitor(model,fixed))
        start=time.monotonic()
        with (output/'train.jsonl').open('x') as log:
            for batch in range(1,301):
                selected=rng.choice(len(ids),cfg['eagle']['batch_size'],replace=False)
                partner=[neighbors[j,rng.integers(cfg['eagle']['neighbor_sample_topk'])] for j in selected]
                anchors=[ids[j] for j in selected];partners=[ids[j] for j in partner]
                images=[data.batch(anchors),data.batch(partners),data.batch(partners,augment=True)]
                value,parts=one_batch(model,extractor,objective,opt,images,batch)
                row=dict(batch=batch,loss=value,**parts)
                if batch%50==0:row.update(**monitor(model,fixed))
                log.write(json.dumps(row)+'\n');log.flush()
                if batch%10==0:
                    sync(cfg['eagle']['device'])
                    print(arm,'batch',batch,'elapsed_seconds',round(time.monotonic()-start,1),json.dumps(row),flush=True)
                if batch==10:
                    dump(f'{arm}/timing.json',dict(seconds=time.monotonic()-start,projected_300_minutes=(time.monotonic()-start)/10*300/60))
        torch.save(dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),config=cfg,batch=300,
            numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state(),
            diagnostic_color_weight=1 if arm=='color1' else 0,labels_read=False),output/'final.pt')
        dump(f'{arm}/complete.json',dict(seconds=time.monotonic()-start,checkpoint_sha256=sha(output/'final.pt'),
            batches=300,labels_read=False,monitor=monitor(model,fixed)))
        extractor.close()
        del images,model,extractor,opt,objective,fixed
        import gc
        gc.collect();torch.mps.empty_cache()
    assert source_before=={str(p.relative_to(ROOT)):sha(p) for folder in ('src_eagle','src2') for p in (ROOT/folder).glob('*.py')}
loss_module.eigen_cues=original_eigen
dump('h2_completed.json',dict(arms=['color1','color0'],batches_each=300,labels_opened=0,source_unchanged=True))
