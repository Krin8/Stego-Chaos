"""Before/after numerical and backward checks; no optimizer updates."""
from common import *
from adapters import install,BASE_EIGEN
from src_eagle.utils import load_config,labels_closed,setup
from src_eagle.modules import EagleHead
from src_eagle.reference import _ns
from src_eagle import loss as original

cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'));cal=read(OUT/'phase_a_measurements.json')
plan=read('audit/eagle_diag/feature_plan.json');lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
records=read('audit/naming/image_records.json');chosen=plan['anchors'][:2]
assert all(records[i]['split']=='train' for i in chosen)
before={str(p):sha(p) for folder in ['src_eagle','src2'] for p in (ROOT/folder).glob('*.py')}
setup(cfg)
with labels_closed():
    keys=array('audit/eagle_diag/sample_keys.npy');images=array('audit/eagle_diag/sample_images.npy')
    k=torch.from_numpy(np.stack([keys[lookup[i]] for i in chosen])).reshape(2,28,28,2304).permute(0,3,1,2)
    im=torch.from_numpy(np.stack([images[lookup[i]] for i in chosen]))
    f=k[:,:,:3,:3];c=torch.randn(2,8,3,3,requires_grad=True);g=f.flip(0);d=c.flip(0)
    control=install(cfg,'control',cal)
    assert original.eigen_cues is BASE_EIGEN
    oldpos,_=control.corr.helper(f,g,c,d,True);oldneg,_=control.corr.helper(f,g,c,d,False)
    neg=install(cfg,'negative',cal)
    newpos,_=neg.corr.helper(f,g,c,d,True);newneg,cd=neg.corr.helper(f,g,c,d,False)
    fd=_ns['tensor_correlation'](F.normalize(f,dim=1),F.normalize(g,dim=1))
    oldmean=fd.mean();fd=fd-fd.mean([3,4],keepdim=True);fd=fd-fd.mean()+oldmean
    expected=-cd.clamp(0,.8)*(fd-cal['negative_fixed_q90'])
    assert torch.equal(oldpos,newpos) and torch.equal(newneg,expected)
    newneg.mean().backward();assert torch.isfinite(c.grad).all()
    report=dict(positive_unchanged_max=float((oldpos-newpos).abs().max().detach()),
        fixed_negative_formula_max=float((newneg-expected).abs().max().detach()),
        negative_loss_before=float(oldneg.mean().detach()),negative_loss_after=float(newneg.mean().detach()),
        finite_negative_gradients=True,optimizer_updates=0,labels_opened=0,full_objective={})
    # Exercise the actual spectral+object+correspondence path on real train tensors.
    for arm in ['control','color','negative','combined']:
        torch.manual_seed(41);model=EagleHead(cfg).eval()
        objective=install(cfg,arm,cal)
        features,codes=zip(*(model(x) for x in [k,k,k]))
        loss,parts=objective(model,[im,im,im],features,codes,1000)
        loss.backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        assert torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads)
        report['full_objective'][arm]=dict(loss=float(loss.detach()),finite_gradients=True,parts={n:float(v.detach()) if torch.is_tensor(v) else v for n,v in parts.items()})
        del model,objective,features,codes,loss,parts,grads
    install(cfg,'control',cal)
assert before=={str(p):sha(p) for folder in ['src_eagle','src2'] for p in (ROOT/folder).glob('*.py')}
report['existing_sources_unchanged']=True
dump('adapter_verification.json',report);print(json.dumps(report,indent=2))
