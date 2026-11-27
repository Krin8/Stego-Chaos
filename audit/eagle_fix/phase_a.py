"""Label-free fidelity measurements on the previously fixed train200 only."""
from common import *
from types import SimpleNamespace
from src_eagle.reference import CorrespondenceLoss, _ns
from src_eagle.utils import load_config, labels_closed

UP=Path('/Users/navneetbavineni/Downloads/EAGLE-main')
cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'))
plan=read('audit/eagle_diag/feature_plan.json')
records=read('audit/naming/image_records.json')
anchors=plan['anchors']; lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
assert len(anchors)==200 and all(records[i]['split']=='train' for i in anchors)
comparisons={}
for local,up in [('modules.py','src_EAGLE/modules.py'),('eigen_modules.py','src_EAGLE/eigen_modules.py'),('train_segmentation_eigen.py','src_EAGLE/train_segmentation_eigen.py'),('train_config_cocostuff.yml','src_EAGLE/configs/train_config_cocostuff.yml')]:
    a=track('src_eagle/vendor/'+local); b=track(UP/up)
    comparisons[local]=dict(vendor_sha256=sha(a),local_upstream_sha256=sha(b),identical=a.read_bytes()==b.read_bytes())
for p in ['src_EAGLE/utils.py','src_EAGLE/data.py','src_EAGLE/dino/vision_transformer.py','environment.yml']:
    track(UP/p)
for folder in ['src_eagle','src2']:
    for p in (ROOT/folder).glob('*.py'):track(p)

# Execute the upstream helper unchanged except expose its intermediate values.
tree=ast.parse(track('src_eagle/vendor/modules.py').read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CorrespondenceLoss')
helper=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='helper')
helper.name='inspect_helper'
helper.body[-1]=ast.parse('return fd, cd, shift, loss').body[0]
ast.fix_missing_locations(helper)
ns=dict(_ns); exec(compile(ast.Module(body=[helper],type_ignores=[]),'upstream_helper_with_diagnostic_return','exec'),ns)
corr=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']))
def summary(x):
    x=np.asarray(x)
    return dict(min=float(x.min()),max=float(x.max()),mean=float(x.mean()),quantiles={str(q):float(np.quantile(x,q)) for q in [0,.01,.05,.25,.5,.75,.9,.95,.99,1]})

with labels_closed(),torch.no_grad():
    images=array('audit/eagle_diag/sample_images.npy')
    keys=array('audit/eagle_diag/sample_keys.npy')
    codes=array('audit/eagle_diag/sample_codes.npy')
    mean=torch.tensor(cfg['preprocessing']['mean'])[None,:,None,None]
    std=torch.tensor(cfg['preprocessing']['std'])[None,:,None,None]
    color_rows=[]; adjacent=[]
    for ii,i in enumerate(anchors):
        im=torch.tensor(np.asarray(images[lookup[i]]))[None]
        rgb=F.interpolate(im,(28,28),mode='bilinear',align_corners=False)
        unit=rgb*std+mean
        # Label-free sigma rule declared in CALIBRATION_RULES.md, before this run.
        for d in [unit[:,:,:,1:]-unit[:,:,:,:-1],unit[:,:,1:,:]-unit[:,:,:-1,:]]:
            dist=d.square().sum(1).sqrt().numpy().ravel()
            adjacent.append(dist[dist>1e-6])
        if ii<8:
            pix=(rgb/255).permute(0,2,3,1).reshape(-1,3)
            distance=torch.pdist(pix)
            color=torch.exp(-distance.square()/(2*.1**2))
            color_rows.append(dict(index=i,sample_id=records[i]['sample_id'],normalized_image=summary(im.numpy()),
                color_rbf_input=summary(pix.numpy()),pairwise_distance=summary(distance.numpy()),
                color_affinity=summary(color.numpy()),unit_image=summary(unit.numpy())))
    sigma=float(np.median(np.concatenate(adjacent)))
    assert sigma>0
    affinities=[]; shifts=[]; attraction=[]; rawmeans=[]; codemeans=[]; fd_parity=[]
    torch.manual_seed(plan['seed'])
    for st in range(0,200,16):
        aa=anchors[st:st+16]; rr=plan['randoms'][st:st+16]
        assert all(records[j]['split']=='train' and j!=i for i,j in zip(aa,rr))
        def sample_rows(arr,ids,dim):
            return torch.from_numpy(np.stack([arr[lookup[j]] for j in ids])).reshape(-1,28,28,dim).permute(0,3,1,2).float()
        coords1=torch.rand(len(aa),11,11,2)*2-1;coords2=torch.rand(len(aa),11,11,2)*2-1
        f1=_ns['sample'](sample_rows(keys,aa,2304),coords1);f2=_ns['sample'](sample_rows(keys,rr,2304),coords2)
        c1=_ns['sample'](sample_rows(codes,aa,512),coords1);c2=_ns['sample'](sample_rows(codes,rr,512),coords2)
        fd,cd,b,loss=ns['inspect_helper'](corr,f1,f2,c1,c2,False)
        official,_=corr.helper(f1,f2,c1,c2,False)
        fd_parity.append(float((official-loss).abs().max()))
        affinities.append(fd.numpy().ravel()); shifts.append(float(b)); attraction.append(float((fd>b).float().mean()))
        rawmeans.append(float(fd.mean()));codemeans.append(float(cd.mean()))
    aa=np.concatenate(affinities);q90=float(np.quantile(aa,.9))
    # Demonstrate actual behavior of the upstream repeatedly reconstructed scheduler.
    parameter=torch.nn.Parameter(torch.ones(())); opt=torch.optim.Adam([parameter],lr=.005)
    for _ in range(60):
        scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=50,gamma=.1)
        scheduler.step();parameter.grad=torch.ones_like(parameter);opt.step()
    result=dict(producer='phase_a.py',labels_opened=0,sample_seed=plan['seed'],sample_indices=anchors,
        local_upstream_comparison=comparisons,color_train8=color_rows,
        calibrated_color_sigma=sigma,color_sigma_rule='Median strictly-positive (>1e-6) Euclidean RGB distance over horizontal and vertical adjacent 28x28 grid cells, all 200 train images, inverse-normalized windowed RGB [0,1].',
        negative_A=summary(aa),negative_fixed_q90=q90,negative_fixed_attraction=float((aa>q90).mean()),
        prior_final_code_dynamic_shift_per_batch=shifts,prior_final_code_dynamic_attraction_per_batch=attraction,
        prior_final_mean_A_per_batch=rawmeans,prior_final_mean_C_per_batch=codemeans,
        helper_loss_parity_max=max(fd_parity),recreated_StepLR_final_lr=opt.param_groups[0]['lr'])
    dump('phase_a_measurements.json',result)
    print(json.dumps({k:result[k] for k in ['labels_opened','calibrated_color_sigma','negative_A','negative_fixed_q90','negative_fixed_attraction','helper_loss_parity_max','recreated_StepLR_final_lr']},indent=2))
