"""Repeat affinity scoring with labels aligned to the original helper's coordinate transpose."""
from common import *
from types import SimpleNamespace
from sklearn.metrics import roc_auc_score,average_precision_score
from src_eagle.reference import CorrespondenceLoss,_ns
from src_eagle.utils import load_config
from src2.preprocessing import crop_image
import shutil
shutil.copyfile(OUT/'affinity_results.json',OUT/'affinity_results_INVALID_label_axis.json')
plan=read(OUT/'feature_plan.json');seed=plan['seed'];anchors=plan['anchors'];partners=plan['partners'];randoms=plan['randoms'];ids=plan['extraction_ids'];index={i:j for j,i in enumerate(ids)}
cfg=load_config(ROOT/'src_eagle/configs/ct_seed0_full.json');records=read('audit/naming/image_records.json')
keys=array(OUT/'sample_keys.npy');codes=array(OUT/'sample_codes.npy');rawtokens=array('audit/improve/B2_448_features.npy')
source=track(OUT/'feature_tests.py').read_text()
section=source.split('# Label-dependent measurements begin only after the image-only sample is fixed.')[1].split('# Quantify the exact color and semantic graph')[0]
exec(compile(section,str(OUT/'feature_tests.py'),'exec'),globals())
# Explicit synthetic identity test: the label sampler and actual feature sampler must use the same order.
t=torch.arange(784).float().reshape(1,1,28,28)
c=torch.stack(torch.meshgrid(torch.linspace(-1,1,11),torch.linspace(-1,1,11),indexing='ij'),dim=-1)[None]
sampled=_ns['sample'](t,c)
manual=F.grid_sample(t,c.permute(0,2,1,3),padding_mode='border',align_corners=True)
assert torch.equal(sampled,manual)
dump('affinity_alignment_verification.json',dict(passed=True,max_difference=float((sampled-manual).abs().max()),
    original_error='First diagnostic label sampler omitted original sample() coordinate transpose; invalid AUCs preserved, never used for any choice.',
    replacement='affinity_results.json',invalid='affinity_results_INVALID_label_axis.json',pipeline_changed=False))
