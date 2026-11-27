"""Real image/strict-backbone/attention-key checks, labels never opened."""
import time
import argparse
import torch
from src_eagle.utils import load_config,setup,labels_closed,source_hashes,write_json,sha256
from src_eagle.backbone import KeyExtractor
from src_eagle.modules import EagleHead
from src_eagle.data import CTImages


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='src_eagle/REAL_SMOKE.json');args=p.parse_args()
    cfg=load_config();setup(cfg);before=source_hashes();start=time.monotonic()
    with labels_closed():
        data=CTImages(cfg);indices=data.indices('train')[:2];images=data.batch(indices)
        extractor=KeyExtractor(cfg,cfg['eagle']['device'])
        with torch.no_grad():
            a=extractor(images);b=extractor(images)
            if not torch.equal(a,b):raise AssertionError('Non-deterministic attention keys')
            model=EagleHead(cfg).to(extractor.device).eval();code=model.embed(a)
        if extractor.model.training or any(p.requires_grad for p in extractor.model.parameters()):
            raise AssertionError('Backbone not fully frozen/eval')
        result=dict(labels_read=False,indices=indices,images=list(images.shape),keys=list(a.shape),
                    codes=list(code.shape),deterministic_keys=True,backbone_frozen_eval=True,
                    parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-start,
                    stego_sources_unchanged=source_hashes()==before,
                    declaration_sha256=sha256('src_eagle/DECLARED.md'),
                    config_sha256=sha256(cfg['_config']),
                    backbone_weight_sha256=cfg['preprocessing']['backbone_sha256'],
                    eigen_object_clusters=cfg['eagle']['eigen_cluster_out'])
        write_json(args.output,result);print(result,flush=True)
        extractor.close()


if __name__=='__main__':main()
