"""Two tiny optimizer-free loss/backward checks on the configured accelerator."""
import torch
from src_eagle.utils import load_config,setup,write_json,labels_closed
from src_eagle.modules import EagleHead
from src_eagle.loss import EagleObjective


def main():
    cfg=load_config();setup(cfg)
    cfg['eagle'].update(input_dim=12,dim=8,feature_samples=2,neg_samples=1)
    rows=[]
    with labels_closed():
        model=EagleHead(cfg).to('mps');objective=EagleObjective(cfg)
        for batch in (1,201):
            model.zero_grad(set_to_none=True)
            keys=[torch.randn(2,12,4,4,device='mps') for _ in range(3)]
            values=[model(k) for k in keys];features,codes=zip(*values)
            images=[torch.randn(2,3,32,32,device='mps') for _ in range(3)]
            loss,_=objective(model,images,features,codes,batch)
            loss.backward();torch.mps.synchronize()
            if not bool(torch.isfinite(model.cluster1.weight.grad).all()):
                raise AssertionError('Non-finite accelerator gradient')
            rows.append(dict(batch=batch,loss=float(loss.detach().cpu()),finite_gradient=True))
    result=dict(passed=True,rows=rows,labels_read=False,optimizer_steps=0)
    write_json('src_eagle/MPS_SMOKE.json',result);print(result)


if __name__=='__main__':main()
