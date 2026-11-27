from pathlib import Path
import sys,os,hashlib,json
d=Path(__file__).resolve().parent;prior=d.parent/'p1_training_alignment';sys.path.insert(0,str(prior))
from run_heads import root,FitStore,runner,patch,load_config
from src2.utils import sha256,write_json,labels_closed
import predict_arms
def main():
 old=json.loads((prior/'manifest.json').read_text())
 for rel in ['run_heads.py','predict_arms.py','score.py']:
  assert sha256(prior/rel)==old[rel]
 cfg=load_config(root/'src2/configs/train_config.yaml')
 prev=json.loads((prior/'control/resolved_config.json').read_text())
 assert cfg['training']==prev['training']
 cfg['training']['clean_teacher']=True
 cfg['diagnostic_arm']='clean'
 write_json(d/'inputs.json',dict(protocol=sha256(d/'PROTOCOL.md'),prior_manifest=sha256(prior/'manifest.json'),trainer=sha256(root/'src2/train_segmentation.py'),model=sha256(root/'src2/modules.py'),prior_control_checkpoint=sha256(prior/'control/final.pt')))
 with patch.object(runner,'FeatureStore',FitStore):
  runner.train(cfg,d/'clean')
 assert json.loads((prior/'control/initial.json').read_text())==json.loads((d/'clean/initial.json').read_text()),'unmatched initialization'
 with labels_closed(),patch.object(predict_arms,'out',d):
  predict_arms.predict('clean')
if __name__=='__main__': main()
