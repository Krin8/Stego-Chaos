from common import *
from src2.backbone import load_backbone,tokens
from src2.utils import load_config
import time
R,B=guard('A');cfg=load_config(ROOT/'src2/configs/pipeline.yaml');t=time.monotonic();model=load_backbone(cfg)
r=read(OUT/'image_records.json')[0];im,body,box,flags=normalize(r['dicom']);g,xy,bbox=geometry(body,box);x=image_tensor(crop_image(im,box),448)[None]
with torch.inference_mode():
 f=tokens(model,x);again=tokens(model,x);emb=model.encode_image(image_tensor(im,224)[None],normalize=True)
assert torch.equal(f,again) and f.shape==(1,768,28,28) and not model.training and not any(p.requires_grad for p in model.parameters())
from open_clip.tokenizer import HFTokenizer
spec=read(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json');tok=HFTokenizer(spec['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
with torch.inference_mode():text=model.encode_text(tok(['an axial T1-weighted in-phase MRI image of the abdomen showing the liver']),normalize=True)
record=dict(shape=list(f.shape),image_embedding=list(emb.shape),text_embedding=list(text.shape),deterministic=True,eval=True,frozen=True,seconds=time.monotonic()-t,flags=flags,body_pixels=int(body.sum()),geometry_area=float(g[:,0].sum()),labels_opened=False,blocked=B)
dump(OUT/'checks.json',record);print(json.dumps(record),flush=True)
