import os, sys, json, time, hashlib, zipfile, importlib.util, socket
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

ROOT = Path('/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO')
SCR = Path.home() / 'stego_scratch' / 'round18'
LOCAL = Path.home() / 'stego_scratch' / 'round16'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
socket.socket.connect = lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError('network disabled for Round 18'))
torch.set_num_threads(2)
sys.path[:0] = [str(LOCAL), str(ROOT/'src'), str(ROOT/'audit/round16/stageA_support'), str(ROOT/'audit/round13')]

def mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

sys.modules['modules'] = mod('modules', LOCAL/'modules.py')
stage = mod('stage16', ROOT/'audit/round16/stageA_support/stageA_run.py')
v3 = mod('v3', ROOT/'audit/round8/v3.py')

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def free_gib(): return __import__('shutil').disk_usage(SCR).free / 2**30
def gate(label):
    if free_gib() < 15: raise RuntimeError(f'free space below 15 GiB before {label}')

dev = set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
test = set((ROOT/'audit/round15/TEST.txt').read_text().split())
assert not dev & test
records = json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records']
rows = sorted([r for r in records if r['case_id'] in dev], key=lambda r: r['case_id'])
assert len(rows) == 128

out = SCR/'v12_features'; out.mkdir(parents=True, exist_ok=True)
whole = out/'whole'; roi = out/'roi'; whole.mkdir(exist_ok=True); roi.mkdir(exist_ok=True)
model = v3.Model()

for ni, row in enumerate(rows, 1):
    case = row['case_id']; gate(f'case {case}')
    receipt = out/(case+'.json')
    if receipt.exists():
        print('SKIP', case, flush=True); continue
    old = json.loads((Path.home()/'stego_scratch/round16_v2/features_third'/(case+'.json')).read_text())
    zs = old['z_indices']
    full_features = []; roi_features = []; boxes = []; roi_boxes = []
    with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z:
        volume, image_hash = stage.load_archive_vol(z, row)
    assert image_hash == old['image_member_sha256']
    for start in range(0, len(zs), 8):
        gate(f'{case} batch {start}')
        batch_full=[]; batch_roi=[]; batch_boxes=[]; batch_roi_boxes=[]
        for zidx in zs[start:start+8]:
            hu = volume[zidx]
            win = np.rint(stage.normalize_pixels(hu, 'CT', 1, 0, (-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
            box, _ = stage.body_box(win)
            y0,x0,s = box; crop = stage.crop_image(win, box)
            body = ndi.binary_fill_holes(ndi.binary_opening(hu > -500, structure=np.ones((5,5), bool)))
            if body.any():
                yy,xx=np.where(body); by0,by1=int(yy.min()),int(yy.max()+1); bx0,bx1=int(xx.min()),int(xx.max()+1)
                rbox=[int(np.floor(by0+.30*(by1-by0))), int(np.floor(bx0+.45*(bx1-bx0))), int(np.ceil(by1)), int(np.ceil(bx1))]
            else: rbox=[0,0,win.shape[0],win.shape[1]]
            ry0,rx0,ry1,rx1=rbox
            batch_full.append(stage.image_tensor(crop,448)); batch_roi.append(stage.image_tensor(win[ry0:ry1,rx0:rx1],448))
            batch_boxes.append(box); batch_roi_boxes.append(rbox)
        with torch.inference_mode():
            full_features.append(model.extract(torch.stack(batch_full), source='V12', fp16=True))
            roi_features.append(model.extract(torch.stack(batch_roi), source='V12', fp16=True))
        boxes.extend(batch_boxes); roi_boxes.extend(batch_roi_boxes)
    fa=np.concatenate(full_features); ra=np.concatenate(roi_features)
    assert fa.shape == ra.shape == (len(zs),784,768)
    gate(f'save {case}')
    np.save(whole/(case+'.npy'), fa, allow_pickle=False); np.save(roi/(case+'.npy'), ra, allow_pickle=False)
    rec={'case_id':case,'z_indices':zs,'image_member_sha256':image_hash,'shape':list(fa.shape),'dtype':str(fa.dtype),'whole_box':boxes,'roi_box':roi_boxes,'whole_sha256':sha(whole/(case+'.npy')),'roi_sha256':sha(roi/(case+'.npy')),'labels_opened':0,'test_case':False,'seconds':None}
    receipt.write_text(json.dumps(rec, sort_keys=True, indent=2)+'\n')
    print('DONE', ni, len(rows), case, flush=True)

manifest={'stage':'Round18 V12 image-only extraction','cases':len(rows),'files':{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*.npy'))},'receipts':{p.name:sha(p) for p in sorted(out.glob('*.json'))},'labels_opened':0,'test_cases_opened':0,'declaration_sha256':sha(ROOT/'audit/round18/DECLARED.md'),'frozen_v31_sha256':sha(ROOT/'audit/round9/FROZEN_V31.md'),'free_gib':free_gib()}
(out/'MANIFEST.json').write_text(json.dumps(manifest, sort_keys=True, indent=2)+'\n')
(out/'MANIFEST.sha256').write_text(sha(out/'MANIFEST.json')+'  MANIFEST.json\n')
print('SEALED', sha(out/'MANIFEST.json'), flush=True)
