import os, sys, time, json, importlib.util, zipfile, socket
from pathlib import Path
import numpy as np

ROOT = Path('/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO')
SCR = Path.home() / 'stego_scratch' / 'round18'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
socket.socket.connect = lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError('network disabled for Round 18 timing'))
LOCAL_MODEL = Path.home() / 'stego_scratch' / 'round16'
sys.path[:0] = [str(LOCAL_MODEL), str(ROOT / 'src'), str(ROOT / 'audit' / 'round16' / 'stageA_support'), str(ROOT / 'audit' / 'round13')]

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Bind the local scratch implementation before the frozen V3 helper imports its model.
local_modules = load_module('modules', LOCAL_MODEL / 'modules.py')
sys.modules['modules'] = local_modules
stage = load_module('round16_stage', ROOT / 'audit/round16/stageA_support/stageA_run.py')
v3 = load_module('round8_v3', ROOT / 'audit/round8/v3.py')

dev = set((ROOT / 'audit/round15/DEVELOPMENT.txt').read_text().split())
records = json.loads((ROOT / 'audit/round13/HEADER_CENSUS.json').read_text())['records']
rows = sorted([r for r in records if r['case_id'] in dev], key=lambda r: r['case_id'])
row = rows[0]
meta = json.loads((Path.home() / 'stego_scratch/round16_v2/features_third' / (row['case_id'] + '.json')).read_text())
zs = meta['z_indices'][:20]
model = v3.Model()
inputs = []
boxes = []
with zipfile.ZipFile(ROOT / 'external_data/amos22/amos22.zip') as z:
    volume, image_hash = stage.load_archive_vol(z, row)
    for zidx in zs:
        hu = volume[zidx]
        window = np.rint(stage.normalize_pixels(hu, 'CT', 1, 0, (-150, 250)) * 65535).astype(np.uint16).astype(np.float32) / 65535.
        box, _ = stage.body_box(window)
        inputs.append(stage.image_tensor(stage.crop_image(window, box), 448))
        boxes.append(box)
batch = __import__('torch').stack(inputs)
t0 = time.monotonic()
features = model.extract(batch, source='V12', fp16=True)
elapsed = time.monotonic() - t0
record = {
    'case': row['case_id'], 'slices': len(zs), 'z_indices': zs,
    'seconds': elapsed, 'seconds_per_slice': elapsed / len(zs),
    'projected_every_third_seconds': elapsed / len(zs) * 6768,
    'projected_every_third_hours': elapsed / len(zs) * 6768 / 3600,
    'feature_shape': list(features.shape), 'dtype': str(features.dtype),
    'labels_opened': 0, 'test_cases_opened': 0,
}
(ROOT / 'audit/round18/V12_TIMING.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
